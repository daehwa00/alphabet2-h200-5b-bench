"""Causal A2 and complex WY ablations. Complex features use [real | imag]."""

import math

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-6
NAMES = ("a2_causal", "a2_wy_unitary_3m", "a2_wy_delta_3m", "a2_wy_delta_addr_3m")


def split(z):
    return torch.cat((z.real, z.imag), -1)


def complexify(x):
    return torch.complex(*x.chunk(2, -1))


def channel(d):
    return nn.RMSNorm(d, eps=EPS)


class WY(nn.Module):
    """Separate or shared Q/K lifts and a 32 x 128 complex state per head."""

    def __init__(self, arm, d):
        super().__init__()
        self.arm = arm
        self.h = h = d // 64
        if arm == 3:
            self.k_lift = nn.Parameter(torch.randn(h, 64, 256) / math.sqrt(64))
            self.addr_bias = nn.Parameter(torch.full((2, h, 256), -0.15))
            self.kappa = nn.Parameter(torch.linspace(0.95, 0.05, h).logit())
        else:
            self.lift = nn.Parameter(torch.randn(2, h, 32, 256) / math.sqrt(32))
        self.controls = nn.Parameter(torch.randn(h, 128, 3) * 0.025)
        self.theta = nn.Parameter(torch.linspace(-1.2, 1.2, h))
        self.alpha_bias = nn.Parameter(torch.linspace(2.0, 5.0, h))
        self.beta_bias = nn.Parameter(torch.zeros(h))
        if arm in (2, 3):
            # The extra gate consumes no RNG, preserving every shared weight.
            self.erase = nn.Parameter(torch.zeros(h, 128))
            self.erase_bias = nn.Parameter(torch.zeros(h))


class BaseBlock(nn.Module):
    def __init__(self, arm, d):
        super().__init__()
        self.arm = arm
        self.physics = WY(arm, d)
        w = 3 * d if arm == 3 else (d if arm == 0 else 2 * d)
        self.in_norm = channel(d)
        if arm == 3:
            rank = max(16, d // 8)
            self.qk = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.q_delta = nn.Sequential(
                nn.Linear(d, rank, bias=False),
                nn.SiLU(),
                nn.Linear(rank, d, bias=False),
            )
            nn.init.zeros_(self.q_delta[-1].weight)
        else:
            self.project = nn.Linear(d, w, bias=False)
        self.conv = nn.Conv1d(w, w, 4, groups=w)
        self.gate = nn.Linear(d, d, bias=False)
        self.out_norm = channel(d)
        self.out = nn.Linear(d, d, bias=False)
        self.ff_norm = channel(d)
        hidden = round(992 * d / 512) - (
            round(
                (d * d + 2 * d * 5 + self.physics.h * (2 * 32 * 256 + 128 * 3))
                / (3 * d)
            )
            if arm
            else 0
        )
        if arm == 3:
            # Lift size is unchanged. Offset the residual, extra conv channels,
            # address biases and per-head mixing coefficients with SwiGLU.
            extra = 2 * d * rank + 5 * d + self.physics.h * (2 * 256 + 1)
            hidden -= round(extra / (3 * d))
        self.up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)


def project(layer, x):
    # Avoid a GEMV/GEMM reduction-order change on CPU single-sequence decode.
    # Only pointwise modules may be passed, never a convolution or the scan.
    if x.device.type == "cpu" and x.shape[:2] == (1, 1):
        return layer(F.pad(x, (0, 0, 0, 1)))[:, :1].contiguous()
    return layer(x)


def zero_projection(d, h):
    m = nn.Linear(d, h, bias=False)
    nn.init.zeros_(m.weight)
    return m


def affine_prefix(a, b):
    """Inclusive pairs for EMA. Pair reduction and interleaving take linear work."""
    t = b.shape[1]
    if t == 1:
        return a, b
    odd = a[:, 1::2]
    aa, bb = affine_prefix(
        odd * a[:, : t - 1 : 2], odd * b[:, : t - 1 : 2] + b[:, 1::2]
    )
    even = a[:, 2::2]
    count = even.shape[1]
    ae = torch.cat((a[:, :1], even * aa[:, :count]), 1)
    be = torch.cat((b[:, :1], even * bb[:, :count] + b[:, 2::2]), 1)
    if t % 2:
        aa = torch.cat((aa, aa[:, :1]), 1)
        bb = torch.cat((bb, bb[:, :1]), 1)
    return (
        torch.stack((ae, aa), 2).flatten(1, 2)[:, :t],
        torch.stack((be, bb), 2).flatten(1, 2)[:, :t],
    )


def serial(q, k, v, alpha, theta, r, beta, reset=None, state=None):
    """O(d_k d_v) independent complex recurrence. Also used by step()."""
    q, k, v = map(complexify, (q, k, v.to(q.dtype)))
    if state is None:
        state = q.new_zeros((q.size(0), q.size(2), 32, 128))
    if reset is not None:
        alpha = alpha.masked_fill(reset[..., None], 0.0)
    c = r * torch.exp(1j * theta) - 1
    out = []
    for qi, ki, vi, ai, wi, ci in zip(
        *(t.unbind(1) for t in (q, k, v, alpha, beta, c))
    ):
        prev = ai[..., None, None] * state
        d = (prev @ ki[..., None]).squeeze(-1) * ci[..., None] + wi[..., None] * vi
        state = prev + d[..., None] * ki.conj()[..., None, :]
        out.append((state @ qi[..., None]).squeeze(-1))
    return split(torch.stack(out, 1)), state


class Block(BaseBlock):
    def configure(self, arm, d, layers):
        self.arm = arm
        h = self.physics.h
        if arm == 4:
            self.gamma = nn.Parameter(torch.full((2 * h,), -math.log(19)))
            self.eta = nn.Parameter(torch.zeros(2 * h))
            self.center_norm = channel(64)
            self.shift_proj = zero_projection(d, h)
            self.shift_bias = nn.Parameter(torch.linspace(-2.0, 2.2, h))

    def convolve(self, drive, cache, reset):
        # drive is B,T,C. A reset clears all three look-back positions.
        hist = None if cache is None else cache.history
        x = F.pad(drive, (0, 0, 3, 0)) if hist is None else torch.cat((hist, drive), 1)
        if reset is None:
            y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        else:
            segment = F.pad(reset.long().cumsum(1), (3, 0))
            windows = x.unfold(1, 4, 1)
            valid = segment.unfold(1, 4, 1) == segment[:, 3:, None]
            taps = windows.masked_fill(~valid[:, :, None, :], 0.0)
            y = (taps * self.conv.weight[:, 0]).sum(-1) + self.conv.bias
            y = y.to(x.dtype)
            x = x.masked_fill((segment != segment[:, -1:])[..., None], 0.0)
        if cache is not None:
            cache.history = x[:, -3:].clone()
        return y

    def shifted(self, p, u, reset, cache):
        # As in va25_v5.center, the current token is excluded from its mean.
        b, t, _, h, _ = p.shape
        x = F.rms_norm(p.contiguous().flatten(2, 3), (64,), None, EPS)
        gamma = self.gamma.sigmoid()[:, None]
        eta = self.eta.sigmoid()[:, None]
        start = (
            x.new_zeros((b, 2 * h, 64))
            if cache is None or cache.mean is None
            else cache.mean
        )
        a = (1 - gamma).expand(b, t, -1, -1)
        if reset is not None:
            a = a.masked_fill(reset[..., None, None], 0.0)
        if x.is_cuda and x.dtype != torch.float64 and cache is None:
            coeff, add = affine_prefix(a, x * gamma)
            means = coeff * start[:, None] + add
        else:
            # Independent serial implementation for decoding and CPU/FP64 oracles.
            state = start
            history = []
            for coef, token in zip(a.unbind(1), x.unbind(1)):
                state = coef * state + gamma * token
                history.append(state)
            means = torch.stack(history, 1)
        prev = torch.cat((start[:, None], means[:, :-1]), 1)
        if reset is not None:
            prev = prev.masked_fill(reset[..., None, None], 0.0)
        qp, kp = self.center_norm(x - eta * prev).reshape(b, t, 2, h, 64).unbind(2)
        first = (
            kp.new_zeros((b, 1, h, 64))
            if cache is None or cache.key is None
            else cache.key[:, None]
        )
        old = torch.cat((first, kp[:, :-1]), 1)
        valid = (torch.arange(t, device=p.device)[None, :] > 0).expand(b, t)
        if cache is not None and cache.valid is not None:
            valid = valid | cache.valid[:, None]
        if reset is not None:
            valid = valid & ~reset
        old = old.masked_fill(~valid[..., None, None], 0.0)
        shift = (project(self.shift_proj, u).to(p.dtype) + self.shift_bias).sigmoid()
        if cache is not None:
            cache.mean = means[:, -1].clone()
            cache.key = kp[:, -1].clone()
            cache.valid = torch.ones(b, dtype=torch.bool, device=p.device)
        s = shift[..., None]
        return torch.stack((qp, (1 - s) * kp + s * old), 2), torch.where(
            valid[..., None], 1.0, 1 - shift
        )


class LM(nn.Module):
    def __init__(self, arm, d=512, layers=12, vocab=32768, backend="orig"):
        super().__init__()
        if arm != 4 or backend not in ("orig", "fast") or d not in (128, 512):
            raise ValueError("Expected arm 3..7, backend orig/fast, width 128 or 512")
        self.arm, self.backend = arm, backend
        self.embed = nn.Embedding(vocab, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        # Construct all baseline layers first to preserve identical common draws.
        self.blocks = nn.ModuleList(Block(3, d) for _ in range(layers))
        self.final_norm = channel(d)
        before = sum(p.numel() for p in self.parameters())
        for block in self.blocks:
            block.configure(arm, d, layers)
        if arm == 7:
            self.k0 = nn.Sequential(channel(d), nn.Linear(d, 64, bias=False))
            self.v0 = nn.Sequential(channel(d), nn.Linear(d, d, bias=False))
        extra = sum(p.numel() for p in self.parameters()) - before
        old = self.blocks[0].down.in_features
        width = old - round(extra / (3 * d * layers))
        if width < 1:
            raise ValueError("Too few layers to match width")
        if width != old:
            for block in self.blocks:
                block.up = nn.Linear(d, 2 * width, bias=False)
                block.down = nn.Linear(width, d, bias=False)
        self.width = width


TARGET = 44_536_800


class Fixes(LM):
    def __init__(self, variant, d=512, layers=12, vocab=32768):
        if variant != "s3b":
            raise ValueError(variant)
        super().__init__(4, d, layers, vocab, backend="fast")
        self.variant = variant
        target = TARGET if d == 512 else count(self)
        for m in self.blocks:
            m.gate = nn.Sequential(nn.Linear(d, 64, bias=False), nn.Linear(64, d))
            nn.init.zeros_(m.gate[1].weight)
            nn.init.constant_(m.gate[1].bias, 1.27846454)
            m.out_norm = nn.RMSNorm(64, eps=1e-6)
        if variant != "s3a":
            for m in self.blocks:
                p = m.physics
                m.global_ctrl = nn.Linear(d, 4 * p.h)
                nn.init.zeros_(m.global_ctrl.weight)
                with torch.no_grad():
                    m.global_ctrl.bias.view(-1, 4).copy_(
                        torch.stack(
                            (p.alpha_bias, p.beta_bias, p.theta, p.erase_bias), -1
                        )
                    )
                del (
                    p.controls,
                    p.erase,
                    p.alpha_bias,
                    p.beta_bias,
                    p.theta,
                    p.erase_bias,
                )
        if variant == "s3c":
            for m in self.blocks:
                h = m.physics.h
                shape = (2, h, 256)
                m.scale = nn.Parameter(1 + 0.02 * torch.randn(shape))
                m.shift = nn.Parameter(0.02 * torch.randn(shape))
                with torch.no_grad():
                    m.scale[0].copy_(m.scale[1])
                    m.shift[0].copy_(m.shift[1])
                m.vlag_proj = zero_projection(d, h)
                m.vlag_bias = nn.Parameter(torch.full((h,), -2.2))
        self.width += round((target - count(self)) / (layers * d * 3))
        for m in self.blocks:
            if self.width != m.down.in_features:
                m.up = nn.Linear(d, 2 * self.width, bias=False)
                m.down = nn.Linear(self.width, d, bias=False)
            with torch.no_grad():
                m.out.weight.div_(math.sqrt(2 * layers))
                m.down.weight.div_(math.sqrt(2 * layers))


def count(m):
    return sum(p.numel() for p in m.parameters())


class Identity(Fixes):
    def __init__(self, arm, d=512, layers=12, vocab=32768):
        if arm != "s5_idconv":
            raise ValueError(arm)
        super().__init__("s3b", d, layers, vocab)
        self.variant = arm
        self.identity = arm in ("s5_idconv", "s5_init_all")
        self.theta0 = arm in ("s5_theta0", "s5_init_all")
        self.spectrum = arm in ("s5_spectrum", "s5_init_all")
        with torch.no_grad():
            for m in self.blocks:
                if self.identity:
                    m.conv.weight.zero_()[..., -1] = 1
                    # The fused convolution requires a tensor even without a bias.
                    zero = torch.zeros_like(m.conv.bias)
                    del m.conv.bias
                    m.conv.register_buffer("bias", zero)


class Init(Identity):
    def __init__(self, arm, d=512, layers=12, vocab=32768):
        if arm != "s6_k0v0":
            raise ValueError(arm)
        super().__init__("s5_idconv", d, layers, vocab)
        self.variant = arm
        h = d // 64
        target = count(self)
        if arm == "s6_k0v0":
            self.v0 = nn.Sequential(
                nn.RMSNorm(d, eps=1e-6), nn.Linear(d, d, bias=False)
            )
            self.k0 = nn.Sequential(
                nn.RMSNorm(d, eps=1e-6), nn.Linear(d, 64, bias=False)
            )
        with torch.no_grad():
            for m in self.blocks:
                m.kres_proj = zero_projection(d, h)
                m.kres_logit = nn.Parameter(torch.full((h,), -1.5))
                m.vres_logit = nn.Parameter(torch.full((h, 1), -1.5))
            # Keep the same gate/up rows and down columns in the common FFN.
            old = self.width
            self.width -= round((count(self) - target) / (3 * d * layers))
            if old != self.width:
                for m in self.blocks:
                    u = nn.Linear(d, 2 * self.width, bias=False)
                    v = nn.Linear(self.width, d, bias=False)
                    u.weight.view(2, self.width, d).copy_(
                        m.up.weight.view(2, old, d)[:, : self.width]
                    )
                    v.weight.copy_(
                        m.down.weight[:, : self.width] * math.sqrt(old / self.width)
                    )
                    m.up, m.down = u, v

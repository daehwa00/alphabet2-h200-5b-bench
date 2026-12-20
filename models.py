import torch
import torch.nn.functional as F

from llama import Llama
from reference import fp32
from s6 import Init, count


def sym():
    m = Init("s6_k0v0")
    with torch.no_grad():
        for layer in m.blocks:
            layer.up.weight = torch.nn.Parameter(
                layer.up.weight.view(2, m.width, 512)[:, :768]
                .flatten(0, 1)
                .contiguous()
            )
            layer.down.weight = torch.nn.Parameter(
                layer.down.weight[:, :768].contiguous() * (m.width / 768) ** 0.5
            )
            layer.up.out_features, layer.down.in_features = 1536, 768
    m.width = 768
    assert sum(layer.physics.h * 32 * 128 * 8 for layer in m.blocks) == 3145728
    assert m.k0[1].out_features == 64
    return m


NAMES = ("sym128_decorr", "llama_45m")


def make(name, device):
    torch.manual_seed(501)
    m = sym() if name == NAMES[0] else Llama()
    assert count(m) == (44251264 if name == NAMES[0] else 44708352)
    if device == "cuda" and name == NAMES[0]:
        from fast_s6.runtime import enable

        enable(m)
    return m.to(device)


def optimizer(m, lr):
    decay, skip = [], []
    for name, p in m.named_parameters():
        exempt = (
            p.ndim < 2
            or name == "embed.weight"
            or name.endswith((".addr_bias", ".vres_logit"))
        )
        (skip if exempt else decay).append(p)
    return torch.optim.AdamW(
        [dict(params=decay, weight_decay=0.1), dict(params=skip, weight_decay=0.0)],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
        capturable=isinstance(lr, torch.Tensor),
    )


def positions(reset):
    t = torch.arange(reset.size(1), device=reset.device)
    return t - torch.where(reset, t, 0).cummax(1).values


def llama(m, ids, reset, fast):
    x = m.embed(ids)
    b, t = ids.shape
    if reset is None:
        rope = m.rope[:, :, :t]
        mask = None
    else:
        rope = m.rope[:, 0, positions(reset)]
        if fast:
            starts = F.pad(
                reset.flatten().nonzero().flatten().int(), (0, 1), value=b * t
            )
        else:
            doc = reset.cumsum(1)
            mask = (doc[:, :, None] == doc[:, None, :]).tril()[:, None]
    if fast:
        from fast_common.swiglu import fused_swiglu
        from fast_common.tc_rms import rms
        from fast_common.tc_rope import rotate
        from fast_common.tc_varlen import varlen

        x = x.bfloat16()
        rope = rope.bfloat16().contiguous()
        for l in m.blocks:
            qkv = rotate(l.qkv(rms(x, l.in_norm.weight)), rope, False)
            x = x + l.out(varlen(qkv, starts, t))
            x = x + l.down(fused_swiglu(l.up(rms(x, l.ff_norm.weight))))
        return rms(x, m.final_norm.weight)
    c, s = rope.unbind(0)

    def rot(z):
        a, d = z.chunk(2, -1)
        return torch.cat((a * c - d * s, a * s + d * c), -1)

    for l in m.blocks:
        q, k, v = l.qkv(l.in_norm(x)).view(b, t, 3, 8, 64).unbind(2)
        y = F.scaled_dot_product_attention(
            rot(q).transpose(1, 2),
            rot(k).transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask,
            is_causal=mask is None,
        )
        x = x + l.out(y.transpose(1, 2).reshape(b, t, 512))
        a, d = l.up(l.ff_norm(x)).chunk(2, -1)
        x = x + l.down(F.silu(a) * d)
    return m.final_norm(x)


def hidden(m, ids, reset, fast=True):
    if isinstance(m, Llama):
        return llama(m, ids, reset, fast)
    if not fast:
        return fp32(m, ids, reset)
    from fast_s6.runtime import hidden as trunk

    return trunk(m, m.embed(ids), reset)


@torch.no_grad()
def verify(m):
    device = m.embed.weight.device
    gpu = device.type == "cuda"
    x = torch.randint(3, 32768, (2, 128), device=device)
    r = torch.zeros_like(x, dtype=torch.bool)
    r[:, [0, 11, 65, 112]] = True
    z = x.clone()
    z[:, :65] = torch.randint_like(z[:, :65], 3, 32768)
    if not isinstance(m, Llama):
        # Exercise learned convolution taps, including nonzero lookback.
        for layer in m.blocks:
            layer.conv.weight[..., :3].normal_(0, 0.03)
    with torch.autocast(device.type, torch.bfloat16, enabled=gpu):
        a, b = [hidden(m, t, r, gpu) for t in (x, z)]
        future = x.clone()
        future[:, 47:] = torch.randint_like(x[:, 47:], 3, 32768)
        future_leak = (hidden(m, future, r, gpu)[:, :47] - a[:, :47]).abs().max().item()
        assert future_leak == 0, future_leak
    leak = (a[:, 65:] - b[:, 65:]).abs().max().item()
    assert leak == 0 and not torch.equal(a[:, :65], b[:, :65]), leak
    ref = hidden(m, x, r, False)
    rel = ((a.float() - ref).norm() / ref.norm()).item()
    info = dict(leak=leak, future_leak=future_leak, relative_error=rel, params=count(m))
    assert rel < 0.15, info
    if gpu and not isinstance(m, Llama):
        parity = (ref - fp32(m, x, r, True)).abs().max().item()
        assert parity < 1.0e-4, parity
        info["fp32_max_error"] = parity
    return info

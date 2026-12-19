"""Bounded-memory tied linear + summed CE. First-order training gradients."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _ce(
        X,
        Y,
        Loss,
        Max,
        LogSum,
        Scale,
        V: tl.constexpr,
        BLOCK: tl.constexpr,
        BACK: tl.constexpr,
        ROUND: tl.constexpr,
    ):
        i = tl.program_id(0)
        j = tl.arange(0, BLOCK)
        p = X + i * V
        y = tl.load(Y + i)
        x = tl.load(p + j, j < V, other=-float("inf")).to(tl.float32)
        if BACK:
            logp = (x - tl.load(Max + i)) - tl.load(LogSum + i)
            scale = tl.load(Scale)
            if ROUND:
                logp = logp.to(tl.bfloat16).to(tl.float32)
                scale = scale.to(tl.bfloat16).to(tl.float32)
            g = (tl.exp(logp) - (j == y).to(tl.float32)) * scale
            tl.store(p + j, tl.where(y == -100, 0.0, g), j < V)
        else:
            m = tl.max(x, 0)
            s = tl.log(tl.sum(tl.exp(x - m), 0))
            # Invalid, non-ignored labels produce a nonfinite loss, never an OOB read.
            truth = tl.load(p + y, (y >= 0) & (y < V), other=float("nan")).to(
                tl.float32
            )
            tl.store(Max + i, m)
            tl.store(LogSum + i, s)
            value = s - (truth - m)
            if ROUND:
                value = value.to(tl.bfloat16).to(tl.float32)
            tl.store(Loss + i, tl.where(y == -100, 0.0, value))


@lru_cache(None)
def _amp_rounded(device):
    # NGC 25.11 rounds log-softmax to BF16 before the FP32 NLL reduction.
    # Other builds run all of CE in FP32. Probe once per device.
    with torch.autocast("cuda", torch.bfloat16):
        x = torch.zeros((2, 257), device=device, dtype=torch.bfloat16)
        target = torch.zeros(2, device=device, dtype=torch.long)
        val = torch.nn.functional.cross_entropy(x, target, reduction="none")
        return torch.equal(val, val.bfloat16().float())


def _project(h, w, y, loss, mx, ls, scale=None, rounded=False, tc_grad=False):
    logits = h @ w.T
    v = w.size(0)
    if rounded and scale is not None and not tc_grad:
        # The NGC AMP implementation saves a rounded log-softmax. Reproduce
        # its CUDA reduction order here: even a single changed BF16 value can
        # propagate across many layers and alter the next Adam update.
        logp = torch.ops.aten._log_softmax.default(logits, -1, False)
        logits.zero_()
        valid = y != -100
        logits.scatter_(
            1, y.masked_fill(~valid, 0)[:, None], (-scale * valid).to(h.dtype)[:, None]
        )
        return torch.ops.aten._log_softmax_backward_data.default(
            logits, logp, -1, h.dtype
        )
    if h.is_cuda and v <= 65536:
        with torch.cuda.device(h.device):
            _ce[(len(h),)](
                logits,
                y,
                loss,
                mx,
                ls,
                scale,
                v,
                triton.next_power_of_2(v),
                scale is not None,
                rounded,
                num_warps=16,
            )
    elif scale is None:
        loss.copy_(
            torch.nn.functional.cross_entropy(logits.float(), y, reduction="none")
        )
    else:
        prob = logits.float().softmax(-1)
        valid = y != -100
        prob[torch.arange(len(y), device=y.device), y.masked_fill(~valid, 0)] -= 1
        logits.copy_(prob * (scale * valid[:, None]))
    return logits


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, y, chunk, rounded, tc_grad):
        # Explicit casts in linear_ce_sum match autocast linear and its cast-back.
        with torch.autocast(h.device.type, enabled=False):
            loss, mx, ls = torch.empty(
                (3, len(y)), device=h.device, dtype=torch.float32
            ).unbind()
            for i in range(0, len(y), chunk):
                s = slice(i, i + chunk)
                _project(h[s], w, y[s], loss[s], mx[s], ls[s], rounded=rounded)
            ctx.tc_grad = tc_grad
            ctx.rounded = rounded
            ctx.chunk = chunk
            ctx.save_for_backward(h, w, y, mx, ls)
            return loss.sum()

    @staticmethod
    @once_differentiable
    def backward(ctx, scale):
        h, w, y, mx, ls = ctx.saved_tensors
        with torch.autocast(h.device.type, enabled=False):
            dh = torch.empty_like(h, memory_format=torch.contiguous_format)
            dw = torch.zeros_like(w, dtype=torch.float32)
            # Recompute one projection so arbitrary upstream scales round to
            # BF16 at the same point as autograd for autocast linear.
            for i in range(0, len(y), ctx.chunk):
                s = slice(i, i + ctx.chunk)
                g = _project(
                    h[s], w, y[s], None, mx[s], ls[s], scale, ctx.rounded, ctx.tc_grad
                )
                torch.mm(g, w, out=dh[s])
                if len(y) <= ctx.chunk:
                    # No cross-chunk accumulation. Use linear's native dW GEMM.
                    dw = torch.mm(g.T, h[s])
                elif h.is_cuda and h.dtype != torch.float32:
                    dw.add_(torch.mm(g.T, h[s], out_dtype=torch.float32))
                else:
                    dw.addmm_(g.float().T, h[s].float())
                del g
            return dh, dw.to(w.dtype), None, None, None, None


def linear_ce_sum(h, weight, targets, idx=None, *, chunk=2048, tc_grad=False):
    """Summed CE over all rows or over idx with already selected targets (train.prepare).

    h may be [B,T,D] or [N,D]. For dense targets, -100 is ignored, 0 is a
    normal class. For pad id 0 pass train.prepare's y and idx. Duplicated
    indices accumulate their gradients. Empty selections give zero.
    tc_grad uses saved row statistics for the rounded BF16 VJP instead of
    repeating the native reduction. This may change BF16 rounding at ties.
    """
    if (
        chunk < 1
        or h.ndim not in (2, 3)
        or weight.ndim != 2
        or h.size(-1) != weight.size(1)
    ):
        raise ValueError("expected positive chunk, h [...,D], weight [V,D]")
    h = h.flatten(0, -2)
    if idx is not None:
        h = h.index_select(0, idx)
    y = targets.reshape(-1).contiguous()
    if (
        y.dtype != torch.long
        or len(y) != len(h)
        or h.device != y.device
        or h.device != weight.device
    ):
        raise ValueError(
            "need one int64 target per selected hidden row on the same device"
        )
    if torch.is_autocast_enabled(h.device.type):
        dtype = torch.get_autocast_dtype(h.device.type)
        h, weight = h.to(dtype), weight.to(dtype)
    if h.dtype != weight.dtype or h.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("expected matching FP32 or BF16 tensors")
    rounded = (
        h.is_cuda
        and weight.size(0) <= 65536
        and h.dtype == torch.bfloat16
        and _amp_rounded(h.device)
    )
    return _LinearCE.apply(h, weight, y, chunk, rounded, tc_grad)

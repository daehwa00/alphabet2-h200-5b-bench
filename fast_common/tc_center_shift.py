"""Strictly previous EMA, key interpolation and their adjoints on [2,H,B*T,64]."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _compose(a, b, c, d):
    return a * c, b * c + d


@triton.jit
def _unit(x):
    r = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 64.0) + 1.0e-6)
    return x * r[:, None], r


@triton.jit
def _ema(
    P,
    G,
    E,
    Reset,
    Prev,
    DC,
    DP,
    Part,
    T,
    H: tl.constexpr,
    R: tl.constexpr,
    BACK: tl.constexpr,
):
    # Forward state at t excludes t. In reverse v_t is the cotangent
    # of the inclusive state at t. Both transitions stop at reset edges.
    bh = tl.program_id(0)
    sh = bh % (2 * H)
    b = bh // (2 * H)
    n = tl.num_programs(0) // (2 * H) * T
    base = sh * n + b * T
    g = tl.sigmoid(tl.load(G + sh))
    e = tl.sigmoid(tl.load(E + sh))
    j = tl.arange(0, 64)
    r = tl.arange(0, R)
    carry = tl.full((64,), 0.0, tl.float32)
    dg = tl.full((64,), 0.0, tl.float32)
    de = tl.full((64,), 0.0, tl.float32)
    for i in tl.range(0, tl.cdiv(T, R), num_stages=1):
        off = i * R + r
        t = T - 1 - off if BACK else off
        valid = off < T
        ix = (base + t[:, None]) * 64 + j[None, :]
        cut = t + 1 if BACK else t
        live = valid & (cut > 0) & (cut < T)
        if Reset is not None:
            live = live & ~tl.load(Reset + b * T + cut, live, 0).to(tl.int1)
        if BACK:
            v = -e * tl.load(DC + ix + 64, live[:, None], 0.0).to(tl.float32)
        else:
            prev_token = tl.load(P + ix - 64, live[:, None], 0.0).to(tl.float32)
            xold, _ = _unit(prev_token)
            v = g * xold
        coef = tl.where(live, 1.0 - g, 0.0)[:, None] + tl.full((R, 64), 0.0, tl.float32)
        v += tl.where((r == 0)[:, None], coef * carry[None, :], 0.0)
        _, state = tl.associative_scan((coef, v), 0, _compose)
        carry = tl.sum(tl.where((r == R - 1)[:, None], state, 0.0), 0)
        if BACK:
            prev = tl.load(Prev + ix, valid[:, None], 0.0).to(tl.float32)
            dc = tl.load(DC + ix, valid[:, None], 0.0).to(tl.float32)
            x, inv = _unit(tl.load(P + ix, valid[:, None], 0.0).to(tl.float32))
            dg += tl.sum((x - prev) * state, 0)
            de -= tl.sum(dc * prev, 0)
            dx = dc + g * state
            dp = (dx - x * (tl.sum(dx * x, 1) / 64.0)[:, None]) * inv[:, None]
            tl.store(DP + ix, dp, valid[:, None])
        else:
            tl.store(Prev + ix, state, valid[:, None])
    if BACK:
        tl.store(Part + bh, tl.sum(dg, 0) * g * (1.0 - g))
        tl.store(Part + bh + tl.num_programs(0), tl.sum(de, 0) * e * (1.0 - e))


@triton.jit
def _center(P, Prev, idx, valid, e):
    x = tl.load(P + idx, valid[:, None], 0.0).to(tl.float32)
    if Prev is not None:
        unit, _ = _unit(x)
        c = unit - e * tl.load(Prev + idx, valid[:, None], 0.0).to(tl.float32)
        return _unit(c)
    return x, tl.full((x.shape[0],), 1.0, tl.float32)


@triton.jit
def _mix(
    P,
    Prev,
    E,
    W,
    S,
    Reset,
    Y,
    A,
    DY,
    DA,
    DC,
    DW,
    DS,
    N,
    T,
    H: tl.constexpr,
    R: tl.constexpr,
    BACK: tl.constexpr,
):
    sh = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, 64)
    ix = (sh * N + row[:, None]) * 64 + j[None, :]
    valid = row < N
    if W is not None:
        w = tl.load(W + j)
        e = tl.sigmoid(tl.load(E + sh))
    else:
        w = tl.full((64,), 1.0, tl.float32)
        e = 0.0
    y, inv = _center(P, Prev, ix, valid, e)
    value = y * w[None, :]
    if BACK:
        grad = tl.load(DY + ix, valid[:, None], 0.0).to(tl.float32)
    if S is not None:  # noqa: SIM102 - specialize for no shift before branching on head.
        if sh >= H:
            si = row * H + sh - H
            live = valid & (row % T != 0)
            if Reset is not None:
                live = live & ~tl.load(Reset + row, valid, 0).to(tl.int1)
            s = tl.sigmoid(tl.load(S + si, valid, 0.0).to(tl.float32))
            old, _ = _center(P, Prev, ix - 64, live, e)
            old = old * w[None, :]
            if BACK:
                da = tl.load(DA + si, valid, 0.0).to(tl.float32)
                ds = tl.sum(grad * (old - value), 1) - tl.where(live, 0.0, da)
                tl.store(DS + si, ds * s * (1.0 - s), valid)
                nxt = valid & (row % T != T - 1)
                if Reset is not None:
                    nxt = nxt & ~tl.load(Reset + row + 1, nxt, 0).to(tl.int1)
                ns = tl.sigmoid(tl.load(S + si + H, nxt, 0.0).to(tl.float32))
                dy = tl.load(DY + ix + 64, nxt[:, None], 0.0).to(tl.float32)
                grad = grad * (1.0 - s[:, None]) + dy * ns[:, None]
            else:
                value = value * (1.0 - s[:, None]) + s[:, None] * old
                tl.store(A + si, tl.where(live, 1.0, 1.0 - s), valid)
    if BACK:
        if W is not None:
            tl.atomic_add(
                DW + (tl.program_id(0) % 64) * 64 + j,
                tl.sum(grad * y, 0),
                sem="relaxed",
            )
            du = grad * w[None, :]
            grad = (du - y * (tl.sum(du * y, 1) / 64.0)[:, None]) * inv[:, None]
        tl.store(DC + ix, grad, valid[:, None])
    else:
        tl.store(Y + ix, value, valid[:, None])


ROWS = 16
WARPS = 1


@torch.library.custom_op("a2tc::center_shift", mutates_args=())
def _forward(
    p: Tensor,
    g: Tensor | None,
    e: Tensor | None,
    w: Tensor | None,
    s: Tensor | None,
    reset: Tensor | None,
    t: int,
) -> list[Tensor]:
    _, h, n, _ = p.shape
    y, a, prev = _fake(p, g, e, w, s, reset, t)
    if g is not None:
        _ema[(n // t * 2 * h,)](
            p, g, e, reset, prev, None, None, None, t, h, ROWS, False, num_warps=WARPS
        )
    _mix[(triton.cdiv(n, 16), 2 * h)](
        p,
        prev if g is not None else None,
        e,
        w,
        s,
        reset,
        y,
        a,
        None,
        None,
        None,
        None,
        None,
        n,
        t,
        h,
        16,
        False,
    )
    return [y, a, prev]


@_forward.register_fake
def _fake(p, g, e, w, s, reset, t):
    return [
        torch.empty_like(p),
        torch.empty_like(s) if s is not None else p.new_empty((0,)),
        torch.empty_like(p) if g is not None else p.new_empty((0,)),
    ]


@torch.library.custom_op("a2tc::center_shift_vjp", mutates_args=())
def _backward(
    p: Tensor,
    g: Tensor | None,
    e: Tensor | None,
    w: Tensor | None,
    s: Tensor | None,
    reset: Tensor | None,
    t: int,
    prev: Tensor,
    dy: Tensor,
    da: Tensor,
) -> list[Tensor]:
    _, h, n, _ = p.shape
    dc = torch.empty_like(p)
    dw = w.new_zeros((64, 64)) if w is not None else None
    ds = torch.empty_like(s) if s is not None else None
    _mix[(triton.cdiv(n, 16), 2 * h)](
        p,
        prev if g is not None else None,
        e,
        w,
        s,
        reset,
        None,
        None,
        dy.contiguous(),
        da.contiguous(),
        dc,
        dw,
        ds,
        n,
        t,
        h,
        16,
        True,
    )
    if g is not None:
        dp = torch.empty_like(p)
        part = g.new_empty((2, n // t, 2 * h))
        _ema[(n // t * 2 * h,)](
            p, g, e, reset, prev, dc, dp, part, t, h, ROWS, True, num_warps=WARPS
        )
        dg, de = part.sum(1).unbind()
        out = [dp, dg.clone(), de.clone(), dw.sum(0)]
    else:
        out = [dc]
    return out if s is None else out + [ds]


@_backward.register_fake
def _fake_b(p, g, e, w, s, reset, t, prev, dy, da):
    return [torch.empty_like(x) for x in (p, g, e, w, s) if x is not None]


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:-1], output[-1])
    ctx.t = inputs[-1]
    ctx.mark_non_differentiable(output[-1])


def _back(ctx, grad):
    p, g, e, w, s, reset, prev = ctx.saved_tensors
    result = iter(_backward(p, g, e, w, s, reset, ctx.t, prev, grad[0], grad[1]))
    return tuple(next(result) if x is not None else None for x in (p, g, e, w, s)) + (
        None,
        None,
    )


_forward.register_autograd(_back, setup_context=_setup)


def center_shift(p, gamma, eta, weight, shift_logits, t, reset=None):
    """Return head-major pair and BT-head write mask. None disables either axis."""
    _, h, n, d = p.shape
    if (
        not p.is_cuda
        or p.shape[0] != 2
        or d != 64
        or t <= 0
        or n % t
        or not n
        or p.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("expected CUDA [2,H,B*T,64] FP32/BF16")
    for x, shape in (
        (gamma, (2 * h,)),
        (eta, (2 * h,)),
        (weight, (64,)),
        (shift_logits, (n // t, t, h)),
        (reset, (n // t, t)),
    ):
        if x is not None and (
            x.shape != shape or x.device != p.device or not x.is_contiguous()
        ):
            raise ValueError("invalid center or shift tensor")
    if reset is not None and reset.dtype != torch.bool:
        raise ValueError("reset must be a boolean BT mask")
    for param in (gamma, eta, weight, shift_logits):
        if param is not None and param.dtype != torch.float32:
            raise ValueError("expected FP32 center parameters and shift logits")
    if (gamma is None) != (eta is None) or (weight is None) != (gamma is None):
        raise ValueError("centering requires all three parameters")
    y, a, _ = _forward(p.contiguous(), gamma, eta, weight, shift_logits, reset, t)
    return y, a if shift_logits is not None else None

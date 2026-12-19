"""Bias-free identity-initialized depthwise conv with anchor interpolation.

Each program owns 32 key (and corresponding query) or value channels.
Forward gathers four source rows. Reverse gathers four output adjoints,
so overlapping windows need no atomics. Round at the original BF16 boundaries.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _source(
    X,
    D,
    K,
    V,
    G,
    S,
    t,
    j,
    h,
    valid,
    H: tl.constexpr,
    STR: tl.constexpr,
    VALUE: tl.constexpr,
):
    c = h * 64 + j
    x = tl.load(
        X + t[:, None] * STR + VALUE * H * 64 + c[None, :], valid[:, None], 0.0
    ).to(tl.float32)
    if VALUE:
        a = tl.load(V + t[:, None] * H * 64 + c[None, :], valid[:, None], 0.0).to(
            tl.float32
        )
        g = tl.sigmoid(tl.load(S + h))
        d = 0.0
        p = x + (a - x) * g
        q = 0.0
    else:
        a = tl.load(K + t[:, None] * 64 + j[None, :], valid[:, None], 0.0).to(
            tl.float32
        )
        g = tl.sigmoid(tl.load(G + t * H + h, valid, 0.0))
        d = tl.load(D + t[:, None] * H * 64 + c[None, :], valid[:, None], 0.0).to(
            tl.float32
        )
        p = x + (a - x) * g[:, None]
        dd = (d * (1.0 - g[:, None])).to(X.dtype.element_ty)
        q = (
            (p.to(X.dtype.element_ty).to(tl.float32) + dd.to(tl.float32))
            .to(X.dtype.element_ty)
            .to(tl.float32)
        )
    return p.to(X.dtype.element_ty).to(tl.float32), q, a - x, d, g


@triton.jit
def _anchor(
    X,
    D,
    K,
    V,
    G,
    S,
    W,
    Start,
    P,
    VR,
    VI,
    Z,
    DX,
    DD,
    DK,
    DV,
    DG,
    DS,
    DW,
    N,
    T: tl.constexpr,
    H: tl.constexpr,
    STR: tl.constexpr,
    R: tl.constexpr,
    VALUE: tl.constexpr,
    BACK: tl.constexpr,
):
    bid = tl.program_id(0)
    s = tl.program_id(1)
    h = s // 2
    t = bid * R + tl.arange(0, R)
    j = s % 2 * 32 + tl.arange(0, 32)
    c = h * 64 + j
    off = t[:, None] * H * 64 + c[None, :]
    iq = (h * N + t[:, None]) * 64 + j[None, :]
    iv = (t[:, None] * H + h) * 32 + tl.arange(0, 32)[None, :]
    stride = (1 + VALUE) * H * 64
    live = t < N
    acc = tl.full((R, 32), 0.0, tl.float32)
    aq = tl.full((R, 32), 0.0, tl.float32)
    if BACK:
        x, q, diff, d, g = _source(X, D, K, V, G, S, t, j, h, live, H, STR, VALUE)
    for lag in tl.static_range(4):
        if lag > 0:
            if BACK:
                live = live & ((t % T + lag) < T)
                if Start is not None:
                    live = live & ~tl.load(Start + t + lag, live, 0)
            else:
                live = live & (t % T >= lag)
                if Start is not None:
                    live = live & ~tl.load(Start + t - lag + 1, live, 0)
        w = tl.load(W + (stride + c) * 4 + 3 - lag)
        if not VALUE:
            wq = tl.load(W + c * 4 + 3 - lag)
        if BACK:
            if VALUE:
                if s % 2 == 0:
                    grad = tl.load(VR + iv + lag * H * 32, live[:, None], 0.0).to(
                        tl.float32
                    )
                else:
                    grad = tl.load(VI + iv + lag * H * 32, live[:, None], 0.0).to(
                        tl.float32
                    )
                z = tl.load(Z + off + lag * H * 64, live[:, None], 0.0).to(tl.float32)
                sig = tl.sigmoid(z)
                grad = (
                    (grad * sig * (1.0 + z * (1.0 - sig)))
                    .to(X.dtype.element_ty)
                    .to(tl.float32)
                )
            else:
                grad = tl.load(P + iq + H * N * 64 + lag * 64, live[:, None], 0.0).to(
                    tl.float32
                )
                gq = tl.load(P + iq + lag * 64, live[:, None], 0.0).to(tl.float32)
                aq += wq[None, :] * gq
                tl.store(DW + ((bid * 4 + 3 - lag) * 3 * H * 64) + c, tl.sum(q * gq, 0))
            acc += w[None, :] * grad
            tl.store(
                DW + ((bid * 4 + 3 - lag) * 3 * H * 64) + stride + c,
                tl.sum(x * grad, 0),
            )
        else:
            val, query, _, _, _ = _source(
                X, D, K, V, G, S, t - lag, j, h, live, H, STR, VALUE
            )
            acc += val * w[None, :]
            if not VALUE:
                aq += query * wq[None, :]
    ok = t < N
    if BACK:
        acc = acc.to(X.dtype.element_ty).to(tl.float32)
        if VALUE:
            tl.store(DV + off, acc * g, ok[:, None])
            tl.store(DS + bid * (2 * H) + s, tl.sum(acc * diff) * g * (1.0 - g))
            dx = acc * (1.0 - g)
        else:
            aq = aq.to(X.dtype.element_ty).to(tl.float32)
            acc = (acc + aq).to(X.dtype.element_ty).to(tl.float32)
            tl.store(DK + off, acc * g[:, None], ok[:, None])
            tl.store(DD + off, aq * (1.0 - g[:, None]), ok[:, None])
            tl.store(
                DG + t * H * 2 + s, tl.sum(acc * diff - aq * d, 1) * g * (1.0 - g), ok
            )
            dx = acc * (1.0 - g[:, None])
        tl.store(
            DX + t[:, None] * (2 * H * 64) + VALUE * H * 64 + c[None, :],
            dx,
            ok[:, None],
        )
    elif VALUE:
        tl.store(Z + off, acc, ok[:, None])
        val = acc * tl.sigmoid(acc)
        if s % 2 == 0:
            tl.store(VR + iv, val, ok[:, None])
        else:
            tl.store(VI + iv, val, ok[:, None])
    else:
        tl.store(P + iq, aq, ok[:, None])
        tl.store(P + iq + H * N * 64, acc, ok[:, None])


def _run(inputs, out, grad=None, *, tuned):
    x, d, k, v, g, s, w, start = inputs
    b, t, f = d.shape
    assert all(z.is_contiguous() for z in (d, k, v, g, s, w)) and (
        start is None or start.is_contiguous()
    )
    assert x.stride(0) == t * x.stride(1) and x.stride(2) == 1 and f % 64 == 0
    back = grad is not None
    for value in (False, True):
        # Keep a common 32-row DW reduction for both backward branches.
        rows = 16 if tuned and not back and not value else 32
        warps = 1 if tuned and (back or not value) else 2
        _anchor[(triton.cdiv(b * t, rows), f // 32)](
            *inputs,
            *out,
            *(grad if back else [None] * 7),
            b * t,
            t,
            f // 64,
            x.stride(1),
            rows,
            value,
            back,
            num_warps=warps,
        )


@torch.library.custom_op("fs6::anchor", mutates_args=())
def anchor(
    x: Tensor,
    d: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    s: Tensor,
    w: Tensor,
    start: Tensor | None,
    tuned: bool,
) -> list[Tensor]:
    args = (x, d, k, v, g, s, w, start)
    out = _shape(*args, tuned)
    _run(args, out, tuned=tuned)
    return out


@anchor.register_fake
def _shape(x, d, k, v, g, s, w, start, tuned):
    b, t, f = d.shape
    return [
        x.new_empty((2, f // 64, b * t, 64)),
        x.new_empty((b, t, f // 64, 32)),
        x.new_empty((b, t, f // 64, 32)),
        torch.empty_like(d),
    ]


def _setup(ctx, inputs, output):
    ctx.tuned = inputs[-1]
    ctx.save_for_backward(*inputs[:-1], output[-1])
    ctx.mark_non_differentiable(output[-1])


def _back(ctx, grad):
    *inputs, z = ctx.saved_tensors
    x, d, k, v, g, s, w, _start = inputs
    b, t, f = d.shape
    r = triton.cdiv(b * t, 32)
    dx, dd, dv = x.new_empty(x.shape), torch.empty_like(d), torch.empty_like(v)
    dk = g.new_empty((b, t, f // 64, 64))
    dg = g.new_empty((b, t, f // 64, 2))
    ds = s.new_empty((r, f // 64, 2))
    dw = w.new_empty((r, 4, 3 * f))
    _run(
        inputs,
        [u.contiguous() for u in grad[:3]] + [z],
        [dx, dd, dk, dv, dg, ds, dw],
        tuned=ctx.tuned,
    )
    return (
        dx,
        dd,
        dk.sum(2).to(k.dtype),
        dv,
        dg.sum(-1),
        ds.sum((0, 2)).view_as(s),
        dw.sum(0).T.contiguous().view_as(w),
        None,
        None,
    )


anchor.register_autograd(_back, setup_context=_setup)

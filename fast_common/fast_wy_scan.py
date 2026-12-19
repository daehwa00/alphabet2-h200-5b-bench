"""GH200 training path for zero-initialized WY, 128 complex keys and 32 values.

Launch plumbing follows scan.py and reuses its Triton primitives. The factor
budget is in padded B*T*H rows. Set it to zero for the low-memory strategy.
"""

import torch
from torch import Tensor
from torch.nn import functional as F

from scan import (
    _adjoint,
    _alloc,
    _basis,
    _controls,
    _features,
    _gram,
    _inverse,
    _pair,
    _read,
    _scan,
    _scores,
    _segments,
    _unpack,
)

from .tc_tiles import gram_read, key_grad


TC_TILES = {"gram": (64, 4)}

DEFAULT_LIMIT = 524288

# Frozen mixed-precision GH200 settings after bitwise filtering.
# Zero stages selects scan._scan. The alternative sweeps in tune_wy
# are benchmark candidates only: altered rounding fails the training gate.
# The single-sequence oracle also exercises the micro=32 launch settings.
_GEOMETRY = {
    "G": (64, 4),
    "L": (64, 4),
    "W": 4,
    "U": 4,
    "read": 4,
    "adjoint": 4,
    "dq": 4,
    "dk": 4,
    "scores": 4,
    "controls": 4,
}
CONFIG = {b: _GEOMETRY.copy() for b in range(1, 33)}


def _check(stage, x):
    if x.shape[1] == 128:
        try:
            torch.cuda.synchronize()
        except RuntimeError as e:
            raise RuntimeError("GPU failure in " + stage) from e


def _buffers(x, width):
    # The tensor-core path tags addresses with BF16. Keep sensitive work in
    # FP32 registers and round only at kernel boundaries.
    if x.dtype != torch.bfloat16:
        return _alloc(x, width)
    b, t, h, d = x.shape
    p = b * h * (t // 64)

    def pair(*shape):
        return _pair(shape, x, torch.float16)

    return (
        pair(b, t, h, width),
        pair(t // 64 + 1, b, h, width, d),
        x.new_empty((p, 256), dtype=torch.float32),
        pair(p, 64, 64),
        pair(p, 64, 64),
        pair(p, 64, 64),
        pair(p, 64, d),
        pair(p, 64, width),
    )


def _run(grid, *params, num_warps, num_stages):
    # Avoid speculative pipeline loads on short, reset-heavy sequences.
    warps = 2 if params[-2] and grid[0] >= 192 else num_warps
    _scan[grid](*params, num_warps=warps, num_stages=1)


def _gram_tuned(q, k, m, out, h, n, d, strict, mix):
    b = q[0].size(0)
    rows, warps = (
        CONFIG.get(b, {}).get("G" if strict else "L", (32, 4 if strict else 8))
        if mix
        else (32, 8)
    )
    _gram[(b * h * n * 64 // rows,)](
        q, k, m, out, h, n, d, strict, mix, rows, num_warps=warps
    )


@torch.library.custom_op("a2wyfast::forward", mutates_args=())
def _forward(args: list[Tensor], save: bool) -> list[Tensor]:
    q, k, v, a, g, w, r, _b0 = _unpack(args)
    width = v[0].size(-1)
    x = q[0]
    b, t, h, d = x.shape
    n, p, mix = t // 64, b * h * (t // 64), x.dtype != torch.float32
    cfg = CONFIG.get(b, {}) if mix else {}
    if x.dtype == torch.bfloat16:
        cfg = dict(_GEOMETRY, inverse=2)
    z, B, M, G, T, L, W, Y = _buffers(x, width)
    U = _pair((p, 64, width), x, Y[0].dtype)
    for j in range(2):
        B[j][0].zero_()
    _check("features", x)
    _segments[(p,)](a, r, M, h, n)
    _check("segments", x)
    if x.dtype == torch.bfloat16 and TC_TILES.get("gram"):
        bk, warps = TC_TILES["gram"]
        gram_read[(p,)](k, k, M, G, None, None, None, h, n, bk, False, num_warps=warps)
    else:
        _gram_tuned(k, k, M, G, h, n, d, 1, mix)
    _check("gram", x)
    _inverse[(p,)](G, g, T, h, n, num_warps=cfg.get("inverse", 4))
    _check("inverse", x)
    _basis[(p,)](T, v, g, w, M, U, h, n, width, False, mix, num_warps=cfg.get("U", 8))
    _basis[(p * d // 32,)](
        T, k, g, w, M, W, h, n, d, True, mix, num_warps=cfg.get("W", 4 if mix else 8)
    )
    _check("basis", x)
    _run(
        (b * h, width // 16),
        k,
        q,
        W,
        U,
        M,
        B,
        Y,
        z,
        B,
        M,
        h,
        n,
        d,
        width,
        mix,
        False,
        16,
        num_warps=4,
        num_stages=1,
    )
    _check("recurrence", x)
    if x.dtype == torch.bfloat16 and TC_TILES.get("read"):
        bk, warps = TC_TILES["read"]
        gram_read[(p,)](q, k, M, L, B, Y, z, h, n, bk, True, num_warps=warps)
    else:
        _gram_tuned(q, k, M, L, h, n, d, 0, mix)
        _check("query Gram", x)
        _read[(p,)](
            q, B, L, Y, M, z, h, n, b * h, d, width, mix, num_warps=cfg.get("read", 8)
        )
    _check("readout", x)
    return [*z, *B, M, *Y, *G, *T, *L, *W] if save else [*z, *B, M, *Y]


@_forward.register_fake
def _fake(args, save):
    x = args[0]
    z, B, M, G, T, L, W, Y = _buffers(x, args[4].size(-1))
    return [*z, *B, M, *Y, *G, *T, *L, *W] if save else [*z, *B, M, *Y]


@torch.library.custom_op("a2wyfast::backward", mutates_args=())
def _backward(
    args: list[Tensor], out: list[Tensor], grad: list[Tensor]
) -> list[Tensor]:
    q, k, v, _a, g, w, r, _b0 = _unpack(args)
    z, B, M = tuple(out[:2]), tuple(out[2:4]), out[4]
    Y = tuple(out[5:7])
    width = v[0].size(-1)
    x = q[0]
    b, t, h, d = x.shape
    n, p, mix = t // 64, b * h * (t // 64), x.dtype != torch.float32
    cfg = CONFIG.get(b, {}) if mix else {}
    if x.dtype == torch.bfloat16:
        cfg = dict(_GEOMETRY, inverse=2)
    if len(out) == 15:
        G, T, L, W = (tuple(out[i : i + 2]) for i in range(7, 15, 2))
    else:
        # Regenerate chunk-local factors with the same specialization as forward.
        # Neither the recurrent state sweep nor the model block is replayed.
        small = torch.float16 if mix else torch.float32
        G, T = (_pair((p, 64, 64), x) for _ in range(2))
        L = _pair((p, 64, 64), x, small)
        W = _pair((p, 64, d), x, small)
        _gram_tuned(k, k, M, G, h, n, d, 1, mix)
        _inverse[(p,)](G, g, T, h, n, num_warps=cfg.get("inverse", 4))
        _basis[(p * d // 32,)](
            T,
            k,
            g,
            w,
            M,
            W,
            h,
            n,
            d,
            True,
            mix,
            num_warps=cfg.get("W", 4 if mix else 8),
        )
        _gram_tuned(q, k, M, L, h, n, d, 0, mix)
        _check("query Gram", x)
    dz = tuple(u.contiguous() for u in grad[:2])
    db = _pair(B[0].shape, x, B[0].dtype)
    for j in range(2):
        db[j][-1].zero_()
    tail = torch.empty((p, width // 16), device=x.device, dtype=torch.float32)
    u = _pair(Y[0].shape, x, Y[0].dtype)
    dy = _pair(Y[0].shape, x, Y[0].dtype)
    _adjoint[(p,)](
        L, dz, u, h, n, width, mix, num_warps=cfg.get("adjoint", 4 if mix else 8)
    )
    _run(
        (b * h, width // 16),
        k,
        q,
        W,
        u,
        M,
        B,
        dy,
        dz,
        db,
        tail,
        h,
        n,
        d,
        width,
        mix,
        True,
        16,
        num_warps=8 if mix and width == 32 and d == 256 else 4,
        num_stages=1,
    )
    del u, W
    X = _pair(z[0].shape, x, z[0].dtype)
    _read[(p,)](
        k, B, G, Y, M, X, h, n, b * h, d, width, mix, num_warps=cfg.get("read", 8)
    )
    dq, dk, dv, da, dg, dw, _, _ = _unpack([torch.empty_like(u) for u in args])
    dx = _pair(z[0].shape, x, z[0].dtype)
    _controls[(p,)](
        T,
        dy,
        X,
        g,
        w,
        v,
        z,
        dz,
        tail,
        r,
        dx,
        dg,
        dw,
        dv,
        da,
        h,
        n,
        width,
        mix,
        num_warps=cfg.get("controls", 8),
    )
    del X, dy, G, T
    J, S = (_pair(L[0].shape, x, L[0].dtype) for _ in range(2))
    _scores[(p * 2,)](dz, Y, M, J, h, n, 0, width, mix, num_warps=cfg.get("scores", 8))
    _scores[(p * 2,)](dx, Y, M, S, h, n, 1, width, mix, num_warps=cfg.get("scores", 8))
    dq_tile = 64 if mix and d == 128 and width == 32 else 32
    _features[(p * d // dq_tile,)](
        dz,
        B,
        k,
        J,
        M,
        dq,
        h,
        n,
        d,
        width,
        mix,
        False,
        q,
        J,
        Y,
        db,
        b * h,
        num_warps=cfg.get("dq", 4 if mix else 8),
    )
    if x.dtype == torch.bfloat16 and TC_TILES.get("key"):
        bk, warps = TC_TILES["key"]
        key_grad[(p * d // bk,)](
            dx, B, k, S, M, dk, h, n, q, J, Y, db, bk, num_warps=warps
        )
    else:
        _features[(p * d // 32,)](
            dx,
            B,
            k,
            S,
            M,
            dk,
            h,
            n,
            d,
            width,
            mix,
            True,
            q,
            J,
            Y,
            db,
            b * h,
            num_warps=cfg.get("dk", 4 if mix else 8),
        )
    return [
        *dq,
        *dk,
        *dv,
        da,
        *dg,
        dw,
        db[0][0].float().clone(),
        db[1][0].float().clone(),
    ]


@_backward.register_fake
def _fake_backward(args, out, grad):
    return [torch.empty_like(x) for x in args[:10] + args[11:]]


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[0], *output)
    ctx.mark_non_differentiable(*output[2:])
    ctx.set_materialize_grads(False)


def _vjp(ctx, grad):
    saved = ctx.saved_tensors
    args, out = list(saved[:13]), list(saved[13:])
    dz = [
        g if g is not None else torch.zeros_like(o) for g, o in zip(grad[:2], out[:2])
    ]
    with torch.cuda.device(args[0].device):
        grads = _backward(args, out, dz + [torch.zeros_like(x) for x in args[11:]])
    return grads[:10] + [None, None, None], None


_forward.register_autograd(_vjp, setup_context=_setup)


def wy_scan(
    qr,
    qi,
    kr,
    ki,
    vr,
    vi,
    loga,
    gr,
    gi,
    w,
    *,
    max_bth=DEFAULT_LIMIT,
    resets=None,
    raw_output=False,
):
    """Split-complex BTHD inputs, zero initial state. Optional BT reset mask."""
    b, t, h, d = qr.shape
    xs = (qr, qi, kr, ki, vr, vi, loga, gr, gi, w)
    if (
        not qr.is_cuda
        or min(b, t, h) < 1
        or d != 128
        or vr.size(-1) != 32
        or qr.dtype not in (torch.float16, torch.float32, torch.bfloat16)
        or vr.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("expected CUDA tensors with Dk=128, Dv=32")
    for i, x in enumerate(xs):
        shape = (b, t, h, 128) if i < 4 else (b, t, h, 32) if i < 6 else (b, t, h)
        dtype = qr.dtype if i < 4 else vr.dtype if i < 6 else torch.float32
        if x.shape != shape or x.device != qr.device or x.dtype != dtype:
            raise ValueError("inconsistent WY feature or FP32 control")
    if qr.dtype == torch.bfloat16:
        # Never regenerate factors at a different rounding precision.
        max_bth = b * (t + 63) * h
    pad = -t % 64
    packed = [
        (F.pad(x, (0, 0) * (x.ndim - 2) + (0, pad)) if pad else x).contiguous()
        for x in xs
    ]
    if resets is None:
        reset = torch.zeros((b, t + pad), device=qr.device, dtype=torch.bool)
        reset[:, 0] = True
    else:
        if (
            resets.shape != (b, t)
            or resets.dtype != torch.bool
            or resets.device != qr.device
        ):
            raise ValueError("expected boolean BT resets")
        reset = F.pad(resets, (0, pad)).contiguous()
        reset[:, 0] = True
    init = [qr.new_zeros((b, h, 32, d), dtype=torch.float32) for _ in range(2)]
    with torch.cuda.device(qr.device):
        out = _forward(packed + [reset] + init, b * (t + pad) * h <= max_bth)
    if raw_output:
        return out[0][:, :t], out[1][:, :t]
    return out[0][:, :t].to(vr.dtype), out[1][:, :t].to(vr.dtype)

"""Unit addresses with optional Step +1 nonlinear lift. Only BF16 feature buffers."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _tile(
    tile,
    Z,
    B,
    K,
    Q0,
    Q1,
    K0,
    K1,
    DZ,
    DB,
    DK,
    N,
    H: tl.constexpr,
    R: tl.constexpr,
    BACK: tl.constexpr,
    SHARDS: tl.constexpr = 0,
    SR=None,
    SI=None,
    SampleAt=None,
    Gain=None,
    Offset=None,
    DGain=None,
    DOffset=None,
):
    s = tl.program_id(2)
    h = tl.program_id(1)
    sh = s * H + h
    t = tile * R + tl.arange(0, R)
    j = tl.arange(0, 128)
    ix = ((h * 2 + s) * N + t[:, None]) * 256 + j[None, :]
    dst = (t[:, None] * H + h) * 128 + j[None, :]
    x = tl.load(Z + ix).to(tl.float32)
    y = tl.load(Z + ix + 128).to(tl.float32)
    if Gain is not None:
        a0 = tl.load(Gain + sh * 256 + j)
        a1 = tl.load(Gain + sh * 256 + 128 + j)
        x0 = x
        y0 = y
        x = x * a0[None, :] + tl.load(Offset + sh * 256 + j)[None, :]
        y = y * a1[None, :] + tl.load(Offset + sh * 256 + 128 + j)[None, :]
    if B is not None:
        p = tl.maximum(0.0, x + tl.load(B + sh * 256 + j[None, :]))
        q = tl.maximum(0.0, y + tl.load(B + sh * 256 + 128 + j[None, :]))
        k = tl.sigmoid(tl.load(K + h))
        u = (1.0 - k) * p * p * p + k * x
        v = (1.0 - k) * q * q * q + k * y
        peak = tl.max(tl.maximum(tl.abs(u), tl.abs(v)), 1)
        scale = tl.where(peak > 1.0e16, 1.0 / peak, 1.0)
        u = u * scale[:, None]
        v = v * scale[:, None]
    else:
        u = x
        v = y
    norm = tl.sum(u * u + v * v, 1)
    r = tl.where(norm > 1.0e-16, tl.rsqrt(tl.maximum(norm, 1.0e-16)), 0.0)
    a = tl.where(
        (norm > 1.0e-16)[:, None], u * r[:, None], (j == 0)[None, :].to(tl.float32)
    )
    b = v * r[:, None]
    if BACK:
        if s == 0:
            ga = tl.load(Q0 + dst).to(tl.float32)
            gb = tl.load(Q1 + dst).to(tl.float32)
        else:
            ga = tl.load(K0 + dst).to(tl.float32)
            gb = tl.load(K1 + dst).to(tl.float32)
            if SR is not None:
                # Sparse cotangent from the lag loss, no full-size scatter.
                off = ((t[:, None] // 64) * H + h) * 128 + j[None, :]
                ok = (t[:, None] % 64) == tl.load(SampleAt)
                ga += tl.load(SR + off, ok, 0.0).to(tl.float32)
                gb += tl.load(SI + off, ok, 0.0).to(tl.float32)
        proj = tl.sum(a * ga + b * gb, 1)
        du = (ga - proj[:, None] * a) * r[:, None]
        dv = (gb - proj[:, None] * b) * r[:, None]
        if B is not None:
            du = du * scale[:, None]
            dv = dv * scale[:, None]
            dp = 3.0 * (1.0 - k) * p * p * du
            dq = 3.0 * (1.0 - k) * q * q * dv
            dk = tl.sum(du * (x - p * p * p) + dv * (y - q * q * q)) * k * (1.0 - k)
            if SHARDS:
                bidx = sh * SHARDS + tl.program_id(0) % SHARDS
                ixp = bidx * 256 + j
                tl.atomic_add(DB + ixp, tl.sum(dp, 0), sem="relaxed")
                tl.atomic_add(DB + ixp + 128, tl.sum(dq, 0), sem="relaxed")
                tl.atomic_add(DK + bidx, dk, sem="relaxed")
            else:
                ixp = (sh * tl.num_programs(0) + tl.program_id(0)) * 256 + j
                tl.store(DB + ixp, tl.sum(dp, 0))
                tl.store(DB + ixp + 128, tl.sum(dq, 0))
                tl.store(DK + sh * tl.num_programs(0) + tl.program_id(0), dk)
            du = k * du + dp
            dv = k * dv + dq
        if Gain is not None:
            tl.atomic_add(DGain + ixp, tl.sum(x0 * du, 0), sem="relaxed")
            tl.atomic_add(DGain + ixp + 128, tl.sum(y0 * dv, 0), sem="relaxed")
            tl.atomic_add(DOffset + ixp, tl.sum(du, 0), sem="relaxed")
            tl.atomic_add(DOffset + ixp + 128, tl.sum(dv, 0), sem="relaxed")
            du *= a0[None, :]
            dv *= a1[None, :]
        tl.store(DZ + ix, du)
        tl.store(DZ + ix + 128, dv)
    else:
        if s == 0:
            tl.store(Q0 + dst, a)
            tl.store(Q1 + dst, b)
        else:
            tl.store(K0 + dst, a)
            tl.store(K1 + dst, b)


@triton.jit
def _normalize(
    Z,
    B,
    K,
    Q0,
    Q1,
    K0,
    K1,
    DZ,
    DB,
    DK,
    N,
    H: tl.constexpr,
    R: tl.constexpr,
    BACK: tl.constexpr,
    SHARDS: tl.constexpr = 0,
    SR=None,
    SI=None,
    SampleAt=None,
):
    # Keep tile indexing separate. This shortens register lifetimes in the
    # one-warp SM90 VJP with the PyTorch 25.11 Triton compiler.
    _tile(
        tl.program_id(0),
        Z,
        B,
        K,
        Q0,
        Q1,
        K0,
        K1,
        DZ,
        DB,
        DK,
        N,
        H,
        R,
        BACK,
        SHARDS,
        SR,
        SI,
        SampleAt,
    )


FORWARD = (16, 8)


@torch.library.custom_op("s11::address", mutates_args=())
def address(z: Tensor, bias: Tensor | None, kappa: Tensor | None) -> list[Tensor]:
    h, _, n, _ = z.shape
    out = _fake(z, bias, kappa)
    if n % 8:
        raise ValueError("expected addresses padded to a multiple of eight rows")
    r, warps = FORWARD if bias is not None and n % FORWARD[0] == 0 else (8, 4)
    _normalize[(n // r, h, 2)](
        z, bias, kappa, *out, None, None, None, n, h, r, False, num_warps=warps
    )
    return out


@address.register_fake
def _fake(z, bias, kappa):
    return [z.new_empty((z.size(2), z.size(0), 128)) for _ in range(4)]


# The benchmark can replay the original (16, 4, 0) reduction for comparison.
VJP = (4, 1, 0)


@torch.library.custom_op("s11::address_grad", mutates_args=())
def _grad(
    z: Tensor,
    bias: Tensor | None,
    kappa: Tensor | None,
    grad: list[Tensor],
    offset: Tensor | None = None,
) -> list[Tensor]:
    h, _, n, _ = z.shape
    r, warps, shards = VJP if bias is not None else (8, 4, 0)
    dz = torch.empty_like(z)
    db = dk = None
    if bias is not None:
        alloc = bias.new_zeros if shards else bias.new_empty
        db = alloc((2, h, shards or n // r, 256))
        dk = alloc((2, h, shards or n // r))
    _normalize[(n // r, h, 2)](
        z,
        bias,
        kappa,
        *(x.contiguous() for x in grad[:4]),
        dz,
        db,
        dk,
        n,
        h,
        r,
        True,
        shards,
        grad[4].contiguous() if len(grad) > 4 else None,
        grad[5].contiguous() if len(grad) > 4 else None,
        offset,
        num_warps=warps,
    )
    return [dz] if bias is None else [dz, db.sum(2), dk.sum((0, 2))]


@_grad.register_fake
def _fake_grad(z, bias, kappa, grad, offset=None):
    return (
        [torch.empty_like(z)]
        if bias is None
        else [torch.empty_like(x) for x in (z, bias, kappa)]
    )


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _back(ctx, grad):
    results = _grad(*ctx.saved_tensors, grad)
    return tuple(results) if len(results) == 3 else (results[0], None, None)


address.register_autograd(_back, setup_context=_setup)

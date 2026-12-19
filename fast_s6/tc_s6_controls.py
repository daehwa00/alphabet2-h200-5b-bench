"""Read interleaved control columns in place and emit FP32 WY controls."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _controls(
    X,
    B,
    M,
    L,
    U,
    V,
    W,
    DX,
    DB,
    DM,
    N,
    H: tl.constexpr,
    STR: tl.constexpr,
    R: tl.constexpr,
):
    i = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, H)
    z = i[:, None] * H + j[None, :]
    x = i[:, None] * STR + 4 * j[None, :]
    ok = i[:, None] < N
    a = tl.sigmoid(tl.load(X + x, ok, 0.0).to(tl.float32) + tl.load(B + j * 4)[None, :])
    b = tl.sigmoid(
        tl.load(X + x + 1, ok, 0.0).to(tl.float32) + tl.load(B + j * 4 + 1)[None, :]
    )
    t = tl.load(X + x + 2, ok, 0.0).to(tl.float32) + tl.load(B + j * 4 + 2)[None, :]
    e = tl.sigmoid(
        tl.load(X + x + 3, ok, 0.0).to(tl.float32) + tl.load(B + j * 4 + 3)[None, :]
    )
    m = tl.load(M + z, ok, 0.0)
    r = tl.minimum(0.9999, e)
    s = tl.sin(t)
    c = tl.cos(t)
    if DX is None:
        tl.store(L + z, tl.log(tl.maximum(0.0001, tl.minimum(0.9999, a))), ok)
        tl.store(U + z, 1.0 - r * c, ok)
        tl.store(V + z, -r * s, ok)
        tl.store(W + z, b * m, ok)
    else:
        du = tl.load(U + z, ok, 0.0)
        dv = tl.load(V + z, ok, 0.0)
        dw = tl.load(W + z, ok, 0.0)
        da = tl.where(
            (a >= 0.0001) & (a <= 0.9999), tl.load(L + z, ok, 0.0) * (1.0 - a), 0.0
        )
        db = dw * m * b * (1.0 - b)
        dt = r * (du * s - dv * c)
        de = tl.where(e <= 0.9999, -(du * c + dv * s) * e * (1.0 - e), 0.0)
        tl.store(DM + z, dw * b, ok)
        p = tl.program_id(0) * H * 4 + 4 * j
        tl.store(DX + 4 * z, da, ok)
        tl.store(DX + 4 * z + 1, db, ok)
        tl.store(DX + 4 * z + 2, dt, ok)
        tl.store(DX + 4 * z + 3, de, ok)
        tl.store(DB + p, tl.sum(da, 0))
        tl.store(DB + p + 1, tl.sum(db, 0))
        tl.store(DB + p + 2, tl.sum(dt, 0))
        tl.store(DB + p + 3, tl.sum(de, 0))


@torch.library.custom_op("fs6::controls", mutates_args=())
def controls(x: Tensor, bias: Tensor, mask: Tensor) -> list[Tensor]:
    b, t, h = mask.shape
    out = _fake(x, bias, mask)
    assert x.stride(0) == t * x.stride(1) and x.stride(2) == 1 and mask.is_contiguous()
    _controls[(triton.cdiv(b * t, 64),)](
        x, bias, mask, *out, None, None, None, b * t, h, x.stride(1), 64
    )
    return out


@controls.register_fake
def _fake(x, bias, mask):
    return [torch.empty_like(mask) for _ in range(4)]


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _back(ctx, grad):
    x, bias, mask = ctx.saved_tensors
    b, t, h = mask.shape
    dx = x.new_empty(x.shape)
    db = bias.new_empty((triton.cdiv(b * t, 64), 4 * h))
    dm = torch.empty_like(mask)
    _controls[(len(db),)](
        x,
        bias,
        mask,
        *(z.contiguous() for z in grad),
        dx,
        db,
        dm,
        b * t,
        h,
        x.stride(1),
        64,
    )
    return dx, db.sum(0), dm


controls.register_autograd(_back, setup_context=_setup)

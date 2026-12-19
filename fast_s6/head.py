"""Step 3 CUDA kernels. Contiguous split planes are B,T,H,32."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _head(A, B, G, W, Y, D, DA, DB, DG, DW, R: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * R + tl.arange(0, R)
    j = tl.arange(0, 32)
    q = row[:, None] * 32 + j[None, :]
    i = row[:, None] * 64 + j[None, :]
    a = tl.load(A + q).to(tl.float32)
    b = tl.load(B + q).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + b * b, 1) / 64.0 + 1.0e-6)
    u = a * inv[:, None]
    v = b * inv[:, None]
    g = tl.load(G + i).to(tl.float32)
    h = tl.load(G + i + 32).to(tl.float32)
    s = tl.sigmoid(g)
    r = tl.sigmoid(h)
    w = tl.load(W + j)[None, :]
    z = tl.load(W + j + 32)[None, :]
    if D is None:
        tl.store(Y + i, u * w * g * s)
        tl.store(Y + i + 32, v * z * h * r)
    else:
        dy = tl.load(D + i).to(tl.float32)
        dz = tl.load(D + i + 32).to(tl.float32)
        du = dy * g * s
        dv = dz * h * r
        addr = (pid % 64) * 64 + j
        tl.atomic_add(DW + addr, tl.sum(du * u, 0), sem="relaxed")
        tl.atomic_add(DW + addr + 32, tl.sum(dv * v, 0), sem="relaxed")
        tl.store(DG + i, dy * u * w * s * (1.0 + g * (1.0 - s)))
        tl.store(DG + i + 32, dz * v * z * r * (1.0 + h * (1.0 - r)))
        da = du * w
        db = dv * z
        proj = tl.sum(da * u + db * v, 1) / 64.0
        tl.store(DA + q, (da - u * proj[:, None]) * inv[:, None])
        tl.store(DB + q, (db - v * proj[:, None]) * inv[:, None])


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


@torch.library.custom_op("s3::head", mutates_args=())
def head(a: Tensor, b: Tensor, g: Tensor, w: Tensor) -> Tensor:
    assert (
        g.is_contiguous()
        and g.numel() % 2048 == 0
        and w.shape == (64,)
        and a.is_contiguous()
        and b.is_contiguous()
    )
    out = torch.empty_like(g)
    _head[(g.numel() // 2048,)](
        a, b, g, w, out, None, None, None, None, None, 32, num_warps=2
    )
    return out


@head.register_fake
def _fake(a, b, g, w):
    return torch.empty_like(g)


@torch.library.custom_op("s3::head_grad", mutates_args=())
def _head_grad(a: Tensor, b: Tensor, g: Tensor, w: Tensor, d: Tensor) -> list[Tensor]:
    da, db, dg = [torch.empty_like(x) for x in (a, b, g)]
    dw = w.new_zeros((64, 64))
    _head[(g.numel() // 2048,)](
        a, b, g, w, None, d.contiguous(), da, db, dg, dw, 32, num_warps=2
    )
    return [da, db, dg, dw.sum(0)]


@_head_grad.register_fake
def _fake_grad(a, b, g, w, d):
    return [torch.empty_like(x) for x in (a, b, g, w)]


def _head_back(ctx, d):
    return tuple(_head_grad(*ctx.saved_tensors, d))


head.register_autograd(_head_back, setup_context=_save)

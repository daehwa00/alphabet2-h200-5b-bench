"""BF16 RMSNorm with FP32 row statistics and tiled weight-gradient reductions."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _rms(X, W, G, Y, Part, EPS: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, 512)
    ix = (i * R + tl.arange(0, R)[:, None]) * 512 + j[None, :]
    x = tl.load(X + ix).to(tl.float32)
    w = tl.load(W + j).to(tl.float32)
    a = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 512.0) + EPS)
    u = x * a[:, None]
    if G is None:
        y = u * w[None, :]
    else:
        g = tl.load(G + ix).to(tl.float32)
        dw = tl.sum(g * u, 0)
        tl.store(Part + i * 512 + j, dw)
        p = g * w[None, :]
        y = (p - u * (tl.sum(p * u, 1) * (1.0 / 512.0))[:, None]) * a[:, None]
    tl.store(Y + ix, y)


@torch.library.custom_op("a2tc::rms", mutates_args=())
def rms(x: Tensor, w: Tensor) -> Tensor:
    out = torch.empty_like(x)
    _rms[(x.numel() // 4096,)](x, w, None, out, None, 1.0e-6, 8)
    return out


@rms.register_fake
def _fake(x, w):
    return torch.empty_like(x)


@torch.library.custom_op("a2tc::rms_grad", mutates_args=())
def _grad(x: Tensor, w: Tensor, g: Tensor) -> list[Tensor]:
    out = torch.empty_like(x)
    partial = w.new_empty((x.numel() // 4096, 512))
    _rms[(len(partial),)](x, w, g.contiguous(), out, partial, 1.0e-6, 8)
    return [out, partial.sum(0)]


@_grad.register_fake
def _fake_grad(x, w, g):
    return [torch.empty_like(x), torch.empty_like(w)]


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _back(ctx, grad):
    return tuple(_grad(*ctx.saved_tensors, grad))


rms.register_autograd(_back, setup_context=_setup)

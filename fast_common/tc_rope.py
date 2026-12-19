"""Fused query/key RoPE for the matched LLaMA Flash SDPA benchmark."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _rotate(X, Y, C, T: tl.constexpr, OFFSET: tl.constexpr, BACK: tl.constexpr):
    t = tl.program_id(0)
    j = tl.arange(0, 512)
    i = t * 1536 + j // 32 * 64 + j % 32
    r = t * 32 + j % 32
    c = tl.load(C + r).to(tl.float32)
    s = tl.load(C + r + OFFSET).to(tl.float32)
    if BACK:
        s = -s
    a = tl.load(X + i).to(tl.float32)
    b = tl.load(X + i + 32).to(tl.float32)
    tl.store(Y + i, a * c - b * s)
    tl.store(Y + i + 32, a * s + b * c)
    vi = t * 1536 + 1024 + j
    tl.store(Y + vi, tl.load(X + vi))


@torch.library.custom_op("a2tc::rotate", mutates_args=())
def rotate(x: Tensor, rope: Tensor, back: bool) -> Tensor:
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _rotate[(x.size(0) * x.size(1),)](
        x.contiguous(), out, rope, x.size(1), rope.stride(0), back
    )
    return out


@rotate.register_fake
def _fake(x, rope, back):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])
    ctx.back = inputs[2]


def _back(ctx, grad):
    return rotate(grad, ctx.saved_tensors[0], not ctx.back), None, None


rotate.register_autograd(_back, setup_context=_setup)

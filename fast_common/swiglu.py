"""Fused BF16 and FP32 SwiGLU with the eager SiLU rounding boundary."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@triton.jit
def _kernel(
    X,
    Y,
    G,
    DX,
    N,
    H: tl.constexpr,
    BF: tl.constexpr,
    BACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i + (i // H) * H
    mask = i < N
    x = tl.load(X + j, mask, other=0.0).to(tl.float32)
    up = tl.load(X + j + H, mask, other=0.0).to(tl.float32)
    den = 1.0 + libdevice.exp(-x)
    gate = tl.div_rn(x, den)
    if BF:
        gate = gate.to(tl.bfloat16).to(tl.float32)
    if BACK:
        dy = tl.load(G + i, mask, other=0.0).to(tl.float32)
        dg = dy * up
        if BF:
            dg = dg.to(tl.bfloat16).to(tl.float32)
        sig = tl.div_rn(1.0 + tl.zeros([BLOCK], tl.float32), den)
        tl.store(DX + j, dg * sig * (1.0 + x * (1.0 - sig)), mask)
        tl.store(DX + j + H, dy * gate, mask)
    else:
        tl.store(Y + i, gate * up, mask)


def _launch(x, g=None):
    n = x.numel() // 2
    out = torch.empty_like(x) if g is not None else _fake(x)
    with torch.cuda.device(x.device):
        _kernel[(triton.cdiv(n, 512),)](
            x,
            out,
            g,
            out,
            n,
            x.size(-1) // 2,
            x.dtype == torch.bfloat16,
            g is not None,
            512,
            enable_fp_fusion=False,
        )
    return out


@torch.library.custom_op("a2fast::swiglu", mutates_args=())
def fused_swiglu(x: Tensor) -> Tensor:
    return _launch(x)


@fused_swiglu.register_fake
def _fake(x):
    return x.new_empty((*x.shape[:-1], x.size(-1) // 2))


@torch.library.custom_op("a2fast::swiglu_vjp", mutates_args=())
def _backward(x: Tensor, grad: Tensor) -> Tensor:
    return _launch(x, grad.contiguous())


@_backward.register_fake
def _fake_grad(x, grad):
    return torch.empty_like(x)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _vjp(ctx, grad):
    return _backward(ctx.saved_tensors[0], grad)


fused_swiglu.register_autograd(_vjp, setup_context=_setup)

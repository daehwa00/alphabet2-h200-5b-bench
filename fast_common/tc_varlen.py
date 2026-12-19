"""Use FlashAttention's packed-sequence entry point with a causal block per document."""

import torch


class _Flash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, starts, span):
        q, k, v = qkv.view(-1, 3, 8, 64).unbind(1)
        out, lse, rng, extra, _ = torch.ops.aten._flash_attention_forward.default(
            q, k, v, starts, starts, span, span, 0.0, True, False
        )
        ctx.save_for_backward(qkv, starts, out, lse, rng, extra)
        ctx.span = span
        return out.reshape(qkv.size(0), qkv.size(1), 512)

    @staticmethod
    def backward(ctx, grad):
        qkv, starts, out, lse, rng, extra = ctx.saved_tensors
        q, k, v = qkv.view(-1, 3, 8, 64).unbind(1)
        dq, dk, dv = torch.ops.aten._flash_attention_backward.default(
            grad.contiguous().view_as(out),
            q,
            k,
            v,
            out,
            lse,
            starts,
            starts,
            ctx.span,
            ctx.span,
            0.0,
            True,
            rng,
            extra,
        )
        return torch.stack((dq, dk, dv), 1).view_as(qkv), None, None


@torch.compiler.allow_in_graph
def varlen(qkv, starts, span):
    return _Flash.apply(qkv, starts, span)

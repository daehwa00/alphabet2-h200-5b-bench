"""Packed S6 block. All fast paths use the original parameter names."""

import torch
from torch.nn import functional as F

from fast_common.common_ops import native_fusions, swiglu
from fast_common.fast_wy_scan import wy_scan
from fast_common.tc_rms import rms

from .head import head


def norm(x, module):
    return rms(x.contiguous(), module.weight)


from .tc_address import _grad, address
from .tc_center import center_shift
from .tc_k0v0_conv import anchor
from .tc_s6_controls import controls


def lift(a, w):
    h, _, n, _ = a.shape
    return torch.bmm(a.view(h, 2 * n, 64), w.to(a.dtype)).view(h, 2, n, 256)


@torch.library.custom_op("fs6::remat", mutates_args=())
def remat(
    a: torch.Tensor, w: torch.Tensor, b: torch.Tensor, k: torch.Tensor
) -> list[torch.Tensor]:
    return address(lift(a, w), b, k)


@remat.register_fake
def _fake(a, w, b, k):
    return [a.new_empty((a.size(2), a.size(0), 128)) for _ in range(4)]


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _back(ctx, grad):
    a, w, b, k = ctx.saved_tensors
    dz, db, dk = _grad(lift(a, w), b, k, grad)
    dz = dz.flatten(1, 2)
    da = torch.bmm(dz, w.to(a.dtype).transpose(1, 2)).view_as(a)
    dw = torch.bmm(a.flatten(1, 2).transpose(1, 2), dz).to(w.dtype)
    return da, dw, db, dk


remat.register_autograd(_back, setup_context=_setup)


def block(m, x, start, k0, v0):
    b, t, d = x.shape
    p = m.physics
    h = p.h
    u = norm(x, m.in_norm)
    weights = (m.qk.weight, m.v_proj.weight, m.gate[0].weight, m.q_delta[0].weight)
    matrix = torch.cat(
        (*weights, m.kres_proj.weight, m.shift_proj.weight, m.global_ctrl.weight)
    )
    kv, lo, delta, kr, shift, scores = F.linear(u, matrix).split(
        (2 * d, 64, 64, h, h, 4 * h), -1
    )
    gate = m.gate[1](lo)
    delta = m.q_delta[2](F.silu(delta))
    p0, vr, vi, _ = anchor(
        kv,
        delta,
        k0,
        v0,
        kr.float() + m.kres_logit,
        m.vres_logit,
        m.conv.weight,
        start,
        True,
    )
    a, mask = center_shift(
        p0, m.gamma, m.eta, m.center_norm.weight, shift.float() + m.shift_bias, t, start
    )
    planes = remat(a, p.k_lift, p.addr_bias, p.kappa)
    qk = tuple(z.view(b, t, h, 128) for z in planes)

    y = wy_scan(
        *qk,
        vr,
        vi,
        *controls(scores, m.global_ctrl.bias, mask),
        resets=start,
        raw_output=True,
    )
    x = x + m.out(head(*y, gate, m.out_norm.weight))
    width = m.down.in_features
    up, down = m.up.weight, m.down.weight
    pad = (-width) % 64
    if pad:
        up = F.pad(up.view(2, width, d), (0, 0, 0, pad)).flatten(0, 1)
        down = F.pad(down, (0, pad))
    return x + F.linear(swiglu(F.linear(norm(x, m.ff_norm), up)), down)


def hidden(model, x, start=None):
    x = x.bfloat16()
    k0 = v0 = None
    if hasattr(model, "k0"):
        k0 = model.k0[1](norm(x, model.k0[0]))
        v0 = model.v0[1](norm(x, model.v0[0]))
    run = model.compiled_block
    for m in model.blocks:
        x = run(m, x, start, k0, v0)
    return norm(x, model.final_norm)


def enable(model):
    model.compiled_block = torch.compile(
        block, backend=native_fusions, fullgraph=True, dynamic=False
    )
    return model

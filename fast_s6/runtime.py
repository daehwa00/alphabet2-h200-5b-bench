"""Packed S6 block. All fast paths use the original parameter names."""

import torch
from torch.nn import functional as F

from fast_common.common_ops import native_fusions, swiglu
from fast_s6_extreme.wy import wy_scan
from decorr import remat_sampled, baseline, penalty, mask_weights
from fast_common.tc_rms import rms

from .head import head


def norm(x, module):
    return rms(x.contiguous(), module.weight)


from .tc_address import address
from .tc_center import center_shift
from .tc_k0v0_conv import anchor
from .tc_s6_controls import controls


def lift(a, w):
    h, _, n, _ = a.shape
    return torch.bmm(a.view(h, 2 * n, 64), w.to(a.dtype)).view(h, 2, n, 256)


def block(m, x, start, k0, v0, offset=None, recompute=True):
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
    if offset is None:
        planes = address(lift(a, p.k_lift), p.addr_bias, p.kappa)
    else:
        op = remat_sampled if recompute else baseline
        *planes, sr, si = op(a, p.k_lift, p.addr_bias, p.kappa, offset)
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
    x = x + m.down(swiglu(m.up(norm(x, m.ff_norm))))
    return x if offset is None else (x, sr, si)


def regularized(model, ids, start, valid, offset, recompute=True, mark=None):
    x = model.embed(ids).bfloat16()
    k0 = model.k0[1](norm(x, model.k0[0]))
    v0 = model.v0[1](norm(x, model.v0[0]))
    samples = []
    for m in model.blocks:
        x, sr, si = model.compiled_block(m, x, start, k0, v0, offset, recompute)
        samples.append((sr, si))
    mark("trunk")

    def pack(xs):
        return torch.stack(xs, 1).view(ids.size(0), ids.size(1) // 64, -1, 128)

    result = (
        norm(x, model.final_norm),
        penalty(*map(pack, zip(*samples)), mask_weights(ids, start, valid, offset)),
    )
    mark("decorr")
    return result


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

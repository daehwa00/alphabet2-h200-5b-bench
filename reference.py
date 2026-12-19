import torch
from torch.nn import functional as F

from s6 import serial


def wy(q, k, v, alpha, theta, r, beta, reset):
    from scan import va25_wy_triton

    assert q.dtype == k.dtype == v.dtype == torch.float32
    result = va25_wy_triton(
        *q.chunk(2, -1),
        *k.chunk(2, -1),
        *v.chunk(2, -1),
        alpha.log(),
        1 - r * theta.cos(),
        -r * theta.sin(),
        beta,
        doc_reset=reset,
    )
    return torch.cat(result, -1), None


def features(layer, u, k0, v0, reset):
    b, t, d = u.shape
    h = d // 64
    p = layer.physics
    k = layer.qk(u)
    qk = torch.stack((k + layer.q_delta(u), k), 2).view(b, t, 2, h, 64)
    v = layer.v_proj(u).view(b, t, h, 64)
    if k0 is not None:
        f = (layer.kres_proj(u) + layer.kres_logit).sigmoid()
        qk = torch.lerp(qk, k0[:, :, None, None, :], f[:, :, None, :, None])
        v = torch.lerp(v, v0.view_as(v), layer.vres_logit.sigmoid())
    drive = torch.cat((qk.flatten(2), v.flatten(2)), 2)
    w = layer.conv.weight
    if hasattr(layer, "tap_mask"):
        w = w * layer.tap_mask
    c = (
        layer.convolve(drive, None, reset)
        if reset is not None
        else F.conv1d(F.pad(drive.transpose(1, 2), (3, 0)), w, groups=3 * d).transpose(
            1, 2
        )
    )
    v = F.silu(c[..., 2 * d :]).reshape(b, t, h, 64)
    pair, mask = layer.shifted(c[..., : 2 * d].reshape(b, t, 2, h, 64), u, reset, None)
    z = torch.einsum("btshd,hdn->btshn", pair, p.k_lift)
    raw = torch.lerp(F.relu(z + p.addr_bias).pow(3), z, p.kappa.sigmoid()[:, None])
    e = raw.square().sum(-1, keepdim=True)
    q, k = torch.where(
        e > 1.0e-16,
        raw * e.clamp_min(1.0e-16).rsqrt(),
        F.pad(torch.ones_like(e), (0, 255)),
    ).unbind(2)
    la, lb, theta, er = layer.global_ctrl(u).view(b, t, h, 4).unbind(-1)
    alpha = la.sigmoid().clamp(1e-4, 1.0 - 1.0e-4)
    if hasattr(layer, "tau_raw"):
        E = e[:, :, 1, :, 0]
        strength = E / (E + (F.softplus(layer.tau_raw) + 0.001).square())
        theta = theta * (E / (E + 1.0e-6))
        r = 1 - er.sigmoid() * strength
        beta = 2 * lb.sigmoid() * strength
    else:
        r = er.sigmoid().clamp_max(1.0 - 1.0e-4)
        beta = lb.sigmoid()
    return q, k, v, alpha, theta, r, beta * mask


def fp32(m, ids, reset=None, fast=False):
    x = m.embed(ids)
    k0 = v0 = None
    if hasattr(m, "k0"):
        k0, v0 = m.k0(x), m.v0(x)
    for layer in m.blocks:
        u = layer.in_norm(x)
        q, k, v, alpha, theta, r, beta = features(layer, u, k0, v0, reset)
        y, _ = (wy if fast else serial)(q, k, v, alpha, theta, r, beta, reset)
        if hasattr(layer, "D"):
            y = y + (layer.D + 0.5 * layer.D_mod_proj(u).tanh())[..., None] * v
        if hasattr(layer, "dynamic"):
            h = layer.physics.h
            y = y + (0.5 * layer.dynamic(u).tanh().unflatten(-1, (h, h))) @ y
        out = layer.out_norm(y).flatten(2)
        x = x + layer.out(out * F.silu(layer.gate(u)))
        gate, value = layer.up(layer.ff_norm(x)).chunk(2, -1)
        x = x + layer.down(F.silu(gate) * value)
    return m.final_norm(x)

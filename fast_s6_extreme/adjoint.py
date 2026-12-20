"""Fuse state, symmetric key and causal query contributions within a chunk."""

import triton
import triton.language as tl
from scan import (
    _add,
    _conj,
    _dot,
    _get,
    _inner,
    _left,
    _mask,
    _mul,
    _put,
    _scale,
    _tokens,
    _tr,
)


@triton.jit
def features(
    DZ, DX, B, K, M, DQ, DK, H, N, Q, Y, DB, BK: tl.constexpr, JOINT: tl.constexpr
):
    p = tl.program_id(0) // (128 // BK)
    d = tl.program_id(0) % (128 // BK) * BK + tl.arange(0, BK)
    heads = tl.num_programs(0) // (128 // BK) // N
    t = tl.arange(0, 64)
    v = tl.arange(0, 32)
    i = _tokens(p, t, H, N)[:, None]
    idx = i * 128 + d[None, :]
    bi = ((p % N * heads + p // N) * 32 + v[:, None]) * 128 + d[None, :]
    a = tl.load(M + p * 256 + 128 + t[:, None])
    y = _get(Y, (p * 64 + t[:, None]) * 32 + v[None, :])
    dz = _get(DZ, i * 32 + v[None, :])
    j = _scale(_dot(dz, _tr(_conj(y)), True), _mask(M, p, t, t, 0))
    if JOINT:
        dq = _add(
            _scale(_dot(dz, _conj(_get(B, bi)), True), a), _dot(j, _get(K, idx), True)
        )
        _put(DQ, idx, dq)
    dk = _dot(_tr(_conj(j)), _get(Q, idx), True)
    dx = _get(DX, i * 32 + v[None, :])
    s = _scale(_dot(dx, _tr(_conj(y)), True), _mask(M, p, t, t, 1))
    dk = _add(dk, _dot(_add(s, _tr(_conj(s))), _get(K, idx), True))
    dk = _add(dk, _scale(_dot(dx, _conj(_get(B, bi)), True), a))
    dk = _add(
        dk,
        _scale(
            _dot(y, _conj(_get(DB, bi + heads * 4096)), True),
            tl.load(M + p * 256 + 192 + t[:, None]),
        ),
    )
    _put(DK, idx, dk)


@triton.jit
def read_controls(
    T,
    DY,
    B,
    G,
    K,
    Y,
    M,
    Gamma,
    W,
    Value,
    Z,
    DZ,
    Boundary,
    Reset,
    DX,
    DG,
    DW,
    DV,
    DA,
    H,
    N,
):
    p = tl.program_id(0)
    t = tl.arange(0, 64)
    v = tl.arange(0, 32)
    i = _tokens(p, t, H, N)
    j = i[:, None] * 32 + v[None, :]
    heads = tl.num_programs(0) // N
    x = (tl.full((64, 32), 0.0, tl.float32), tl.full((64, 32), 0.0, tl.float32))
    for l in tl.range(4, num_stages=1):
        d = l * 32 + tl.arange(0, 32)
        bi = ((p % N * heads + p // N) * 32 + v[:, None]) * 128 + d[None, :]
        x = _add(
            x, _dot(_get(K, i[:, None] * 128 + d[None, :]), _tr(_get(B, bi)), True)
        )
    x = _scale(x, tl.load(M + p * 256 + 128 + t[:, None]))
    x = _add(
        x,
        _dot(
            _get(G, p * 4096 + t[:, None] * 64 + t[None, :]),
            _get(Y, (p * 64 + t[:, None]) * 32 + v[None, :]),
            True,
        ),
    )
    r = _left(T, DY, p, t, v, H, N, 32, True, True)
    _put(DX, j, _mul(r, _scale(_conj(_get(Gamma, i[:, None])), -1.0)))
    dg = _mul(r, _conj(x))
    _put(DG, i, (-tl.sum(dg[0], 1), -tl.sum(dg[1], 1)))
    w = tl.load(W + i)
    _put(DV, j, _scale(r, w[:, None]))
    dw = _inner(r, _get(Value, j))
    tl.store(DW + i, dw)
    delta = _inner(_get(DZ, j), _get(Z, j)) - w * dw
    tail = tl.load(Boundary + p * 2) + tl.load(Boundary + p * 2 + 1)
    seg = tl.load(M + p * 256 + 64 + t)
    active = (seg[:, None] == seg[None, :]) & (t[:, None] <= t[None, :])
    da = tl.sum(tl.where(active, delta[None, :], 0.0), 1) + tl.where(
        seg == tl.max(seg, 0), tail, 0.0
    )
    tl.store(DA + i, tl.where(tl.load(Reset + i // H), 0.0, da))

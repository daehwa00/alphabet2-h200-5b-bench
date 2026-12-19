"""Hopper candidates for 64x64 WY chunks with half precision scratch storage."""

import triton
import triton.language as tl

from scan import _add, _conj, _dot, _get, _mask, _put, _scale, _tokens, _tr


@triton.jit
def gram_read(Q, K, M, L, B, Y, Z, H, N, BK: tl.constexpr, READ: tl.constexpr):
    p = tl.program_id(0)
    t = tl.arange(0, 64)
    v = tl.arange(0, 32)
    i = _tokens(p, t, H, N)[:, None]
    score = (tl.full((64, 64), 0.0, tl.float32), tl.full((64, 64), 0.0, tl.float32))
    out = (tl.full((64, 32), 0.0, tl.float32), tl.full((64, 32), 0.0, tl.float32))
    heads = tl.num_programs(0) // N
    for r in tl.range(0, 128 // BK, num_stages=1):
        d = r * BK + tl.arange(0, BK)
        q = _get(Q, i * 128 + d[None, :])
        k = _get(K, i * 128 + d[None, :])
        score = _add(score, _dot(q, _tr(_conj(k)), True))
        if READ:
            bi = ((p % N * heads + p // N) * 32 + v[:, None]) * 128 + d[None, :]
            out = _add(out, _dot(q, _tr(_get(B, bi)), True))
    a = _scale(score, _mask(M, p, t, t, 0 if READ else 1))
    _put(L, p * 4096 + t[:, None] * 64 + t[None, :], a)
    if READ:
        out = _scale(out, tl.load(M + p * 256 + 128 + t[:, None]))
        y = _get(Y, (p * 64 + t[:, None]) * 32 + v[None, :])
        out = _add(out, _dot(a, y, True))
        _put(Z, i * 32 + v[None, :], out)


@triton.jit
def key_grad(DX, B, K, S, M, DK, H, N, Q, J, Y, DB, BK: tl.constexpr):
    # S is strictly lower triangular. Build S + S^H before the K dot.
    p = tl.program_id(0) // (128 // BK)
    d = (tl.program_id(0) % (128 // BK)) * BK + tl.arange(0, BK)
    t = tl.arange(0, 64)
    v = tl.arange(0, 32)
    i = _tokens(p, t, H, N)[:, None]
    heads = tl.num_programs(0) // (128 // BK) // N
    bi = ((p % N * heads + p // N) * 32 + v[:, None]) * 128 + d[None, :]
    x = _scale(
        _dot(_get(DX, i * 32 + v[None, :]), _conj(_get(B, bi)), True),
        tl.load(M + p * 256 + 128 + t[:, None]),
    )
    a = p * 4096 + t[:, None] * 64 + t[None, :]
    s = _get(S, a)
    sym = _add(s, _tr(_conj(s)))
    idx = i * 128 + d[None, :]
    x = _add(x, _dot(sym, _get(K, idx), True))
    x = _add(x, _dot(_tr(_conj(_get(J, a))), _get(Q, idx), True))
    y = _get(Y, (p * 64 + t[:, None]) * 32 + v[None, :])
    db = _get(DB, bi + heads * 32 * 128)
    x = _add(
        x, _scale(_dot(y, _conj(db), True), tl.load(M + p * 256 + 192 + t[:, None]))
    )
    _put(DK, idx, x)

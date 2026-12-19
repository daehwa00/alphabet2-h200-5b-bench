"""SM90 address-tiled variants for the 128-key, 32-value complex sweep."""

import triton
import triton.language as tl

from scan import _add, _conj, _dot, _get, _put, _scale, _tokens, _tr


@triton.jit(do_not_specialize=["H", "N"])
def sweep(
    K,
    Q,
    W,
    U,
    M,
    B,
    Y,
    Z,
    DB,
    Boundary,
    H,
    N,
    D: tl.constexpr,
    V: tl.constexpr,
    MIX: tl.constexpr,
    BWD: tl.constexpr,
    TILE: tl.constexpr,
    STAGES: tl.constexpr,
):
    # Two retained 64-key panels per CTA. Don't split the reduction across
    # CTAs: every chunk needs the complete correction before its state write.
    h = tl.program_id(0)
    v = tl.program_id(1) * TILE + tl.arange(0, TILE)
    t = tl.arange(0, 64)
    d = tl.arange(0, 64)
    stride = tl.num_programs(0) * V * D
    base = (h * V + v[None, :]) * D + d[:, None]
    if BWD:
        s0 = _get(DB, base + N * stride)
        s1 = _get(DB, base + 64 + N * stride)
    else:
        s0 = _get(B, base)
        s1 = _get(B, base + 64)
    for c in tl.range(0, N, num_stages=STAGES):
        n = N - 1 - c if BWD else c
        p = h * N + n
        i = _tokens(p, t, H, N)[:, None]
        j = (p * 64 + t[:, None]) * V + v[None, :]
        decay = tl.load(M + p * 256 + 191)
        end = tl.load(M + p * 256 + 192 + t[:, None])
        y = _get(U, j)
        ix = i * D + d[None, :]
        iw = (p * 64 + t[:, None]) * D + d[None, :]
        w0 = _get(W, iw)
        w1 = _get(W, iw + 64)
        k0 = _scale(_get(K, ix), end)
        k1 = _scale(_get(K, ix + 64), end)
        if BWD:
            y = _add(y, _dot(k0, s0, True))
            y = _add(y, _dot(k1, s1, True))
            b0 = _get(B, base + (n + 1) * stride)
            b1 = _get(B, base + 64 + (n + 1) * stride)
            acc = tl.sum(s0[0] * b0[0] + s0[1] * b0[1]) + tl.sum(
                s1[0] * b1[0] + s1[1] * b1[1]
            )
            tl.store(Boundary + p * 2 + tl.program_id(1), acc)
        else:
            y = _add(y, _scale(_dot(w0, s0, True), -1.0))
            y = _add(y, _scale(_dot(w1, s1, True), -1.0))
        _put(Y, j, y)
        if BWD:
            a = tl.load(M + p * 256 + 128 + t[:, None])
            dz = _get(Z, i * V + v[None, :])
            q0 = _scale(_get(Q, ix), a)
            q1 = _scale(_get(Q, ix + 64), a)
            z0 = _dot(_tr(_conj(q0)), dz, True)
            z1 = _dot(_tr(_conj(q1)), dz, True)
            s0 = _add(
                _scale(s0, decay), _add(z0, _scale(_dot(_tr(_conj(w0)), y, True), -1.0))
            )
            s1 = _add(
                _scale(s1, decay), _add(z1, _scale(_dot(_tr(_conj(w1)), y, True), -1.0))
            )
            _put(DB, base + n * stride, s0)
            _put(DB, base + 64 + n * stride, s1)
        else:
            s0 = _add(_scale(s0, decay), _dot(_tr(_conj(k0)), y, True))
            s1 = _add(_scale(s1, decay), _dot(_tr(_conj(k1)), y, True))
            _put(B, base + (n + 1) * stride, s0)
            _put(B, base + 64 + (n + 1) * stride, s1)

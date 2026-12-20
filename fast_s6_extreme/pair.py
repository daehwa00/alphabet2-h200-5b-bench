"""128-token WY via block triangular composition of two 64-token solves.

Y0=U0-W0 S.  Y1=U1-W1 (decay0 S + K0_end^H Y0).
Thus U1'=U1-R U0 and W1'=decay0 W1-R W0 for R=W1 K0_end^H.
Both halves use the same incoming state. Emit midpoint for 64-token read/VJP.
"""

import triton
import triton.language as tl
from scan import _add, _conj, _dot, _get, _put, _scale, _tokens, _tr


@triton.jit
def compose(K, W, U, M, WP, UP, H, N):
    z = tl.program_id(0) // 3
    tile = tl.program_id(0) % 3
    p = 2 * z
    t = tl.arange(0, 64)
    j = (p * 64 + t[:, None]) * 128 + t[None, :]
    idx = _tokens(p, t, H, N)[:, None] * 128 + t[None, :]
    end = tl.load(M + p * 256 + 192 + t[:, None])
    r0 = _dot(_get(W, j + 8192), _tr(_conj(_scale(_get(K, idx), end))), True)
    r1 = _dot(_get(W, j + 8256), _tr(_conj(_scale(_get(K, idx + 64), end))), True)
    r = _add(r0, r1)
    if tile == 2:
        v = tl.arange(0, 32)
        i = (p * 64 + t[:, None]) * 32 + v[None, :]
        y = _add(_get(U, i + 2048), _scale(_dot(r, _get(U, i), True), -1.0))
        _put(UP, i - p * 1024, y)
    else:
        a = j + tile * 64
        w = _add(
            _scale(_get(W, a + 8192), tl.load(M + p * 256 + 191)),
            _scale(_dot(r, _get(W, a), True), -1.0),
        )
        _put(WP, a - p * 4096, w)


@triton.jit
def sweep128(K, W, U, WP, UP, M, B, Y, H, N, V: tl.constexpr):
    h = tl.program_id(0)
    t = tl.arange(0, 64)
    v = tl.program_id(1) * V + tl.arange(0, V)
    stride = tl.num_programs(0) * 4096
    base = (h * 32 + v[None, :]) * 128 + t[:, None]
    s0 = (tl.full((64, V), 0.0, tl.float32), tl.full((64, V), 0.0, tl.float32))
    s1 = (tl.full((64, V), 0.0, tl.float32), tl.full((64, V), 0.0, tl.float32))
    for c in tl.range(0, N // 2, num_stages=1):
        p = h * N + 2 * c
        j = (p * 64 + t[:, None]) * 32 + v[None, :]
        w = (p * 64 + t[:, None]) * 128 + t[None, :]
        wp = w - p * 4096
        y0 = _add(
            _add(_get(U, j), _scale(_dot(_get(W, w), s0, True), -1.0)),
            _scale(_dot(_get(W, w + 64), s1, True), -1.0),
        )
        y1 = _add(
            _add(_get(UP, j - p * 1024), _scale(_dot(_get(WP, wp), s0, True), -1.0)),
            _scale(_dot(_get(WP, wp + 64), s1, True), -1.0),
        )
        _put(Y, j, y0)
        _put(Y, j + 2048, y1)
        for l in tl.static_range(2):
            y = y0 if l == 0 else y1
            idx = _tokens(p + l, t, H, N)[:, None] * 128 + t[None, :]
            decay = tl.load(M + (p + l) * 256 + 191)
            end = tl.load(M + (p + l) * 256 + 192 + t[:, None])
            s0 = _add(
                _scale(s0, decay), _dot(_tr(_conj(_scale(_get(K, idx), end))), y, True)
            )
            s1 = _add(
                _scale(s1, decay),
                _dot(_tr(_conj(_scale(_get(K, idx + 64), end))), y, True),
            )
            _put(B, base + (2 * c + l + 1) * stride, s0)
            _put(B, base + 64 + (2 * c + l + 1) * stride, s1)

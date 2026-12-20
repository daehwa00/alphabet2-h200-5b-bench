"""State-resident WY, optional inline readout and L^H dz. History kept only when requested."""

import triton
import triton.language as tl
from scan import _add, _conj, _dot, _get, _mask, _put, _scale, _tokens, _tr

from .prep import _half


@triton.jit
def _product(x, y, MIX: tl.constexpr):
    # Interleave 8 complex columns into one TC-compatible 16-wide panel.
    if y[0].shape[1] == 8:
        panel = tl.reshape(tl.join(y[0].to(tl.float16), y[1].to(tl.float16)), (64, 16))
        pr = tl.dot(x[0].to(tl.float16), panel)
        pi = tl.dot(x[1].to(tl.float16), panel)
        rr, ri = tl.split(tl.reshape(pr, (64, 8, 2)))
        ir, ii = tl.split(tl.reshape(pi, (64, 8, 2)))
        return rr - ii, ri + ir
    else:
        return _dot(x, y, MIX)


@triton.jit
def recurrent(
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
    L,
    H,
    N,
    V: tl.constexpr,
    BACK: tl.constexpr,
    READ: tl.constexpr,
    SAVE: tl.constexpr,
    STAGES: tl.constexpr,
):
    h = tl.program_id(0)
    v = tl.program_id(1) * V + tl.arange(0, V)
    t = tl.arange(0, 64)
    stride = tl.num_programs(0) * 4096
    base = (h * 32 + v[None, :]) * 128 + t[:, None]
    s0 = (tl.full((64, V), 0.0, tl.float32), tl.full((64, V), 0.0, tl.float32))
    s1 = (tl.full((64, V), 0.0, tl.float32), tl.full((64, V), 0.0, tl.float32))
    for c in tl.range(0, N, num_stages=STAGES):
        n = N - 1 - c if BACK else c
        p = h * N + n
        i = _tokens(p, t, H, N)[:, None]
        j = (p * 64 + t[:, None]) * 32 + v[None, :]
        zidx = i * 32 + v[None, :]
        ix = i * 128 + t[None, :]
        iw = (p * 64 + t[:, None]) * 128 + t[None, :]
        decay = tl.load(M + p * 256 + 191)
        end = tl.load(M + p * 256 + 192 + t[:, None])
        a = tl.load(M + p * 256 + 128 + t[:, None])
        k0 = _get(K, ix)
        k1 = _get(K, ix + 64)
        w0 = _get(W, iw)
        w1 = _get(W, iw + 64)
        if BACK:
            dz = _get(Z, zidx)
            if READ:
                l = _get(L, p * 4096 + t[:, None] * 64 + t[None, :])
                y = _half(_product(_tr(_conj(l)), dz, True))
            else:
                y = _get(U, j)
            y = _add(
                _add(y, _product(_scale(k0, end), s0, True)),
                _product(_scale(k1, end), s1, True),
            )
            b0 = _get(B, base + (n + 1) * stride)
            b1 = _get(B, base + 64 + (n + 1) * stride)
            acc = tl.sum(s0[0] * b0[0] + s0[1] * b0[1]) + tl.sum(
                s1[0] * b1[0] + s1[1] * b1[1]
            )
            if V == 8:
                tl.store(Boundary + p * 4 + tl.program_id(1), acc)
            else:
                tl.store(Boundary + p * 2 + tl.program_id(1), acc)
            if V == 32:
                tl.store(Boundary + p * 2 + 1, 0.0)
            _put(Y, j, y)
            z0 = _product(_tr(_conj(_scale(_get(Q, ix), a))), dz, True)
            z1 = _product(_tr(_conj(_scale(_get(Q, ix + 64), a))), dz, True)
            s0 = _half(
                _add(
                    _scale(s0, decay),
                    _add(z0, _scale(_product(_tr(_conj(w0)), y, True), -1.0)),
                )
            )
            s1 = _half(
                _add(
                    _scale(s1, decay),
                    _add(z1, _scale(_product(_tr(_conj(w1)), y, True), -1.0)),
                )
            )
            _put(DB, base + n * stride, s0)
            _put(DB, base + 64 + n * stride, s1)
        else:
            y = _add(
                _add(_get(U, j), _scale(_product(w0, s0, True), -1.0)),
                _scale(_product(w1, s1, True), -1.0),
            )
            if SAVE:
                _put(Y, j, y)
            if READ:
                q0 = _get(Q, ix)
                q1 = _get(Q, ix + 64)
                z = _scale(_add(_product(q0, s0, True), _product(q1, s1, True)), a)
                l = _scale(
                    _add(
                        _dot(q0, _tr(_conj(k0)), True), _dot(q1, _tr(_conj(k1)), True)
                    ),
                    _mask(M, p, t, t, 0),
                )
                if SAVE:
                    _put(L, p * 4096 + t[:, None] * 64 + t[None, :], l)
                _put(Z, zidx, _add(z, _product(l, y, True)))
            s0 = _add(_scale(s0, decay), _product(_tr(_conj(_scale(k0, end))), y, True))
            s1 = _add(_scale(s1, decay), _product(_tr(_conj(_scale(k1, end))), y, True))
            if SAVE:
                _put(B, base + (n + 1) * stride, s0)
                _put(B, base + 64 + (n + 1) * stride, s1)

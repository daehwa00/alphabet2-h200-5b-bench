"""In-register block triangular solves. The experiments use the same split-complex convention as scan."""

import triton
import triton.language as tl
from scan import _add, _conj, _dot, _get, _mask, _mul, _put, _scale, _tokens, _tr


@triton.jit
def _halves(x, D: tl.constexpr):
    return tl.split(tl.permute(tl.reshape(x, (D, 2, D // 2)), (0, 2, 1)))


@triton.jit
def _lower(x, D: tl.constexpr):
    l, r = _halves(x, D)
    a, b = tl.split(tl.permute(tl.reshape(l, (2, D // 2, D // 2)), (1, 2, 0)))
    _, c = tl.split(tl.permute(tl.reshape(r, (2, D // 2, D // 2)), (1, 2, 0)))
    return a, b, c


@triton.jit
def _combine(a, b, c, D: tl.constexpr):
    top = tl.reshape(
        tl.permute(tl.join(a, tl.full((D, D), 0.0, tl.float32)), (0, 2, 1)), (D, D * 2)
    )
    low = tl.reshape(tl.permute(tl.join(b, c), (0, 2, 1)), (D, D * 2))
    return tl.reshape(tl.permute(tl.join(top, low), (2, 0, 1)), (D * 2, D * 2))


@triton.jit
def _inv16(ar, ai):
    # Each elimination step updates all rows using one column. This is stable
    # on repeated addresses where a Neumann expansion in half can overflow.
    u = tl.arange(0, 16)
    yr = (u[:, None] == u[None, :]).to(tl.float32)
    yi = tl.full((16, 16), 0.0, tl.float32)
    for l in tl.range(0, 15, num_stages=1):
        sel = u == 15 - l
        cr = tl.sum(tl.where(sel[None, :], yr, 0.0), 1)
        ci = tl.sum(tl.where(sel[None, :], yi, 0.0), 1)
        xr = tl.sum(tl.where(sel[:, None], ar, 0.0), 0)
        xi = tl.sum(tl.where(sel[:, None], ai, 0.0), 0)
        yr, yi = _add(
            (yr, yi), _mul((cr[:, None], ci[:, None]), (xr[None, :], xi[None, :]))
        )
    return yr, yi


@triton.jit
def _inv32(xr, xi):
    ar, br, cr = _lower(xr, 32)
    ai, bi, ci = _lower(xi, 32)
    a = _inv16(ar, ai)
    c = _inv16(cr, ci)
    b = _dot(c, _dot((br, bi), a, True), True)
    return _combine(a[0], b[0], c[0], 16), _combine(a[1], b[1], c[1], 16)


@triton.jit
def _solve(x):
    ar, br, cr = _lower(x[0], 64)
    ai, bi, ci = _lower(x[1], 64)
    a = _inv32(ar, ai)
    c = _inv32(cr, ci)
    b = _dot(c, _dot((br, bi), a, True), True)
    return _combine(a[0], b[0], c[0], 32), _combine(a[1], b[1], c[1], 32)


@triton.jit
def _half(x):
    return x[0].to(tl.float16).to(tl.float32), x[1].to(tl.float16).to(tl.float32)


@triton.jit
def prep(
    K, V, M, Gamma, Beta, G, T, W, U, H, N, SAVE: tl.constexpr, BASIS: tl.constexpr
):
    p = tl.program_id(0)
    t = tl.arange(0, 64)
    i = _tokens(p, t, H, N)[:, None]
    j = p * 4096 + t[:, None] * 64 + t[None, :]
    gram = (tl.full((64, 64), 0.0, tl.float32), tl.full((64, 64), 0.0, tl.float32))
    for r in tl.static_range(2):
        k = _get(K, i * 128 + t[None, :] + 64 * r)
        gram = _add(gram, _dot(k, _tr(_conj(k)), True))
    gram = _half(_scale(gram, _mask(M, p, t, t, 1)))
    gamma = _get(Gamma, i)
    if SAVE:
        _put(G, j, gram)
    inv = _solve(_mul(gram, _scale(gamma, -1.0)))
    if SAVE:
        _put(T, j, inv)
    if BASIS:
        d = tl.arange(0, 32)
        _put(
            U,
            (p * 64 + t[:, None]) * 32 + d[None, :],
            _dot(inv, _scale(_get(V, i * 32 + d[None, :]), tl.load(Beta + i)), True),
        )
        a = _scale(gamma, tl.load(M + p * 256 + 128 + t[:, None]))
        for r in tl.range(4, num_stages=1):
            x = r * 32 + d[None, :]
            _put(
                W,
                (p * 64 + t[:, None]) * 128 + x,
                _dot(inv, _mul(_get(K, i * 128 + x), a), True),
            )


@triton.jit
def basis(T, K, V, Gamma, Beta, M, W, U, H, N, BK: tl.constexpr):
    p = tl.program_id(0) // (128 // BK + 1)
    tile = tl.program_id(0) % (128 // BK + 1)
    t = tl.arange(0, 64)
    i = _tokens(p, t, H, N)[:, None]
    inv = _get(T, p * 4096 + t[:, None] * 64 + t[None, :])
    if tile == 128 // BK:
        v = tl.arange(0, 32)
        _put(
            U,
            (p * 64 + t[:, None]) * 32 + v[None, :],
            _dot(inv, _scale(_get(V, i * 32 + v[None, :]), tl.load(Beta + i)), True),
        )
    else:
        d = tile * BK + tl.arange(0, BK)
        a = _scale(_get(Gamma, i), tl.load(M + p * 256 + 128 + t[:, None]))
        _put(
            W,
            (p * 64 + t[:, None]) * 128 + d[None, :],
            _dot(inv, _mul(_get(K, i * 128 + d[None, :]), a), True),
        )


@triton.jit
def inverse(G, Gamma, T, H, N):
    p = tl.program_id(0)
    t = tl.arange(0, 64)
    i = p * 4096 + t[:, None] * 64 + t[None, :]
    x = _mul(_get(G, i), _scale(_get(Gamma, _tokens(p, t, H, N)[:, None]), -1.0))
    _put(T, i, _solve(x))


@triton.jit
def diag(G, Gamma, T, H, N, UNROLL: tl.constexpr):
    p = tl.program_id(0) // 4
    t = tl.arange(0, 16) + tl.program_id(0) % 4 * 16
    j = p * 4096 + t[:, None] * 64 + t[None, :]
    x = _mul(_get(G, j), _scale(_get(Gamma, _tokens(p, t, H, N)[:, None]), -1.0))
    u = tl.arange(0, 16)
    yr = (u[:, None] == u[None, :]).to(tl.float32)
    yi = tl.full((16, 16), 0.0, tl.float32)
    for l in tl.range(0, 15, num_stages=1, loop_unroll_factor=UNROLL):
        sel = u == 15 - l
        cr = tl.sum(tl.where(sel[None, :], yr, 0.0), 1)
        ci = tl.sum(tl.where(sel[None, :], yi, 0.0), 1)
        xr = tl.sum(tl.where(sel[:, None], x[0], 0.0), 0)
        xi = tl.sum(tl.where(sel[:, None], x[1], 0.0), 0)
        yr, yi = _add(
            (yr, yi), _mul((cr[:, None], ci[:, None]), (xr[None, :], xi[None, :]))
        )
    _put(T, j, (yr, yi))


@triton.jit
def merge(G, Gamma, T, H, N, D: tl.constexpr):
    p = tl.program_id(0) // (32 // D)
    t = tl.arange(0, D) + tl.program_id(0) % (32 // D) * D * 2
    j = p * 4096 + t[:, None] * 64 + t[None, :]
    a = _get(T, j)
    c = _get(T, j + 65 * D)
    x = _mul(
        _get(G, j + 64 * D), _scale(_get(Gamma, _tokens(p, t + D, H, N)[:, None]), -1.0)
    )
    _put(T, j + D, _scale(a, 0.0))
    _put(T, j + 64 * D, _dot(c, _dot(x, a, True), True))

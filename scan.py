"""Split-complex chunked WY scan. State storage is [chunk,B,H,V,K].

All complex adjoints use the real Frobenius inner product. Scratch matrices
are chunk-major within each batch/head. External data stays in BTHD order.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _get(P, i):
    return tl.load(P[0] + i).to(tl.float32), tl.load(P[1] + i).to(tl.float32)


@triton.jit
def _put(P, i, a):
    tl.store(P[0] + i, a[0])
    tl.store(P[1] + i, a[1])


@triton.jit
def _conj(a):
    return a[0], -a[1]


@triton.jit
def _tr(a):
    return tl.trans(a[0]), tl.trans(a[1])


@triton.jit
def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


@triton.jit
def _scale(a, s):
    return a[0] * s, a[1] * s


@triton.jit
def _mul(a, b):
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


@triton.jit
def _dot(a, b, MIX: tl.constexpr):
    if MIX == 1:
        ar, ai = a[0].to(tl.float16), a[1].to(tl.float16)
        br, bi = b[0].to(tl.float16), b[1].to(tl.float16)
        return (tl.dot(ar, br) - tl.dot(ai, bi), tl.dot(ar, bi) + tl.dot(ai, br))
    return (
        tl.dot(a[0], b[0], input_precision="ieee")
        - tl.dot(a[1], b[1], input_precision="ieee"),
        tl.dot(a[0], b[1], input_precision="ieee")
        + tl.dot(a[1], b[0], input_precision="ieee"),
    )


@triton.jit
def _tokens(p, t, H, N):
    return ((p // N // H * N + p % N) * 64 + t) * H + p // N % H


@triton.jit(do_not_specialize=["H", "N"])
def _segments(A, Reset, M, H, N):
    p = tl.program_id(0)
    t = tl.arange(0, 64)
    i = _tokens(p, t, H, N)
    r = tl.load(Reset + i // H).to(tl.int32)
    s = tl.cumsum(r, 0)
    a = tl.where(r == 1, 0.0, tl.load(A + i).to(tl.float32))
    same = s[:, None] == s[None, :]
    g = tl.sum(tl.where(same & (t[:, None] >= t[None, :]), a[None, :], 0.0), 1)
    last = tl.sum(tl.where(t == 63, g, 0.0), 0)
    tl.store(M + p * 256 + t, g)
    tl.store(M + p * 256 + 64 + t, s)
    tl.store(M + p * 256 + 128 + t, tl.where(s == 0, tl.exp(g), 0.0))
    tl.store(M + p * 256 + 192 + t, tl.where(s == tl.max(s, 0), tl.exp(last - g), 0.0))


@triton.jit
def _mask(M, p, t, j, STRICT: tl.constexpr):
    g = tl.load(M + p * 256 + t)
    h = tl.load(M + p * 256 + j)
    s = tl.load(M + p * 256 + 64 + t)
    u = tl.load(M + p * 256 + 64 + j)
    valid = (s[:, None] == u[None, :]) & (t[:, None] >= j[None, :] + STRICT)
    return tl.where(valid, tl.exp(g[:, None] - h[None, :]), 0.0)


@triton.jit
def _chunk_tile(tiles: tl.constexpr):
    # Schedule all tiles sharing a chunk consecutively for L2 reuse.
    # Flatten the grid to avoid the 65535 limit on grid.y for long inputs.
    pid = tl.program_id(0)
    return pid // tiles, pid % tiles


@triton.jit(do_not_specialize=["H", "N"])
def _gram(
    Q,
    K,
    M,
    O,
    H,
    N,
    D: tl.constexpr,
    STRICT: tl.constexpr,
    MIX: tl.constexpr,
    R: tl.constexpr,
):
    p, tile = _chunk_tile(64 // R)
    t = tile * R + tl.arange(0, R)
    j = tl.arange(0, 64)
    x = (tl.full((R, 64), 0.0, tl.float32), tl.full((R, 64), 0.0, tl.float32))
    for l in tl.range(0, D // 32, num_stages=1, loop_unroll_factor=1):
        d = l * 32 + tl.arange(0, 32)
        q = _get(Q, _tokens(p, t, H, N)[:, None] * D + d[None, :])
        k = _get(K, _tokens(p, j, H, N)[:, None] * D + d[None, :])
        x = _add(x, _dot(q, _tr(_conj(k)), MIX))
    _put(
        O, p * 4096 + t[:, None] * 64 + j[None, :], _scale(x, _mask(M, p, t, j, STRICT))
    )


@triton.jit
def _neg_l(G, Gamma, p, t, j, H, N):
    x = _get(G, p * 4096 + t[:, None] * 64 + j[None, :])
    return _mul(x, _scale(_get(Gamma, _tokens(p, t, H, N)[:, None]), -1.0))


@triton.jit
def _inv16(G, Gamma, p, t, H, N):
    x = _neg_l(G, Gamma, p, t, t, H, N)
    # Descending elementary row operations avoid forming powers of the
    # strictly lower part, which are ill-conditioned for repeated reflections.
    yr = (t[:, None] == t[None, :]).to(tl.float32)
    yi = tl.full((16, 16), 0.0, tl.float32)
    for l in tl.range(0, 15, num_stages=1):
        select = tl.arange(0, 16) == 15 - l
        cr = tl.sum(tl.where(select[None, :], yr, 0.0), 1)
        ci = tl.sum(tl.where(select[None, :], yi, 0.0), 1)
        xr = tl.sum(tl.where(select[:, None], x[0], 0.0), 0)
        xi = tl.sum(tl.where(select[:, None], x[1], 0.0), 0)
        yr, yi = _add(
            (yr, yi), _mul((cr[:, None], ci[:, None]), (xr[None, :], xi[None, :]))
        )
    return yr, yi


@triton.jit
def _join(a, b):
    return tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (16, 32))


@triton.jit
def _block(a, b, c):
    return tl.reshape(
        tl.permute(
            tl.join(_join(a, tl.full((16, 16), 0.0, tl.float32)), _join(b, c)),
            (2, 0, 1),
        ),
        (32, 32),
    )


@triton.jit
def _inv32(G, Gamma, p, t, H, N):
    a = _inv16(G, Gamma, p, t, H, N)
    c = _inv16(G, Gamma, p, t + 16, H, N)
    b = _dot(c, _dot(_neg_l(G, Gamma, p, t + 16, t, H, N), a, False), False)
    return _block(a[0], b[0], c[0]), _block(a[1], b[1], c[1])


@triton.jit
def _split32(x):
    return tl.split(tl.permute(tl.reshape(x, (32, 2, 16)), (0, 2, 1)))


@triton.jit
def _dot32(a, b):
    ar, br = _split32(a[0])
    ai, bi = _split32(a[1])
    cr, dr = _split32(tl.trans(b[0]))
    ci, di = _split32(tl.trans(b[1]))
    return _add(
        _dot((ar, ai), _tr((cr, ci)), False), _dot((br, bi), _tr((dr, di)), False)
    )


@triton.jit(do_not_specialize=["H", "N"])
def _inverse(G, Gamma, T, H, N):
    p = tl.program_id(0)
    t = tl.arange(0, 16)
    a = _inv32(G, Gamma, p, t, H, N)
    c = _inv32(G, Gamma, p, t + 32, H, N)
    j = tl.arange(0, 32)
    i = p * 4096 + j[:, None] * 64 + j[None, :]
    _put(T, i, a)
    _put(T, i + 32, _scale(a, 0.0))
    _put(T, i + 2080, c)
    tl.debug_barrier()
    a = _get(T, i)
    tmp = _dot32(_neg_l(G, Gamma, p, j + 32, j, H, N), a)
    b = _dot32(_get(T, i + 2080), tmp)
    _put(T, i + 2048, b)


@triton.jit(do_not_specialize=["H", "N"])
def _basis(
    T, X, Gamma, W, M, O, H, N, D: tl.constexpr, KEY: tl.constexpr, MIX: tl.constexpr
):
    t = tl.arange(0, 64)
    TILE: tl.constexpr = 32 if KEY else D
    p, tile = _chunk_tile(D // TILE)
    d = tile * TILE + tl.arange(0, TILE)
    R: tl.constexpr = 64 if MIX else 16
    y = (tl.full((64, TILE), 0.0, tl.float32), tl.full((64, TILE), 0.0, tl.float32))
    for l in tl.range(0, 64 // R, num_stages=1):
        j = l * R + tl.arange(0, R)
        i = _tokens(p, j, H, N)
        x = _get(X, i[:, None] * D + d[None, :])
        if KEY:
            x = _mul(
                x,
                _scale(
                    _get(Gamma, i[:, None]), tl.load(M + p * 256 + 128 + j[:, None])
                ),
            )
        else:
            x = _scale(x, tl.load(W + i[:, None]).to(tl.float32))
        y = _add(y, _dot(_get(T, p * 4096 + t[:, None] * 64 + j[None, :]), x, MIX))
    _put(O, (p * 64 + t[:, None]) * D + d[None, :], y)


@triton.jit(do_not_specialize=["H", "N"])
def _scan(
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
):
    R: tl.constexpr = 64 if MIX and D >= 128 else (32 if MIX else 16)
    h = tl.program_id(0)
    v = tl.program_id(1) * TILE + tl.arange(0, TILE)
    t = tl.arange(0, 64)
    stride = tl.num_programs(0) * V * D
    for c in tl.range(0, N, num_stages=1):
        n = N - 1 - c if BWD else c
        p = h * N + n
        i = _tokens(p, t, H, N)[:, None]
        j = (p * 64 + t[:, None]) * V + v[None, :]
        decay = tl.load(M + p * 256 + 191)
        end = tl.load(M + p * 256 + 192 + t[:, None])
        y = _get(U, j)
        acc = 0.0
        for l in tl.range(0, D // R, num_stages=1):
            d = l * R + tl.arange(0, R)
            bi = (h * V + v[None, :]) * D + d[:, None] + n * stride
            if BWD:
                b = _get(B, bi + stride)
                s = _get(DB, bi + stride)
                acc += tl.sum(s[0] * b[0] + s[1] * b[1])
                ke = _scale(_get(K, i * D + d[None, :]), end)
                y = _add(y, _dot(ke, s, MIX))
            else:
                w = _get(W, (p * 64 + t[:, None]) * D + d[None, :])
                y = _add(y, _scale(_dot(w, _get(B, bi), MIX), -1.0))
        if BWD:
            tl.store(Boundary + p * (V // TILE) + tl.program_id(1), acc)
        _put(Y, j, y)
        if BWD and not MIX:
            tl.debug_barrier()
        for l in tl.range(0, D // R, num_stages=1):
            d = l * R + tl.arange(0, R)
            bi = (h * V + v[None, :]) * D + d[:, None] + n * stride
            if BWD:
                ds = (
                    tl.full((R, TILE), 0.0, tl.float32),
                    tl.full((R, TILE), 0.0, tl.float32),
                )
                ZR: tl.constexpr = 64 if MIX else 16
                for row in tl.range(0, 64 // ZR, num_stages=1):
                    u = row * ZR + tl.arange(0, ZR)
                    idx = _tokens(p, u, H, N)[:, None]
                    q = _scale(
                        _get(Q, idx * D + d[None, :]),
                        tl.load(M + p * 256 + 128 + u[:, None]),
                    )
                    dz = _get(Z, idx * V + v[None, :])
                    ds = _add(ds, _dot(_tr(_conj(q)), dz, MIX))
                if MIX:
                    w = _get(W, (p * 64 + t[:, None]) * D + d[None, :])
                    dw = _dot(_tr(_conj(w)), y, MIX)
                else:
                    dw = (
                        tl.full((R, TILE), 0.0, tl.float32),
                        tl.full((R, TILE), 0.0, tl.float32),
                    )
                    for row in tl.range(0, 4, num_stages=1):
                        u = row * 16 + tl.arange(0, 16)
                        w = _get(W, (p * 64 + u[:, None]) * D + d[None, :])
                        part = _get(Y, (p * 64 + u[:, None]) * V + v[None, :])
                        dw = _add(dw, _dot(_tr(_conj(w)), part, MIX))
                _put(
                    DB,
                    bi,
                    _add(
                        _scale(_get(DB, bi + stride), decay), _add(ds, _scale(dw, -1.0))
                    ),
                )
            else:
                ke = _scale(_get(K, i * D + d[None, :]), end)
                _put(
                    B,
                    bi + stride,
                    _add(_scale(_get(B, bi), decay), _dot(_tr(_conj(ke)), y, MIX)),
                )
        tl.debug_barrier()


@triton.jit(do_not_specialize=["H", "N"])
def _read(X, B, A, Y, M, O, H, N, D: tl.constexpr, V: tl.constexpr, MIX: tl.constexpr):
    p = tl.program_id(0)
    t = tl.arange(0, 64)
    v = tl.arange(0, V)
    i = _tokens(p, t, H, N)[:, None]
    z = (tl.full((64, V), 0.0, tl.float32), tl.full((64, V), 0.0, tl.float32))
    for l in tl.range(0, D // 32, num_stages=1):
        d = l * 32 + tl.arange(0, 32)
        bi = ((p % N * (tl.num_programs(0) // N) + p // N) * V + v[:, None]) * D + d[
            None, :
        ]
        x = _get(X, i * D + d[None, :])
        z = _add(z, _dot(x, _tr(_get(B, bi)), MIX))
    z = _scale(z, tl.load(M + p * 256 + 128 + t[:, None]))
    R: tl.constexpr = 64 if MIX else 16
    for l in tl.range(0, 64 // R, num_stages=1):
        j = l * R + tl.arange(0, R)
        a = _get(A, p * 4096 + t[:, None] * 64 + j[None, :])
        y = _get(Y, (p * 64 + j[:, None]) * V + v[None, :])
        z = _add(z, _dot(a, y, MIX))
    _put(O, i * V + v[None, :], z)


def _pair(shape, x, dtype=torch.float32):
    return tuple(torch.empty(shape, device=x.device, dtype=dtype) for _ in range(2))


def _alloc(x, width):
    b, t, h, d = x.shape
    n = t // 64
    p = b * h * n
    # Retain FP32 triangular factors and boundary states.
    small = torch.float16 if x.dtype != torch.float32 else torch.float32
    gram = (p, 64, 64)
    return (
        _pair((b, t, h, width), x),
        _pair((n + 1, b, h, width, d), x),
        torch.empty((p, 256), device=x.device, dtype=torch.float32),
        _pair(gram, x),
        _pair(gram, x),
        _pair(gram, x, small),
        _pair((p, 64, d), x, small),
        _pair((p, 64, width), x),
    )


@torch.library.custom_op("a2ablate::va25_wy_forward", mutates_args=())
def _forward(args: list[Tensor]) -> list[Tensor]:
    q, k, v, a, g, w, r, b0 = _unpack(args)
    width = v[0].size(-1)
    x = q[0]
    b, t, h, d = x.shape
    n, p, mix = t // 64, b * h * (t // 64), x.dtype != torch.float32
    z, B, M, G, T, L, W, Y = _alloc(x, width)
    U = _pair((p, 64, width), x)
    for j in range(2):
        B[j][0].copy_(b0[j])
    _segments[(p,)](a, r, M, h, n)
    _gram[(p * 2,)](k, k, M, G, h, n, d, 1, mix, 32, num_warps=4 if mix else 8)
    _inverse[(p,)](G, g, T, h, n, num_warps=4)
    _basis[(p,)](T, v, g, w, M, U, h, n, width, False, mix, num_warps=8)
    _basis[(p * d // 32,)](
        T, k, g, w, M, W, h, n, d, True, mix, num_warps=4 if mix and d == 128 else 8
    )
    _scan[(b * h, width // 16)](
        k,
        q,
        W,
        U,
        M,
        B,
        Y,
        z,
        B,
        M,
        h,
        n,
        d,
        width,
        mix,
        False,
        16,
        num_warps=4,
        num_stages=1,
    )
    _gram[(p * 2,)](q, k, M, L, h, n, d, 0, mix, 32, num_warps=8)
    _read[(p,)](q, B, L, Y, M, z, h, n, d, width, mix, num_warps=8)
    return _saved(x, z, B, M, Y, G, T, L, W)


@_forward.register_fake
def _fake(args):
    x = args[0]
    z, B, M, G, T, L, W, Y = _alloc(x, args[4].size(-1))
    return _saved(x, z, B, M, Y, G, T, L, W)


def _saved(x, z, B, M, Y, G, T, L, W):
    # At 8A mb8 these factors add 224 MiB/layer. Recompute on larger grids.
    # Retain the original forward dtypes, including FP32 G and T.
    if x.size(-1) <= 128 and x.size(0) * x.size(1) * x.size(2) <= 131072:
        return [*z, *B, M, *Y, *G, *T, *L, *W]
    return [*z, *B, M, *Y]


def _unpack(args):
    return (
        tuple(args[:2]),
        tuple(args[2:4]),
        tuple(args[4:6]),
        args[6],
        tuple(args[7:9]),
        args[9],
        args[10],
        tuple(args[11:13]),
    )


@triton.jit(do_not_specialize=["H", "N"])
def _adjoint(L, Z, O, H, N, V: tl.constexpr, MIX: tl.constexpr):
    p = tl.program_id(0)
    t = tl.arange(0, 64)
    v = tl.arange(0, V)
    y = _left(L, Z, p, t, v, H, N, V, MIX, False)
    _put(O, (p * 64 + t[:, None]) * V + v[None, :], y)


@triton.jit
def _left(
    L, Z, p, t, v, H, N, V: tl.constexpr, MIX: tl.constexpr, PACKED: tl.constexpr
):
    R: tl.constexpr = 64 if MIX else 16
    y = (tl.full((64, V), 0.0, tl.float32), tl.full((64, V), 0.0, tl.float32))
    for l in tl.range(0, 64 // R, num_stages=1):
        j = l * R + tl.arange(0, R)
        i = p * 64 + j if PACKED else _tokens(p, j, H, N)
        z = _get(Z, i[:, None] * V + v[None, :])
        a = _get(L, p * 4096 + j[:, None] * 64 + t[None, :])
        y = _add(y, _dot(_tr(_conj(a)), z, MIX))
    return y


@triton.jit
def _inner(a, b):
    return tl.sum(a[0] * b[0] + a[1] * b[1], 1)


@triton.jit(do_not_specialize=["H", "N"])
def _controls(
    T,
    DY,
    X,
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
    V: tl.constexpr,
    MIX: tl.constexpr,
):
    p = tl.program_id(0)
    t = tl.arange(0, 64)
    v = tl.arange(0, V)
    i = _tokens(p, t, H, N)
    j = i[:, None] * V + v[None, :]
    # Differentiate (I + diag(gamma) G) Y = wV - diag(gamma) K_in B.
    r = _left(T, DY, p, t, v, H, N, V, MIX, True)
    _put(DX, j, _mul(r, _scale(_conj(_get(Gamma, i[:, None])), -1.0)))
    dg = _mul(r, _conj(_get(X, j)))
    _put(DG, i, (-tl.sum(dg[0], 1), -tl.sum(dg[1], 1)))
    w = tl.load(W + i).to(tl.float32)
    _put(DV, j, _scale(r, w[:, None]))
    dw = _inner(r, _get(Value, j))
    tl.store(DW + i, dw)
    # <dB_t,B_t> telescopes through the homogeneous transition.
    delta = _inner(_get(DZ, j), _get(Z, j)) - w * dw
    tail = tl.load(Boundary + p * (V // 16))
    if V == 32:
        tail += tl.load(Boundary + p * 2 + 1)
    # Stop at each reset explicitly, even in the presence of roundoff.
    reset = tl.load(Reset + i // H)
    seg = tl.cumsum(reset.to(tl.int32), 0)
    same = seg[:, None] == seg[None, :]
    active = same & (t[:, None] <= t[None, :])
    da = tl.sum(tl.where(active, delta[None, :], 0.0), 1)
    da += tl.where(seg == tl.max(seg, 0), tail, 0.0)
    tl.store(DA + i, tl.where(reset, 0.0, da))


@triton.jit(do_not_specialize=["H", "N"])
def _scores(
    DZ, Y, M, O, H, N, STRICT: tl.constexpr, V: tl.constexpr, MIX: tl.constexpr
):
    t = tl.arange(0, 64)
    v = tl.arange(0, V)
    p, tile = _chunk_tile(2)
    u = tile * 32 + tl.arange(0, 32)
    dz = _get(DZ, _tokens(p, u, H, N)[:, None] * V + v[None, :])
    y = _get(Y, (p * 64 + t[:, None]) * V + v[None, :])
    a = _dot(dz, _tr(_conj(y)), MIX)
    _put(
        O, p * 4096 + u[:, None] * 64 + t[None, :], _scale(a, _mask(M, p, u, t, STRICT))
    )


@triton.jit(do_not_specialize=["H", "N"])
def _features(
    DZ,
    B,
    K,
    S,
    M,
    O,
    H,
    N,
    D: tl.constexpr,
    V: tl.constexpr,
    MIX: tl.constexpr,
    WRITE: tl.constexpr,
    Q,
    J,
    Y,
    DB,
):
    TILE: tl.constexpr = 64 if MIX and D == 128 and V == 32 and not WRITE else 32
    # A single tile has no inter-tile reuse. Keep its original grid.y
    # indexing to avoid a BF16 dQ spill on Ada when D == V == 32.
    if D == TILE:
        p, tile = tl.program_id(0), tl.program_id(1)
    else:
        p, tile = _chunk_tile(D // TILE)
    d = tile * TILE + tl.arange(0, TILE)
    t = tl.arange(0, 64)
    v = tl.arange(0, V)
    i = _tokens(p, t, H, N)[:, None]
    j = i * D + d[None, :]
    heads = tl.num_programs(0) // (D // TILE) // N
    bi = ((p % N * heads + p // N) * V + v[:, None]) * D + d[None, :]
    dz = _get(DZ, i * V + v[None, :])
    x = _scale(
        _dot(dz, _conj(_get(B, bi)), MIX), tl.load(M + p * 256 + 128 + t[:, None])
    )
    R: tl.constexpr = 32 if MIX else 16
    for l in tl.range(0, 64 // R, num_stages=1):
        u = l * R + tl.arange(0, R)
        idx = _tokens(p, u, H, N)[:, None] * D + d[None, :]
        a = p * 4096 + t[:, None] * 64 + u[None, :]
        x = _add(x, _dot(_get(S, a), _get(K, idx), MIX))
        if WRITE:
            a = p * 4096 + u[:, None] * 64 + t[None, :]
            x = _add(x, _dot(_tr(_conj(_get(S, a))), _get(K, idx), MIX))
            if MIX:
                x = _add(x, _dot(_tr(_conj(_get(J, a))), _get(Q, idx), MIX))
    if WRITE and not MIX:
        for l in tl.range(0, 64 // R, num_stages=1):
            u = l * R + tl.arange(0, R)
            idx = _tokens(p, u, H, N)[:, None] * D + d[None, :]
            a = p * 4096 + u[:, None] * 64 + t[None, :]
            x = _add(x, _dot(_tr(_conj(_get(J, a))), _get(Q, idx), MIX))
    if WRITE:
        y = _get(Y, (p * 64 + t[:, None]) * V + v[None, :])
        db = _get(DB, bi + heads * V * D)
        x = _add(
            x, _scale(_dot(y, _conj(db), MIX), tl.load(M + p * 256 + 192 + t[:, None]))
        )
    _put(O, j, x)


@torch.library.custom_op("a2ablate::va25_wy_backward", mutates_args=())
def _backward(
    args: list[Tensor], out: list[Tensor], grad: list[Tensor]
) -> list[Tensor]:
    q, k, v, _a, g, w, r, _b0 = _unpack(args)
    z, B, M = tuple(out[:2]), tuple(out[2:4]), out[4]
    Y = tuple(out[5:7])
    width = v[0].size(-1)
    x = q[0]
    b, t, h, d = x.shape
    n, p, mix = t // 64, b * h * (t // 64), x.dtype != torch.float32
    if len(out) == 15:
        G, T, L, W = (tuple(out[i : i + 2]) for i in range(7, 15, 2))
    else:
        # Regenerate chunk-local factors with the same specialization as forward.
        # Neither the recurrent state sweep nor the model block is replayed.
        small = torch.float16 if mix else torch.float32
        G, T = (_pair((p, 64, 64), x) for _ in range(2))
        L = _pair((p, 64, 64), x, small)
        W = _pair((p, 64, d), x, small)
        _gram[(p * 2,)](k, k, M, G, h, n, d, 1, mix, 32, num_warps=4 if mix else 8)
        _inverse[(p,)](G, g, T, h, n, num_warps=4)
        _basis[(p * d // 32,)](
            T, k, g, w, M, W, h, n, d, True, mix, num_warps=4 if mix and d == 128 else 8
        )
        _gram[(p * 2,)](q, k, M, L, h, n, d, 0, mix, 32, num_warps=8)
    dz = tuple(u.contiguous() for u in grad[:2])
    db = _pair(B[0].shape, x)
    for j in range(2):
        db[j][-1].copy_(grad[j + 2])
    tail = torch.empty((p, width // 16), device=x.device, dtype=torch.float32)
    u = _pair(Y[0].shape, x)
    dy = _pair(Y[0].shape, x)
    _adjoint[(p,)](
        L, dz, u, h, n, width, mix, num_warps=4 if mix and width == 32 else 8
    )
    _scan[(b * h, width // 16)](
        k,
        q,
        W,
        u,
        M,
        B,
        dy,
        dz,
        db,
        tail,
        h,
        n,
        d,
        width,
        mix,
        True,
        16,
        num_warps=8 if mix and width == 32 and d == 256 else 4,
        num_stages=1,
    )
    del u, W
    X = _pair(z[0].shape, x)
    _read[(p,)](k, B, G, Y, M, X, h, n, d, width, mix, num_warps=8)
    dq, dk, dv, da, dg, dw, _, _ = _unpack([torch.empty_like(u) for u in args])
    dx = _pair(z[0].shape, x)
    _controls[(p,)](
        T,
        dy,
        X,
        g,
        w,
        v,
        z,
        dz,
        tail,
        r,
        dx,
        dg,
        dw,
        dv,
        da,
        h,
        n,
        width,
        mix,
        num_warps=8,
    )
    del X, dy, G, T
    J, S = (_pair(L[0].shape, x, L[0].dtype) for _ in range(2))
    _scores[(p * 2,)](dz, Y, M, J, h, n, 0, width, mix, num_warps=8)
    _scores[(p * 2,)](dx, Y, M, S, h, n, 1, width, mix, num_warps=8)
    dq_tile = 64 if mix and d == 128 and width == 32 else 32
    _features[(p * d // dq_tile,)](
        dz,
        B,
        k,
        J,
        M,
        dq,
        h,
        n,
        d,
        width,
        mix,
        False,
        q,
        J,
        Y,
        db,
        num_warps=(2 if width == 16 else 4) if mix else 8,
    )
    _features[(p * d // 32,)](
        dx,
        B,
        k,
        S,
        M,
        dk,
        h,
        n,
        d,
        width,
        mix,
        True,
        q,
        J,
        Y,
        db,
        num_warps=4 if mix else 8,
    )
    return [*dq, *dk, *dv, da, *dg, dw, db[0][0].clone(), db[1][0].clone()]


@_backward.register_fake
def _fake_backward(args, out, grad):
    return [torch.empty_like(x) for x in args[:10] + args[11:]]


class _WY(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        out = _forward(list(args))
        ctx.save_for_backward(*args, *out)
        return out[0], out[1], out[2][-1].clone(), out[3][-1].clone()

    @staticmethod
    def backward(ctx, *grad):
        saved = ctx.saved_tensors
        grads = _backward(list(saved[:13]), list(saved[13:]), list(grad))
        return *grads[:10], None, *grads[10:]


def va25_wy_triton(
    q_re,
    q_im,
    k_re,
    k_im,
    v_re,
    v_im,
    log_alpha,
    gamma_re,
    gamma_im,
    w,
    doc_reset=None,
    initial_state=None,
    return_final_state=False,
):
    """Return (z_re,z_im) and optionally a nested FP32 final state pair.

    Inputs are contiguous or strided BTHD features, BTH controls, BT boolean
    reset and optional BHDvDk FP32 initial state. Use unit keys and |1-gamma|<=1.
    """
    b, t, h, d = q_re.shape
    width = v_re.size(-1)
    features = (q_re, q_im, k_re, k_im, v_re, v_im)
    controls = (log_alpha, gamma_re, gamma_im, w)
    if not q_re.is_cuda or d not in (32, 64, 128, 256) or min(b, t, h) < 1:
        raise ValueError("expected nonempty CUDA BTHD with D=32,64,128,256")
    if (
        width not in (16, 32)
        or q_re.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or v_re.dtype not in (torch.float32, torch.bfloat16)
        or any(
            x.shape != (b, t, h, d if i < 4 else width)
            or x.dtype != (q_re.dtype if i < 4 else v_re.dtype)
            for i, x in enumerate(features)
        )
    ):
        raise ValueError("expected matching FP32 or BF16 features and Dv=16,32")
    if any(
        x.shape != (b, t, h) or x.dtype not in (torch.float32, torch.bfloat16)
        for x in controls
    ):
        raise ValueError("expected BTH floating controls")
    if doc_reset is None:
        doc_reset = torch.zeros((b, t), dtype=torch.bool, device=q_re.device)
    if doc_reset.shape != (b, t) or doc_reset.dtype != torch.bool:
        raise ValueError("expected BT bool reset")
    if initial_state is None:
        # A zero incoming state has identically zero decay derivative.
        doc_reset = doc_reset.clone()
        doc_reset[:, 0] = True
        initial_state = _pair((b, h, width, d), q_re)
        for x in initial_state:
            x.zero_()
    if len(initial_state) != 2 or any(
        x.shape != (b, h, width, d) or x.dtype != torch.float32 for x in initial_state
    ):
        raise ValueError("expected two FP32 initial state tensors")
    args = (*features, *controls, doc_reset, *initial_state)
    if any(x.device != q_re.device for x in args):
        raise ValueError("all inputs must share a device")
    pad = (-t) % 64
    # Padding preserves channels-last layouts from the causal convolution.
    # Triton indexes physical BTHD order even for partial chunks.
    packed = [
        torch.nn.functional.pad(x, (0, 0) * (x.ndim - 2) + (0, pad)).contiguous()
        if pad and i < 11
        else x.contiguous()
        for i, x in enumerate(args)
    ]
    zr, zi, br, bi = _WY.apply(*packed)
    z = (zr[:, :t].to(v_re.dtype), zi[:, :t].to(v_re.dtype))
    return (*z, (br, bi)) if return_final_state else z

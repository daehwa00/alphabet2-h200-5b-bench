"""Experimental specializations for Sym128. Use the reference dispatch for FP32."""

import torch
from fast_common.fast_wy_scan import _buffers, _run
from fast_common.fast_wy_scan import wy_scan as reference
from fast_common.tc_tiles import gram_read, key_grad
from fast_common.wy_tiles import sweep
from scan import (
    _adjoint,
    _controls,
    _features,
    _inverse,
    _pair,
    _read,
    _scores,
    _segments,
    _unpack,
)
from torch import Tensor
from torch.nn import functional as F

from .adjoint import features, read_controls
from .pair import compose, sweep128
from .prep import basis, diag, inverse, merge, prep
from .sweep import recurrent

# One fixed config per process/experiment. Avoid changing while a VJP is live.
CONFIG = {"joint": (64, 4), "prep": "diagonal", "unroll": 15}


def _config(b, t):
    # At 4x16K, the 16-column sweep occupies only 64 of 132 SMs.
    # Interleave real and imaginary columns so 8 values still use a full MMA.
    if b == 4 and t == 16384 and not CONFIG.get("benchmark"):
        return dict(CONFIG, fw=(8, 4, 2), bw=(8, 4, 2))
    return CONFIG


@torch.library.custom_op("exts6::forward", mutates_args=())
def forward(args: list[Tensor], training: bool, preserve_inverse: bool) -> list[Tensor]:
    q, k, v, a, g, w, r, _ = _unpack(args)
    x = q[0]
    b, t, h, _d = x.shape
    n = t // 64
    p = b * h * n
    z, B, M, G, T, L, W, Y = _buffers(x, 32)
    U = _pair((p, 64, 32), x, torch.float16)
    cfg = _config(b, t)
    _segments[(p,)](a, r, M, h, n)
    mode = "split" if preserve_inverse else cfg.get("prep", "split")
    if mode in ("mega", "solve"):
        prep[(p,)](
            k,
            v,
            M,
            g,
            w,
            G,
            T,
            W,
            U,
            h,
            n,
            (training and not cfg.get("recompute")) or mode == "solve",
            mode == "mega",
            num_warps=cfg.get("pw", 4),
        )
    else:
        gram_read[(p,)](k, k, M, G, None, None, None, h, n, 64, False, num_warps=4)
        if mode == "diagonal":
            diag[(p * 4,)](G, g, T, h, n, cfg.get("unroll", 1), num_warps=1)
            merge[(p * 2,)](G, g, T, h, n, 16, num_warps=1)
            merge[(p,)](G, g, T, h, n, 32, num_warps=1)
        elif mode == "single":
            inverse[(p,)](G, g, T, h, n, num_warps=cfg.get("pw", 4))
        else:
            _inverse[(p,)](G, g, T, h, n, num_warps=2)
    if mode != "mega":
        bk = cfg.get("basis", 64)
        basis[(p * (128 // bk + 1),)](T, k, v, g, w, M, W, U, h, n, bk, num_warps=4)
    read = cfg.get("read", False)
    if training or not read:
        for u in B:
            u[0].zero_()
    if cfg.get("chunk") == 128 and n % 2 == 0:
        wp = _pair((p // 2, 64, 128), x, torch.float16)
        up = _pair((p // 2, 64, 32), x, torch.float16)
        compose[(p // 2 * 3,)](k, W, U, M, wp, up, h, n, num_warps=4)
        sweep128[(b * h, 2)](
            k, W, U, wp, up, M, B, Y, h, n, 16, num_warps=4, num_stages=1
        )
    elif "forward" in cfg:
        stages, warps = cfg["forward"]
        sweep[(b * h, 2)](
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
            128,
            32,
            True,
            False,
            16,
            stages,
            num_warps=warps,
            num_stages=stages,
        )
    elif read or "fw" in cfg:
        tile, warps, stages = cfg.get("fw", (32, 4, 1))
        recurrent[(b * h, 32 // tile)](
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
            L,
            h,
            n,
            tile,
            False,
            read,
            training or not read,
            stages,
            num_warps=warps,
            num_stages=stages,
        )
    else:
        _run(
            (b * h, 2),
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
            128,
            32,
            True,
            False,
            16,
            num_warps=4,
            num_stages=1,
        )
    if not read:
        gram_read[(p,)](q, k, M, L, B, Y, z, h, n, 64, True, num_warps=4)
    if monitor is not None:
        monitor.append(
            torch.stack(
                [u.abs().amax().float() for u in (*z, *B, *G, *T, *W, *U, *Y, *L)]
            ).max()
        )
    if training and CONFIG.get("recompute"):
        return [*z, *B, M, *Y, *L, *W]
    return [*z, *B, M, *Y, *G, *T, *L, *W] if training else list(z)


monitor = None


@forward.register_fake
def _fake(args, training, preserve_inverse):
    z, B, M, G, T, L, W, Y = _buffers(args[0], 32)
    if training and CONFIG.get("recompute"):
        return [*z, *B, M, *Y, *L, *W]
    return [*z, *B, M, *Y, *G, *T, *L, *W] if training else list(z)


@torch.library.custom_op("exts6::backward", mutates_args=())
def backward(args: list[Tensor], out: list[Tensor], grad: list[Tensor]) -> list[Tensor]:
    q, k, v, _a, g, w, r, _ = _unpack(args)
    z, B, Y, G, T, L, W = (tuple(out[i : i + 2]) for i in (0, 2, 5, 7, 9, 11, 13))
    M = out[4]
    x = q[0]
    b, t, h, _d = x.shape
    n = t // 64
    p = b * h * n
    if len(out) == 11:
        L, W = G, T
        G, T = (_pair((p, 64, 64), x, torch.float16) for _ in range(2))
        prep[(p,)](k, v, M, g, w, G, T, None, None, h, n, True, False, num_warps=4)
    dz = tuple(u.contiguous() for u in grad)
    db = _pair(B[0].shape, x, torch.float16)
    for u in db:
        u[-1].zero_()
    tail = M.new_empty((p, 4 if _config(b, t).get("bw", (16,))[0] == 8 else 2))
    u = _pair(Y[0].shape, x, torch.float16)
    dy = _pair(Y[0].shape, x, torch.float16)
    cfg = _config(b, t)
    adj = cfg.get("adj", False)
    if not adj:
        _adjoint[(p,)](L, dz, u, h, n, 32, True, num_warps=4)
    if "backward" in cfg:
        stages, warps = cfg["backward"]
        sweep[(b * h, 2)](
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
            128,
            32,
            True,
            True,
            16,
            stages,
            num_warps=warps,
            num_stages=stages,
        )
    elif adj or "bw" in cfg:
        tile, warps, stages = cfg.get("bw", (16, 4, 1))
        recurrent[(b * h, 32 // tile)](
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
            L,
            h,
            n,
            tile,
            True,
            adj,
            True,
            stages,
            num_warps=warps,
            num_stages=stages,
        )
    else:
        _run(
            (b * h, 2),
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
            128,
            32,
            True,
            True,
            16,
            num_warps=4,
            num_stages=1,
        )
    if tail.size(1) == 4:
        tail = tail.reshape(p, 2, 2).sum(-1)
    result = [torch.empty_like(u) for u in args[:10]]
    dq, dk, dv, da, dg, dw, _, _ = _unpack(result + [r])
    dx = _pair(z[0].shape, x, torch.float16)
    if cfg.get("controls", False):
        read_controls[(p,)](
            T,
            dy,
            B,
            G,
            k,
            Y,
            M,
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
            num_warps=4,
        )
    else:
        X = _pair(z[0].shape, x, torch.float16)
        _read[(p,)](k, B, G, Y, M, X, h, n, 128, 32, True, num_warps=4)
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
            32,
            True,
            num_warps=4,
        )
    if "joint" in cfg:
        bk, warps = cfg["joint"]
        features[(p * 128 // bk,)](
            dz, dx, B, k, M, dq, dk, h, n, q, Y, db, bk, True, num_warps=warps
        )
    else:
        J, S = (_pair(L[0].shape, x, torch.float16) for _ in range(2))
        _scores[(p * 2,)](dz, Y, M, J, h, n, 0, 32, True, num_warps=4)
        _scores[(p * 2,)](dx, Y, M, S, h, n, 1, 32, True, num_warps=4)
        _features[(p * 2,)](
            dz, B, k, J, M, dq, h, n, 128, 32, True, False, q, J, Y, db, num_warps=4
        )
        key_grad[(p * 2,)](dx, B, k, S, M, dk, h, n, q, J, Y, db, 64, num_warps=4)
    return result


@backward.register_fake
def _fake_b(args, out, grad):
    return [torch.empty_like(u) for u in args[:10]]


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[0], *output)
    ctx.mark_non_differentiable(*output[2:])
    ctx.set_materialize_grads(False)


def _back(ctx, grad):
    saved = ctx.saved_tensors
    dz = [
        u if u is not None else torch.zeros_like(v)
        for u, v in zip(grad[:2], saved[11:])
    ]
    return backward(list(saved[:11]), list(saved[11:]), dz) + [None], None, None


forward.register_autograd(_back, setup_context=_setup)


def wy_scan(*args, resets=None, raw_output=False):
    x = args[0]
    if x.dtype != torch.bfloat16:
        return reference(*args, resets=resets, raw_output=raw_output)
    b, t, h, _d = x.shape
    if not x.is_cuda or min(b, t, h) < 1 or _d != 128 or len(args) != 10:
        raise ValueError("Sym128 only")
    for i, a in enumerate(args):
        shape = (b, t, h, 128) if i < 4 else (b, t, h, 32) if i < 6 else (b, t, h)
        dtype = x.dtype if i < 4 else args[4].dtype if i < 6 else torch.float32
        if (
            a.shape != shape
            or a.device != x.device
            or a.dtype != dtype
            or dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError("inconsistent Sym128 feature or control")
    if resets is not None and (
        resets.shape != (b, t)
        or resets.dtype != torch.bool
        or resets.device != x.device
    ):
        raise ValueError("expected boolean BT resets")
    pad = -t % 64
    packed = [
        (F.pad(a, (0, 0) * (a.ndim - 2) + (0, pad)) if pad else a).contiguous()
        for a in args
    ]
    reset = (
        torch.zeros((b, t + pad), device=x.device, dtype=torch.bool)
        if resets is None
        else F.pad(resets, (0, pad)).contiguous()
    )
    reset[:, 0] = True
    z = forward(packed + [reset], torch.is_grad_enabled(), False)
    return tuple(y[:, :t] if raw_output else y[:, :t].to(args[4].dtype) for y in z[:2])

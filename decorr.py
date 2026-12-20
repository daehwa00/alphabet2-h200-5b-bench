"""Sparse within-document key decorrelation. No device-to-host scalar reads."""

import math, random
import torch
from torch import Tensor

STEPS = 7630
FLAT = STEPS * 4 // 5


def coefficient(step):
    return (
        0.25
        if step <= FLAT
        else 0.125 * (1 + math.cos(math.pi * (step - FLAT) / (STEPS - FLAT)))
    )


def offset_at(step, seed=501):
    return random.Random((seed << 32) + step).randrange(64)


def indices(n, offset):
    return torch.arange(0, n, 64, device=offset.device) + offset


def mask_weights(ids, reset, valid, offset):
    live = valid & ids.ne(0)
    idx = indices(ids.size(1), offset)
    seg = (reset | ~live).cumsum(1).index_select(1, idx)
    keep = live.index_select(1, idx)
    return torch.cat(
        [(seg[:, d:] == seg[:, :-d]) & keep[:, d:] & keep[:, :-d] for d in (1, 3, 8)], 1
    ).float()


def penalty(re, im, mask):
    a, b = re.float(), im.float()
    terms = []
    for d in (1, 3, 8):
        x, y, u, v = a[:, d:], b[:, d:], a[:, :-d], b[:, :-d]
        mag2 = (x * u + y * v).sum(-1).square() + (x * v - y * u).sum(-1).square()
        terms.append(torch.relu(mag2 - 1.0 / re.size(-1)))
    return (torch.cat(terms, 1).mean(-1) * mask).sum() / mask.sum().clamp_min(1)


def lift(a, w):
    h, _, n, d = a.shape
    return torch.bmm(a.view(h, 2 * n, d), w.to(a.dtype)).view(h, 2, n, 256)


def planes(z, b, k, offset):
    if z.is_cuda:
        from fast_s6.tc_address import address

        out = address(z, b, k)
    else:
        x = z.permute(1, 2, 0, 3).float()
        raw = torch.lerp(torch.relu(x + b[:, None]) ** 3, x, k.sigmoid()[:, None])
        norm = raw.square().sum(-1, keepdim=True)
        unit = torch.where(
            norm > 1e-16,
            raw * norm.clamp_min(1e-16).rsqrt(),
            torch.nn.functional.pad(torch.ones_like(norm), (0, 255)),
        )
        out = [
            u.contiguous().clone()
            for pair in unit.to(z.dtype).unbind()
            for u in pair.chunk(2, -1)
        ]
    idx = indices(z.size(2), offset)
    return [*out, *(p.index_select(0, idx) for p in out[2:])]


@torch.library.custom_op("decorr::sampled", mutates_args=())
def sampled(z: Tensor, b: Tensor, k: Tensor, offset: Tensor) -> list[Tensor]:
    return planes(z, b, k, offset)


def baseline(a, w, b, k, offset):
    z = lift(a, w)
    return (sampled if a.is_cuda else planes)(z, b, k, offset)


@torch.library.custom_op("decorr::remat_sampled", mutates_args=())
def remat_sampled(
    a: Tensor, w: Tensor, b: Tensor, k: Tensor, offset: Tensor
) -> list[Tensor]:
    return planes(lift(a, w), b, k, offset)


@sampled.register_fake
def fake(z, b, k, offset):
    return [
        z.new_empty((n, z.size(0), 128))
        for n in [z.size(2)] * 4 + [z.size(2) // 64] * 2
    ]


@remat_sampled.register_fake
def fake_remat(a, w, b, k, offset):
    return fake(a, b, k, offset)


def setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def vjp(ctx, grad):
    from fast_s6.tc_address import _grad

    z, b, k, offset = ctx.saved_tensors
    return (*_grad(z, b, k, grad, offset), None)


def backward(ctx, grad):
    a, w, b, k, offset = ctx.saved_tensors
    if not a.is_cuda:
        with torch.enable_grad():
            params = [t.detach().requires_grad_() for t in (a, w, b, k)]
            return (*torch.autograd.grad(baseline(*params, offset), params, grad), None)
    from fast_s6.tc_address import _grad

    dz, db, dk = _grad(lift(a, w), b, k, grad, offset)
    dz = dz.flatten(1, 2)
    da = torch.bmm(dz, w.to(a.dtype).transpose(1, 2)).view_as(a)
    dw = torch.bmm(a.flatten(1, 2).transpose(1, 2), dz).to(w.dtype)
    return da, dw, db, dk, None


sampled.register_autograd(vjp, setup_context=setup)
remat_sampled.register_autograd(backward, setup_context=setup)


def verify(device):
    torch.manual_seed(501)
    errors = {}
    for dtype, tol in ((torch.float32, 1e-6), (torch.bfloat16, 0.01)):

        def rand(*shape, dtype=torch.float32):
            return torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)

        params = (
            rand(8, 2, 256, 64, dtype=dtype),
            rand(8, 64, 256) / 8,
            rand(2, 8, 256),
            rand(8),
        )
        worst = 0
        for off in (0, 17, 63):
            offset = torch.tensor(off, device=device)
            ref = baseline(*params, offset)
            got = remat_sampled(*params, offset)
            assert all(torch.equal(x, y) for x, y in zip(got, ref))
            assert all(torch.equal(x[off::64], y) for x, y in zip(got[2:4], got[4:]))
            grad = [torch.randn_like(y) for y in got]
            dx, dy = [torch.autograd.grad(z, params, grad) for z in (ref, got)]
            err = (
                torch.stack([(x - y).abs().max().float() for x, y in zip(dx, dy)])
                .max()
                .item()
            )
            assert err < tol, (dtype, off, err)
            worst = max(worst, err)
        errors[str(dtype)] = worst
    return errors

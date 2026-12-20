import io

import torch

import models
import stream

torch.set_num_threads(4)
for name in models.NAMES:
    m = models.make(name, "cpu")
    result = models.verify(m)
    f = io.BytesIO()
    torch.save(m.state_dict(), f)
    f.seek(0)
    copy = models.make(name, "cpu")
    copy.load_state_dict(torch.load(f, weights_only=True), strict=True)
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            m.state_dict().values(), copy.state_dict().values(), strict=True
        )
    )
    print(name, result, "strict reload PASS")
enc = stream.tokenizer()


def gen():
    return next(
        stream.pack([["The first document. This is a sentence. " * 50] * 500], enc)
    )


a, b = gen(), gen()
x, y, r = stream.batch(a)
assert stream.digest(a) == stream.digest(b)
assert x.min() > 0 and r[:, 0].all() and torch.equal(r[:, 1:], x[:, :-1] == 1)
assert (x == 1).any() and torch.equal(y == -100, x == 1)
assert torch.equal(y[x != 1], a.long()[:, 1:][x != 1])
assert models.positions(r)[r].eq(0).all()
print("pack PASS", a.shape, stream.digest(a))

import decorr

print("remat VJP", decorr.verify("cpu"))
offs = [decorr.offset_at(i) for i in range(1, 7631)]
assert set(offs) == set(range(64)) and offs == [
    decorr.offset_at(i) for i in range(1, 7631)
]
assert offs[:64] != offs[64:128]
assert decorr.FLAT == 6104 and decorr.coefficient(1) == decorr.coefficient(6104) == 0.25
assert decorr.coefficient(7630) == 0 and abs(decorr.coefficient(6867) - 0.125) < 1e-12
assert all(decorr.coefficient(i) > decorr.coefficient(i + 1) for i in range(6104, 7630))
for d in [8, 64, 96, 128]:
    z = torch.zeros(2, 16, 8, d)
    z[..., 0] = 1
    assert abs(decorr.penalty(z, z * 0, torch.ones(2, 36)).item() - (1 - 1 / d)) < 2e-7
ids = torch.ones(2, 1024, dtype=torch.long)
reset = torch.zeros_like(ids, dtype=torch.bool)
reset[:, [0, 7, 128, 300]] = True
valid = ~torch.zeros_like(reset)
valid[0, 419] = False
ids[1, 600] = 0
for off in range(64):
    mask = decorr.mask_weights(ids, reset, valid, torch.tensor(off))
    expect = []
    for row in range(2):
        live = valid[row] & ids[row].ne(0)
        expect.append(
            [
                live[i : j + 1].all() and not reset[row, i + 1 : j + 1].any()
                for d in (64, 192, 512)
                for i in range(off, 1024 - d, 64)
                for j in (i + d,)
            ]
        )
    assert torch.equal(mask, torch.tensor(expect).float())
print("offset, dynamic d_k, masks and cosine PASS")

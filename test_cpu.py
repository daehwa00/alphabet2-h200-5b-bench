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

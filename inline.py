"""Same-container audit from the strictly reloaded FP32 checkpoint."""

from collections import defaultdict
from time import monotonic
import math
import torch
from torch.nn import functional as F
import models, reference, stream, s6, xray_5b
from control import Stop


class Serial:
    """Graph replay of 64 independent FP32 serial steps with token resets."""

    def __init__(self, args, reset):
        self.inputs = [a[:, :64].contiguous() for a in (*args, reset)]
        self.state = torch.zeros(
            len(reset), 8, 32, 128, dtype=torch.complex64, device=reset.device
        )
        self.graph = torch.cuda.CUDAGraph()
        for _ in range(2):
            s6.serial(*self.inputs, self.state)
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.out, self.last = s6.serial(*self.inputs, self.state)

    def __call__(self, args, reset, snaps=None):
        self.state.zero_()
        ys = []
        for i in range(0, reset.size(1), 64):
            for buf, x in zip(self.inputs, (*args, reset)):
                buf.copy_(x[:, i : i + 64])
            self.graph.replay()
            ys.append(self.out.clone())
            self.state.copy_(self.last)
            if snaps is not None:
                snaps.append(self.last.clone())
        return torch.cat(ys, 1)


def rank(p):
    return (-torch.xlogy(p, p).sum(-1)).exp()


def diagnose(u, l, args, r, snaps):
    q, k, _, alpha, theta, erase, beta = args
    K = s6.complexify(k).transpose(1, 2).contiguous()
    # Energy spectrum of the complex normalized key matrix for each head.
    z = K.transpose(0, 1).flatten(1, 2)
    eig = torch.linalg.eigvalsh(z.mH @ z).clamp_min(0)
    er = rank(eig / eig.sum(-1, keepdim=True))
    states = torch.stack(snaps)
    norms = states.norm(dim=(-2, -1)).flatten()
    S = states[[1, 7, 15, 23, 31]].to(torch.complex128)
    Q = s6.complexify(q[:, [127, 511, 1023, 1535, 2047]]).transpose(0, 1).to(S.dtype)
    e, U = torch.linalg.eigh(S @ S.mH)
    p = e.clamp_min(0) / e.clamp_min(0).sum(-1, keepdim=True).clamp_min(1e-30)
    y = S @ Q.unsqueeze(-1)
    err = (U[..., :16].mH @ y).norm(dim=(-2, -1)) / y.norm(dim=(-2, -1)).clamp_min(
        1e-30
    )

    def avg(x):
        return x.mean((0, 1))

    cells = torch.stack(
        [
            avg((alpha >= 0.9999).float()),
            -math.log(2) / avg(alpha.double().log()),
            avg(erase),
            avg(theta.abs()),
            avg((l.shift_proj(u) + l.shift_bias).sigmoid()),
            avg(rank(p)),
            avg(1 / p.square().sum(-1).clamp_min(1e-30)),
            avg(err),
            er,
        ],
        -1,
    )
    seg = r.cumsum(1)
    ok = seg[:, 1024:] == seg[:, :-1024]
    assert ok.any()
    overlap = (
        (K[:, :, 1024:] * K[:, :, :-1024].conj()).sum(-1).abs().transpose(0, 1)[:, ok]
    )
    prefix = alpha.transpose(1, 2).double().log().cumsum(-1)
    c = (erase * torch.exp(1j * theta) - 1).transpose(1, 2).unsqueeze(2)
    sums = 0
    for start in range(0, 1024, 128):
        j = torch.arange(start, start + 128, device=r.device)
        o = (K[:, :, start : start + 128] @ K.mH).abs().square()
        cum = (1 + c * o).abs().clamp_min(1e-35).log().cumsum(-1)
        i = j - start
        le = cum[:, :, i, j + 1024] - cum[:, :, i, j]
        la = prefix[:, :, j + 1024] - prefix[:, :, j]
        mask = ok[:, None, j] & (beta.transpose(1, 2)[:, :, j] > 0)
        sums = sums + (
            torch.stack([mask, la, le, la.exp(), (la + le).exp()]) * mask
        ).sum((1, 3))
    return cells, overlap, sums, norms


def trunk(m, x, r, scan, records=None):
    x = m.embed(x)
    k0, v0 = m.k0(x), m.v0(x)
    for l in m.blocks:
        u = l.in_norm(x)
        args = reference.features(l, u, k0, v0, r)
        if not scan:
            scan.append(Serial(args, r))
        snaps = [] if records is not None else None
        y = scan[0](args, r, snaps)
        if records is not None:
            records.append(diagnose(u, l, args, r, snaps))
        x = x + l.out(l.out_norm(y).flatten(2) * F.silu(l.gate(u)))
        a, b = l.up(l.ff_norm(x)).chunk(2, -1)
        x = x + l.down(F.silu(a) * b)
    return m.final_norm(x)


@torch.no_grad()
def monitor(m, val, full=False):
    from fast_s6_extreme import wy

    start = monotonic()
    # Four natural packed blocks and four with the longest document spans.
    x, _, r = stream.batch(val)
    idx = [0, 1, 2, 3] + (
        models.positions(r[4:]).amax(1).argsort(descending=True, stable=True)[:4] + 4
    ).tolist()
    x, r = x[idx].cuda(), r[idx].cuda()
    wy.monitor = []
    try:
        with torch.autocast("cuda", torch.bfloat16):
            models.hidden(m, x, r)
        assert len(wy.monitor) == 12
        peak = torch.stack(wy.monitor).max().item()
    finally:
        wy.monitor = None
    if not math.isfinite(peak) or peak > 8192:
        raise Stop(f"max_wy_elem={peak}")
    records = []
    h = trunk(m, x, r, [], records)
    if full:
        # Check graph tile carry and document resets against the direct serial oracle.
        diff = (
            (h[:1, :128] - reference.fp32(m, x[:1, :128], r[:1, :128]))
            .abs()
            .max()
            .item()
        )
        assert diff < 0.001, diff
    cells, ov, sums, norms = zip(*records)
    cells = torch.stack(cells)
    ov = torch.cat(ov, 1)
    n, a, c, A, AC = sum(sums)
    stats = torch.stack(
        [
            cells[:, :, 8].mean(0),
            ov.mean(1),
            ov.quantile(0.95, dim=1),
            A / n,
            AC / n,
            c / (a + c),
        ],
        1,
    )
    fields = ["K_unit_ER", "lag1024_mean", "lag1024_p95", "A", "AC", "erase_share"]
    norms = torch.cat(norms)
    row = dict(
        blocks=idx,
        max_state_F=norms.max().item(),
        p95_state_F=norms.quantile(0.95).item(),
        max_wy_elem=peak,
        alpha_clamp_rate=cells[:, :, 0].mean().item(),
        heads={f"h{i}": dict(zip(fields, v)) for i, v in enumerate(stats.tolist())},
        pairs=int(n[0].item()),
    )
    if full:
        row.update(
            serial_check=diff,
            cell_columns=[
                "alpha_clamp_rate",
                "tau",
                "r",
                "abs_theta",
                "shift",
                "state_ER",
                "state_PR",
                "epsilon16",
                "K_unit_ER",
            ],
            cells=cells.tolist(),
        )
    return dict(**row, seconds=monotonic() - start)


def scores(m, x, y, idx):
    h = (
        models.llama(m, x, None, False)
        if isinstance(m, models.Llama)
        else reference.fp32(m, x, None, True)
    )
    logits = F.linear(h.flatten(0, 1).index_select(0, idx), m.embed.weight)
    target = y.flatten().index_select(0, idx)
    return torch.stack(
        [
            F.cross_entropy(logits, target, reduction="none"),
            logits.argmax(-1).eq(target).float(),
        ],
        1,
    )


def retrieval(m, data, guard):
    out = {}
    for key, rows in xray_5b.prompts(None, data).items():
        groups = defaultdict(list)
        rows.sort(key=lambda r: -len(r["ids"]))
        while rows:
            guard()
            n = max(1, 8192 // len(rows[0]["ids"]))
            part, rows = rows[:n], rows[n:]
            x, y, idx = xray_5b.batchify(part, "cuda")
            true = scores(m, x, y, idx)
            if key != "LAMBADA":
                swap, _, _ = xray_5b.batchify(part, "cuda", True)
                false = scores(m, swap, y, idx)
            else:
                false = true
            vals = torch.stack(
                [true[:, 0], false[:, 0], true[:, 1], false[:, 1]], 1
            ).cpu()
            for d, v in zip(part, vals.split([d["n"] for d in part])):
                entry = [*v[:, :2].sum(0).tolist(), *v[:, 2:].amin(0).tolist(), len(v)]
                for group in ("all", d["group"]):
                    groups[group].append(entry)
        out[key] = {}
        for group, entries in groups.items():
            a, b, ok, bad, tokens = (
                torch.tensor(entries, dtype=torch.double).sum(0).tolist()
            )
            size = len(entries)
            row = dict(n=size, accuracy=ok / size, nll=a / tokens)
            if key != "LAMBADA":
                row.update(
                    false_accuracy=bad / size,
                    false_nll=b / tokens,
                    delta_fact=(b - a) / tokens,
                    delta_fact_sequence=(b - a) / size,
                )
            out[key][group] = row
    assert len(out) == 4
    return out


@torch.no_grad()
def audit(m, val, data, guard):
    start = monotonic()
    m.eval()
    scan = []
    losses = []
    is_sym = not isinstance(m, models.Llama)
    for batch in val.split(32):
        guard()
        x, y, r = stream.batch(batch.long().cuda())
        h = trunk(m, x, r, scan) if is_sym else models.llama(m, x, r, False)
        losses.append(
            torch.cat(
                [
                    F.cross_entropy(F.linear(a, m.embed.weight), b, reduction="none")
                    for a, b in zip(
                        h.flatten(0, 1).split(4096), y.flatten().split(4096)
                    )
                ]
            )
            .view_as(y)
            .cpu()
        )
    loss = torch.cat(losses).double().numpy()
    bins = {
        ("trigram_repeat" if k == "near_copy" else k): dict(
            n=int(mask.sum()), ce=float(loss[mask].mean()) if mask.any() else None
        )
        for k, mask in xray_5b.slices(val)
    }
    states = monitor(m, val, True) if is_sym else {}
    prompts = retrieval(m, data, guard)
    return dict(
        fp32_val_ce=bins["overall"]["ce"],
        blocks=len(val),
        slices=bins,
        states=states,
        retrieval=prompts,
        seconds=monotonic() - start,
    )

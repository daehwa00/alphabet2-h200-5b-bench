"""Read-only audit. Reuse production packing, prompt construction and kernels."""

import base64
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import traceback
import urllib.request
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/app/output")
S, L = "s6_k0v0", "llama_45m"
TARGET = {S: 3.207209825515747, L: 3.17661452293396}
VAL_SHA = "4abf8878a13ab8065fae5f85aa633db305daf3cb8b78ab19c91945f49486a5a2"


def listing():
    return subprocess.run(
        ["ls", "-lah", str(ROOT), str(ROOT / S), str(ROOT / L)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ).stdout


def missing():
    # No pip, torch, CUDA or dataset startup if the volume did not survive.
    headers = {"X-Run": os.environ["RUN_ID"], "Content-Type": "application/json"}

    def send(path, data):
        req = urllib.request.Request(
            os.environ["HUB"] + path, json.dumps(data).encode(), headers
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.load(response)

    headers["X-Key"] = send("/bootstrap", {})["key"]
    for i, line in enumerate(listing().splitlines()):
        send("/report", dict(event="listing", index=i, line=line))
    names = [n for n in (S, L) if not (ROOT / n / "weights_5B.pt").is_file()]
    send("/report", dict(event="missing", models=names))
    print("XRAY STOP missing 5B checkpoint", names)


if __name__ == "__main__" and "--missing" in sys.argv:
    missing()
    sys.exit(0)

import numpy as np
import torch
import torch.nn.functional as F

import bench
import models
import reference
import s6
import stream
from control import Hub


def encode(data):
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest(), base64.b64encode(
        zlib.compress(raw, 6)
    ).decode()


def save(table, data):
    sha, b = encode(data)
    step = 240000
    for i in range(0, len(b), step):
        if hub.post(
            "/report", dict(event="chunk", table=table, offset=i, data=b[i : i + step])
        )["stop"]:
            raise RuntimeError("remote stop")
    hub.emit("saved", table=table, sha256=sha, size=len(b), rows=len(data))


def reload(name, label):
    m = models.make(name, "cuda").eval()
    base = ROOT / name
    state = torch.load(
        base / f"weights_{label}.pt", map_location="cpu", weights_only=True
    )
    m.load_state_dict(state, strict=True)
    assert all(torch.isfinite(v).all() for v in state.values())
    hub.emit("strict_finite", model=name, label=label, params=s6.count(m))
    return m, state


def val_losses(m, val):
    from fast_common.fused_ce import _amp_rounded, _project

    out = []
    with torch.autocast("cuda", torch.bfloat16):
        rounded = _amp_rounded(torch.device("cuda"))
        for block in val.split(64):
            x, y, r = stream.batch(block.long().cuda())
            h = models.hidden(m, x, r).flatten(0, 1).bfloat16()
            w = m.embed.weight.bfloat16()
            loss, mx, ls = torch.empty((3, len(h)), device="cuda").unbind()
            with torch.autocast("cuda", enabled=False):
                for i in range(0, len(h), 4096):
                    st = slice(i, i + 4096)
                    _project(
                        h[st],
                        w,
                        y.flatten()[st],
                        loss[st],
                        mx[st],
                        ls[st],
                        rounded=rounded,
                    )
            out.append(loss.view_as(y))
    loss = torch.cat(out)
    n = val[:, :-1].ne(1).sum().item()
    ce = (sum(t.sum() for t in out) / n).item()
    assert math.isfinite(ce)
    return ce, loss.cpu().numpy().astype(float)


def restore(name, val):
    m, state = reload(name, "5B")
    ce, loss = val_losses(m, val)
    hub.emit("snapshot_ce", model=name, ce=ce, delta=ce - TARGET[name])
    path = ROOT / name / "latest.pt"
    if path.exists():
        d = torch.load(path, map_location="cpu", weights_only=True)
        assert d["step"] == 38147 and d["revision"] == stream.REV
        assert all(
            torch.equal(v, d["model"][key].bfloat16()) for key, v in state.items()
        )
        m.load_state_dict(d["model"], strict=True)
        ce, loss = val_losses(m, val)
    hub.emit(
        "replay",
        model=name,
        ce=ce,
        delta=ce - TARGET[name],
        fp32=path.exists(),
        exact=ce == TARGET[name],
    )
    assert abs(ce - TARGET[name]) < (0.00005 if path.exists() else 0.002)
    return m, loss


def slices(val):
    x, y, r = stream.batch(val)
    pos = models.positions(r).numpy()
    cat = np.full(pos.shape, -1)
    old = np.zeros_like(pos, bool)
    for i, row in enumerate(val.tolist()):
        for j, a in enumerate(row[:-1]):
            if j == 0 or row[j - 1] == 1:
                one, tri, four = {}, {}, set()
                start = j
            one.setdefault(a, j)
            if a == 1:
                continue
            b = row[j + 1]
            t = tuple(row[j - 1 : j + 2]) if j > start else None
            q = tuple(row[j - 2 : j + 2]) if j >= start + 2 else None
            cat[i, j] = (
                0
                if j - start < 4
                else 1
                if q in four
                else 2
                if t in tri
                else 5
                if b not in one
                else 3
                if j + 1 - one[b] <= 16
                else 4
            )
            if t:
                old[i, j] = j + 1 - tri.setdefault(t, j + 1) > 512
            if q:
                four.add(q)
    valid = y.ne(-100).numpy()
    assert np.array_equal(valid, cat >= 0)
    bins = [0, 32, 64, 128, 256, 512, 1024, 1536, 2048]
    yield "overall", valid
    for lo, hi in zip(bins, bins[1:]):
        yield f"{lo}-{hi - 1}", valid & (pos >= lo) & (pos < hi)
    for i, k in enumerate(
        [
            "first4",
            "strict_copy",
            "near_copy",
            "recent_only",
            "other_distant",
            "novel_token",
        ]
    ):
        yield k, cat == i
    yield "older_trigram", old & valid


def attribute(val, a, b):
    rows = []
    for key, mask in slices(val):
        if key == "overall":
            total = mask.sum()
        n = mask.sum()
        if not n:
            continue
        delta = (a - b) * mask
        gap = delta.sum() / n
        se = np.linalg.norm(delta.sum(1) - gap * mask.sum(1)) / n
        rows.append(
            dict(
                slice=key,
                n=int(n),
                s6=a[mask].mean(),
                llama=b[mask].mean(),
                gap=gap,
                weighted=delta.sum() / total,
                se=se,
            )
        )
    return rows


def energy(ev):
    ev = ev.clamp_min(0)
    p = ev / ev.sum(-1, keepdim=True).clamp_min(1e-40)
    return (-torch.xlogy(p, p).sum(-1)).exp() * (p.sum(-1) > 0), p


def eig(x):
    x = x.double()
    if x.size(-1) > x.size(-2):
        x = x.mT
    return torch.linalg.eigvalsh(x.mT @ x).clamp_min(0)


def weights(m):
    rows = []

    def add(name, w, part=False):
        a = w.reshape(len(w), -1)
        ev = eig(a)
        rank = float(energy(ev)[0])
        rows.append(
            dict(
                name=name,
                shape=list(w.shape),
                part=part,
                n=w.numel(),
                frob=float(ev.sum().sqrt()),
                spectral=float(ev[-1].sqrt()),
                rank=rank,
                ratio=rank / min(a.shape),
                sv_rank=float(energy(ev.sqrt())[0]),
            )
        )

    for name, w in m.named_parameters():
        add(name, w)
        if name.endswith((".up.weight", ".qkv.weight")):
            labels = ["gate", "up"] if ".up." in name else ["q", "k", "v"]
            for label, v in zip(labels, w.chunk(len(labels))):
                add(name + "/" + label, v, True)
        if name.endswith("k_lift"):
            for h, v in enumerate(w):
                add(name + f"/h{h}", v, True)
    for i, l in enumerate(m.blocks):
        if hasattr(l, "qk"):
            add(
                f"blocks.{i}.packed_input",
                torch.cat(
                    [
                        p.weight
                        for p in (
                            l.qk,
                            l.v_proj,
                            l.gate[0],
                            l.q_delta[0],
                            l.kres_proj,
                            l.shift_proj,
                            l.global_ctrl,
                        )
                    ]
                ),
                True,
            )
    return rows


def residual(m, ids, r):
    streams = []
    handles = []
    for layer in m.blocks:
        for mod in [layer.in_norm, layer.out, layer.down]:
            handles.append(
                mod.register_forward_hook(
                    lambda mod, args, z: streams.append(
                        args[0] if isinstance(mod, torch.nn.RMSNorm) else z
                    )
                )
            )
    try:
        if isinstance(m, models.Llama):
            models.llama(m, ids, r, False)
        else:
            reference.fp32(m, ids, r, True)
    finally:
        for hook in handles:
            hook.remove()
    rows = []
    for i, (x, y, z) in enumerate(zip(*[iter(streams)] * 3)):
        rows.append(
            dict(
                layer=i,
                mixer=float(y.norm() / x.norm()),
                ffn=float(z.norm() / x.norm()),
                ffn_input=float(z.norm() / (x + y).norm()),
            )
        )
    return rows


def rank_stats(x):
    z = x.reshape(-1, 8, x.size(-1)).transpose(0, 1)
    ev = eig(z)
    return energy(ev)[0], energy(ev.sqrt())[0]


def cell_stats(l, u, pair, shared, features, y, o, g, r):
    q, k, v, a, theta, radius, b = features
    stats = {}

    def flat(t):
        return t.reshape(-1, 8)

    def summarize(name, t):
        z = flat(t)
        stats[name] = z.mean(0)
        stats[name + "_std"] = z.std(0, unbiased=False)

    def percent(name, x, ps):
        for p in ps:
            stats[name + f"_p{p}"] = torch.quantile(flat(x), p / 100, dim=0)

    summarize("alpha", a)
    percent("alpha", a, [10, 50, 90])
    log = a.double().log()
    stats["tau"] = flat(-math.log(2) / log).mean(0)
    stats["log_half"] = -math.log(2) / flat(log).mean(0)
    for lag in (512, 1024, 2048):
        if a.shape[1] < lag:
            continue
        windows = log.unfold(1, lag, lag).sum(-1).exp()
        valid = ~r.unfold(1, lag, lag)[..., 1:].any(-1)
        stats[f"ret_{lag}"] = flat(windows).mean(0)
        stats[f"ret_{lag}_reset"] = flat(windows * valid[..., None]).mean(0)
    summarize("beta", b)
    stats["beta_max"] = flat(b).amax(0)
    summarize("r", radius)
    stats["r_low"] = flat((radius < 0.05).float()).mean(0)
    stats["r_high"] = flat((radius > 0.95).float()).mean(0)
    summarize("theta_abs", theta.abs())
    summarize("shift", (l.shift_proj(u) + l.shift_bias).sigmoid())
    stats["kappa"] = l.physics.kappa.sigmoid()
    summarize("k0", (l.kres_proj(u) + l.kres_logit).sigmoid())
    stats["v0"] = l.vres_logit.sigmoid().flatten()
    summarize("gate", g.transpose(-1, -2))
    for label, t in [("pre", y), ("post", o)]:
        stats[label + "_rms"] = t.square().mean((0, 1, 3)).sqrt()
    for label, t in [
        ("shared", shared),
        ("q_pre", pair[:, :, 0]),
        ("k_pre", pair[:, :, 1]),
        ("q", q),
        ("k", k),
    ]:
        stats[label + "_rank"], stats[label + "_sv_rank"] = rank_stats(t)
        if label.endswith("_pre"):
            z = torch.einsum("bthd,hdn->bthn", t, l.physics.k_lift)
            stats[label[0] + "_linear_rank"], stats[label[0] + "_linear_sv_rank"] = (
                rank_stats(z)
            )
    q, k = map(s6.complexify, (q, k))

    def sim(x, y):
        return (x.conj() * y).sum(-1).abs()

    summarize("qk", sim(q, k))
    doc = r.cumsum(1)
    for lag in [1, 4, 16, 64, 256, 512, 1024]:
        if lag >= k.shape[1]:
            continue
        valid = doc[:, lag:] == doc[:, :-lag]
        if not valid.any():
            continue
        score = sim(k[:, lag:], k[:, :-lag])[valid]
        summarize(f"kk{lag}", score)
        percent(f"kk{lag}", score, [95])
        stats[f"kk{lag}_n"] = torch.full_like(stats["alpha"], len(score))
        if lag == 1:
            summarize("q_prev_k", sim(q[:, 1:], k[:, :-1])[valid])
    heads = F.normalize(o * g, dim=-1)
    mat = heads @ heads.mT
    return (
        [
            dict(zip(stats, row))
            for row in torch.stack(list(stats.values()), 1).tolist()
        ],
        mat.mean((0, 1)).tolist(),
        mat.abs().mean((0, 1)).tolist(),
    )


def snapshot(state, query):
    # Left singular vectors give exact truncated reads U_k U_k^H S q.
    s = state.to(torch.complex128)
    ev, U = torch.linalg.eigh(s @ s.mH)
    ev = ev.flip(-1).clamp_min(0)
    rank, p = energy(ev)
    read = s @ s6.complexify(query).to(s.dtype).unsqueeze(-1)
    power = (U.mH @ read).squeeze(-1).abs().square().flip(-1)
    stats = dict(
        rank=rank,
        pr=1 / p.square().sum(-1).clamp_min(1e-40) * (rank > 0),
        frob=ev.sum(-1).sqrt(),
        spectral=ev[..., 0].sqrt(),
        read=power.sum(-1),
    )
    for n in [4, 8, 12, 16, 24, 32]:
        stats[f"top{n}"] = p[..., :n].sum(-1)
        stats[f"lost{n}"] = power[..., n:].sum(-1)
    stats["tail16"] = p[..., 16:].sum(-1)
    for i, v in enumerate(ev.sqrt().unbind(-1)):
        stats[f"s{i + 1}"] = v
    return stats


def run_serial(m, ids, r, natural, times=(128, 512, 1024, 2048)):
    x = m.embed(ids)
    k0, v0 = m.k0(x), m.v0(x)
    cells = []
    spectra = []
    cosine = []
    for i, l in enumerate(m.blocks):
        u = l.in_norm(x)
        # Tap the real shift output directly, preserving the feature path.
        pre = []
        shift = l.shifted

        def tap(*args):
            pair, mask = shift(*args)
            pre.append(pair)
            return pair, mask

        l.shifted = tap
        try:
            feat = reference.features(l, u, k0, v0, r)
        finally:
            del l.shifted
        state = None
        start = 0
        outputs = []
        for t in times:
            y, state = s6.serial(*(f[:, start:t] for f in feat), r[:, start:t], state)
            outputs.append(y)
            z = snapshot(state, feat[0][:, t - 1])
            data = torch.stack(list(z.values()), -1).tolist()
            for j, block in enumerate(data):
                for h, row in enumerate(block):
                    spectra.append(
                        dict(
                            layer=i,
                            head=h,
                            t=t,
                            block=j,
                            group="packed" if j < natural else "long",
                            **dict(zip(z, row)),
                        )
                    )
            start = t
        y = torch.cat(outputs, 1)
        o = l.out_norm(y)
        g = F.silu(l.gate(u)).view_as(o)
        stats, mat, ams = cell_stats(
            l, u, pre.pop(), l.qk(u).view_as(o), feat, y, o, g, r
        )
        cells.extend(dict(layer=i, head=h, **row) for h, row in enumerate(stats))
        cosine.append(dict(layer=i, matrix=mat, absolute=ams))
        x = x + l.out((o * g).flatten(2))
        a, d = l.up(l.ff_norm(x)).chunk(2, -1)
        x = x + l.down(F.silu(a) * d)
        if ids.is_cuda:
            hub.guard()
    return cells, spectra, cosine, m.final_norm(x)


def summarize_states(spectra):
    groups = defaultdict(list)
    for row in spectra:
        for group in [row["group"], "all"]:
            for l, h in [
                (row["layer"], row["head"]),
                (row["layer"], -1),
                (-1, row["head"]),
                (-1, -1),
            ]:
                groups[group, l, h, row["t"]].append(row)
    out = []
    names = list(spectra[0])[5:]
    for (group, l, h, t), rows in groups.items():
        a = np.array([[r[k] for k in names] for r in rows])
        d = dict(zip(names, a.mean(0)))
        for k in ["frob", "spectral", "rank"]:
            d[k + "_p95"] = np.percentile(a[:, names.index(k)], 95)
        for n in [4, 8, 12, 16, 24, 32]:
            d[f"rel{n}"] = math.sqrt(d[f"lost{n}"] / max(d["read"], 1e-40))
        out.append(dict(group=group, layer=l, head=h, t=t, n=len(rows), **d))
    return out


def sample(val):
    x, y, r = stream.batch(val)
    natural = list(range(16))
    long = (r[16:, 1:].sum(1) == 0).nonzero().flatten()[:16].add(16).tolist()
    if len(long) < 16:
        alt = (models.positions(r).amax(1) >= 1023).nonzero().flatten().tolist()
        long.extend([j for j in alt if j not in natural + long][: 16 - len(long)])
    assert len(long) == 16
    idx = natural + long
    save(
        "sample",
        [
            dict(block=i, source=j, resets=r[j].nonzero().flatten().tolist())
            for i, j in enumerate(idx)
        ],
    )
    return x[idx].cuda(), r[idx].cuda()


def audit(label, m, x, r):
    cells, spectra, cos, _ = run_serial(m, x, r, 16)
    save("cells_" + label, cells)
    save("cosine_" + label, cos)
    save("state_" + label, summarize_states(spectra))


def prompts(val, data=None):
    meta, examples = bench.prepare(val) if data is None else data
    groups = defaultdict(list)
    texts = iter(next(bench.CACHE.glob("LAMBADA_*")).read_text().splitlines())
    enc = bench.tokenizer()
    enc_dot = enc(".\n")
    enc_is = enc(" is")[0]
    for name, opts, _, depth, _ in meta["items"]:
        if name not in ("LAMBADA", "Key512", "Key1024", "Key2048"):
            continue
        ids, n = examples[opts[0][0]]
        row = dict(ids=ids, n=n)
        if name == "LAMBADA":
            ctx, word = json.loads(next(texts))["text"].rstrip().rsplit(" ", 1)
            matches = list(
                re.finditer(r"(?<!\w)" + re.escape(word) + r"(?!\w)", ctx, re.I)
            )
            lag = len(enc(ctx[matches[-1].start() :])) if matches else 0
            row.update(
                lag=lag,
                group=(
                    "never"
                    if not lag
                    else "<=32"
                    if lag <= 32
                    else "33-128"
                    if lag <= 128
                    else ">128"
                ),
            )
        else:
            prefix = ids[:-n].tolist()
            ans = ids[-n:].tolist()
            # The embedded code is followed by a period and newline.
            loc = [
                j
                for j in range(1, len(prefix) - n - 1)
                if prefix[j - 1] == enc_is
                and prefix[j : j + n] == ans
                and prefix[j + n : j + n + 2] == enc_dot
            ]
            assert len(loc) == 1
            row.update(write=loc[0], group=depth)
        groups[name].append(row)
    for name, rows in groups.items():
        if name == "LAMBADA":
            continue
        for row in rows:
            n = row["n"]
            other = next(
                b for b in rows if b["n"] == n and b["ids"][-n] != row["ids"][-n]
            )
            ids = row["ids"].copy()
            ids[row["write"] : row["write"] + n] = other["ids"][-n:]
            row["swap"] = ids
    return groups


def batchify(rows, device, swap=False):
    length = max(len(d["ids"]) for d in rows)
    arr = np.zeros((len(rows), length), dtype=np.int64)
    mask = np.zeros((len(rows), length - 1), bool)
    for j, d in enumerate(rows):
        a = d["swap" if swap else "ids"]
        arr[j, : len(a)] = a
        mask[j, len(a) - 1 - d["n"] : len(a) - 1] = True
    ids = torch.from_numpy(arr).to(device)
    return (
        ids[:, :-1].contiguous(),
        ids[:, 1:].contiguous(),
        torch.from_numpy(np.flatnonzero(mask)).to(device),
    )


def score(m, x, y, idx):
    h = m.final_norm(x).flatten(0, 1)
    target = y.flatten()
    if idx is not None:
        h = h.index_select(0, idx)
        target = target.index_select(0, idx)
    parts = []
    for a, b in zip(h.split(4096), target.split(4096)):
        logits = F.linear(a, m.embed.weight)
        ce = F.cross_entropy(logits, b, reduction="none")
        parts.append(
            ce
            if idx is None
            else torch.stack((ce, (logits.argmax(-1) == b).float()), -1)
        )
    loss = torch.cat(parts)
    return loss.double().sum() if idx is None else loss


def needle(feat, rows, layer, trace):
    q, k, v, a, theta, r, b = feat
    B, T, H = a.shape
    ix = torch.arange(B, device=a.device)
    start = torch.tensor([d["write"] for d in rows], device=a.device)
    stop = torch.tensor([len(d["ids"]) - 1 - d["n"] for d in rows], device=a.device)
    mask = (torch.arange(T, device=a.device)[None, :] > start[:, None]) & (
        torch.arange(T, device=a.device)[None, :] <= stop[:, None]
    )
    kc = s6.complexify(k)
    key = kc[ix, start].conj()
    overlap = (kc * key[:, None]).sum(-1).abs().square()
    fac = 1 + (r * torch.exp(1j * theta) - 1) * overlap
    la = a.double().log().masked_fill(~mask[..., None], 0).sum(1)
    le = (
        fac.abs()
        .double()
        .clamp_min(1e-35)
        .log()
        .masked_fill(~mask[..., None], 0)
        .sum(1)
    )
    align = (s6.complexify(q[ix, stop]) * key).sum(-1).abs()
    # Exact transport of a unit impulse through all rank-one updates, without subsequent writes.
    impulse = torch.zeros_like(b)
    impulse[ix, start] = 1
    unit = torch.zeros_like(v)
    unit[..., 0] = 1
    resp = (reference.wy if q.is_cuda else s6.serial)(
        q, k, unit, a, theta, r, impulse, None
    )[0][ix, stop]
    transfer = s6.complexify(resp)[..., 0].abs()
    metrics = dict(
        decay=la.exp(),
        erase=le.exp(),
        survival=(la + le).exp(),
        log_decay=la,
        log_erase=le,
        align=align,
        transfer=transfer,
        write_beta=b[ix, start],
        weighted_transfer=transfer * b[ix, start],
    )
    vals = torch.stack(list(metrics.values()), -1).tolist()
    for j, d in enumerate(rows):
        for h, res in enumerate(vals[j]):
            trace[layer, h, d["group"]].append(res)
    return list(metrics)


def finish(l, x, z):
    mid = x + l.out(z.flatten(2))
    a, d = l.up(l.ff_norm(mid)).chunk(2, -1)
    return mid + l.down(F.silu(a) * d)


def mix(l, x, k0, v0, r, probe=None):
    u = l.in_norm(x)
    f = reference.features(l, u, k0, v0, r)
    if getattr(l, "unitary", False):
        f = (*f[:5], torch.ones_like(f[5]), f[6])
    if probe:
        probe(f)
    y = (reference.wy if x.is_cuda else s6.serial)(*f, r)[0]
    return l.out_norm(y) * F.silu(l.gate(u)).view_as(y)


def run_batch(m, ids, y, r, idx, variants, probe=None):
    x = m.embed(ids)
    k0, v0 = m.k0(x), m.v0(x)
    prefix = []
    for i, l in enumerate(m.blocks):
        z = mix(l, x, k0, v0, r, (lambda f: probe(i, f)) if probe else None)
        prefix.append((x, z))
        x = finish(l, x, z)
    result = [score(m, x, y, idx)]
    for layer, h in variants:
        start = max(0, layer)
        x, z = prefix[start]
        z = z.clone()
        z[:, :, h] = 0
        x = finish(m.blocks[start], x, z)
        for j in range(start + 1, len(m.blocks)):
            l = m.blocks[j]
            z = mix(l, x, k0, v0, r)
            if layer < 0:
                z[:, :, h] = 0
            x = finish(l, x, z)
        result.append(score(m, x, y, idx))
    return torch.stack(result).cpu().numpy()


def evaluate(name, rows, m, llama, variants):
    result = []
    trace = defaultdict(list)

    def probe(i, feat):
        nonlocal labels
        labels = needle(feat, part, i, trace)

    labels = []
    order = sorted(rows, key=lambda d: -len(d["ids"]))
    i = 0
    while i < len(order):
        hub.guard()
        part = order[i : i + max(1, 32768 // len(order[i]["ids"]))]
        ids, y, idx = batchify(part, "cuda")
        scores = run_batch(
            m, ids, y, None, idx, variants, probe if name.startswith("Key") else None
        )

        def other(x):
            h = models.llama(llama, x, None, False).flatten(0, 1).index_select(0, idx)
            logits = F.linear(h, llama.embed.weight)
            target = y.flatten().index_select(0, idx)
            return (
                torch.stack(
                    (
                        F.cross_entropy(logits, target, reduction="none"),
                        (logits.argmax(-1) == target).float(),
                    ),
                    1,
                )
                .cpu()
                .numpy()
            )

        outputs = [scores, other(ids)[None]]
        if name.startswith("Key"):
            swap, _, _ = batchify(part, "cuda", True)
            outputs.extend([run_batch(m, swap, y, None, idx, []), other(swap)[None]])
        a = np.concatenate(outputs, 0)
        start = 0
        for d in part:
            n = d["n"]
            z = a[:, start : start + n]
            result.append(
                np.stack(
                    [z[:, :, 0].sum(1), z[:, :, 1].min(1), z[:, 0, 0], z[:, 0, 1]], 1
                )
            )
            start += n
        i += len(part)
        if i < len(order) and len(result) % 2 == 0:
            print(name, i, flush=True)
    if trace:
        save(
            "needle_" + name,
            [
                dict(
                    layer=i,
                    head=h,
                    depth=d,
                    n=len(z),
                    **dict(zip(labels, np.mean(z, 0))),
                )
                for (i, h, d), z in sorted(trace.items())
            ],
        )
    a = np.array(result, dtype=float)
    labels = (
        ["intact"]
        + [f"L{i}h{h}" if i >= 0 else f"h{h}" for i, h in variants]
        + ["llama"]
    )
    if trace:
        labels += ["s6_swap", "llama_swap"]
    groups = np.array([r["group"] for r in order])
    lens = np.array([r["n"] for r in order])
    stats = []
    for group in ["all", *sorted(set(groups))] + (["seen"] if not trace else []):
        mask = (
            np.ones(len(order), bool)
            if group == "all"
            else groups != "never"
            if group == "seen"
            else groups == group
        )
        v = a[mask]
        for j, label in enumerate(labels):
            nll, acc, first, hit = v[:, j].mean(0)
            diff = v[:, j] - v[:, 0]
            stats.append(
                dict(
                    group=group,
                    variant=label,
                    n=len(v),
                    tokens=int(lens[mask].sum()),
                    nll=nll,
                    acc=acc,
                    first_ce=first,
                    first_acc=hit,
                    ce=nll / lens[mask].mean(),
                    delta=diff[:, 0].mean() / lens[mask].mean(),
                    acc_delta=diff[:, 1].mean(),
                )
            )
    save("scores_" + name, stats)
    save(
        "pairs_" + name,
        [
            dict(
                group=d["group"],
                lag=d.get("lag", len(d["ids"]) - 1 - d["n"] - d.get("write", 0)),
                tokens=d["n"],
                s6=v[0].tolist(),
                llama=v[len(variants) + 1].tolist(),
                swap=v[-2:].tolist() if trace else [],
            )
            for d, v in zip(order, a)
        ],
    )


def intervene(m, kind):
    for l in m.blocks:
        if kind == "no_k0":
            l.kres_logit.fill_(-1000)
        elif kind == "no_v0":
            l.vres_logit.fill_(-1000)
        elif kind == "no_shift":
            l.shift_bias.fill_(-1000)
        elif kind == "no_center_sub":
            l.eta.fill_(-1000)
        elif kind == "zero_theta":
            l.global_ctrl.weight[2::4].zero_()
            l.global_ctrl.bias[2::4].zero_()
        elif kind == "unitary_r1":
            l.unitary = True
        elif kind == "no_q_delta":
            l.q_delta[2].weight.zero_()
        elif kind == "linear_addr":
            l.physics.kappa.fill_(1000)
        elif kind == "reset_conv_id":
            l.conv.weight.zero_()[..., -1] = 1
        else:
            raise ValueError(kind)


def ablate(m, val, variants):
    x, y, r = stream.batch(val[:128].cuda())
    n = int((y != -100).sum())
    batches = list(zip(x.split(16), y.split(16), r.split(16)))
    ce = sum(run_batch(m, a, b, c, None, variants) for a, b, c in batches) / n
    names = ["intact"] + [f"L{i}h{h}" if i >= 0 else f"h{h}" for i, h in variants]
    rows = [dict(variant=name, ce=v, delta=v - ce[0]) for name, v in zip(names, ce)]
    state = {k: v.clone() for k, v in m.state_dict().items()}
    for kind in "no_k0 no_v0 no_shift no_center_sub zero_theta unitary_r1 no_q_delta linear_addr reset_conv_id".split():
        hub.guard()
        try:
            intervene(m, kind)
            v = sum(run_batch(m, a, b, c, None, [])[0] for a, b, c in batches) / n
            rows.append(dict(variant=kind, ce=v, delta=v - ce[0]))
        finally:
            for l in m.blocks:
                l.unitary = False
            m.load_state_dict(state, strict=True)
    return rows


def main():
    import triton

    hub.emit(
        "boot",
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
    )
    assert triton.__version__ == "3.5.0" and "H200" in torch.cuda.get_device_name()
    threading.Thread(target=hub.watchdog, daemon=True).start()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    save("listing", listing().splitlines())
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(stream.validation, "sample/10BT/013_00000.parquet")
        for name in (S, L):
            for path in sorted((ROOT / name).glob("*.pt")):
                if path.name.startswith("weights_") or path.name == "latest.pt":
                    hub.emit(
                        "hash",
                        model=name,
                        file=path.name,
                        sha256=bench.sha(path),
                        bytes=path.stat().st_size,
                    )
        val = future.result()
        hub.emit("validation", digest=stream.digest(val))
        assert stream.digest(val) == VAL_SHA
        data = pool.submit(prompts, val)
        m, s = restore(S, val)
        llama, l = restore(L, val)
        save("attribution", attribute(val, s, l))
        x, r = sample(val)
        for model, name in ((m, S), (llama, L)):
            save("weights_" + name, weights(model))
            save("updates_" + name, residual(model, x, r))
        audit("5B", m, x, r)
        groups = data.result()
    variants = [(i, h) for i in range(-1, 12) for h in range(8)]
    for label in ("100M", "1B"):
        if (ROOT / S / f"weights_{label}.pt").exists():
            early, _ = reload(S, label)
            audit(label, early, x, r)
            if label == "100M":
                save("ablate_" + label, ablate(early, val, []))
            del early
    save("ablate_5B", ablate(m, val, variants))
    for name in ["LAMBADA", "Key512", "Key1024", "Key2048"]:
        hub.emit("benchmark_start", name=name)
        evaluate(name, groups[name], m, llama, variants)
    hub.emit("done", peak_gib=torch.cuda.max_memory_allocated() / 2**30)


def test():
    torch.manual_seed(34)
    torch.set_num_threads(2)
    m = s6.Init(S, layers=2).eval()
    val = torch.randint(2, 512, (2, 17))
    val[1, 4] = 1
    ids, y, r = stream.batch(val)
    cells, spectra, cos, h = run_serial(m, ids, r, 1, (4, 8, 16))
    assert torch.allclose(h, reference.fp32(m, ids, r), atol=1e-5)
    assert len(spectra) == 96 and len(cells) == 16
    v = run_batch(m, ids, y, r, None, [(-1, 0), (1, 1)])
    assert np.isclose(
        v[0],
        F.cross_entropy(
            F.linear(h, m.embed.weight).flatten(0, 1), y.flatten(), reduction="sum"
        ).item(),
    )
    for row in spectra:
        assert (
            row["lost32"] == 0
            and row["lost16"] <= row["lost8"]
            and row["rank"] <= 16.001
        )
    x = np.ones(ids.shape)
    tables = attribute(val, x, x * 2)
    assert np.isclose(
        sum(d["weighted"] for d in tables[2:] if d["slice"] != "older_trigram"), -1
    )
    w = weights(m)
    assert sum(d["n"] for d in w if not d["part"]) == s6.count(m)
    for kind in "no_k0 no_v0 no_shift no_center_sub zero_theta unitary_r1 no_q_delta linear_addr reset_conv_id".split():
        intervene(m, kind)
        assert np.isfinite(run_batch(m, ids, y, r, None, [])).all()
    items = [dict(write=2, n=2, ids=row, group="test") for row in val.numpy()]
    trace = defaultdict(list)
    sc = run_batch(
        m,
        ids,
        y,
        None,
        batchify(items, "cpu")[2],
        [],
        lambda i, z: needle(z, items, i, trace),
    )
    assert len(trace) == 16 and sc.shape == (1, 4, 2) and np.isfinite(sc).all()
    sha, b = encode([cells, summarize_states(spectra), cos, w, tables])
    assert sha == hashlib.sha256(zlib.decompress(base64.b64decode(b))).hexdigest()
    print("CPU PASS", sha)


if __name__ == "__main__":
    with torch.no_grad():
        if "--test" in sys.argv:
            test()
        else:
            hub = Hub(os.environ["RUN_ID"])
            try:
                main()
            except Exception as e:
                hub.post(
                    "/report",
                    dict(
                        event="error",
                        error=type(e).__name__,
                        trace=traceback.format_exc()[-6000:],
                    ),
                )
                raise

"""Canonical ten-dataset prompts and FP32 scoring, plus held-out retrieval probes."""

import collections
import hashlib
import json
import math
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from models import fp32, llama
from stream import retries
from stream import tokenizer as bpe

ROOT = Path("/tmp/eval_cache")
CACHE = ROOT / "hf_cache"


def tokenizer():
    t = bpe()
    return lambda s: t.encode(s, add_special_tokens=False).ids


QA = ["ARC", "SciQ", "PIQA", "HellaSwag", "WinoGrande", "BoolQ"]
SOURCES = {
    "Wiki": (
        "Salesforce/wikitext",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
        "wikitext-103-raw-v1/test",
    ),
    "LAMBADA": (
        "EleutherAI/lambada_openai",
        "900124bf3b8235c6daf21033af9948b3f07346c4",
        "data/lambada_test.jsonl",
    ),
    "BLiMP": ("nyu-mll/blimp", "877fba0801ffb7cbd8c39c1ff314a46f053f6036", "*/train"),
    "ARC": (
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Easy/test",
    ),
    "SciQ": ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815", "data/test"),
    "PIQA": (
        "baber/piqa",
        "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
        "piqa_validation.parquet",
    ),
    "HellaSwag": (
        "Rowan/hellaswag",
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "data/validation",
    ),
    "WinoGrande": (
        "allenai/winogrande",
        "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        "winogrande_xl/validation",
    ),
    "BoolQ": (
        "google/boolq",
        "35b264d03638db9f4ce671b711558bf7ff0f80d5",
        "data/validation",
    ),
    "SQuAD": (
        "rajpurkar/squad",
        "7b6d24c440a36b6815f21b70d25016731768db1f",
        "plain_text/validation",
    ),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download():
    import pyarrow.parquet as pq
    import requests

    CACHE.mkdir(parents=True, exist_ok=True)

    def fetch(pair):
        k, p = pair
        repo, rev, _ = SOURCES[k]
        file = CACHE / (k + "_" + p.replace("/", "_"))
        if not file.exists():
            for i in range(5):
                try:
                    r = requests.get(
                        f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{p}",
                        timeout=90,
                    )
                    r.raise_for_status()
                    file.write_bytes(r.content)
                    break
                except requests.RequestException:
                    if i == 4:
                        raise
                    time.sleep(2**i)
        if p.endswith("parquet"):
            t = pq.ParquetFile(file)
            if k != "BLiMP" or p.startswith("adjunct"):
                print(k, t.metadata.num_rows, t.schema_arrow.names)
        else:
            print(k, len(file.read_bytes().splitlines()))
        return file.name, sha(file)

    files = []
    for k, (repo, rev, p) in SOURCES.items():
        if k == "BLiMP":
            rows = requests.get(
                f"https://huggingface.co/api/datasets/{repo}/revision/{rev}", timeout=60
            ).json()["siblings"]
            files.extend(
                (k, r["rfilename"]) for r in rows if r["rfilename"].endswith(".parquet")
            )
        else:
            files.append((k, p if "." in p else p + "-00000-of-00001.parquet"))
    with ThreadPoolExecutor(8) as pool:
        (ROOT / "files.json").write_text(
            json.dumps(dict(pool.map(fetch, files)), sort_keys=True)
        )


def prepare(val):
    retries(download)
    assert (
        sha(ROOT / "files.json")
        == "1ffe53540bfc3ba617091c42d3370e0e9275617b7f78dbb70e60a2d59e87aaca"
    )
    import pyarrow.parquet as pq

    enc = tokenizer()
    meta = {}
    examples = []

    def rows(key):
        for p in sorted(CACHE.glob(key + "_*")):
            if p.suffix == ".jsonl":
                yield from map(json.loads, p.read_text().splitlines())
            else:
                yield from pq.read_table(p).to_pylist()

    def add(name, options, gold=0, cat="", uid=""):
        indices = []
        for ctx, target in options:
            if isinstance(ctx, str):
                prefix = enc(ctx)
                full = enc(ctx + target)
                if full[: len(prefix)] != prefix:
                    meta["boundary_fallback"] = meta.get("boundary_fallback", 0) + 1
                    full = prefix + enc(target)
                size = len(target.lstrip(" ").encode())
            else:
                prefix = ctx
                full = ctx + target
                size = len(target)
            n = len(full) - len(prefix)
            assert n and prefix and 0 not in full, (name, len(prefix), n)
            indices.append((len(examples), size))
            examples.append((np.array(full, dtype=np.int32), n))
        meta.setdefault("items", []).append((name, indices, gold, cat, uid))

    text = "".join(d["text"] for d in rows("Wiki"))
    ids = enc(text)
    meta.update(words=len(text.split()), bytes=len(text.encode()), tokens=len(ids))
    for i in range(0, len(ids), 2048):
        add("Wiki", [([1] if i == 0 else [ids[i - 1]], ids[i : i + 2048])])
    for d in rows("LAMBADA"):
        ctx, word = d["text"].rstrip().rsplit(" ", 1)
        add("LAMBADA", [(ctx, " " + word)])
    for d in rows("BLiMP"):
        add(
            "BLiMP",
            [([1], enc(d["sentence_" + s])) for s in ("good", "bad")],
            0,
            d["linguistics_term"],
            d["UID"],
        )

    def clean(s):
        return re.sub(r"\[.*?\]", "", s.strip().replace(" [title]", ". ")).replace(
            "  ", " "
        )

    for k in QA:
        print(k, len(examples), flush=True)
        for d in rows(k):
            q = d.get("question", d.get("goal"))
            p = f"Question: {q}\nAnswer:"
            if k == "ARC":
                opts, g = (
                    d["choices"]["text"],
                    d["choices"]["label"].index(d["answerKey"]),
                )
            if k == "SciQ":
                p = d["support"].lstrip() + "\n" + p
                opts, g = (
                    [d[f"distractor{i}"] for i in (1, 2, 3)] + [d["correct_answer"]],
                    3,
                )
            if k == "PIQA":
                opts, g = [d["sol1"], d["sol2"]], int(d["label"])
            if k == "HellaSwag":
                p = clean(
                    d["activity_label"]
                    + ": "
                    + d["ctx_a"]
                    + " "
                    + d["ctx_b"].capitalize()
                )
                opts, g = list(map(clean, d["endings"])), int(d["label"])
            if k == "WinoGrande":
                a, b = d["sentence"].split("_", 1)
                add(
                    k,
                    [(a + d[o], " " + b.strip()) for o in ("option1", "option2")],
                    int(d["answer"]) - 1,
                )
                continue
            if k == "BoolQ":
                p = d["passage"] + f"\nQuestion: {q}?\nAnswer:"
                opts, g = ["no", "yes"], int(d["answer"])
            add(k, [(p, " " + o) for o in opts], g)
    rng = random.Random(501)
    squad = list(rows("SQuAD"))
    rng.shuffle(squad)
    seen = set()
    for d in squad:
        ctx = d["context"]
        p = f"Context: {ctx}\nQuestion: {d['question']}\nAnswer:"
        ans = " " + d["answers"]["text"][0]
        if ctx not in seen and len(enc(p + ans)) <= 1536:
            seen.add(ctx)
            add("SQuAD", [(p, ans)])
            if len(seen) == 500:
                break
    assert len(seen) == 500
    stream = val.numpy().flatten()
    stream = stream[stream > 1]
    for trial in range(100):
        name = rng.choice(
            ["Atlas", "Beacon", "Cedar", "Dawn", "Echo", "Forest", "Glacier", "Harbor"]
        )
        answer = " " + str(rng.randint(10000, 99999))
        fact = enc(f"\nThe secret code for project {name} is{answer}.\n")
        query = enc(f"\nQuestion: What is the secret code for project {name}? Answer:")
        for length in [512, 1024, 2048, 4096]:
            m = length - len(query) - len(fact)
            bg = stream[trial * 4096 : trial * 4096 + m].tolist()
            for depth in [15, 50, 85]:
                pos = m * depth // 100
                add(
                    f"Key{length}",
                    [(bg[:pos] + fact + bg[pos:] + query, enc(answer))],
                    0,
                    str(depth),
                )

    assert len(examples) == 207416
    counts = collections.Counter(k for k, *_ in meta["items"])
    meta["counts"] = counts
    assert [counts[k] for k in SOURCES] == [
        144,
        5153,
        67000,
        2376,
        1000,
        1838,
        10042,
        1267,
        3270,
        500,
    ]
    return meta, examples


def evaluate(model, key, data, guard):
    meta, examples = data
    info = {}

    def net(x, use_triton=True, doc_reset=None):
        if key == "llama_45m":
            return llama(model, x, None, False)
        return fp32(model, x, None, use_triton)

    def head(h):
        return linear(h, model.embed.weight)

    @torch.inference_mode()
    def score(batch, fast=True):
        lengths = np.array([len(a) - 1 for a, n in batch])
        width = int(max(lengths))
        ids = np.zeros((len(batch), width + 1), dtype=np.int64)
        mask = np.zeros((len(batch), width), dtype=bool)
        for i, (a, n) in enumerate(batch):
            ids[i, : len(a)] = a
            mask[i, len(a) - 1 - n : len(a) - 1] = True
        data = torch.from_numpy(ids).cuda()
        x = data[:, :-1].contiguous()
        # Each selected hidden state predicts the token one column to its right.
        idx = torch.from_numpy(np.flatnonzero(mask)).cuda()
        hidden = net(x, fast)
        logits = head(hidden.flatten(0, 1).index_select(0, idx))
        y = data[:, 1:].flatten().index_select(0, idx)
        loss = torch.nn.functional.cross_entropy(logits, y, reduction="none")
        matched = logits.argmax(-1) == y
        out = torch.stack([loss, matched.float()]).cpu().numpy()
        assert np.isfinite(out).all()
        starts = np.cumsum([0] + [n for a, n in batch[:-1]])
        return np.stack(
            [
                np.add.reduceat(out[0].astype(float), starts),
                np.minimum.reduceat(out[1], starts),
                out[1, starts],
            ],
            axis=1,
        )

    enc = tokenizer()
    sample = [
        (np.array(enc(p) + enc(a)), len(enc(a)))
        for p, a in [
            ("The sky is", " blue."),
            ("Yesterday the students were reading books in the", " library."),
            ("Question: What is the capital city of France?\nAnswer:", " Paris"),
        ]
    ]
    ref = score(sample, False)
    single = np.vstack([score([s], False) for s in sample])
    fast = score(sample)
    solo = np.vstack([score([s]) for s in sample])
    info.update(
        ref_parity=float(abs(ref[:, 0] - single[:, 0]).max()),
        fast_parity=float(abs(fast[:, 0] - solo[:, 0]).max()),
        scan_delta=float(abs(fast[:, 0] - ref[:, 0]).max()),
    )
    print(key, info, flush=True)
    assert max(info[k] for k in ["ref_parity", "fast_parity", "scan_delta"]) < 1e-4
    order = sorted(
        range(len(examples)), key=lambda j: len(examples[j][0]), reverse=True
    )
    out = np.empty((len(order), 3))
    start = time.monotonic()
    i = tokens = batches = 0
    while i < len(order):
        length = len(examples[order[i]][0]) - 1
        budget = 16384 if key == "llama_45m" else 8192
        guard()
        indices = order[i : i + min(512, max(1, budget // length))]
        out[indices] = score([examples[j] for j in indices])
        tokens += length * len(indices)
        i += len(indices)
        batches += 1
        if batches % 50 == 0 or batches == 1:
            print(
                key, i, length, tokens, round(time.monotonic() - start, 1), flush=True
            )

    lens = np.array([n for a, n in examples])
    metrics = collections.defaultdict(list)
    ties = collections.Counter()
    items = meta["items"]
    if True:
        for k, opts, g, c, uid in items:
            if len(opts) == 1:
                j = opts[0][0]
                nll, em, first = out[j]
                for label in [k, k + "/" + c] if c else [k]:
                    metrics[label + "/nll"].append(nll)
                    metrics[label + "/em"].append(em)
                    metrics[label + "/first"].append(first)
                    metrics[label + "/tokens"].append(lens[j])
                continue
            ids, den = zip(*opts)
            vals = out[list(ids), 0]
            if k == "BLiMP":
                for suffix, s in [("", vals), ("_norm", vals / lens[list(ids)])]:
                    hit = float(s[0] < s[1])
                    metrics[k + suffix].append(hit)
                    metrics[c + suffix].append(hit)
                    if uid.startswith("distractor_agreement_"):
                        metrics["attractors" + suffix].append(hit)
                        metrics[uid + suffix].append(hit)
                    ties[k + suffix] += int(s[0] == s[1])
            else:
                for suffix, s in [("", vals), ("_norm", vals / den)]:
                    if suffix and k in QA[-2:]:
                        continue
                    if k == "BoolQ":
                        metrics["yes_rate"].append(float(s.argmin()))
                    metrics[k + suffix].append(float(s.argmin() == g))
                    ties[k + suffix] += int((s == s.min()).sum() > 1)
        a = {k: np.asarray(v, dtype=float) for k, v in metrics.items()}
        # BLiMP files are sorted by paradigm, each containing exactly 1,000 items.
        a["paradigms"] = a["BLiMP"].reshape(67, 1000).mean(1)

        means = {k: float(v.mean()) for k, v in a.items()}
        for k in meta["counts"]:
            if k + "/tokens" not in a:
                continue
            means[k + "/ce"] = float(a[k + "/nll"].sum() / a[k + "/tokens"].sum())
        total = float(a["Wiki/nll"].sum())
        means.update(
            token_ppl=math.exp(total / meta["tokens"]),
            word_ppl=math.exp(total / meta["words"]),
            bpb=total / math.log(2) / meta["bytes"],
            last_ppl=math.exp(means["LAMBADA/nll"]),
        )

    scores = {
        k: v
        for k, v in means.items()
        if k.split("/")[0].removesuffix("_norm")
        in (
            *SOURCES,
            "Key512",
            "Key1024",
            "Key2048",
            "Key4096",
            "token_ppl",
            "word_ppl",
            "bpb",
            "last_ppl",
            "yes_rate",
        )
    }
    scores.update(macro=float(np.mean([means[k] for k in QA])))
    return dict(
        **info, scores=scores, seconds=time.monotonic() - start, sequences=len(order)
    )

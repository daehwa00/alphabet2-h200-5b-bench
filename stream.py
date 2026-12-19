import hashlib
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

REPO = "HuggingFaceFW/fineweb-edu"
REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
ROOT = Path("/tmp/fw_cache")
VAL = Path("/tmp/fw_val.pt")
BATCH = 64 * 2048
WORDS = BATCH + 64


def tokenizer():
    path = Path("tokenizer.json")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "46719feef9627e2b3d0984b489ae67f3e3cc1dd7661533c3b41df8f1522ff12e"
    )
    enc = Tokenizer.from_file(str(path))
    enc.encode_special_tokens = True
    assert [enc.token_to_id(k) for k in ("<pad>", "<eos>", "<unk>")] == [0, 1, 2]
    return enc


def batch(raw):
    x = raw[:, :-1].long().contiguous()
    y = raw[:, 1:].long().contiguous().clone()
    r = torch.ones_like(x, dtype=torch.bool)
    r[:, 1:] = x[:, :-1] == 1
    y.masked_fill_(x == 1, -100)
    return x, y, r


def digest(raw):
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def pack(batches, enc):
    rest = np.empty(0, dtype=np.uint16)
    for docs in batches:
        rows = enc.encode_batch(docs, add_special_tokens=False)
        flat = []
        for r in rows:
            flat.extend(r.ids)
            flat.append(1)
        buf = np.concatenate((rest, np.asarray(flat, dtype=np.uint16)))
        end = len(buf) // WORDS * WORDS
        for off in range(0, end, WORDS):
            yield torch.from_numpy(buf[off : off + WORDS].reshape(64, 2049).copy())
        rest = buf[end:].copy()


def retries(fn):
    for i in range(6):
        try:
            return fn()
        except Exception as e:
            print("retry", type(e).__name__, i, flush=True)
            if i == 5:
                raise
            time.sleep(2**i)


def shards():
    from huggingface_hub import HfApi

    files = retries(
        lambda: HfApi().list_repo_files(REPO, repo_type="dataset", revision=REV)
    )
    files = sorted(
        f for f in files if f.startswith("sample/10BT/") and f.endswith(".parquet")
    )
    assert len(files) > 2
    train = files[:-1]
    random.Random(501).shuffle(train)
    return train, files[-1]


def fetch(f):
    from huggingface_hub import hf_hub_download

    t = time.monotonic()
    p = Path(
        retries(
            lambda: hf_hub_download(
                REPO, f, revision=REV, repo_type="dataset", local_dir=ROOT
            )
        )
    )
    print("download", f, p.stat().st_size, time.monotonic() - t, flush=True)
    return p


def documents(files):
    import pyarrow.parquet as pq

    with ThreadPoolExecutor(1) as pool:
        dl = pool.submit(fetch, files[0])
        for i in range(len(files)):
            p = dl.result()
            if i + 1 < len(files):
                dl = pool.submit(fetch, files[i + 1])
            try:
                with pq.ParquetFile(p) as pf:
                    for rows in pf.iter_batches(512, columns=["text"]):
                        yield rows.column(0).to_pylist()
            finally:
                p.unlink(missing_ok=True)


def validation(file):
    it = pack(documents([file]), tokenizer())
    val = torch.cat([next(it) for _ in range(16)]).int()
    it.close()
    assert val.shape == (1024, 2049) and val.min() > 0
    torch.save(val, VAL)
    return val


class Stream:
    def __init__(self, train, n):
        ROOT.mkdir(exist_ok=True)
        self.queue = queue.Queue(128)
        self.path = ROOT / "train.bin"
        self.hashes = []
        self.rate = 0
        self.n = n
        threading.Thread(target=self.produce, args=(train,), daemon=True).start()

    def produce(self, train):
        try:
            it = pack(documents(train), tokenizer())
            with self.path.open("wb", buffering=0) as f:
                for i in range(self.n):
                    raw = next(it)
                    if not i:
                        start = time.monotonic()
                    assert raw.numpy().min() > 0
                    self.hashes.append(digest(raw))
                    raw.numpy().tofile(f)
                    if i == 30:
                        self.rate = 30 * BATCH / (time.monotonic() - start)
                    self.queue.put(raw)
        except BaseException as e:
            self.queue.put(e)

    def get(self, i, replay=False):
        if replay:
            a = np.fromfile(
                self.path, dtype=np.uint16, count=WORDS, offset=i * WORDS * 2
            )
            raw = torch.from_numpy(a.reshape(64, 2049))
        else:
            raw = self.queue.get(timeout=300)
            if isinstance(raw, BaseException):
                raise raw
        assert digest(raw) == self.hashes[i]
        return raw

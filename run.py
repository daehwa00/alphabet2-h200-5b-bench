"""Matched training and H200 acceptance run."""

import gc
import json
import math
import os
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import monotonic as now

import torch
import triton

import bench
import models
import stream
from control import OUT, Hub, Stop
from fast_common.fused_ce import linear_ce_sum
from stream import BATCH

import dense, decorr, inline, hashlib
from decorr import STEPS

PRE = os.environ["RUN_ID"] == "a2-1b-pre"
assert PRE or os.environ["RUN_ID"] == "a2-1b-main"
PEAK = 6e-4
BUDGET = 10**9
MICRO = dict.fromkeys(models.NAMES, 64)
GRAPH = os.environ.get("GRAPH") == "1"
if not PRE:
    assert os.environ.get("GRAPH") in ("0", "1")
SUMMARY = dict(
    budget=BUDGET, steps=STEPS, peak_lr=PEAK, micro=MICRO, preflight=PRE, models={}
)


def save_summary(status):
    SUMMARY.update(status=status, elapsed_s=hub.elapsed())
    p = OUT / "summary.tmp"
    p.write_text(json.dumps(SUMMARY, allow_nan=False, indent=2))
    p.replace(OUT / "summary.json")


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def lr_at(step):

    if step <= 400:
        return PEAK * step / 400
    return PEAK * (0.55 + 0.45 * math.cos(math.pi * (step - 400) / (STEPS - 400)))


def schedules(budget):
    def label(v):
        return f"{v // 10**9}B" if v % 10**9 == 0 else f"{v // 10**6}M"

    marks = {math.ceil(v / BATCH): label(v) for v in (10**8, 500000000, 10**9)}
    return marks, set(marks) | {
        math.ceil(v / BATCH) for v in (250000000, 750000000)
    } | {decorr.FLAT}


def objective(m, x, y, r):
    with torch.autocast("cuda", torch.bfloat16):
        h = models.hidden(m, x, r)
        return linear_ce_sum(
            h,
            m.embed.weight,
            y,
            chunk=8192 if not isinstance(m, models.Llama) else 4096,
            tc_grad=True,
        )


def trace_launches():
    # Only during the first warm-up. Restore dispatch before timing.
    from triton.runtime.jit import JITFunction

    orig = JITFunction.run

    def run(kernel, *args, **kwargs):
        result = orig(kernel, *args, **kwargs)
        try:
            torch.cuda.synchronize()
        except Exception as e:
            raise RuntimeError(
                "Launch failed in " + kernel.fn.__module__ + "." + kernel.fn.__name__
            ) from e
        return result

    JITFunction.run = run

    def end():
        JITFunction.run = orig

    return end


def clear():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def compare(source, mode):
    clear()
    hub.emit("profile_start", mode=mode)
    m = models.make(models.NAMES[0], "cuda")
    eng = dense.Dense(m, mode == "graph", True, mode != "stored")
    eng.prime(source.get(0, True))
    losses = []
    steps = 5 if mode == "stored" else 30
    start = now()
    for i in range(1, steps + 1):
        hub.guard()
        result = eng.update(source.get(i - 1, True), i, lr_at(i))
        assert result and 0 < result["grad_norm"] < 100
        losses.append(result["loss"])
    dt = (now() - start) / steps
    assert next(iter(eng.opt.state.values()))["step"].item() == steps
    report = dict(
        mode=mode,
        steps=steps,
        tok_per_sec=BATCH / dt,
        seconds=dt,
        losses=losses,
        **eng.summary(),
    )
    hub.emit("profile", **report)
    if mode != "stored":
        hub.emit(
            "kernels",
            mode=mode,
            **dense.kernels(eng, source.get(0, True), steps + 1, lr_at(steps + 1)),
        )
    return report


def tune(source):
    stored, compiled, graph = [
        compare(source, mode) for mode in ("stored", "compiled", "graph")
    ]
    delta = max(abs(x - y) for x, y in zip(compiled["losses"], graph["losses"]))
    baseline = max(abs(x - y) for x, y in zip(compiled["losses"], stored["losses"]))
    chosen = min([compiled, graph], key=lambda r: r["seconds"])
    hub.emit(
        "parity",
        max_loss_delta=delta,
        stored_delta=baseline,
        choice=chosen["mode"],
        savings_gib=stored["peak_gib"] - compiled["peak_gib"],
    )
    assert max(delta, baseline) < 0.001, (delta, baseline)
    return chosen is graph


def await_ready(f):
    while not f.done():
        hub.guard()
        time.sleep(0.25)
    return f.result()


class Training:
    def __init__(self, name):
        self.name = name
        self.dir = OUT / name
        self.dir.mkdir(exist_ok=True)
        self.step = 0
        self.val_ce = None
        self.meta = SUMMARY["models"][name] = {"milestones": {}}
        self.m = models.make(name, "cuda")
        self.engine = dense.Dense(
            self.m, GRAPH and name == models.NAMES[0], PRE and name == models.NAMES[1]
        )
        self.opt = self.engine.opt
        self.micro = MICRO[name]
        self.last_bench = -1

    def checkpoint(self, label=None):
        d = self.m.state_dict()
        save(
            dict(
                model=d,
                optimizer=self.opt.state_dict(),
                step=self.step,
                tokens=self.step * BATCH,
                seed=501,
                peak_lr=PEAK,
                steps=STEPS,
                revision=stream.REV,
            ),
            self.dir / "latest.pt",
        )
        if label:
            save(
                {k: v.bfloat16().cpu() for k, v in d.items()},
                self.dir / f"weights_{label}.pt",
            )
        self.meta.update(step=self.step, tokens=self.step * BATCH)
        save_summary("running")

    def reload(self):
        d = torch.load(self.dir / "latest.pt", map_location="cpu", weights_only=True)
        clone = models.make(self.name, "cuda")
        clone.load_state_dict(d["model"], strict=True)
        opt = models.optimizer(clone, PEAK)
        opt.load_state_dict(d["optimizer"])
        assert d["step"] == self.step and len(opt.state) == len(self.opt.state) > 0
        assert all(
            torch.equal(t, clone.state_dict()[k])
            for k, t in self.m.state_dict().items()
        )
        assert all(torch.isfinite(v).all().item() for v in d["model"].values())
        hub.emit("strict_reload", model=self.name, step=self.step)
        return clone

    @torch.no_grad()
    def validate(self, val):
        hub.check()
        start = now()
        self.m.eval()
        ce = n = 0
        for raw in val.split(self.micro):
            hub.guard()
            x, y, r = stream.batch(raw.long().cuda())
            ce += objective(self.m, x, y, r)
            n += y.ne(-100).sum()
        self.val_ce = (ce / n).item()
        assert math.isfinite(self.val_ce)
        self.m.train()
        row = dict(
            model=self.name,
            step=self.step,
            tokens=self.step * BATCH,
            val_ce=self.val_ce,
            seconds=now() - start,
        )
        append(self.dir / "log.jsonl", dict(event="val", **row))
        self.meta["val"] = row
        hub.emit("val", **row)

    def benchmark(self, label, data, stopping=False):
        if not stopping:
            hub.emit("benchmark_start", model=self.name, label=label, step=self.step)
        start = now()
        self.m.eval()

        def guard():
            if stopping:
                if hub.elapsed() >= hub.limit - 10:
                    raise Stop("time limit")
            else:
                hub.guard()

        metrics = bench.evaluate(self.m, self.name, data, guard)
        self.m.train()
        row = dict(
            model=self.name,
            label=label,
            step=self.step,
            tokens=self.step * BATCH,
            **metrics,
        )
        row["seconds"] = now() - start
        append(self.dir / "benchmarks.jsonl", row)
        self.last_bench = self.step
        self.meta["milestones"][label] = row
        save_summary("running")
        hub.emit("benchmark", **row)

    def run(self, source, val, suite):
        name = self.name
        marks, vals = schedules(BUDGET)
        sym = name == models.NAMES[0]
        steps = (60 if sym else 30) if PRE else STEPS
        if PRE:
            marks, vals = {steps: "preflight"}, {steps}
        recent = deque(maxlen=20)
        errors = 0
        norms = []
        elapsed = 0.0
        torch.cuda.reset_peak_memory_stats()
        hub.emit("training_start", model=name, micro=self.micro, steps=steps)
        first = source.get(0, not sym)
        start = now()
        self.engine.prime(first)
        self.meta["prime"] = now() - start
        hub.emit(
            "primed",
            model=name,
            seconds=self.meta["prime"],
            graph=self.engine.graph is not None,
        )
        for step in range(1, steps + 1):
            hub.guard()
            t = now()
            raw = first if step == 1 else source.get(step - 1, not sym)
            lr = PEAK if PRE and sym and step > 30 else lr_at(step)
            while True:
                result = self.engine.update(raw, step, lr)
                if result is not None:
                    break
                errors += 1
                hub.emit("nonfinite", model=name, step=step, count=errors)
                if PRE:
                    raise RuntimeError("nonfinite preflight")
                if errors >= 3:
                    raise Stop("nonfinite")
            loss, grad = result["loss"], result["grad_norm"]
            self.step = step
            recent.append(loss)
            norms.append(grad)
            torch.cuda.synchronize()
            dt = now() - t
            elapsed += dt
            row = dict(
                model=name,
                step=step,
                tokens=step * BATCH,
                **result,
                ma20=sum(recent) / len(recent),
                lr=lr,
                tok_per_sec=step * BATCH / elapsed,
                step_seconds=dt,
                peak_gib=self.engine.peak,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                val_ce=self.val_ce,
                elapsed_s=hub.elapsed(),
                eta_s=(steps - step) * elapsed / step,
            )
            if step in (1, 10, 100, 1000, 10000) or step % 1000 == 0 or PRE:
                row["sha256"] = source.hashes[step - 1]
            append(self.dir / "log.jsonl", row)
            if (
                step in (1, 10, steps)
                or step % 100 == 0
                or (PRE and step in (20, 30, 31, 40, 50))
            ):
                hub.emit(
                    "heartbeat", **{k: v for k, v in row.items() if k != "elapsed_s"}
                )
            elif step % 25 == 0:
                hub.check(model=name, step=step)
            if step == steps:
                self.meta.update(
                    seconds_per_step=elapsed / steps, max_grad=max(norms), last=row
                )
                if PRE:
                    assert max(norms) < 100 and loss < 12, (max(norms), loss)
            if sym and (
                step in vals or step in ((1, 30, 31, 45) if PRE else (100, 200, 500))
            ):
                state = inline.monitor(self.m, val)
                hub.emit(
                    "state",
                    model=name,
                    step=step,
                    loss_orth_raw=result["loss_orth_raw"],
                    **state,
                )
                self.meta["monitor_s"] = state["seconds"]
            if step == steps:
                assert next(iter(self.opt.state.values()))["step"].item() == steps
                if PRE and not sym:
                    hub.emit(
                        "profile",
                        mode="llama",
                        steps=steps,
                        tok_per_sec=steps * BATCH / elapsed,
                        seconds=elapsed / steps,
                        **self.engine.summary(),
                    )
                hub.emit(
                    "stream_digest",
                    model=name,
                    steps=steps,
                    sha256=hashlib.sha256(
                        "".join(source.hashes[:steps]).encode()
                    ).hexdigest(),
                    shared30=hashlib.sha256(
                        "".join(source.hashes[:30]).encode()
                    ).hexdigest(),
                )
            if step in vals or step % 1000 == 0:
                tic = now()
                self.checkpoint(marks.get(step))
                self.meta["checkpoint_s"] = now() - tic
            if step in vals:
                self.validate(val)
            if step == steps:
                tic = now()
                clone = self.reload()
                hub.emit("xray_start", model=name, step=step)
                row = inline.audit(clone, val, await_ready(suite), hub.guard)
                del clone
                self.meta["xray_s"] = now() - tic
                append(self.dir / "audit.jsonl", row)
                hub.emit("xray_1b", model=name, step=step, preflight=PRE, **row)
            if step in marks:
                self.benchmark(marks[step], await_ready(suite))
            if step == steps and PRE and not sym:
                hub.emit(
                    "kernels",
                    mode="llama",
                    **dense.kernels(self.engine, first, steps + 1, lr_at(steps + 1)),
                )


def projection(rate):
    a, b = SUMMARY["models"].values()
    parts = dict(
        setup=SUMMARY["setup_s"],
        prime=a["prime"] + b["prime"],
        sym=STEPS * max(a["seconds_per_step"], BATCH / rate),
        llama=STEPS * b["seconds_per_step"],
        validation=6 * sum(x["val"]["seconds"] for x in (a, b)),
        benchmarks=3 * sum(x["milestones"]["preflight"]["seconds"] for x in (a, b)),
        xray=sum(x["xray_s"] for x in (a, b)),
        monitors=9 * a["monitor_s"],
        checkpoints=13 * sum(x["checkpoint_s"] for x in (a, b)),
        polls=2 * STEPS / 25 * 0.35,
    )
    return dict(**parts, total=sum(parts.values()))


def main():
    global current, suite, GRAPH
    hub.emit(
        "boot",
        torch=torch.__version__,
        triton=triton.__version__,
        device=torch.cuda.get_device_name(),
        run=hub.run,
    )
    assert "H200" in torch.cuda.get_device_name()
    assert tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 11)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    assert triton.__version__ == "3.5.0"
    assert torch.version.cuda == "13.0"
    stream.tokenizer()
    if PRE:
        probe = Hub("a2-1b-probe")
        assert probe.post("/report", dict(event="probe"))["stop"]
        hub.emit("probe_pass")
    train, held = stream.shards()
    hub.emit(
        "shards", count=len(train), first=train[0], validation=held, revision=stream.REV
    )
    pool = ThreadPoolExecutor(2)
    future = pool.submit(stream.validation, held)
    source = stream.Stream(train, 60 if PRE else STEPS)
    suite = pool.submit(lambda: bench.prepare(future.result()))
    if PRE:
        restore = trace_launches()
        for name in models.NAMES:
            hub.emit("verify", model=name, **models.verify(models.make(name, "cuda")))
        restore()
        hub.emit("remat_vjp", errors=decorr.verify("cuda"))
    val = await_ready(future)
    assert (
        held.endswith("/013_00000.parquet")
        and stream.digest(val) == inline.xray_5b.VAL_SHA
    )
    hub.emit("validation_ready", blocks=len(val), sha256=stream.digest(val))
    if PRE:
        while source.queue.qsize() < 31:
            hub.guard()
            if not source.queue.empty() and isinstance(
                source.queue.queue[-1], BaseException
            ):
                raise source.queue.queue[-1]
            time.sleep(0.2)
        assert source.rate > 0
        hub.emit("stream", tok_per_sec=source.rate)
    SUMMARY["setup_s"] = hub.elapsed()
    if PRE:
        GRAPH = tune(source)
    for name in models.NAMES:
        hub.check()
        clear()
        current = Training(name)
        current.run(source, val, suite)
        current = None
    if PRE:
        assert not torch._dynamo.utils.counters["graph_break"]
        eta = projection(source.rate)
        SUMMARY.update(eta=eta, rate=source.rate)
        hub.emit(
            "preflight_pass",
            eta_seconds=eta,
            micro=MICRO,
            peak_lr=PEAK,
            hashes_match=30,
            graph_breaks=0,
            graph=GRAPH,
            stream_rate=source.rate,
        )
    save_summary("done")
    hub.emit("done")
    print("PREFLIGHT PASS" if PRE else "TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    current = suite = None
    OUT.mkdir(exist_ok=True, parents=True)
    hub = Hub(os.environ["RUN_ID"])
    threading.Thread(target=hub.watchdog, daemon=True).start()
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            main()
    except Stop as e:
        SUMMARY["stop"] = str(e)
        if current is not None and current.step:
            current.checkpoint("stop")
        save_summary("stopped")

        print("STOP", e, flush=True)
    except Exception as e:
        traceback.print_exc()
        save_summary("failed")
        try:
            hub.emit(
                "error",
                kind=type(e).__name__,
                detail=str(e)[:400]
                if isinstance(e, (AssertionError, RuntimeError))
                else "",
                trace=traceback.format_tb(e.__traceback__)[-4:],
            )
        except Exception:
            pass
        raise

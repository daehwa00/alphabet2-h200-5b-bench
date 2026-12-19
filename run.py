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

PRE = os.environ["RUN_ID"] == "a2-5b-pre"
PEAK = float(os.getenv("PEAK", "0.0006"))
BUDGET = int(os.getenv("BILLIONS", "5")) * 10**9
STEPS = math.ceil(BUDGET / BATCH)
MICRO = {
    k: int(os.getenv(v, "32"))
    for k, v in zip(models.NAMES, ("S6_BATCH", "LLAMA_BATCH"))
}
SUMMARY = {
    "budget": BUDGET,
    "steps": STEPS,
    "peak_lr": PEAK,
    "micro": MICRO,
    "preflight": PRE,
    "models": {},
}
assert PEAK in (0.0006, 0.0004) and all(x in (32, 64) for x in MICRO.values())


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
    if PRE:
        return PEAK
    if step <= 400:
        return PEAK * step / 400
    return PEAK * (0.55 + 0.45 * math.cos(math.pi * (step - 400) / (STEPS - 400)))


def schedules(budget):
    def label(v):
        return f"{v // 10**9}B" if v % 10**9 == 0 else f"{v // 10**6}M"

    marks = {
        math.ceil(v / BATCH): label(v)
        for v in (10**8, 500000000, 10**9, 2 * 10**9, budget)
        if v <= budget
    }
    vals = set(marks) | {
        math.ceil(v / BATCH) for v in range(250000000, budget + 1, 250000000)
    }
    return marks, vals


def objective(m, x, y, r):
    with torch.autocast("cuda", torch.bfloat16):
        h = models.hidden(m, x, r)
        return linear_ce_sum(h, m.embed.weight, y, chunk=4096, tc_grad=True)


def update(m, opt, raw, micro, lr):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y, r = stream.batch(raw.long().cuda())
    n = y.ne(-100).sum()
    total = 0.0
    for i in range(0, 64, micro):
        s = slice(i, i + micro)
        loss = objective(m, x[s], y[s], r[s]) / n
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    loss, grad = torch.stack((total, norm)).tolist()
    if math.isfinite(loss) and math.isfinite(grad):
        opt.step()
        return loss, grad
    return None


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


def tune(name, raw):
    times = {}
    for size in (32, 64):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = models.make(name, "cuda")
        opt = models.optimizer(m, PEAK)
        restore = trace_launches()
        for j in range(5):
            hub.guard()
            if j == 1:
                restore()
            if j == 2:
                torch.cuda.synchronize()
                start = now()
            assert update(m, opt, raw, size, PEAK) is not None
        torch.cuda.synchronize()
        times[size] = (now() - start) / 3
        hub.emit(
            "batch_test",
            model=name,
            micro=size,
            seconds=times[size],
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        del m, opt
    MICRO[name] = min(times, key=times.get)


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
        self.opt = models.optimizer(self.m, PEAK)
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
        hub.emit("strict_reload", model=self.name, step=self.step)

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
        steps = 30 if PRE else STEPS
        if PRE:
            marks, vals = {30: "preflight"}, {30}
        recent = deque(maxlen=20)
        errors = 0
        norms = []
        elapsed = 0.0
        torch.cuda.reset_peak_memory_stats()
        hub.emit("training_start", model=name, micro=self.micro, steps=steps)
        for step in range(1, steps + 1):
            hub.guard()
            t = now()
            raw = source.get(step - 1, name == models.NAMES[1])
            lr = lr_at(step)
            while True:
                result = update(self.m, self.opt, raw, self.micro, lr)
                if result is not None:
                    break
                errors += 1
                hub.emit("nonfinite", model=name, step=step, count=errors)
                if PRE:
                    raise RuntimeError("nonfinite preflight")
                if errors >= 3:
                    raise Stop("nonfinite")
            loss, grad = result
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
                loss=loss,
                ma20=sum(recent) / len(recent),
                lr=lr,
                grad_norm=grad,
                tok_per_sec=step * BATCH / elapsed,
                step_seconds=dt,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                val_ce=self.val_ce,
                elapsed_s=hub.elapsed(),
                eta_s=(steps - step) * elapsed / step,
            )
            if step in (1, 10, 100, 1000, 10000) or step % 1000 == 0 or PRE:
                row["sha256"] = source.hashes[step - 1]
            append(self.dir / "log.jsonl", row)
            if step in (1, 10, steps) or step % 100 == 0:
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
            if step in vals or step % 1000 == 0:
                self.checkpoint(marks.get(step))
                if PRE:
                    self.reload()
            if step in vals:
                self.validate(val)
            if step in marks:
                self.benchmark(marks[step], await_ready(suite))
        self.checkpoint()


def projection(rate):
    a, b = SUMMARY["models"].values()

    def estimate(budget):
        n = math.ceil(budget / BATCH)
        marks, vals = schedules(budget)
        train = n * (max(a["seconds_per_step"], BATCH / rate) + b["seconds_per_step"])
        eval_s = sum(
            len(vals) * m["val"]["seconds"]
            + len(marks) * m["milestones"]["preflight"]["seconds"]
            for m in (a, b)
        )
        # Include startup, checkpoint I/O and synchronous stop/heartbeat overhead.
        return round(
            train
            + eval_s
            + SUMMARY["setup_s"]
            + 2 * n / 25 * 0.35
            + 2 * (n // 1000 + len(vals)) * 2,
            2,
        )

    return {str(b): estimate(b * 10**9) for b in range(1, 6)}


def main():
    global current, suite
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
    stream.tokenizer()
    if PRE:
        probe = Hub("a2-5b-probe")
        assert probe.post("/report", dict(event="probe"))["stop"]
        hub.emit("probe_pass")
    train, held = stream.shards()
    hub.emit(
        "shards", count=len(train), first=train[0], validation=held, revision=stream.REV
    )
    pool = ThreadPoolExecutor(2)
    future = pool.submit(stream.validation, held)
    source = stream.Stream(train, 31 if PRE else STEPS)
    suite = pool.submit(lambda: bench.prepare(future.result()))
    if PRE:
        restore = trace_launches()
        for name in models.NAMES:
            hub.emit("verify", model=name, **models.verify(models.make(name, "cuda")))
        restore()
    val = await_ready(future)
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
    for name in models.NAMES:
        hub.check()
        if PRE:
            tune(name, source.get(0, True))
        gc.collect()
        torch.cuda.empty_cache()
        current = Training(name)
        if name == models.NAMES[0]:
            SUMMARY["setup_s"] = hub.elapsed()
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
        main()
    except Stop as e:
        SUMMARY["stop"] = str(e)
        if current is not None and current.step:
            current.checkpoint("stop")
        save_summary("stopped")
        if (
            not PRE
            and current
            and current.step
            and current.last_bench != current.step
            and str(e) == "remote stop"
            and suite.done()
            and hub.elapsed() < hub.limit - 240
        ):
            try:
                current.benchmark("stop", suite.result(), True)
            except Exception:
                traceback.print_exc()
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

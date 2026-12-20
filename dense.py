"""One full update. Graph and uncaptured execution share device inputs and optimizer."""

import math
import torch
from fast_common.fused_ce import linear_ce_sum
from fast_s6.runtime import regularized
import stream, models, decorr

GIB = 2**30


class Profile:
    """Capture external CUDA events so each replay measures the actual device ranges."""

    def __init__(self, graph):
        self.graph = graph
        self.events = {}
        self.memory = {}

    def mark(self, label):
        event = torch.cuda.Event(enable_timing=True, external=self.graph)
        event.record()
        self.events[label] = event
        self.memory[label] = [
            torch.cuda.memory_allocated() / GIB,
            torch.cuda.max_memory_allocated() / GIB,
        ]
        torch.cuda.reset_peak_memory_stats()

    def times(self):
        events = list(self.events.items())
        return {key: a.elapsed_time(b) for (_, a), (key, b) in zip(events, events[1:])}


class Dense:
    def __init__(self, m, graph, profile, remat=True):
        self.m = m
        self.sym = not isinstance(m, models.Llama)
        assert self.sym or not graph
        self.graph = torch.cuda.CUDAGraph() if graph else None
        self.profile = Profile(graph) if profile else None
        self.remat = remat
        self.lr = torch.zeros((), device="cuda")
        self.lam = self.lr.clone()
        self.offset = self.lr.long()
        self.data = torch.empty((64, 2049), device="cuda", dtype=torch.long)
        self.opt = models.optimizer(m, self.lr)
        self.peak = 0
        self.samples = []

    def mark(self, label):
        if self.profile:
            self.profile.mark(label)

    def core(self):
        opt = self.opt
        opt.zero_grad(set_to_none=True)
        self.mark("start")
        x, y, r = stream.batch(self.data)
        valid = y.ne(-100)
        count = valid.sum()
        self.mark("pack")
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            if self.sym:
                h, raw = regularized(
                    self.m, x, r, valid, self.offset, self.remat, self.mark
                )
            else:
                h = models.hidden(self.m, x, r)
                raw = self.lam.new_zeros(())
                self.mark("trunk")
            ce = (
                linear_ce_sum(
                    h,
                    self.m.embed.weight,
                    y,
                    chunk=8192 if self.sym else 4096,
                    tc_grad=True,
                )
                / count
            )
            total = ce + self.lam * raw
        self.mark("ce")
        total.backward()
        self.mark("backward")
        norm = torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0, foreach=True)
        self.mark("clip")
        # The fused AdamW kernel skips both moments and parameters on invalid steps.
        opt.found_inf = (~(torch.isfinite(total) & torch.isfinite(norm))).float()
        opt.step()
        del opt.found_inf
        out = torch.stack((total.detach(), ce.detach(), raw.detach(), norm))
        self.mark("adamw")
        return out

    def prime(self, raw):
        self.data.copy_(raw.long())
        self.lam.fill_(0.25)
        self.offset.fill_(17)
        state = {k: v.detach().clone() for k, v in self.m.state_dict().items()}
        profile, self.profile = self.profile, None
        for i in range(3):
            assert self.core().isfinite().all().item()
        self.profile = profile
        self.opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if self.graph:
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.out = self.core()
            torch.cuda.synchronize()
        self.m.load_state_dict(state)
        for st in self.opt.state.values():
            for t in st.values():
                t.zero_()
        torch.cuda.synchronize()

    def update(self, raw, step, lr):
        lam = decorr.coefficient(step) if self.sym else 0.0
        off = decorr.offset_at(step) if self.sym else 0
        self.data.copy_(raw.long())
        self.lr.fill_(lr)
        self.lam.fill_(lam)
        self.offset.fill_(off)
        if self.graph:
            self.graph.replay()
            out = self.out
        else:
            out = self.core()
        total, ce, orth, grad = out.tolist()
        if not all(map(math.isfinite, (total, ce, orth, grad))):
            return None
        if self.profile:
            self.samples.append(self.profile.times())
            self.peak = max(self.peak, max(p[1] for p in self.profile.memory.values()))
        self.peak = max(self.peak, torch.cuda.max_memory_allocated() / GIB)
        return dict(
            loss=total,
            loss_total=total,
            loss_ce=ce,
            loss_orth_raw=orth,
            loss_orth_weighted=lam * orth,
            lambda_t=lam,
            orth_ratio=lam * orth / ce,
            sample_offset=off,
            grad_norm=grad,
        )

    def summary(self):
        return dict(
            peak_gib=self.peak,
            reserved_gib=torch.cuda.max_memory_reserved() / GIB,
            stage_ms={
                k: sum(x[k] for x in self.samples) / len(self.samples)
                for k in self.samples[0]
            },
            stage_live_peak_gib=self.profile.memory,
        )


def kernels(engine, raw, step, lr):
    from torch.profiler import profile, ProfilerActivity

    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        return dict(cupti=False)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        result = engine.update(raw, step, lr)
        assert result is not None
        torch.cuda.synchronize()
    groups = {}
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        name = e.name
        lower = name.lower()
        key = next(
            (
                a
                for a in (
                    "_normalize",
                    "gram_read",
                    "recurrent",
                    "sweep",
                    "_scan",
                    "_read",
                    "diag",
                    "merge",
                    "basis",
                    "_controls",
                    "features",
                    "_ce",
                    "swiglu",
                    "flash",
                    "gemm",
                    "adam",
                    "_adjoint",
                    "_segments",
                    "_center",
                    "_conv",
                    "rms",
                )
                if a in lower
            ),
            "other",
        )
        groups[key] = groups.get(key, 0) + e.self_device_time_total / 1000
    return dict(cupti=bool(groups), kernel_ms=groups)

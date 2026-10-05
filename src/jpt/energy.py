"""GPU energy measurement.

Three independent views of the same window:
  * Zeus [16] window energy (NVML total-energy counter on Volta+; the headline number),
  * the raw NVML total-energy counter read directly (sanity check on Zeus/device mapping),
  * a 100 ms power trace integrated over the window (cross-check, proposal §7).

A background sampler runs for the whole run (idle, warmup, measured window) and
windows are cut out of it by timestamp. All timestamps are time.perf_counter().
"""
from __future__ import annotations

import csv
import gzip
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .metrics import integrate_power, rel_diff

# ---------------------------------------------------------------- NVML helpers


def _nvml():
    import pynvml  # provided by nvidia-ml-py

    pynvml.nvmlInit()
    return pynvml


def resolve_nvml_index(cuda_index: int = 0) -> int:
    """Map a CUDA device index (respecting CUDA_VISIBLE_DEVICES) to an NVML index.

    NVML ignores CUDA_VISIBLE_DEVICES. Under SLURM with device cgroups NVML often
    sees only the allocated GPU(s); otherwise CVD may hold indices or UUIDs.
    """
    nv = _nvml()
    n = nv.nvmlDeviceGetCount()
    cvd = [e.strip() for e in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if e.strip()]
    if cvd and cuda_index < len(cvd):
        e = cvd[cuda_index]
        if e.startswith(("GPU-", "MIG-")):
            for i in range(n):
                u = nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(i))
                u = u.decode() if isinstance(u, bytes) else u
                if u.startswith(e):
                    return i
        elif e.isdigit() and int(e) < n and n > 1:
            return int(e)
    return cuda_index if cuda_index < n else 0


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def gpu_info(nvml_index: int) -> dict:
    nv = _nvml()
    h = nv.nvmlDeviceGetHandleByIndex(nvml_index)
    info = {"nvml_index": nvml_index, "name": _s(nv.nvmlDeviceGetName(h)),
            "uuid": _s(nv.nvmlDeviceGetUUID(h)),
            "driver": _s(nv.nvmlSystemGetDriverVersion()),
            "memory_total_gb": nv.nvmlDeviceGetMemoryInfo(h).total / 1e9}
    for key, fn in [
        ("power_limit_w", lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000),
        ("power_default_limit_w", lambda: nv.nvmlDeviceGetPowerManagementDefaultLimit(h) / 1000),
        ("max_sm_clock_mhz", lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM)),
        ("max_mem_clock_mhz", lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)),
        ("persistence_mode", lambda: nv.nvmlDeviceGetPersistenceMode(h)),
        ("cuda_driver_version", lambda: nv.nvmlSystemGetCudaDriverVersion()),
        ("vbios", lambda: _s(nv.nvmlDeviceGetVbiosVersion(h))),
        ("compute_capability", lambda: nv.nvmlDeviceGetCudaComputeCapability(h)),
    ]:
        try:
            info[key] = fn()
        except Exception as e:  # not all fields exist on all GPUs/drivers
            info[key] = f"n/a ({type(e).__name__})"
    return info


def gpu_processes(nvml_index: int) -> list[dict]:
    nv = _nvml()
    h = nv.nvmlDeviceGetHandleByIndex(nvml_index)
    try:
        procs = nv.nvmlDeviceGetComputeRunningProcesses(h)
    except Exception:
        return []
    return [{"pid": p.pid, "used_gb": (p.usedGpuMemory or 0) / 1e9} for p in procs]


# ---------------------------------------------------------------- trace sampler

TRACE_FIELDS = ["t", "power_w", "power_instant_w", "energy_mj", "sm_clock_mhz",
                "mem_clock_mhz", "temp_c", "mem_used_gb", "util_gpu"]


class PowerSampler(threading.Thread):
    """Polls NVML at a fixed interval and stores samples in memory."""

    def __init__(self, nvml_index: int, interval_s: float = 0.1):
        super().__init__(daemon=True)
        self.nv = _nvml()
        self.h = self.nv.nvmlDeviceGetHandleByIndex(nvml_index)
        self.interval = interval_s
        self.samples: list[tuple] = []
        self._stop = threading.Event()
        self._instant_field = getattr(self.nv, "NVML_FI_DEV_POWER_INSTANT", None)

    def read(self) -> tuple:
        nv, h = self.nv, self.h
        t = time.perf_counter()
        p = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
        pi = float("nan")
        if self._instant_field is not None:
            try:
                fv = nv.nvmlDeviceGetFieldValues(h, [self._instant_field])[0]
                if fv.nvmlReturn == 0:
                    pi = fv.value.uiVal / 1000.0
            except Exception:
                self._instant_field = None
        e = nv.nvmlDeviceGetTotalEnergyConsumption(h)
        sm = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
        mem = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)
        temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        used = nv.nvmlDeviceGetMemoryInfo(h).used / 1e9
        util = nv.nvmlDeviceGetUtilizationRates(h).gpu
        return (t, p, pi, e, sm, mem, temp, used, util)

    def run(self):
        nxt = time.perf_counter()
        while not self._stop.is_set():
            self.samples.append(self.read())
            nxt += self.interval
            self._stop.wait(max(0.0, nxt - time.perf_counter()))

    def stop(self):
        self._stop.set()
        self.join(timeout=5)


# ---------------------------------------------------------------- meter


@dataclass
class Window:
    name: str
    t0: float
    t1: float = float("nan")
    counter_j: float = float("nan")
    zeus_j: float = float("nan")
    _c0: float = float("nan")
    extra: dict = field(default_factory=dict)


class NvmlEnergyMeter:
    """Energy meter for one GPU (the one vLLM runs on)."""

    def __init__(self, cuda_index: int = 0, trace_interval_s: float = 0.1, use_zeus: bool = True):
        self.nvml_index = resolve_nvml_index(cuda_index)
        self.nv = _nvml()
        self.h = self.nv.nvmlDeviceGetHandleByIndex(self.nvml_index)
        self.sampler = PowerSampler(self.nvml_index, trace_interval_s)
        self.zeus = None
        self.zeus_error = None
        if use_zeus:
            try:
                from zeus.monitor import ZeusMonitor

                try:
                    self.zeus = ZeusMonitor(gpu_indices=[cuda_index], cpu_indices=[])
                except TypeError:
                    self.zeus = ZeusMonitor(gpu_indices=[cuda_index])
            except Exception as e:  # keep measuring with the raw counter
                self.zeus_error = f"{type(e).__name__}: {e}"

    # lifecycle ------------------------------------------------------------
    def start(self):
        self.sampler.start()

    def close(self):
        self.sampler.stop()

    def info(self) -> dict:
        d = gpu_info(self.nvml_index)
        d["zeus"] = self.zeus is not None
        d["zeus_error"] = self.zeus_error
        return d

    def _counter_j(self) -> float:
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0

    # windows --------------------------------------------------------------
    def begin(self, name: str) -> Window:
        w = Window(name=name, t0=time.perf_counter())
        w._c0 = self._counter_j()
        if self.zeus is not None:
            try:  # never let Zeus create a CUDA context / sync in the client process
                self.zeus.begin_window(name, sync_execution=False)
            except TypeError:
                self.zeus.begin_window(name)
        return w

    def end(self, w: Window) -> Window:
        if self.zeus is not None:
            try:
                m = self.zeus.end_window(w.name, sync_execution=False)
            except TypeError:
                m = self.zeus.end_window(w.name)
            w.zeus_j = float(sum(m.gpu_energy.values()))
        w.counter_j = self._counter_j() - w._c0
        w.t1 = time.perf_counter()
        return w

    # analysis -------------------------------------------------------------
    def trace_columns(self):
        s = self.sampler.samples
        return [x[0] for x in s], [x[1] for x in s]

    def summarize(self, w: Window) -> dict:
        t, p = self.trace_columns()
        dur = w.t1 - w.t0
        trace_j = integrate_power(t, p, w.t0, w.t1)
        primary = w.zeus_j if w.zeus_j == w.zeus_j else w.counter_j  # NaN check
        inside = [s for s in self.sampler.samples if w.t0 <= s[0] <= w.t1]
        return {
            "duration_s": dur,
            "energy_j": primary,
            "energy_source": "zeus" if w.zeus_j == w.zeus_j else "nvml_counter",
            "zeus_j": w.zeus_j,
            "counter_j": w.counter_j,
            "trace_j": trace_j,
            "trace_vs_counter": rel_diff(trace_j, w.counter_j),
            "zeus_vs_counter": rel_diff(w.zeus_j, w.counter_j),
            "mean_power_w": primary / dur if dur > 0 else float("nan"),
            "max_power_w": max((s[1] for s in inside), default=float("nan")),
            "mean_sm_clock_mhz": _avg([s[4] for s in inside]),
            "mean_temp_c": _avg([s[6] for s in inside]),
            "max_temp_c": max((s[6] for s in inside), default=float("nan")),
            "peak_mem_used_gb": max((s[7] for s in inside), default=float("nan")),
            "mean_util_gpu": _avg([s[8] for s in inside]),
            "n_trace_samples": len(inside),
        }

    def save_trace(self, path: Path, t_ref: float = 0.0):
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(TRACE_FIELDS)
            for s in self.sampler.samples:
                wr.writerow([f"{s[0] - t_ref:.4f}", *s[1:]])

    def reset_trace(self):
        self.sampler.samples.clear()


def _avg(xs):
    return sum(xs) / len(xs) if xs else float("nan")


# ---------------------------------------------------------------- mock


class MockEnergyMeter(NvmlEnergyMeter):
    """Synthetic meter for laptop tests: power = idle + k * active requests (saturating)."""

    def __init__(self, activity=lambda: 0, trace_interval_s: float = 0.01, idle_w=20.0, **_):
        self.activity = activity
        self.idle_w = idle_w
        self.zeus, self.zeus_error, self.nvml_index = None, "mock", -1
        self._energy = 0.0
        self._last = time.perf_counter()
        self._lock = threading.Lock()
        meter = self

        class _S(threading.Thread):
            def __init__(s):
                super().__init__(daemon=True)
                s.samples, s._stop, s.interval = [], threading.Event(), trace_interval_s

            def run(s):
                while not s._stop.is_set():
                    meter._advance()
                    t = time.perf_counter()
                    p = meter._power()
                    s.samples.append((t, p, p, meter._energy * 1000, 1500, 6000, 50, 10.0, 90))
                    s._stop.wait(s.interval)

            def stop(s):
                s._stop.set()
                s.join(timeout=5)

        self.sampler = _S()

    def _power(self):
        a = self.activity()
        return self.idle_w + 50.0 * min(1.0, a / 8) + 2.0 * a ** 0.5

    def _advance(self):
        with self._lock:
            now = time.perf_counter()
            self._energy += self._power() * (now - self._last)
            self._last = now

    def _counter_j(self):
        self._advance()
        return self._energy

    def info(self):
        return {"name": "MOCK GPU", "uuid": "mock", "driver": "mock", "zeus": False,
                "zeus_error": "mock", "nvml_index": -1}

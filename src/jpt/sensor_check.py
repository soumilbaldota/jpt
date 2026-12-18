"""NVML power-sensor characterisation (proposal risk 1; after Yang et al. [1]).

    python -m jpt.sensor_check --out results/sensor/<gpu>
    python -m jpt.sensor_check --fingerprint --out results/boards/<gpu>__<uuid>__<job>.json

Tests (synthetic matmul load; run on an otherwise idle GPU, no vLLM):
  1. idle / steady-load power: energy counter vs. 100 ms power trace
  2. update period of nvmlDeviceGetPowerUsage, the instant-power field and the energy counter
  3. step response: rise time of the power reading after the load switches on/off
     (reveals the averaging window behind the reported power)
  4. square-wave load at periods 10 ms .. 2 s (50% duty): does the counter / trace
     still give the same mean power when the load changes faster than the sensor?
Writes summary.json and the raw polling traces.

--fingerprint (run by every Slurm worker before vLLM starts): 15 s idle and 30 s of the
same matmul load, giving idle power and energy per matmul for this physical board, so
board-to-board variation within a GPU type can be quantified.
"""
from __future__ import annotations

import argparse
import collections
import json
import threading
import time
from pathlib import Path

import numpy as np

from .energy import NvmlEnergyMeter
from .metrics import rel_diff, update_period


class Load:
    def __init__(self, n=4096, pipeline_depth: int = 4):
        import torch

        self.torch = torch
        self.pipeline_depth = max(1, int(pipeline_depth))
        self.a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        self.b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        self.c = torch.empty_like(self.a)
        for _ in range(10):
            self.mm()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(50):
            self.mm()
        torch.cuda.synchronize()
        self.mm_s = (time.perf_counter() - t) / 50

    def mm(self):
        self.torch.mm(self.a, self.b, out=self.c)

    def busy(self, seconds: float) -> int:
        """Back-to-back matmuls for `seconds` without per-op pipeline bubbles; returns count.

        Keeps up to `depth` matmuls queued on the GPU stream via a bounded ring of CUDA events
        so the GPU stays continuously saturated while total execution stays bounded near `seconds`.
        """
        if seconds <= 0:
            return 0
        # For very short bursts (e.g. fast square-wave pulses), cap queue depth so we don't overshoot.
        est_ops = int(seconds / max(self.mm_s, 1e-6))
        depth = max(1, min(self.pipeline_depth, max(1, est_ops // 2)))
        end = time.perf_counter() + seconds
        n = 0
        if depth == 1:
            while time.perf_counter() < end:
                self.mm()
                self.torch.cuda.synchronize()
                n += 1
            return n
        events: collections.deque = collections.deque()
        while time.perf_counter() < end:
            self.mm()
            ev = self.torch.cuda.Event(enable_timing=False)
            ev.record()
            events.append(ev)
            n += 1
            if len(events) >= depth:
                events.popleft().synchronize()
        self.torch.cuda.synchronize()
        return n

    def square(self, period: float, duration: float, duty: float = 0.5) -> dict:
        """Run a square-wave load and return realized duty cycle and matmul count."""
        t_start = time.perf_counter()
        end = t_start + duration
        busy_s = 0.0
        n_matmul = 0
        cycles = 0
        while True:
            now = time.perf_counter()
            if now >= end:
                break
            cycle_end = min(now + period, end)
            target_busy = min(period * duty, max(0.0, cycle_end - now))
            t0 = time.perf_counter()
            n_matmul += self.busy(target_busy)
            t1 = time.perf_counter()
            busy_s += t1 - t0
            cycles += 1
            rem = cycle_end - t1
            if rem > 0:
                time.sleep(rem)
        total_s = time.perf_counter() - t_start
        return {
            "cycles": cycles,
            "n_matmul": n_matmul,
            "busy_s": busy_s,
            "total_s": total_s,
            "achieved_duty": busy_s / total_s if total_s > 0 else float("nan"),
        }


def analyze_step_response(
    t: np.ndarray,
    p: np.ndarray,
    t_on: float,
    t_off: float,
    fallback_idle: float | None = None,
    fallback_busy: float | None = None,
) -> dict:
    """Extract 10%/90% rise and fall times from the step-response trace's own plateau levels.

    Uses the trace's pre-step baseline `[t_on - 2.0, t_on - 0.05]`, on-plateau tail
    `[t_off - 2.0, t_off - 0.05]`, and post-step tail `[t_off + 4.0, inf)` so thermal or
    clock-state drift between test #1 and test #3 cannot bias crossing thresholds.
    """
    t = np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    finite = np.isfinite(t) & np.isfinite(p)
    t, p = t[finite], p[finite]

    def _plateau(lo: float, hi: float, fb: float | None) -> float:
        vals = p[(t >= lo) & (t <= hi)]
        if len(vals) >= 3:
            return float(np.median(vals))
        return float(fb) if fb is not None else float("nan")

    step_idle = _plateau(t_on - 2.0, t_on - 0.05, fallback_idle)
    on_dur = max(0.0, t_off - t_on)
    plateau_start = t_off - min(2.0, 0.4 * on_dur)
    step_busy = _plateau(plateau_start, t_off - 0.05, fallback_busy)
    post_idle = _plateau(t_off + 4.0, float(t.max()) if len(t) else t_off + 4.0, step_idle)

    def _crossing(t0: float, t1: float, lo_w: float, hi_w: float, frac: float, rising: bool) -> float:
        if not (np.isfinite(lo_w) and np.isfinite(hi_w) and hi_w > lo_w):
            return float("nan")
        lvl = lo_w + frac * (hi_w - lo_w)
        sel = (t >= t0) & (t <= t1)
        idx = np.where((p[sel] >= lvl) if rising else (p[sel] <= lvl))[0]
        return float(t[sel][idx[0]] - t0) if len(idx) else float("nan")

    t_max = float(t.max()) if len(t) else t_off
    return {
        "rise_10_s": _crossing(t_on, t_off, step_idle, step_busy, 0.1, True),
        "rise_90_s": _crossing(t_on, t_off, step_idle, step_busy, 0.9, True),
        "fall_90_s": _crossing(t_off, t_max, post_idle, step_busy, 0.9, False),
        "fall_10_s": _crossing(t_off, t_max, post_idle, step_busy, 0.1, False),
        "step_idle_w": step_idle,
        "step_busy_w": step_busy,
        "step_post_idle_w": post_idle,
    }


def fast_poll(nv, h, seconds: float, fn, interval=0.001):
    """Poll in a background thread; returns (t, values)."""
    out, stop = [], threading.Event()

    def loop():
        while not stop.is_set():
            out.append((time.perf_counter(), fn()))
            time.sleep(interval)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    return out, stop, th


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/sensor")
    ap.add_argument("--cuda-index", type=int, default=0)
    ap.add_argument("--steady-s", type=float, default=30)
    ap.add_argument("--square-s", type=float, default=20)
    ap.add_argument("--periods", nargs="*", type=float, default=[0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    ap.add_argument("--fingerprint", action="store_true", help="short per-board reference only (--out is a .json file)")
    a = ap.parse_args(argv)
    if a.fingerprint:
        return fingerprint(Path(a.out), a.cuda_index)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meter = NvmlEnergyMeter(a.cuda_index, 0.1, use_zeus=False)
    nv, h = meter.nv, meter.h
    summary = {"gpu": meter.info()}
    load = Load()
    summary["matmul_ms"] = load.mm_s * 1e3
    meter.start()

    def window(name, fn):
        w = meter.begin(name)
        fn()
        meter.end(w)
        s = meter.summarize(w)
        print(f"{name:>14}: {s['mean_power_w']:7.1f} W counter | trace/counter diff {s['trace_vs_counter'] * 100:5.2f}%")
        return s

    # 1 ---------------------------------------------------------------- idle & steady
    time.sleep(5)
    summary["idle"] = window("idle", lambda: time.sleep(a.steady_s))
    n_mm = []
    summary["steady"] = window("steady", lambda: n_mm.append(load.busy(a.steady_s)))
    summary["steady"]["n_matmul"] = n_mm[0]
    summary["steady"]["j_per_matmul"] = summary["steady"]["energy_j"] / n_mm[0]
    p_idle, p_busy = summary["idle"]["mean_power_w"], summary["steady"]["mean_power_w"]
    time.sleep(5)

    # 2 ---------------------------------------------------------------- update periods
    instant = getattr(nv, "NVML_FI_DEV_POWER_INSTANT", None)
    readers = {
        "power_usage": lambda: nv.nvmlDeviceGetPowerUsage(h),
        "energy_counter": lambda: nv.nvmlDeviceGetTotalEnergyConsumption(h),
    }
    if instant is not None:
        readers["power_instant"] = lambda: nv.nvmlDeviceGetFieldValues(h, [instant])[0].value.uiVal
    summary["update_period_s"] = {}
    for name, fn in readers.items():
        try:
            samples, stop, th = fast_poll(nv, h, 0, fn)
            load.busy(5)
            stop.set()
            th.join()
            t, v = zip(*samples)
            summary["update_period_s"][name] = update_period(t, v)
            np.savetxt(out / f"poll_{name}.csv", np.array(samples), delimiter=",", header="t,value")
        except Exception as e:
            summary["update_period_s"][name] = f"n/a ({e})"
        print(f"update period {name}: {summary['update_period_s'][name]}")
    time.sleep(5)

    # 3 ---------------------------------------------------------------- step response
    samples, stop, th = fast_poll(nv, h, 0, lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000)
    time.sleep(3)
    t_on = time.perf_counter()
    load.busy(6)
    t_off = time.perf_counter()
    time.sleep(6)
    stop.set()
    th.join()
    t, p = map(np.asarray, zip(*samples))
    np.savetxt(out / "step_response.csv", np.c_[t - t_on, p], delimiter=",", header="t_rel,power_w")

    summary["step"] = analyze_step_response(t, p, t_on, t_off, fallback_idle=p_idle, fallback_busy=p_busy)
    print("step response:", summary["step"])
    time.sleep(3)

    # 4 ---------------------------------------------------------------- square wave
    rows = []
    for period in a.periods:
        sq_stats = []
        s = window(f"square {period * 1000:.0f}ms", lambda: sq_stats.append(load.square(period, a.square_s)))
        st = sq_stats[0]
        naive_expected = (p_idle + p_busy) / 2
        duty = st["achieved_duty"]
        duty_expected = p_idle + duty * (p_busy - p_idle) if np.isfinite(duty) else float("nan")
        rows.append({"period_s": period, "counter_w": s["mean_power_w"],
                     "trace_w": s["trace_j"] / s["duration_s"],
                     "trace_vs_counter": s["trace_vs_counter"],
                     "trace_instant_vs_counter": s["trace_instant_vs_counter"],
                     "achieved_duty": duty,
                     "n_matmul": st["n_matmul"],
                     "expected_w_at_achieved_duty": duty_expected,
                     "counter_vs_expected": rel_diff(s["mean_power_w"], duty_expected),
                     "counter_vs_naive_expected": rel_diff(s["mean_power_w"], naive_expected)})
        time.sleep(3)
    summary["square_wave"] = rows
    summary["naive_expected_w"] = (p_idle + p_busy) / 2

    meter.close()
    meter.save_trace(out / "trace_100ms.csv.gz")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"\nwrote {out}/summary.json")
    print("Pass if steady-load trace/counter < 5% and square-wave trace/counter stays small "
          "for periods >= the update period; note any period where they diverge.")


def fingerprint(path: Path, cuda_index: int = 0, idle_s: float = 15, busy_s: float = 30):
    import torch

    meter = NvmlEnergyMeter(cuda_index, 0.1, use_zeus=False)
    load = Load()
    meter.start()
    time.sleep(3)
    w = meter.begin("idle")
    time.sleep(idle_s)
    meter.end(w)
    idle = meter.summarize(w)
    load.busy(3)  # ramp clocks before the measured window
    w = meter.begin("busy")
    n = load.busy(busy_s)
    meter.end(w)
    busy = meter.summarize(w)
    meter.close()
    rec = {"gpu": meter.info(), "torch": torch.__version__, "matmul": "bf16 4096x4096x4096",
           "matmul_ms": load.mm_s * 1e3, "idle_w": idle["mean_power_w"], "busy_w": busy["mean_power_w"],
           "n_matmul": n, "j_per_matmul": busy["energy_j"] / n,
           "j_per_matmul_idle_sub": (busy["energy_j"] - idle["mean_power_w"] * busy["duration_s"]) / n,
           "busy_mean_sm_clock_mhz": busy["mean_sm_clock_mhz"], "busy_max_temp_c": busy["max_temp_c"],
           "idle": idle, "busy": busy}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, default=str))
    print(f"fingerprint: idle {rec['idle_w']:.1f} W, busy {rec['busy_w']:.1f} W, "
          f"{rec['j_per_matmul'] * 1e3:.2f} mJ/matmul, trace/counter {busy['trace_vs_counter'] * 100:.2f}%")
    return 0


if __name__ == "__main__":
    main()

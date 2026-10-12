"""Does reading the NVML energy counter change what it reports? (sensor check, follow-up)

    python -m jpt.counter_test --out results/sensor/<gpu>/counter_poll.json

Found on an RTX A6000 (driver 575.57): while a steady matmul load held the board at its
300 W cap, the energy counter advanced at ~30 W when polled every 1 ms and ~255 W when
polled every 100 ms. This test holds the same steady load and varies only what is polled
during the window:
  edges_only            counter read at the window edges only (no polling)
  power_100ms           GetPowerUsage every 100 ms; counter at the edges only
  counter_{1000,100,10,1}ms   counter polled at that interval (and at the edges)
References that do not depend on the counter: the power fields (board power, the input of
the power limiter) and the matmul rate (work done per second).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from .energy import _nvml, gpu_info, resolve_nvml_index
from .sensor_check import Load


def run_mode(nv, h, load: Load, poll: str | None, interval: float | None, seconds: float) -> dict:
    load.busy(3)  # reach the steady (power-capped) state first
    stop = threading.Event()
    reads = []

    def poller():
        while not stop.is_set():
            if poll == "counter":
                reads.append(("c", time.perf_counter(), nv.nvmlDeviceGetTotalEnergyConsumption(h)))
            else:
                reads.append(("p", time.perf_counter(), nv.nvmlDeviceGetPowerUsage(h)))
            stop.wait(interval)

    th = threading.Thread(target=poller, daemon=True) if poll else None
    e0, t0 = nv.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    if th:
        th.start()
    n = load.busy(seconds)
    if th:
        stop.set()
        th.join()
    e1, t1 = nv.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    p_end = nv.nvmlDeviceGetPowerUsage(h) / 1000
    sm = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
    dur = t1 - t0
    pw = [r[2] / 1000 for r in reads if r[0] == "p"]
    return {"counter_w": (e1 - e0) / 1000 / dur, "duration_s": dur, "n_reads": len(reads),
            "power_usage_mean_w": sum(pw) / len(pw) if pw else None, "power_usage_end_w": p_end,
            "sm_clock_end_mhz": sm, "matmul_per_s": n / dur, "counter_j_per_matmul": (e1 - e0) / 1000 / n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args(argv)
    nv = _nvml()
    idx = resolve_nvml_index(0)
    h = nv.nvmlDeviceGetHandleByIndex(idx)
    load = Load()
    modes = [("edges_only", None, None), ("power_100ms", "power", 0.1), ("counter_1000ms", "counter", 1.0),
             ("counter_100ms", "counter", 0.1), ("counter_10ms", "counter", 0.01), ("counter_1ms", "counter", 0.001)]
    rows = []
    for rep in range(a.repeats):
        for name, poll, iv in modes:
            r = run_mode(nv, h, load, poll, iv, a.seconds)
            r.update({"mode": name, "rep": rep})
            rows.append(r)
            print(f"{name:>15} rep{rep}: counter {r['counter_w']:6.1f} W | power_usage(end) {r['power_usage_end_w']:6.1f} W"
                  f" | {r['matmul_per_s']:6.1f} matmul/s | {r['counter_j_per_matmul'] * 1e3:6.2f} mJ/matmul | reads {r['n_reads']}",
                  flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gpu": gpu_info(idx), "seconds": a.seconds, "rows": rows}, indent=1, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

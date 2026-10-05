"""One measured run = one RunSpec against an already-running server.

Sequence: idle (model loaded) -> short warmup at the run's concurrency ->
measured closed-loop window -> cooldown. Writes results/raw/<run_id>.json and
results/traces/<run_id>.csv.gz.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path

from .client import run_load
from .config import RESULTS, RunSpec
from .metrics import mean, pct, time_weighted_concurrency


def _metric_window(samples, t0, t1, name):
    vals = [m.get(name) for t, m in samples if t0 <= t <= t1 and name in m]
    return vals


def _first_present(d: dict, *names):
    for n in names:
        if n in d:
            return n
    return None


def summarize_vllm_metrics(samples, t0, t1) -> dict:
    inside = [(t, m) for t, m in samples if t0 <= t <= t1]
    if not inside:
        return {}
    keys = inside[-1][1]
    out = {}
    for label, names in {
        "running": ("vllm:num_requests_running",),
        "waiting": ("vllm:num_requests_waiting",),
        "kv_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    }.items():
        n = _first_present(keys, *names)
        if n:
            vals = _metric_window(samples, t0, t1, n)
            out[f"{label}_mean"] = mean(vals)
            out[f"{label}_max"] = max(vals)
    for label, names in {
        "preemptions": ("vllm:num_preemptions_total", "vllm:num_preemptions"),
        "prefix_cache_hits": ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"),
    }.items():
        n = _first_present(keys, *names)
        if n:
            out[label] = inside[-1][1][n] - inside[0][1].get(n, 0.0)
    return out


async def _run_async(spec: RunSpec, cfg: dict, backend, meter, pool) -> dict:
    m = cfg["measurement"]
    timeline = {}

    # 1) idle power with the model loaded
    w_idle = meter.begin("idle")
    await asyncio.sleep(m["idle_s"])
    meter.end(w_idle)
    idle = meter.summarize(w_idle)
    timeline["idle"] = (w_idle.t0, w_idle.t1)

    # 2) warmup at the same concurrency (unmeasured)
    warm_tokens = 1 if spec.phase == "prefill" else min(m["warmup_output_len"], spec.output_len)
    t0 = time.perf_counter()
    await run_load(backend, pool, spec.batch, warm_tokens, 0.0, fixed_waves=1)
    timeline["warmup"] = (t0, time.perf_counter())

    # 3) measured window
    box = {}

    def on_start():
        box["w"] = meter.begin("run")
        return box["w"].t0

    def on_end():
        meter.end(box["w"])
        return box["w"].t1

    records, samples, ts, te = await run_load(
        backend, pool, spec.batch, spec.output_len, m["min_duration_s"],
        min_waves=m["min_waves"], max_waves=m["max_waves"],
        on_start=on_start, on_end=on_end)
    w = box["w"]
    timeline["run"] = (ts, te)
    energy = meter.summarize(w)

    await asyncio.sleep(m.get("cooldown_s", 0))

    # 4) metrics
    out_tok = sum(r.output_tokens for r in records)
    in_tok = sum(r.prompt_tokens for r in records)
    dur = energy["duration_s"]
    e, e_idle = energy["energy_j"], idle["mean_power_w"] * dur
    e_active = e - e_idle
    ttft = [r.ttft for r in records]
    tpot = [r.tpot for r in records if r.tpot is not None]
    res = {
        "n_requests": len(records),
        "waves": max(r.seq for r in records) + 1,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "idle_power_w": idle["mean_power_w"],
        "idle_trace_vs_counter": idle["trace_vs_counter"],
        "energy_idle_sub_j": e_active,
        "j_per_output_token": e / out_tok,
        "j_per_output_token_idle_sub": e_active / out_tok,
        "j_per_request": e / len(records),
        "j_per_request_idle_sub": e_active / len(records),
        "j_per_input_token": e / in_tok,
        "output_tok_per_s": out_tok / dur,
        "total_tok_per_s": (out_tok + in_tok) / dur,
        "tok_per_j": out_tok / e,
        "ttft_mean_s": mean(ttft), "ttft_p50_s": pct(ttft, 50), "ttft_p90_s": pct(ttft, 90),
        "tpot_mean_s": mean(tpot), "tpot_p50_s": pct(tpot, 50), "tpot_p90_s": pct(tpot, 90),
        "effective_concurrency": time_weighted_concurrency(
            [(r.t_send, r.t_last or r.t_send) for r in records], ts, te),
        "agreement_ok": energy["trace_vs_counter"] <= m["agreement_tolerance"],
        "short_run": dur < m["min_duration_s"],
    }
    vm = summarize_vllm_metrics(samples, ts, te)
    return {"energy": energy, "idle": idle, "result": res, "vllm_metrics": vm,
            "timeline": {k: [a - ts, b - ts] for k, (a, b) in timeline.items()},
            "requests": [r.to_dict() for r in records], "_t_ref": ts}


def run_one(spec: RunSpec, cfg: dict, backend, meter, pool, context: dict,
            out_dir: Path = RESULTS) -> dict:
    meter.reset_trace()
    t_wall = time.time()
    data = asyncio.run(_run_async_with_backend(spec, cfg, backend, meter, pool))
    t_ref = data.pop("_t_ref")
    rec = {
        "spec": spec.to_dict(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t_wall)),
        "config_file": cfg.get("_path"),
        "measurement_cfg": cfg["measurement"],
        **context,
        **data,
    }
    raw = out_dir / "raw" / f"{spec.run_id}.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps(rec, indent=1, default=_json_default))
    meter.save_trace(out_dir / "traces" / f"{spec.run_id}.csv.gz", t_ref=t_ref)
    return rec


async def _run_async_with_backend(spec, cfg, backend, meter, pool):
    async with backend:
        return await _run_async(spec, cfg, backend, meter, pool)


def _json_default(o):
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)

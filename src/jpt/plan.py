"""Back-of-envelope feasibility and GPU-time plan (no GPU needed).

    python -m jpt.plan --config configs/experiment.yaml

Memory: weights + fixed overhead + KV cache must fit in memory * utilization.
Time: decode is modelled as memory-bound (weights + KV read per step at 70% of
peak bandwidth), prefill as compute-bound (50% of dense BF16 peak). These are
rough planning numbers only; the real KV capacity comes from vLLM at startup.
"""
from __future__ import annotations

import argparse
import math

from .config import load_config

OVERHEAD_GB = 2.0      # CUDA context, activations, CUDA graphs, sampler buffers
BW_EFF, FLOP_EFF = 0.70, 0.50


def weights_gb(model: dict, prec: dict) -> float:
    q = model["params_b"] - model["unquantized_params_b"]
    return q * prec["weight_bits"] / 8 + model["unquantized_params_b"] * 2


def kv_bytes_per_token(model: dict, prec: dict) -> float:
    return 2 * model["num_layers"] * model["num_kv_heads"] * model["head_dim"] * prec["kv_bits"] / 8


def max_batch(cfg, gpu, model, prec) -> int:
    g, mo, pr = cfg["gpus"][gpu], cfg["models"][model], cfg["precisions"][prec]
    w = cfg["workload"]
    usable = g["memory_gb"] * cfg["server"]["gpu_memory_utilization"] - weights_gb(mo, pr) - OVERHEAD_GB
    seq = w["input_len"] + w["output_len"]
    return max(0, math.floor(usable * 1e9 / (kv_bytes_per_token(mo, pr) * seq)))


def run_seconds(cfg, gpu, model, prec, batch, phase) -> float:
    g, mo, pr = cfg["gpus"][gpu], cfg["models"][model], cfg["precisions"][prec]
    w, m = cfg["workload"], cfg["measurement"]
    flops = 2 * mo["params_b"] * 1e9 * batch * w["input_len"]
    t_prefill = flops / (g["bf16_tflops"] * 1e12 * FLOP_EFF)
    if phase == "prefill":
        t_req = t_prefill
    else:
        ctx = w["input_len"] + w["output_len"] / 2
        step_bytes = weights_gb(mo, pr) * 1e9 + batch * ctx * kv_bytes_per_token(mo, pr)
        t_req = t_prefill + w["output_len"] * step_bytes / (g["mem_bw_gbs"] * 1e9 * BW_EFF)
    waves = min(m["max_waves"], max(m["min_waves"], math.ceil(m["min_duration_s"] / t_req)))
    warm = t_prefill + (0 if phase == "prefill" else m["warmup_output_len"] * t_req / w["output_len"])
    return m["idle_s"] + warm + waves * t_req + m.get("cooldown_s", 0) + 5


def print_plan(cfg, gpus=None, models=None, precisions=None, batches=None, phases=None, reps=None):
    gr, m = cfg["grid"], cfg["measurement"]
    gpus = gpus or list(cfg["gpus"])
    models, precisions = models or gr["models"], precisions or gr["precisions"]
    batches, phases = batches or gr["batches"], phases or gr["phases"]
    reps = reps or m["repetitions"]
    grand = 0.0
    for gpu in gpus:
        print(f"\n=== {gpu}: {cfg['gpus'][gpu]['arch']}, {cfg['gpus'][gpu]['memory_gb']} GB ===")
        print(f"{'model':16} {'prec':9} {'weights':>8} {'KV/tok':>8} {'maxB':>5}  runs (batch: est. min per rep, decode+prefill)")
        total = 0.0
        for model in models:
            for prec in precisions:
                mo, pr = cfg["models"][model], cfg["precisions"][prec]
                fit = max_batch(cfg, gpu, model, prec)
                run_b = [b for b in batches if b <= fit]
                if gr.get("include_capacity_point") and fit not in run_b and any(b > fit for b in batches) and fit > 0:
                    run_b.append(fit)
                cells, sub = [], 0.0
                for b in sorted(run_b):
                    t = sum(run_seconds(cfg, gpu, model, prec, b, ph) for ph in phases)
                    sub += t
                    cells.append(f"{b}:{t / 60:.1f}")
                skipped = [b for b in batches if b > fit]
                sub = sub * reps + 180  # + server startup
                total += sub
                print(f"{model:16} {prec:9} {weights_gb(mo, pr):6.1f}GB {kv_bytes_per_token(mo, pr) / 1024:6.0f}KB "
                      f"{fit:5d}  {' '.join(cells)}" + (f"  [skip >cap: {skipped}]" if skipped else ""))
        print(f"--> {gpu}: ~{total / 3600:.1f} GPU-hours for {reps} reps (excl. quantization, accuracy, sensor checks)")
        grand += total
    print(f"\nTotal measurement grid: ~{grand / 3600:.1f} GPU-hours (planning estimate)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--gpu", nargs="*")
    a = ap.parse_args(argv)
    print_plan(load_config(a.config), gpus=a.gpu)


if __name__ == "__main__":
    main()

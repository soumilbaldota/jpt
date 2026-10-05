"""Run the measurement grid on the GPU of this machine.

    python -m jpt.grid --config configs/experiment.yaml --gpu l4
    python -m jpt.grid --config configs/first_experiment.yaml --gpu l4
    python -m jpt.grid --config configs/experiment.yaml --gpu l4 --dry-run   # no GPU needed
    python -m jpt.grid --config configs/smoke.yaml --gpu l4 --mock           # laptop test

One vLLM server per (model, precision); all repetitions and batch sizes run
against it (batch order shuffled per repetition). Finished runs are skipped,
so the command can be re-issued after an interruption.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from . import env_info
from .config import RESULTS, batch_order, checkpoint_path, load_config, make_spec, server_args, server_groups
from .server import max_batch_that_fits


def _log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def detect_gpu_key(cfg: dict, name: str) -> str | None:
    for k, g in cfg["gpus"].items():
        if g["match"] in name:
            return k
    return None


def plan_batches(cfg: dict, batches: list[int], fit: int | None) -> tuple[list[int], list[int]]:
    """Split requested batches into (to_run, skipped_over_capacity)."""
    g = cfg["grid"]
    if fit is None or not g.get("skip_over_capacity", True):
        return list(batches), []
    run = [b for b in batches if b <= fit]
    skipped = [b for b in batches if b > fit]
    if skipped and g.get("include_capacity_point", True) and fit >= 1 and fit not in run:
        run.append(fit)
    return run, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--gpu", help="gpu key from config (auto-detected from NVML if omitted)")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--precisions", nargs="*")
    ap.add_argument("--batches", nargs="*", type=int)
    ap.add_argument("--phases", nargs="*")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--force", action="store_true", help="re-run runs that already have results")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--mock", action="store_true", help="no GPU/vLLM: synthetic backend and meter")
    ap.add_argument("--cuda-index", type=int, default=0)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    out = Path(a.out)
    g, m = cfg["grid"], cfg["measurement"]
    batches = a.batches or g["batches"]
    phases = a.phases or g["phases"]
    reps = a.reps or m["repetitions"]
    seq_len = cfg["workload"]["input_len"] + cfg["workload"]["output_len"]

    if a.dry_run:
        from .plan import print_plan

        print_plan(cfg, gpus=[a.gpu] if a.gpu else list(cfg["gpus"]),
                   models=a.models, precisions=a.precisions, batches=batches, phases=phases, reps=reps)
        return 0

    # ---------------------------------------------------------------- meter
    if a.mock:
        from .client import MockBackend
        from .energy import MockEnergyMeter

        mock_backend = MockBackend()
        meter = MockEnergyMeter(activity=lambda: mock_backend.active,
                                trace_interval_s=m["trace_interval_ms"] / 1000)
        gpu = a.gpu or "l4"
    else:
        from .energy import NvmlEnergyMeter, gpu_processes

        meter = NvmlEnergyMeter(a.cuda_index, m["trace_interval_ms"] / 1000, m.get("use_zeus", True))
        info = meter.info()
        gpu = a.gpu or detect_gpu_key(cfg, info["name"])
        if gpu is None:
            sys.exit(f"GPU '{info['name']}' matches no entry in config gpus; pass --gpu")
        if a.gpu and cfg["gpus"][a.gpu]["match"] not in info["name"]:
            sys.exit(f"--gpu {a.gpu} but this machine has '{info['name']}'")
        _log(f"GPU: {info['name']} (nvml {info['nvml_index']}), zeus={info['zeus']} {info['zeus_error'] or ''}")
    meter.start()

    provenance = {"versions": env_info.versions(), "host": env_info.host(), "gpu_info": meter.info()}
    (out / "logs").mkdir(parents=True, exist_ok=True)
    failures = []

    try:
        for model, prec in server_groups(cfg, gpu, a.models, a.precisions):
            cap_file = out / "raw" / f"capacity__{gpu}__{model}__{prec}.json"
            if cap_file.exists() and not a.force:
                known_fit = json.loads(cap_file.read_text()).get("max_batch_fits")
                planned, _ = plan_batches(cfg, batches, known_fit)
                if all((out / "raw" / f"{make_spec(cfg, gpu, model, prec, ph, b, r).run_id}.json").exists()
                       for r in range(reps) for b in planned for ph in phases):
                    _log(f"skip {model}/{prec}: all runs present")
                    continue

            # ------------------------------------------------ server
            served = f"{model}-{prec}"
            if a.mock:
                server, backend, fit = None, mock_backend, None
                tok_id = None
                server_ctx = {"server": {"mock": True}}
            else:
                from .client import HttpBackend
                from .server import VLLMServer

                path = checkpoint_path(cfg, model, prec)
                if cfg["precisions"][prec]["checkpoint"] != "hf" and not Path(path).exists():
                    _log(f"SKIP {model}/{prec}: checkpoint {path} missing (run jpt.quantize first)")
                    failures.append((f"{model}/{prec}", "checkpoint missing"))
                    continue
                server = VLLMServer(path, served, server_args(cfg, prec), cfg["server"]["port"],
                                    out / "logs" / f"vllm__{gpu}__{model}__{prec}.log",
                                    cfg["server"]["startup_timeout_s"])
                _log(f"starting vLLM: {model}/{prec} ({path})")
                try:
                    server.start()
                except Exception as e:
                    _log(f"FAILED to start {model}/{prec}: {e}")
                    failures.append((f"{model}/{prec}", f"server: {str(e)[:2000]}"))
                    continue
                cap = server.capacity()
                fit = max_batch_that_fits(cap, seq_len)
                _log(f"server up in {server.startup_s:.0f}s; KV capacity {cap} -> max batch {fit}")
                backend = HttpBackend(server.base_url, served)
                tok_id = path
                server_ctx = {"server": {"model_path": path, "command": server.command(),
                                         "startup_s": server.startup_s, "capacity": cap,
                                         "max_batch_fits": fit, "kernel_notes": server.kernel_notes(),
                                         "log": str(server.log_path)}}
                others = [p for p in gpu_processes(meter.nvml_index) if p["pid"] not in server.pids()]
                if others:
                    _log(f"WARNING: other processes on the GPU: {others}")
                server_ctx["server"]["other_gpu_processes"] = others

            run_b, skipped = plan_batches(cfg, batches, fit)
            if skipped:
                _log(f"over KV capacity, skipped: {skipped}; capacity point: {fit}")
            (out / "raw").mkdir(parents=True, exist_ok=True)
            cap_file.write_text(json.dumps(
                {"gpu": gpu, "model": model, "precision": prec, "max_batch_fits": fit,
                 "skipped_batches": skipped, **server_ctx}, indent=1, default=str))

            from .workload import build_prompt_pool

            w = cfg["workload"]
            pool = build_prompt_pool(tok_id, model, w["prompt_pool"], w["input_len"],
                                     w["prompt_source"] if not a.mock else "random", w["seed"])
            from .bench import run_one

            try:
                for spec in [make_spec(cfg, gpu, model, prec, ph, b, r)
                             for r in range(reps) for b in batch_order(run_b, r) for ph in phases]:
                    if (out / "raw" / f"{spec.run_id}.json").exists() and not a.force:
                        continue
                    if server and server.proc.poll() is not None:
                        _log("server died; moving to next (model, precision)")
                        failures.append((f"{model}/{prec}", "server died:\n" + server.log_tail()))
                        break
                    _log(f"run {spec.run_id}")
                    try:
                        rec = run_one(spec, cfg, backend, meter, pool,
                                      {**server_ctx, "provenance": provenance}, out)
                    except Exception as e:
                        _log(f"  FAILED {spec.run_id}: {e}")
                        traceback.print_exc()
                        failures.append((spec.run_id, str(e)))
                        continue
                    r, e = rec["result"], rec["energy"]
                    if spec.phase == "decode":
                        perf = (f"{r['j_per_output_token']:.4f} J/out-tok "
                                f"(idle-sub {r['j_per_output_token_idle_sub']:.4f})  "
                                f"{r['output_tok_per_s']:.0f} out-tok/s")
                    else:
                        perf = (f"{r['j_per_input_token'] * 1e3:.3f} mJ/prompt-tok  "
                                f"{r['total_tok_per_s']:.0f} tok/s  ttft {r['ttft_mean_s']:.2f}s")
                    _log(f"  {e['duration_s']:.0f}s  {perf}  {e['mean_power_w']:.0f} W  "
                         f"trace/counter {e['trace_vs_counter'] * 100:.1f}%  "
                         f"conc {r['effective_concurrency']:.1f}")
                    if not r["agreement_ok"]:
                        _log("  WARNING: power trace and NVML counter disagree > tolerance")
            finally:
                if server:
                    server.stop()
                    time.sleep(5)
    finally:
        meter.close()

    if failures:
        _log(f"{len(failures)} failures:")
        for f in failures:
            _log(f"  {f[0]}: {f[1][:300]}")
        (out / "logs").mkdir(parents=True, exist_ok=True)
        (out / "logs" / f"failures__{gpu}__{int(time.time())}.json").write_text(json.dumps(failures, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

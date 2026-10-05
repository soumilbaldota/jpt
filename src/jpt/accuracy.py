"""Accuracy of each (model, precision) with lm-evaluation-harness on the vLLM backend.

    python -m jpt.accuracy --models granite-3.3-8b --precisions bf16 fp8 int4
    python -m jpt.accuracy --dry-run        # print the lm_eval commands

Accuracy does not depend on the GPU (same checkpoint, same kernels up to
numerics), so run it once per (model, precision), on whichever GPU is free.
Writes results/accuracy/<model>__<precision>__<task>.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import shlex
import subprocess
import sys
from pathlib import Path

from .config import RESULTS, checkpoint_path, load_config


def lm_eval_cmd(cfg, model, prec, task, out_dir: Path) -> list[str]:
    acc = cfg["accuracy"]
    margs = {
        "pretrained": checkpoint_path(cfg, model, prec),
        "dtype": "bfloat16",
        "gpu_memory_utilization": acc["gpu_memory_utilization"],
        "max_model_len": acc["max_model_len"],
        "seed": acc["seed"],
    }
    if "--kv-cache-dtype" in cfg["precisions"][prec].get("vllm_args", []):
        args = cfg["precisions"][prec]["vllm_args"]
        margs["kv_cache_dtype"] = args[args.index("--kv-cache-dtype") + 1]
    cmd = [sys.executable, "-m", "lm_eval", "--model", "vllm",
           "--model_args", ",".join(f"{k}={v}" for k, v in margs.items()),
           "--tasks", task["name"], "--num_fewshot", str(task["num_fewshot"]),
           "--batch_size", str(acc["batch_size"]), "--seed", str(acc["seed"]),
           "--output_path", str(out_dir)]
    if acc.get("limit"):
        cmd += ["--limit", str(acc["limit"])]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--precisions", nargs="*")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    tasks = [t for t in cfg["accuracy"]["tasks"] if not a.tasks or t["name"] in a.tasks]
    root = RESULTS / "accuracy"
    for model in a.models or cfg["grid"]["models"]:
        for prec in a.precisions or cfg["grid"]["precisions"]:
            for task in tasks:
                final = root / f"{model}__{prec}__{task['name']}.json"
                if final.exists() and not a.dry_run:
                    print(f"have {final.name}")
                    continue
                work = root / "lm_eval_raw" / f"{model}__{prec}__{task['name']}"
                cmd = lm_eval_cmd(cfg, model, prec, task, work)
                print(shlex.join(cmd))
                if a.dry_run:
                    continue
                subprocess.run(cmd, check=True)
                files = sorted(glob.glob(str(work / "**" / "results_*.json"), recursive=True))
                res = json.loads(Path(files[-1]).read_text())
                final.write_text(json.dumps({
                    "model": model, "precision": prec, "task": task["name"],
                    "num_fewshot": task["num_fewshot"], "results": res["results"],
                    "config": res.get("config"), "versions": res.get("versions")}, indent=1, default=str))


if __name__ == "__main__":
    main()

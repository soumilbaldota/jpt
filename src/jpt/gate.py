"""Proposal §7 gate: the first experiment must pass before the grid starts.

    python -m jpt.gate --gpu a6000      # exit 0 = pass, 1 = fail

Checks the first-experiment runs (Granite BF16, batch 1 and 4, decode + prefill, 3 reps) on
one GPU type: all present, trace vs counter within tolerance, exact token counts, window
>= min duration, decode effective concurrency >= 0.9 x batch, no queueing (vLLM waiting = 0).
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import RESULTS, load_config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--config", default="configs/first_experiment.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    tol = cfg["measurement"]["agreement_tolerance"]
    g = cfg["grid"]
    bad, n = [], 0
    for model in g["models"]:
        for prec in g["precisions"]:
            for b in g["batches"]:
                for ph in g["phases"]:
                    for r in range(cfg["measurement"]["repetitions"]):
                        rid = f"{a.gpu}__{model}__{prec}__{ph}__b{b:03d}__r{r}"
                        f = RESULTS / "raw" / f"{rid}.json"
                        if not f.exists():
                            bad.append(f"{rid}: missing")
                            continue
                        n += 1
                        d = json.loads(f.read_text())
                        e, res, vm = d["energy"], d["result"], d.get("vllm_metrics", {})
                        tvc = e.get("trace_vs_counter")
                        nan = float("nan")
                        zvc = e.get("zeus_vs_counter")
                        msg = (f"{rid}: trace/counter {100 * (nan if tvc is None else tvc):.2f}%  zeus/counter "
                               f"{100 * (nan if zvc is None else zvc):.3f}%  conc {res['effective_concurrency']:.2f}  "
                               f"{res['duration_s'] if 'duration_s' in res else e['duration_s']:.0f}s  J/out {res['j_per_output_token']:.4f}")
                        print(msg)
                        if tvc is None or tvc > tol:
                            bad.append(f"{rid}: trace/counter {tvc}")
                        if not res.get("all_requests_ok", True):
                            bad.append(f"{rid}: token counts")
                        if res.get("short_run"):
                            bad.append(f"{rid}: short window")
                        if ph == "decode" and res["effective_concurrency"] < 0.9 * b:
                            bad.append(f"{rid}: concurrency {res['effective_concurrency']:.2f} < 0.9 x {b}")
                        if (vm.get("waiting_max") or 0) > 0:
                            bad.append(f"{rid}: requests queued in vLLM")
    print(f"\n{n} runs checked; {len(bad)} problems")
    for b in bad:
        print("  FAIL", b)
    print("GATE", "PASS" if not bad else "FAIL")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

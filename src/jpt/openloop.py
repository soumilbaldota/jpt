"""Open-loop (E9) arrival rates from the main grid's measured capacity.

    python -m jpt.openloop            # writes configs/openloop_rates.json

Capacity of a (gpu, model, precision) = mean output tokens/s of its closed-loop decode runs at
the grid's largest batch (64), divided by the output length: the request rate the server
sustains when its batch is full. E9 offers a fraction of it (configs/e9_openloop.yaml loads).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json

from .analyze import load_runs
from .config import RESULTS, ROOT, load_config


def capacity_rates(runs, batch: int) -> dict:
    d = runs[(runs.exp == "grid") & runs.valid & (runs.phase == "decode") & (runs.batch == batch)]
    rates: dict = {}
    for (gpu, model, prec), g in d.groupby(["gpu", "model", "precision"]):
        rates.setdefault(gpu, {}).setdefault(model, {})[prec] = round(float((g.output_tok_per_s / g.output_len).mean()), 5)
    return rates


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--out", default=str(ROOT / "configs" / "openloop_rates.json"))
    a = ap.parse_args(argv)
    from pathlib import Path

    cfg = load_config("configs/experiment.yaml")
    batch = max(cfg["grid"]["batches"])
    runs = load_runs(Path(a.results))
    used = sorted(runs[(runs.exp == "grid") & (runs.batch == batch) & (runs.phase == "decode")].run_id)
    out = {
        "definition": f"requests/s = mean(output_tok_per_s / output_len) over valid E3 decode runs at batch {batch}",
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_runs_sha256": hashlib.sha256("\n".join(used).encode()).hexdigest(),
        "n_source_runs": len(used),
        "rates": capacity_rates(runs, batch),
    }
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for gpu, ms in out["rates"].items():
        for m, ps in ms.items():
            print(gpu, m, ps)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

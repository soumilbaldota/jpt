"""Experiment configuration for the Python tools (YAML with `base:` inheritance).

Run specs, run ids and the batch shuffle live in the Rust harness (harness/src/config.rs)."""
from __future__ import annotations

import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict:
    import yaml

    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    cfg["_path"] = str(path)
    return cfg


def checkpoint_path(cfg: dict, model: str, precision: str) -> str:
    """Local path that vLLM serves for (model, precision) (same rule as harness/src/config.rs)."""
    st = (cfg["models"][model].get("stage") or {}).get(precision)
    if st:
        from .stage import stage_dir

        return str(stage_dir(st["repo"], st["revision"]))
    ck = cfg["precisions"][precision]["checkpoint"]
    p = Path(cfg["models"][model]["path"] if ck == "base" else ck.format(model=model))
    return str(p if p.is_absolute() else ROOT / p)

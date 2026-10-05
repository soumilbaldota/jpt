"""Experiment configuration: YAML loading (with `base:` inheritance) and run enumeration."""
from __future__ import annotations

import copy
import itertools
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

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
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    cfg["_path"] = str(path)
    return cfg


@dataclass(frozen=True)
class RunSpec:
    gpu: str
    model: str
    precision: str
    phase: str  # "decode" | "prefill"
    batch: int
    rep: int
    input_len: int
    output_len: int  # tokens generated per request (1 for prefill)

    @property
    def run_id(self) -> str:
        return (f"{self.gpu}__{self.model}__{self.precision}__{self.phase}"
                f"__b{self.batch:03d}__r{self.rep}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["run_id"] = self.run_id
        return d


def checkpoint_path(cfg: dict, model: str, precision: str) -> str:
    """HF id or local path that vLLM should serve for (model, precision)."""
    ck = cfg["precisions"][precision]["checkpoint"]
    if ck == "hf":
        return cfg["models"][model]["hf_id"]
    p = Path(ck.format(model=model))
    return str(p if p.is_absolute() else ROOT / p)


def server_args(cfg: dict, precision: str) -> list[str]:
    s = cfg["server"]
    return [
        "--max-model-len", str(s["max_model_len"]),
        "--max-num-seqs", str(s["max_num_seqs"]),
        "--gpu-memory-utilization", str(s["gpu_memory_utilization"]),
        *cfg["precisions"][precision].get("vllm_args", []),
        *s.get("extra_args", []),
    ]


def make_spec(cfg: dict, gpu: str, model: str, precision: str, phase: str,
              batch: int, rep: int) -> RunSpec:
    w = cfg["workload"]
    return RunSpec(gpu=gpu, model=model, precision=precision, phase=phase, batch=batch,
                   rep=rep, input_len=w["input_len"],
                   output_len=w["output_len"] if phase == "decode" else 1)


def server_groups(cfg: dict, gpu: str, models=None, precisions=None):
    """(model, precision) pairs; one vLLM server is started per pair."""
    g = cfg["grid"]
    return list(itertools.product(models or g["models"], precisions or g["precisions"]))


def batch_order(batches: list[int], rep: int) -> list[int]:
    """Shuffle batch order per repetition so thermal drift is not aliased onto batch size."""
    b = list(batches)
    random.Random(1000 + rep).shuffle(b)
    return b


def enumerate_runs(cfg: dict, gpu: str, models=None, precisions=None, batches=None,
                   phases=None, reps=None) -> list[RunSpec]:
    g = cfg["grid"]
    batches = batches or g["batches"]
    phases = phases or g["phases"]
    reps = reps or cfg["measurement"]["repetitions"]
    runs = []
    for model, prec in server_groups(cfg, gpu, models, precisions):
        for rep in range(reps):
            for b in batch_order(batches, rep):
                for ph in phases:
                    runs.append(make_spec(cfg, gpu, model, prec, ph, b, rep))
    return runs

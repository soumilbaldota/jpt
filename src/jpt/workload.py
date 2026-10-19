"""Fixed-length prompts as token ids, for the Rust harness.

    python -m jpt.workload                      # every model in the grid
    python -m jpt.workload --models llama-3-8b
    python -m jpt.workload --config configs/e7_context.yaml   # every prompt length of a sweep

Writes cache/prompts/<model>_<source>_<n>x<len>_s<seed>.u32 (little-endian uint32,
n * len values) and a .json sidecar (tokenizer, dataset, SHA-256). The harness sends
these ids as-is, so every request has exactly `len` prompt tokens. WikiText-103
text is tokenized without special tokens and cut into consecutive, non-overlapping
chunks; chunk order is shuffled with the seed. Pools of other lengths (E7) are cut from
the same token stream with the same token budget (n = clamp(budget / len, 16, pool));
the grid's 2048 x 1024 pool is unchanged by this rule. Existing pools are never rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random

import numpy as np

from .config import ROOT, load_config

CACHE = ROOT / "cache" / "prompts"


def pool_size(cfg: dict, length: int) -> int:
    """Same rule as Config::prompt_pool_size in harness/src/config.rs."""
    w = cfg["workload"]
    return max(16, min(w["prompt_pool"], w["prompt_pool"] * w["input_len"] // length))


def lengths_of(cfg: dict, model: str) -> list[int]:
    """Prompt lengths a config's runs use for this model (sweeps clamp to the model's context)."""
    w, g = cfg["workload"], cfg["grid"]
    pairs = g.get("lengths") or [[w["input_len"], w["output_len"]]]
    ctx = cfg["models"][model].get("max_context") or 10**9
    max_len = min(cfg["server"]["max_model_len"], ctx)
    return sorted({i for i, o in pairs if i + o <= max_len})


def prompt_path(cfg: dict, model: str, length: int | None = None):
    w = cfg["workload"]
    length = length or w["input_len"]
    return CACHE / f"{model}_{w['prompt_source']}_{pool_size(cfg, length)}x{length}_s{w['seed']}.u32"


_STREAM: dict[str, list[int]] = {}


def wikitext_tokens(tok, model: str, need: int) -> list[int]:
    """The first >= `need` tokens of the WikiText-103 train stream (rows in order)."""
    buf = _STREAM.get(model, [])
    if len(buf) >= need:
        return buf
    from datasets import load_dataset

    special = set(tok.all_special_ids)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    buf = []
    for row in ds:
        text = row["text"]
        if text.strip():
            buf.extend(t for t in tok(text, add_special_tokens=False)["input_ids"] if t not in special)
        if len(buf) >= need:
            break
    _STREAM[model] = buf
    return buf


def build(cfg: dict, model: str, length: int | None = None) -> dict:
    from transformers import AutoTokenizer

    w = cfg["workload"]
    length = length or w["input_len"]
    n, seed = pool_size(cfg, length), w["seed"]
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["models"][model]["path"])
    special = set(tok.all_special_ids)
    if w["prompt_source"] == "wikitext":
        # a longer stream only appends tokens, so every pool is a prefix cut of the same text
        buf = wikitext_tokens(tok, model, max(n * length, w["prompt_pool"] * w["input_len"]))
        prompts = [buf[i * length:(i + 1) * length] for i in range(n)]
        random.Random(seed).shuffle(prompts)
    elif w["prompt_source"] == "random":
        rng = random.Random(seed)
        ok = [i for i in range(min(tok.vocab_size, 32000)) if i not in special]
        prompts = [[rng.choice(ok) for _ in range(length)] for _ in range(n)]
    else:
        raise ValueError(f"unknown prompt source {w['prompt_source']}")
    assert len(prompts) == n and all(len(p) == length for p in prompts)
    arr = np.asarray(prompts, dtype="<u4")
    out = prompt_path(cfg, model, length)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(arr.tobytes())
    meta = {"model": model, "tokenizer": str(cfg["models"][model]["path"]), "source": w["prompt_source"],
            "dataset": "Salesforce/wikitext wikitext-103-raw-v1 train" if w["prompt_source"] == "wikitext" else None,
            "n": n, "len": length, "seed": seed, "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "example_text": tok.decode(prompts[0][:64])}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--check", action="store_true", help="rebuild existing pools in memory and compare SHA-256")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    for m in a.models or cfg["grid"]["models"]:
        for length in lengths_of(cfg, m):
            path = prompt_path(cfg, m, length)
            if path.exists() and not a.check:
                print(f"{m}: have {path.name}")
                continue
            if path.exists():  # verify reproducibility without touching the file
                old = json.loads(path.with_suffix(".json").read_text())["sha256"]
                print(f"{m}: {path.name} reproducible: {_build_in_memory(cfg, m, length) == old}")
                continue
            meta = build(cfg, m, length)
            print(f"{m}: {meta['n']} x {meta['len']} tokens -> {path} sha256 {meta['sha256'][:16]}")


def _build_in_memory(cfg: dict, model: str, length: int) -> str:
    from transformers import AutoTokenizer

    w = cfg["workload"]
    n = pool_size(cfg, length)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["models"][model]["path"])
    buf = wikitext_tokens(tok, model, max(n * length, w["prompt_pool"] * w["input_len"]))
    prompts = [buf[i * length:(i + 1) * length] for i in range(n)]
    random.Random(w["seed"]).shuffle(prompts)
    return hashlib.sha256(np.asarray(prompts, dtype="<u4").tobytes()).hexdigest()


if __name__ == "__main__":
    main()

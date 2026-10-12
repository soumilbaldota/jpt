"""Fixed-length prompts as token ids, for the Rust harness.

    python -m jpt.workload                      # every model in the grid
    python -m jpt.workload --models llama-3-8b

Writes cache/prompts/<model>_<source>_<n>x<len>_s<seed>.u32 (little-endian uint32,
n * len values) and a .json sidecar (tokenizer, dataset, SHA-256). The harness sends
these ids as-is, so every request has exactly `input_len` prompt tokens. WikiText-103
text is tokenized without special tokens and cut into consecutive, non-overlapping
chunks; chunk order is shuffled with the seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random

import numpy as np

from .config import ROOT, load_config

CACHE = ROOT / "cache" / "prompts"


def prompt_path(cfg: dict, model: str):
    w = cfg["workload"]
    return CACHE / f"{model}_{w['prompt_source']}_{w['prompt_pool']}x{w['input_len']}_s{w['seed']}.u32"


def build(cfg: dict, model: str) -> dict:
    from transformers import AutoTokenizer

    w = cfg["workload"]
    n, length, seed = w["prompt_pool"], w["input_len"], w["seed"]
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["models"][model]["path"])
    special = set(tok.all_special_ids)
    if w["prompt_source"] == "wikitext":
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        buf: list[int] = []
        need = n * length
        for row in ds:
            text = row["text"]
            if text.strip():
                buf.extend(t for t in tok(text, add_special_tokens=False)["input_ids"] if t not in special)
            if len(buf) >= need:
                break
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
    out = prompt_path(cfg, model)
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
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    for m in a.models or cfg["grid"]["models"]:
        meta = build(cfg, m)
        print(f"{m}: {meta['n']} x {meta['len']} tokens -> {prompt_path(cfg, m)} sha256 {meta['sha256'][:16]}")


if __name__ == "__main__":
    main()

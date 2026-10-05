"""Fixed-length prompts as token ids (so every request has exactly input_len tokens)."""
from __future__ import annotations

import random
from pathlib import Path

from .config import ROOT

CACHE = ROOT / "cache" / "prompts"


class PromptPool:
    def __init__(self, prompts: list[list[int]]):
        assert prompts, "empty prompt pool"
        self.prompts = prompts
        self.i = 0

    def next(self) -> list[int]:
        p = self.prompts[self.i % len(self.prompts)]
        self.i += 1
        return p


def _random_pool(vocab_size: int, special: set[int], n: int, length: int, seed: int):
    rng = random.Random(seed)
    ok = [i for i in range(min(vocab_size, 32000)) if i not in special]
    return [[rng.choice(ok) for _ in range(length)] for _ in range(n)]


def build_prompt_pool(tokenizer_id: str | None, model_key: str, n: int, length: int,
                      source: str = "wikitext", seed: int = 0) -> PromptPool:
    if tokenizer_id is None:  # mock mode
        return PromptPool(_random_pool(32000, set(), n, length, seed))

    import numpy as np

    cache = CACHE / f"{model_key}_{source}_{n}x{length}_s{seed}.npy"
    if cache.exists():
        return PromptPool(np.load(cache).tolist())

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    special = set(tok.all_special_ids)
    if source == "wikitext":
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
    elif source == "random":
        prompts = _random_pool(tok.vocab_size, special, n, length, seed)
    else:
        raise ValueError(f"unknown prompt source {source}")

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, np.asarray(prompts, dtype=np.int32))
    return PromptPool(prompts)

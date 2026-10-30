"""Produce the FP8 and INT4 checkpoints with llm-compressor (run in the quant venv).

    python -m jpt.quantize --model granite-3.3-8b --precision fp8
    python -m jpt.quantize --model llama-3-8b    --precision int4            # GPTQ (default)
    python -m jpt.quantize --model llama-3-8b    --precision int4 --method awq

FP8_DYNAMIC needs no calibration data. W4A16 (GPTQ/AWQ) calibrates on
UltraChat text; one GPU with >= 24 GB is enough (layers are processed sequentially).
MoE models (E11, Qwen3-30B-A3B) are loaded with llm-compressor's linearized experts so every
expert is quantized (and, for GPTQ, calibrated with all experts active); the router gates stay
16-bit, like lm_head.
The same checkpoint is served on both GPUs, so the kernel vLLM picks is the
only difference between L4 and A6000 at a given precision.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import ROOT, checkpoint_path, load_config


def calibration_set(tok, n: int, seq_len: int, seed: int = 0):
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{n * 4}]").shuffle(seed=seed).select(range(n))

    def fmt(ex):
        if tok.chat_template:
            text = tok.apply_chat_template(ex["messages"], tokenize=False)
        else:  # base Llama-3-8B has no chat template
            text = "\n\n".join(m["content"] for m in ex["messages"])
        return tok(text, max_length=seq_len, truncation=True, add_special_tokens=False)

    return ds.map(fmt, remove_columns=ds.column_names)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", required=True, choices=["fp8", "int4"])
    ap.add_argument("--method", default="gptq", choices=["gptq", "awq"])
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    mcfg = cfg["models"][a.model]
    src = ROOT / mcfg["path"]  # local, SHA-256-verified copy (models/MANIFEST.json)
    scheme = cfg["precisions"][a.precision]["quant_scheme"]
    out = Path(a.out or checkpoint_path(cfg, a.model, a.precision))
    drive_ckpt = Path("/content/drive/MyDrive/jpt-backup/checkpoints") / out.name
    if (out / "jpt_quantization.json").exists():
        print(f"have {out}")
        return
    if (drive_ckpt / "jpt_quantization.json").exists():
        print(f"Restoring {out.name} from Google Drive: {drive_ckpt} -> {out}")
        import shutil
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(drive_ckpt, out)
        print(f"have {out} (restored from Drive)")
        return
    tmp = out.with_name(out.name + ".tmp")  # renamed at the end: a partial checkpoint is never visible

    import torch
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(src)
    moe = "num_experts" in json.loads((src / "config.json").read_text())
    ignore = ["lm_head"] + (["re:.*mlp.gate$"] if moe else [])
    if moe:
        from llmcompressor.modeling.moe.linearize import load_quantizable_moe

        with load_quantizable_moe():
            model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map="auto")
    t0 = time.time()
    if scheme == "FP8_DYNAMIC":
        from llmcompressor.modifiers.quantization import QuantizationModifier

        recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=ignore)
        oneshot(model=model, recipe=recipe)
    else:
        ds = calibration_set(tok, a.samples, a.seq_len)
        if a.method == "gptq":
            from llmcompressor.modifiers.quantization import GPTQModifier

            recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=ignore)
        else:
            from llmcompressor.modifiers.awq import AWQModifier

            recipe = AWQModifier(targets="Linear", scheme="W4A16", ignore=ignore)
        oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=a.seq_len,
                num_calibration_samples=a.samples)

    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp, save_compressed=True)
    tok.save_pretrained(tmp)
    from importlib.metadata import version

    (tmp / "jpt_quantization.json").write_text(json.dumps({
        "source": mcfg["hf_id"], "source_path": str(src), "source_revision": mcfg.get("revision"), "scheme": scheme,
        "versions": {p: version(p) for p in ["llmcompressor", "compressed-tensors", "torch", "transformers"]},
        "gpu": torch.cuda.get_device_name(0), "method": a.method if scheme != "FP8_DYNAMIC" else "rtn",
        "ignore": ignore, "moe_linearized": moe,
        "calibration": None if scheme == "FP8_DYNAMIC" else
        {"dataset": "HuggingFaceH4/ultrachat_200k", "samples": a.samples, "seq_len": a.seq_len},
        "minutes": (time.time() - t0) / 60}, indent=1))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"saved {out}")
    try:
        drive_backup_dir = Path("/content/drive/MyDrive/jpt-backup/checkpoints")
        if drive_backup_dir.parent.exists():
            drive_backup_dir.mkdir(parents=True, exist_ok=True)
            drive_target = drive_backup_dir / out.name
            shutil.rmtree(drive_target, ignore_errors=True)
            shutil.copytree(out, drive_target)
            print(f"backed up {out.name} to Google Drive: {drive_target}")
    except Exception as exc:
        print(f"Warning: could not backup checkpoint to Google Drive: {exc}")


if __name__ == "__main__":
    main()

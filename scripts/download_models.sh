#!/usr/bin/env bash
# Download the models at pinned revisions into models/<key>/ and verify SHA-256
# against the hub's LFS hashes (models/MANIFEST.json).
#   bash scripts/download_models.sh                 # all
#   bash scripts/download_models.sh qwen3-30b-a3b   # one (E11 MoE)
# Llama-3-8B: NousResearch/Meta-Llama-3-8B is byte-identical to the gated
# meta-llama/Meta-Llama-3-8B (identical LFS pointer files; see CLAUDE.md).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$JPT_ROOT"
dl() {  # key repo revision
  uvx --from "huggingface_hub[hf_xet]==0.36.0" hf download "$2" --revision "$3" --local-dir "models/$1" \
    --exclude "original/*" "*.pth" "*.bin" "*.gguf"
}
want() { [ ${#KEYS[@]} -eq 0 ] || [[ " ${KEYS[*]} " == *" $1 "* ]]; }
KEYS=("$@")
want granite-3.3-8b-instruct && dl granite-3.3-8b-instruct ibm-granite/granite-3.3-8b-instruct 51dd4bc2ade4059a6bd87649d68aa11e4fb2529b
want meta-llama-3-8b && dl meta-llama-3-8b NousResearch/Meta-Llama-3-8B 315b20096dc791d381d514deb5f8bd9c8d6d3061
# MoE weights do not fit the project fileset: config + tokenizer only (weights: python -m jpt.stage)
want qwen3-30b-a3b && uvx --from "huggingface_hub[hf_xet]==0.36.0" hf download Qwen/Qwen3-30B-A3B \
  --revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 --local-dir models/qwen3-30b-a3b --include "*.json" "*.txt"
python3 scripts/verify_models.py "$@"

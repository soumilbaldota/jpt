#!/usr/bin/env bash
# Download the two models at pinned revisions into models/<key>/ and verify SHA-256
# against the hub's LFS hashes (models/MANIFEST.json).
#   bash scripts/download_models.sh
# Llama-3-8B: NousResearch/Meta-Llama-3-8B is byte-identical to the gated
# meta-llama/Meta-Llama-3-8B (identical LFS pointer files; see CLAUDE.md).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$JPT_ROOT"
dl() {  # key repo revision
  uvx --from "huggingface_hub[hf_xet]==0.36.0" hf download "$2" --revision "$3" --local-dir "models/$1" \
    --exclude "original/*" "*.pth" "*.bin" "*.gguf"
}
dl granite-3.3-8b-instruct ibm-granite/granite-3.3-8b-instruct 51dd4bc2ade4059a6bd87649d68aa11e4fb2529b
dl meta-llama-3-8b NousResearch/Meta-Llama-3-8B 315b20096dc791d381d514deb5f8bd9c8d6d3061
python3 scripts/verify_models.py

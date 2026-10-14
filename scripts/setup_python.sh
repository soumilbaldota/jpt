#!/usr/bin/env bash
# Python environments for the third-party tools (the harness itself is Rust).
#   bash scripts/setup_python.sh serve   # .venv: vLLM 0.30.0 (CUDA 12.9 build), Zeus, lm-eval
#   bash scripts/setup_python.sh quant   # .venv-quant: llm-compressor (same torch)
# Insomnia's driver is 575.57 (CUDA <= 12.9), so the default PyPI wheels (CUDA 13) do not run;
# we use the +cu129 vLLM release wheel and the PyTorch cu129 index.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export UV_HTTP_TIMEOUT=900 UV_HTTP_RETRIES=8
cd "$JPT_ROOT"
VLLM_WHL="https://github.com/vllm-project/vllm/releases/download/v0.30.0/vllm-0.30.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
IDX=(--extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match)
case "${1:?serve|quant}" in
  serve)
    [ -d .venv ] || uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python "${IDX[@]}" "vllm @ $VLLM_WHL" "torch==2.13.0+cu129" \
      zeus nvidia-ml-py "lm-eval[vllm]" huggingface_hub pandas matplotlib pyyaml pytest
    # PyPI torchcodec 0.17.0 is built for CUDA 13 (needs libnvrtc.so.13) and vLLM imports it at
    # startup; the CPU build has the same ABI for torch 2.13 and is enough (no audio here).
    uv pip install --python .venv/bin/python "torchcodec==0.17.0+cpu" --index-url https://download.pytorch.org/whl/cpu --no-deps
    # FlashInfer kernels: Ada/Hopper/Blackwell nodes have no nvcc, so FlashInfer cannot JIT-compile
    # (INT4 with an FP8 KV cache uses the FlashInfer attention backend). Official AOT cache, same version.
    uv pip install --python .venv/bin/python --no-deps "flashinfer-jit-cache==0.6.18.post1+cu129" \
      --index-url https://flashinfer.ai/whl/cu129/
    uv pip freeze --python .venv/bin/python > envs/requirements-serve.lock.txt ;;
  quant)
    [ -d .venv-quant ] || uv venv --python 3.12 .venv-quant
    # llmcompressor 0.12.0.1 pins compressed-tensors 0.17.1: the same minor version vLLM 0.30 reads.
    uv pip install --python .venv-quant/bin/python "${IDX[@]}" "torch==2.11.0+cu129" "llmcompressor==0.12.0.1" datasets accelerate
    uv pip freeze --python .venv-quant/bin/python > envs/requirements-quant.lock.txt ;;
esac

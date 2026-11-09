# Source me: tool paths for this project (everything lives inside the repo, gitignored).
JPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export JPT_ROOT
export RUSTUP_HOME="$JPT_ROOT/.tools/rustup" CARGO_HOME="$JPT_ROOT/.tools/cargo"
export UV_CACHE_DIR="$JPT_ROOT/.tools/uv-cache" UV_PYTHON_INSTALL_DIR="$JPT_ROOT/.tools/python"
export PATH="$JPT_ROOT/.tools/cargo/bin:$JPT_ROOT/.tools/uv/bin:$PATH"
export HF_HOME="${HF_HOME:-/insomnia001/home/ssb2234/.cache/huggingface}" HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# Python third-party tools only (vLLM, lm-eval, Zeus sidecar); llm-compressor has its own venv.
export JPT_PY="$JPT_ROOT/.venv/bin/python" JPT_QPY="$JPT_ROOT/.venv-quant/bin/python"
# Compile caches (torch.compile, Triton, FlashInfer JIT) on node-local disk per job, so
# concurrent jobs never share a cache on the shared filesystem.
_JPT_LOCAL="${TMPDIR:-/tmp}/jpt-cache"
export VLLM_CACHE_ROOT="$_JPT_LOCAL/vllm" TRITON_CACHE_DIR="$_JPT_LOCAL/triton" \
       TORCHINDUCTOR_CACHE_DIR="$_JPT_LOCAL/inductor" XDG_CACHE_HOME="$_JPT_LOCAL/xdg" \
       FLASHINFER_WORKSPACE_BASE="$_JPT_LOCAL/flashinfer"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$JPT_ROOT/src:${PYTHONPATH:-}"
export VLLM_USE_FLASHINFER_SAMPLER=0  # see harness/src/server.rs; also applies to lm-eval accuracy runs
export PATH="$JPT_ROOT/.venv/bin:$PATH"  # ninja for any FlashInfer JIT fallback

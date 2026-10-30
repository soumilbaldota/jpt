#!/usr/bin/env bash
# setup_vm.sh — Set up a standalone GPU VM (A100, etc.) for jpt experiments.
# Skips any step that has already been completed.
#
# Usage:
#   bash scripts/setup_vm.sh          # Setup everything & verify
#   bash scripts/setup_vm.sh --run    # Setup everything and start the BF16 grid
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JPT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$JPT_ROOT"

info()  { echo -e "\033[1;34m[INFO]\033[0m $*"; }
ok()    { echo -e "\033[1;32m[OK]\033[0m $*"; }
skip()  { echo -e "\033[1;33m[SKIP]\033[0m $*"; }
warn()  { echo -e "\033[1;33m[WARN]\033[0m $*"; }
err()   { echo -e "\033[1;31m[ERROR]\033[0m $*"; exit 1; }

echo "========================================================"
echo "  jpt VM Setup (Joules per Token Inference Measurement) "
echo "  Root: $JPT_ROOT"
echo "========================================================"

# --- Step 1: Hardware & GPU Pre-flight ---
info "Checking GPU hardware..."
if ! command -v nvidia-smi &>/dev/null; then
  err "nvidia-smi not found. Ensure NVIDIA drivers are installed."
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)"
info "Detected GPU: $GPU_NAME"

if [[ "$GPU_NAME" == *"V100"* ]]; then
  warn "Detected Tesla V100 GPU! The V100 (Compute Capability 7.0) does NOT support native BF16,"
  warn "lacks FP8, has only 16GB VRAM, and is incompatible with PyTorch cu129 in this repo."
  warn "An A100 (sm80), A6000 (sm86), L40S (sm89), or H100 (sm90) is required."
fi

# Check power sampling
if nvidia-smi -q -d POWER 2>&1 | grep -q -i "Power Draw"; then
  ok "NVML power telemetry is accessible."
else
  warn "NVML power telemetry might be restricted or unavailable on this VM."
fi

# --- Step 2: System Packages ---
info "Checking system packages..."
PACKAGES_TO_INSTALL=()
for pkg in build-essential curl git git-lfs; do
  if ! dpkg -s "$pkg" &>/dev/null; then
    PACKAGES_TO_INSTALL+=("$pkg")
  fi
done

if [ ${#PACKAGES_TO_INSTALL[@]} -gt 0 ]; then
  if command -v sudo &>/dev/null; then
    info "Installing missing system packages: ${PACKAGES_TO_INSTALL[*]}"
    sudo apt-get update -y && sudo apt-get install -y "${PACKAGES_TO_INSTALL[@]}"
    ok "Installed system packages."
  else
    warn "Missing packages (${PACKAGES_TO_INSTALL[*]}), but sudo is unavailable. Continuing anyway..."
  fi
else
  skip "System packages (build-essential, curl, git, git-lfs) already installed."
fi

# --- Step 3: Install uv ---
info "Checking uv package manager..."
if command -v uv &>/dev/null; then
  skip "uv already available at $(command -v uv)"
elif [ -f "$HOME/.local/bin/uv" ]; then
  export PATH="$HOME/.local/bin:$PATH"
  skip "uv found in ~/.local/bin"
elif [ -f "$JPT_ROOT/.tools/uv/bin/uv" ]; then
  export PATH="$JPT_ROOT/.tools/uv/bin:$PATH"
  skip "uv found in .tools/uv/bin"
else
  info "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  ok "Installed uv: $(uv --version)"
fi

# --- Step 4: Install Rust & Cargo ---
info "Checking Rust toolchain..."
if command -v cargo &>/dev/null; then
  skip "Cargo already available at $(command -v cargo)"
elif [ -f "$JPT_ROOT/.tools/cargo/bin/cargo" ]; then
  export PATH="$JPT_ROOT/.tools/cargo/bin:$PATH"
  skip "Cargo found in .tools/cargo/bin"
elif [ -f "$HOME/.cargo/bin/cargo" ]; then
  export PATH="$HOME/.cargo/bin:$PATH"
  skip "Cargo found in ~/.cargo/bin"
else
  info "Installing Rust..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  source "$HOME/.cargo/env" || export PATH="$HOME/.cargo/bin:$PATH"
  ok "Installed Rust: $(cargo --version)"
fi

# Source project environment
source "$SCRIPT_DIR/env.sh"
export PYTHONPATH="$JPT_ROOT/src:${PYTHONPATH:-}"

# --- Step 5: Python Virtual Environment (.venv) ---
info "Checking Python virtual environment (.venv)..."
if [ -d "$JPT_ROOT/.venv" ] && [ -f "$JPT_ROOT/.venv/bin/python" ]; then
  skip ".venv already exists."
else
  info "Building .venv with vLLM, PyTorch cu129, and Zeus..."
  bash "$SCRIPT_DIR/setup_python.sh" serve
  ok ".venv built successfully."
fi

# Check editable install of jpt package
if "$JPT_PY" -c "import jpt" &>/dev/null; then
  skip "Python package 'jpt' is already importable."
else
  info "Installing 'jpt' in editable mode..."
  uv pip install --python "$JPT_PY" -e .
  ok "Installed 'jpt' package."
fi

# --- Step 6: Rust Measurement Harness ---
info "Checking Rust measurement harness..."
if [ -x "$JPT_ROOT/harness/target/release/jpt" ]; then
  skip "harness binary already built at harness/target/release/jpt"
else
  info "Compiling Rust harness (release mode)..."
  (cd "$JPT_ROOT/harness" && cargo build --release)
  ok "Harness compiled successfully."
fi

# --- Step 6b: Restore Models & Checkpoints from Google Drive if available ---
DRIVE_BACKUP="/content/drive/MyDrive/jpt-backup"
if [ -d "$DRIVE_BACKUP" ]; then
  info "Checking for cached models & checkpoints in Google Drive ($DRIVE_BACKUP)..."
  if [ -d "$DRIVE_BACKUP/checkpoints" ]; then
    mkdir -p "$JPT_ROOT/checkpoints"
    for ckpt in "$DRIVE_BACKUP/checkpoints"/*; do
      if [ -d "$ckpt" ]; then
        cname=$(basename "$ckpt")
        if [ ! -d "$JPT_ROOT/checkpoints/$cname" ]; then
          info "Restoring checkpoint $cname from Google Drive..."
          cp -r "$ckpt" "$JPT_ROOT/checkpoints/$cname"
          ok "Restored checkpoint $cname."
        fi
      fi
    done
  fi

  if [ -d "$DRIVE_BACKUP/models" ]; then
    mkdir -p "$JPT_ROOT/models"
    for m in "$DRIVE_BACKUP/models"/*; do
      if [ -d "$m" ]; then
        mname=$(basename "$m")
        if [ ! -d "$JPT_ROOT/models/$mname" ]; then
          info "Restoring model $mname from Google Drive..."
          cp -r "$m" "$JPT_ROOT/models/$mname"
          ok "Restored model $mname."
        fi
      fi
    done
  fi
fi

# --- Step 7: Base Models ---
info "Checking base models..."
MODELS_NEED_DOWNLOAD=false
if [ ! -f "$JPT_ROOT/models/granite-3.3-8b-instruct/config.json" ] || [ ! -f "$JPT_ROOT/models/meta-llama-3-8b/config.json" ]; then
  MODELS_NEED_DOWNLOAD=true
fi

if [ "$MODELS_NEED_DOWNLOAD" = true ]; then
  info "Downloading Granite-3.3-8B and Meta-Llama-3-8B (SHA-256 verified)..."
  bash "$SCRIPT_DIR/download_models.sh" granite-3.3-8b-instruct meta-llama-3-8b
  ok "Base models downloaded and verified."
else
  skip "Base models already present in models/."
fi

# --- Step 8: Prompt Pools ---
info "Checking prompt pools..."
PROMPTS_NEED_BUILD=false
if [ ! -f "$JPT_ROOT/cache/prompts/granite-3.3-8b_wikitext_2048x1024_s0.u32" ] || \
   [ ! -f "$JPT_ROOT/cache/prompts/llama-3-8b_wikitext_2048x1024_s0.u32" ]; then
  PROMPTS_NEED_BUILD=true
fi

if [ "$PROMPTS_NEED_BUILD" = true ]; then
  info "Generating WikiText token prompt pools..."
  "$JPT_PY" -m jpt.workload
  ok "Prompt pools generated in cache/prompts/."
else
  skip "Prompt pools already exist in cache/prompts/."
fi

# --- Step 9: Quick NVML Sanity Meter ---
info "Running 3-second NVML power sanity check..."
"$JPT_ROOT/harness/target/release/jpt" meter --seconds 3 || warn "NVML meter check reported issues (check permissions)."

echo "========================================================"
ok "All prerequisites are ready!"
echo "========================================================"
echo "To run sensor characterization (E0):"
echo "  .venv/bin/python -m jpt.sensor_check --out results/sensor/a100"
echo ""
echo "To run the inference experiment grid (BF16):"
echo "  ./harness/target/release/jpt grid \\"
echo "      --config configs/experiment.yaml \\"
echo "      --models granite-3.3-8b llama-3-8b \\"
echo "      --precisions bf16"
echo "========================================================"

if [[ "${1:-}" == "--run" ]]; then
  info "Starting experimental grid as requested (--run)..."
  "$JPT_ROOT/harness/target/release/jpt" grid \
      --config configs/experiment.yaml \
      --models granite-3.3-8b llama-3-8b \
      --precisions bf16
fi

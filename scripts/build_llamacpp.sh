#!/usr/bin/env bash
# llama.cpp server for E13 (serving engines), built from a pinned release tag.
# The official Linux CUDA builds are Ubuntu builds (glibc > 2.34; Insomnia runs RHEL 9, glibc 2.34). The
# cuda/12.3 module points to a toolkit that is not installed on most nodes; the A6000 nodes have a system
# CUDA 12.9 toolkit (/usr/local/cuda-12.9), so build there, for the A6000 (sm86) and L40S (sm89):
#   srun -A edu -p short --qos=h012 -c 8 --mem=32G -t 02:00:00 --constraint=A6000 \
#        --exclude=ins082,ins058,ins091 bash scripts/build_llamacpp.sh   # CPUs only: needs the node's toolkit, not a GPU
# At run time the CUDA 12.9 runtime and cuBLAS come from the serve venv's NVIDIA wheels (the libraries
# torch cu129 uses; scripts/engine_serve sets LD_LIBRARY_PATH), so the L40S nodes (driver 550, no toolkit)
# run it through CUDA minor-version compatibility, like vLLM. SASS for sm86/sm89 is built in (no PTX JIT).
#
# HTTP keep-alive: llama-server's HTTP layer (cpp-httplib) closes a connection after 5 s idle or 100 requests.
# The harness's client keeps a pool of connections (and scrapes /metrics every second); in the smoke test
# every batch-64 run lost a request with "error sending request" (a request sent on a connection the server
# was closing). uvicorn (vLLM, SGLang) has no per-connection request limit. So the keep-alive timeout is raised
# to 1 h and the per-connection limit removed (compile-time defaults of cpp-httplib; not inference settings).
#
# Static build: one self-contained binary, installed to .tools/llama.cpp/bin/llama-server by an atomic rename,
# so a rebuild never pulls libraries from under a running server.
set -euo pipefail
source "$(dirname "$0")/env.sh"
source /usr/share/Modules/init/bash
module load cmake/3.30.2
CUDA_ROOT=${CUDA_ROOT:-/usr/local/cuda-12.9}
[ -x "$CUDA_ROOT/bin/nvcc" ] || { echo "no nvcc in $CUDA_ROOT on $(hostname); build on an A6000 node" >&2; exit 2; }
export PATH="$CUDA_ROOT/bin:$PATH"
TAG=${LLAMACPP_TAG:-b12189}
DIR="$JPT_ROOT/.tools/llama.cpp-$TAG"
[ -d "$DIR/.git" ] || git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$DIR"
B="$DIR/build-static"
rm -rf "$B"
HTTP_FLAGS="-DCPPHTTPLIB_KEEPALIVE_TIMEOUT_SECOND=3600 -DCPPHTTPLIB_KEEPALIVE_MAX_COUNT=0"
# GGML_NATIVE=OFF: build on one node, run on others (CPU features differ); AVX2/FMA/F16C exist on all of them.
cmake -S "$DIR" -B "$B" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86;89" -DCUDAToolkit_ROOT="$CUDA_ROOT" -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCMAKE_CXX_FLAGS="$HTTP_FLAGS" \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$B" -j "${SLURM_CPUS_PER_TASK:-8}" --target llama-server
ln -sfn "llama.cpp-$TAG" "$JPT_ROOT/.tools/llama.cpp"
mkdir -p "$DIR/bin"
cp "$B/bin/llama-server" "$DIR/bin/.llama-server.tmp" && mv "$DIR/bin/.llama-server.tmp" "$DIR/bin/llama-server"
{ echo "# llama.cpp for E13 (scripts/build_llamacpp.sh): tag, commit, CUDA toolkit, archs, build host, flags"
  echo "tag=$TAG"; echo "commit=$(git -C "$DIR" rev-parse HEAD)"
  echo "cuda=$(nvcc --version | grep -o 'release [0-9.]*' | cut -d' ' -f2)"; echo "cuda_architectures=86;89"
  echo "build_host=$(hostname)"; echo "gcc=$(gcc -dumpfullversion)"; echo "static=1"
  echo "cxx_flags=$HTTP_FLAGS"
  echo "llama-server_sha256=$(sha256sum "$DIR/bin/llama-server" | cut -c1-64)"; } > "$JPT_ROOT/envs/llamacpp.lock.txt"
cat "$JPT_ROOT/envs/llamacpp.lock.txt"
ldd "$DIR/bin/llama-server" | grep -iE "cuda|cublas|ggml|llama" || true
"$DIR/bin/llama-server" --version

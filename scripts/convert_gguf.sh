#!/usr/bin/env bash
# E13: convert served safetensors to BF16 GGUF for llama.cpp (same weights, no quantization), with
# llama.cpp's own converter at the pinned tag (.tools/llama.cpp, scripts/build_llamacpp.sh) in .venv-gguf.
# Output: cache/gguf/<model dir name>-bf16.gguf (atomic), SHA-256 in models/MANIFEST_gguf.json.
#   srun -A edu -p short --qos=h012 -c 8 --mem=32G -t 01:00:00 bash scripts/convert_gguf.sh qwen2.5-0.5b ...
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$JPT_ROOT"
mkdir -p cache/gguf
for name in "$@"; do
  src="models/$name"; out="cache/gguf/$name-bf16.gguf"
  [ -d "$src" ] || { echo "no model dir $src" >&2; exit 2; }
  if [ ! -f "$out" ]; then
    .venv-gguf/bin/python .tools/llama.cpp/convert_hf_to_gguf.py "$src" --outtype bf16 --outfile "$out.tmp"
    mv "$out.tmp" "$out"
  fi
  .venv-gguf/bin/python - "$name" "$src" "$out" <<'EOF'
import hashlib, json, os, subprocess, sys, time
name, src, out = sys.argv[1:]
h = hashlib.sha256()
with open(out, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
man_path = "models/MANIFEST_gguf.json"
man = json.load(open(man_path)) if os.path.exists(man_path) else {}
lock = dict(l.strip().split("=", 1) for l in open("envs/llamacpp.lock.txt") if "=" in l and not l.startswith("#")) \
    if os.path.exists("envs/llamacpp.lock.txt") else {}
commit = subprocess.run(["git", "-C", ".tools/llama.cpp", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
man[name] = {"file": out, "sha256": h.hexdigest(), "bytes": os.path.getsize(out), "source": os.path.realpath(src),
             "outtype": "bf16", "converter": "convert_hf_to_gguf.py", "llama_cpp_commit": commit,
             "llama_cpp_tag": lock.get("tag", ""), "converter_env": "envs/requirements-gguf.lock.txt",
             "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
json.dump(man, open(man_path + ".tmp", "w"), indent=1, sort_keys=True)
os.replace(man_path + ".tmp", man_path)
print(name, h.hexdigest(), os.path.getsize(out))
EOF
done

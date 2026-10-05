"""Software / host provenance recorded with every result."""
from __future__ import annotations

import platform
import socket
import subprocess
from importlib import metadata

PACKAGES = ["vllm", "torch", "transformers", "zeus", "nvidia-ml-py", "lm_eval",
            "llmcompressor", "compressed-tensors", "flashinfer-python", "triton"]


def versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def host() -> dict:
    d = {"hostname": socket.gethostname(), "python": platform.python_version(),
         "platform": platform.platform()}
    try:
        d["cpu"] = subprocess.run(["bash", "-c", "lscpu | grep 'Model name' | head -1"],
                                  capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        pass
    try:
        d["nvidia_smi"] = subprocess.run(["nvidia-smi", "-q", "-d", "CLOCK,POWER,PERFORMANCE"],
                                         capture_output=True, text=True, timeout=10).stdout[-4000:]
    except Exception:
        pass
    return d

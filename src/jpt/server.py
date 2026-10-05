"""Launch / stop a vLLM OpenAI-compatible server and read what it reports about itself."""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

KERNEL_PAT = re.compile(
    r"(?i)(marlin|cutlass|machete|fp8|w4a16|w8a8|compressed.tensors|gptq|awq|"
    r"attention backend|kv cache|cuda graph|does not have native support)")


class VLLMServer:
    def __init__(self, model_path: str, served_name: str, args: list[str], port: int,
                 log_path: Path, startup_timeout_s: int = 1500):
        self.model_path = model_path
        self.served_name = served_name
        self.args = args
        self.port = port
        self.log_path = Path(log_path)
        self.timeout = startup_timeout_s
        self.proc: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def command(self) -> list[str]:
        exe = shutil.which("vllm")
        head = [exe, "serve"] if exe else [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
        return [*head, self.model_path, "--port", str(self.port),
                "--served-model-name", self.served_name, *self.args]

    def start(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w")
        self._log.write("# " + " ".join(self.command()) + "\n")
        self._log.flush()
        env = {**os.environ, "VLLM_NO_USAGE_STATS": "1"}
        self.proc = subprocess.Popen(self.command(), stdout=self._log, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {self.proc.returncode}:\n{self.log_tail()}")
            if self._healthy():
                self.startup_s = time.time() - t0
                return self
            time.sleep(2)
        self.stop()
        raise TimeoutError(f"vLLM not healthy after {self.timeout}s:\n{self.log_tail()}")

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGINT)
                self.proc.wait(timeout=60)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if getattr(self, "_log", None):
            self._log.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ------------------------------------------------------------ introspection
    def log_text(self) -> str:
        try:
            return self.log_path.read_text(errors="replace")
        except FileNotFoundError:
            return ""

    def log_tail(self, n: int = 60) -> str:
        return "\n".join(self.log_text().splitlines()[-n:])

    def capacity(self) -> dict:
        """KV-cache capacity as logged by vLLM at startup."""
        return parse_capacity(self.log_text())

    def kernel_notes(self, limit: int = 60) -> list[str]:
        lines = [l.strip() for l in self.log_text().splitlines() if KERNEL_PAT.search(l)]
        return lines[:limit]

    def pids(self) -> set[int]:
        if not self.proc:
            return set()
        try:
            import psutil

            p = psutil.Process(self.proc.pid)
            return {p.pid, *(c.pid for c in p.children(recursive=True))}
        except Exception:
            return {self.proc.pid}


def parse_capacity(log: str) -> dict:
    out = {}
    m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)
    if m:
        out["kv_cache_tokens"] = int(m[-1].replace(",", ""))
    m = re.findall(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", log)
    if m:
        out["max_concurrency_at_len"] = int(m[-1][0].replace(",", ""))
        out["max_concurrency"] = float(m[-1][1])
    return out


def max_batch_that_fits(capacity: dict, seq_len: int) -> int | None:
    """Largest concurrency whose sequences (prompt + output) fit in the KV cache."""
    if "kv_cache_tokens" in capacity:
        return capacity["kv_cache_tokens"] // seq_len
    if "max_concurrency" in capacity:
        return int(capacity["max_concurrency"] * capacity["max_concurrency_at_len"] // seq_len)
    return None


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum every `vllm:*` sample over its label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = re.split(r"[{\s]", line, maxsplit=1)[0]
        try:
            val = float(line.rsplit(" ", 1)[-1])
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + val
    return out

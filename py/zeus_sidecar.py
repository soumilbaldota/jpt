"""Zeus measurement windows on request (driven by the Rust harness, harness/src/zeus.rs).

Protocol: one JSON object per line on stdin -> one JSON object per line on stdout.
  {"cmd": "begin", "name": "run"}  -> {"ok": true}
  {"cmd": "end",   "name": "run"}  -> {"ok": true, "gpu_energy_j": ..., "time_s": ...}
  {"cmd": "quit"}
Zeus reads the same NVML total-energy counter (Volta+); sync_execution=False, so this
process never touches CUDA.
"""
import argparse
import json
import sys


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0", help="CUDA index, or a comma-separated list (tensor-parallel server)")
    a = ap.parse_args()
    gpus = [int(g) for g in a.gpu.split(",")]
    try:
        from importlib.metadata import version

        from zeus.monitor import ZeusMonitor

        try:
            mon = ZeusMonitor(gpu_indices=gpus, cpu_indices=[])
        except TypeError:
            mon = ZeusMonitor(gpu_indices=gpus)
        send({"ok": True, "zeus_version": version("zeus")})
    except Exception as e:  # the harness falls back to the raw NVML counter
        send({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return 1
    for line in sys.stdin:
        try:
            msg = json.loads(line)
            if msg["cmd"] == "quit":
                return 0
            if msg["cmd"] == "begin":
                mon.begin_window(msg["name"], sync_execution=False)
                send({"ok": True})
            elif msg["cmd"] == "end":
                m = mon.end_window(msg["name"], sync_execution=False)
                send({"ok": True, "gpu_energy_j": float(sum(m.gpu_energy.values())), "time_s": m.time})
            else:
                send({"ok": False, "error": f"unknown cmd {msg['cmd']}"})
        except Exception as e:
            send({"ok": False, "error": f"{type(e).__name__}: {e}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())

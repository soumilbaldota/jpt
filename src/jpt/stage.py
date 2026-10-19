"""Stage large checkpoints on node-local disk (the shared project fileset is full).

    python -m jpt.stage --manifest            # write models/MANIFEST_staged.json from the hub (no download)
    python -m jpt.stage --config configs/e11_moe.yaml    # download + verify what this config serves

Models with a `stage:` entry in configs/experiment.yaml (Qwen3-30B-A3B, E10/E11) are served
from $JPT_STAGE/<repo>@<revision> (default /local/jpt-stage-$USER). Every file is downloaded
at the pinned revision and its SHA-256 is checked against models/MANIFEST_staged.json (the
hub's LFS hashes, committed) before a marker file declares the copy complete. A lock file
serialises jobs on the same node; a complete copy is reused.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

from .config import ROOT, load_config

MANIFEST = ROOT / "models" / "MANIFEST_staged.json"
MARKER = ".jpt_verified.json"


def stage_root() -> Path:
    return Path(os.environ.get("JPT_STAGE") or f"/local/jpt-stage-{os.environ.get('USER', 'user')}")


def stage_dir(repo: str, revision: str) -> Path:
    """Same rule as Config::checkpoint_path in harness/src/config.rs."""
    return stage_root() / f"{repo.replace('/', '__')}@{revision[:12]}"


def staged_entries(cfg: dict, models=None, precisions=None):
    g = cfg["grid"]
    for m in models or g["models"]:
        for p in precisions or g["precisions"]:
            st = (cfg["models"][m].get("stage") or {}).get(p)
            if st:
                yield m, p, st["repo"], st["revision"]


def write_manifest(cfg: dict):
    from huggingface_hub import HfApi

    api = HfApi()
    out = {}
    for m, spec in cfg["models"].items():
        for p, st in (spec.get("stage") or {}).items():
            info = api.model_info(st["repo"], revision=st["revision"], files_metadata=True)
            files = {s.rfilename: {"bytes": s.size, "lfs_sha256": s.lfs.sha256 if s.lfs else None, "git_oid": s.blob_id}
                     for s in info.siblings}
            out[f"{st['repo']}@{st['revision']}"] = {"model": m, "precision": p, "files": files,
                                                     "total_gb": round(sum(f["bytes"] or 0 for f in files.values()) / 1e9, 2)}
    MANIFEST.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(f"{k}: {len(v['files'])} files, {v['total_gb']} GB")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def stage(repo: str, revision: str) -> Path:
    want = json.loads(MANIFEST.read_text())[f"{repo}@{revision}"]
    d = stage_dir(repo, revision)
    if (d / MARKER).exists():
        print(f"have {d}")
        return d
    d.parent.mkdir(parents=True, exist_ok=True)
    with open(d.parent / f"{d.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # another job on this node may be staging the same copy
        if (d / MARKER).exists():
            print(f"have {d} (staged by another job)")
            return d
        need = want["total_gb"] * 1e9
        free = shutil.disk_usage(d.parent).free
        if free < need * 1.05:
            sys.exit(f"not enough node-local disk for {repo}: {free / 1e9:.0f} GB free, {need / 1e9:.0f} GB needed")
        from huggingface_hub import snapshot_download

        t0 = time.time()
        snapshot_download(repo, revision=revision, local_dir=d, max_workers=8)
        shutil.rmtree(d / ".cache", ignore_errors=True)
        got = {}
        for name, f in want["files"].items():
            p = d / name
            if not p.exists() or p.stat().st_size != f["bytes"]:
                sys.exit(f"{repo}: {name} missing or wrong size")
            if f["lfs_sha256"]:
                h = sha256(p)
                if h != f["lfs_sha256"]:
                    sys.exit(f"{repo}: {name} SHA-256 mismatch")
                got[name] = h
        (d / MARKER).write_text(json.dumps({"repo": repo, "revision": revision, "sha256": got,
                                            "minutes": round((time.time() - t0) / 60, 1)}, indent=1))
        print(f"staged {d} ({want['total_gb']} GB, {len(got)} weight files verified, {(time.time() - t0) / 60:.1f} min)")
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--precisions", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.manifest:
        write_manifest(cfg)
        return
    for _, _, repo, rev in staged_entries(cfg, a.models, a.precisions):
        stage(repo, rev)


if __name__ == "__main__":
    main()

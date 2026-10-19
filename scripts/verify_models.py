"""SHA-256 of every downloaded weight file vs. the hub's LFS hash; writes models/MANIFEST.json.

    python3 scripts/verify_models.py                  # all models
    python3 scripts/verify_models.py qwen3-30b-a3b    # only these; other entries are kept as they are
"""
import hashlib, json, pathlib, sys, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = {
    "granite-3.3-8b-instruct": ("ibm-granite/granite-3.3-8b-instruct", "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b", None),
    # mirror; official repo id recorded for identity
    "meta-llama-3-8b": ("NousResearch/Meta-Llama-3-8B", "315b20096dc791d381d514deb5f8bd9c8d6d3061", "meta-llama/Meta-Llama-3-8B"),
    # E11 MoE (30.5B total, 3.3B active); not gated
    "qwen3-30b-a3b": ("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", None),
}
ONLY = sys.argv[1:]

def tree(repo, rev):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/{rev}", timeout=60) as r:
        return {x["path"]: x for x in json.load(r)}

MANIFEST = ROOT / "models" / "MANIFEST.json"
manifest = json.loads(MANIFEST.read_text()) if ONLY and MANIFEST.exists() else {}
ok = True
for key, (repo, rev, official) in MODELS.items():
    if ONLY and key not in ONLY:
        continue
    t = tree(repo, rev)
    files = {}
    for p in sorted((ROOT / "models" / key).glob("*")):
        if p.is_dir():
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        entry = t.get(p.name, {})
        want = (entry.get("lfs") or {}).get("oid")
        match = None if want is None else (want == h.hexdigest())
        ok &= match is not False
        files[p.name] = {"sha256": h.hexdigest(), "bytes": p.stat().st_size, "lfs_sha256_match": match,
                         "git_oid": entry.get("oid")}
        print(f"{key}/{p.name}: {'OK' if match else ('no-lfs' if match is None else 'MISMATCH')}")
    rec = {"repo": repo, "revision": rev, "files": files}
    if official:
        ot = tree(official, "main")
        rec["official_repo"] = official
        # weights, config and tokenizer only (the README differs by 5 bytes)
        rec["official_git_oids_equal"] = all(ot.get(n, {}).get("oid") == f["git_oid"] for n, f in files.items()
                                             if n.endswith((".safetensors", ".json")))
        ok &= rec["official_git_oids_equal"]
    manifest[key] = rec
MANIFEST.write_text(json.dumps(manifest, indent=1))
print("ALL OK" if ok else "VERIFICATION FAILED")
sys.exit(0 if ok else 1)

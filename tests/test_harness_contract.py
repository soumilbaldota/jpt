"""Contract between the Rust harness and the Python analysis: run the Rust binary in
--mock mode (no GPU, no vLLM), then analyse its raw JSON with jpt.analyze."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from jpt import analyze

ROOT = Path(__file__).resolve().parents[1]
JPT = ROOT / "harness" / "target" / "release" / "jpt"


@pytest.mark.skipif(not JPT.exists(), reason="build the harness first: cargo build --release")
def test_mock_grid_resume_and_analysis(tmp_path):
    cmd = [str(JPT), "grid", "--config", "configs/smoke.yaml", "--mock", "--gpu", "l4", "--out", str(tmp_path),
           "--models", "granite-3.3-8b", "--precisions", "bf16", "int4", "--batches", "1", "4"]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    raws = sorted((tmp_path / "raw").glob("l4__*.json"))
    assert len(raws) == 2 * 2 * 2 * 2  # precisions x batches x phases x reps
    rec = json.loads(raws[0].read_text())
    for k in ["spec", "energy", "idle", "result", "vllm_metrics", "timeline", "requests", "provenance", "server"]:
        assert k in rec
    r = rec["result"]
    assert r["output_tokens"] > 0 and r["j_per_output_token"] > 0 and r["all_requests_ok"]
    assert rec["energy"]["trace_vs_counter"] < 0.05
    assert (tmp_path / "traces" / f"{rec['spec']['run_id']}.csv.gz").exists()
    mtimes = {p.name: p.stat().st_mtime for p in raws}
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)  # resume: nothing re-runs
    assert {p.name: p.stat().st_mtime for p in sorted((tmp_path / "raw").glob("l4__*.json"))} == mtimes
    analyze.main(["--results", str(tmp_path)])
    assert (tmp_path / "analysis" / "report.md").exists()
    assert (tmp_path / "analysis" / "figures" / "j_per_token_vs_batch.png").exists()
    runs = (tmp_path / "analysis" / "runs.csv").read_text()
    assert "j_per_output_token" in runs

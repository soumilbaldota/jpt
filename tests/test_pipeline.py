"""End-to-end with the mock backend/meter: grid -> raw JSON -> analysis."""
import json

from jpt import analyze, grid
from jpt.config import enumerate_runs, load_config
from jpt.grid import plan_batches
from jpt.server import max_batch_that_fits, parse_capacity, parse_prometheus


def test_enumerate_full_grid():
    cfg = load_config("configs/experiment.yaml")
    runs = enumerate_runs(cfg, "l4")
    assert len(runs) == 2 * 3 * 5 * 2 * 3
    assert len({r.run_id for r in runs}) == len(runs)
    assert all(r.output_len == 1 for r in runs if r.phase == "prefill")


def test_capacity_parsing_and_planning():
    log = "INFO GPU KV cache size: 19,712 tokens\nINFO Maximum concurrency for 2,176 tokens per request: 9.06x"
    cap = parse_capacity(log)
    assert cap["kv_cache_tokens"] == 19712 and cap["max_concurrency"] == 9.06
    fit = max_batch_that_fits(cap, 2048)
    assert fit == 9
    cfg = load_config("configs/experiment.yaml")
    assert plan_batches(cfg, [1, 4, 16, 28, 64], fit) == ([1, 4, 9], [16, 28, 64])


def test_prometheus():
    m = parse_prometheus('# HELP x\nvllm:num_requests_running{model_name="a"} 3.0\n'
                         'vllm:num_requests_running{model_name="b"} 1.0\n')
    assert m["vllm:num_requests_running"] == 4.0


def test_mock_grid_and_analysis(tmp_path):
    rc = grid.main(["--config", "configs/smoke.yaml", "--gpu", "l4", "--mock", "--out", str(tmp_path),
                    "--models", "granite-3.3-8b", "--precisions", "bf16", "int4", "--batches", "1", "4"])
    assert rc == 0
    raws = sorted((tmp_path / "raw").glob("l4__*.json"))
    assert len(raws) == 2 * 2 * 2 * 2  # precisions x batches x phases x reps
    rec = json.loads(raws[0].read_text())
    r = rec["result"]
    assert r["output_tokens"] > 0 and r["j_per_output_token"] > 0
    assert rec["energy"]["trace_vs_counter"] < 0.05
    assert (tmp_path / "traces" / f"{rec['spec']['run_id']}.csv.gz").exists()
    # resume: nothing re-runs
    grid.main(["--config", "configs/smoke.yaml", "--gpu", "l4", "--mock", "--out", str(tmp_path),
               "--models", "granite-3.3-8b", "--precisions", "bf16", "int4", "--batches", "1", "4"])
    assert len(sorted((tmp_path / "raw").glob("l4__*.json"))) == len(raws)
    analyze.main(["--results", str(tmp_path)])
    assert (tmp_path / "analysis" / "report.md").exists()
    assert (tmp_path / "analysis" / "figures" / "j_per_token_vs_batch.png").exists()

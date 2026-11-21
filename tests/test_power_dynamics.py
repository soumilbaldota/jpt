import math

import numpy as np
import pandas as pd

from jpt.power_dynamics import bin_means, run_metrics


def _run(phase="decode", square=False):
    """Idle 50 W for 15 s, warmup from -1 s, window [0, 100) at 250 W (or a 1 s square wave
    150/350 W), then 5 s cooldown at 70 W; 100 ms samples; 300 W limit."""
    t = np.round(np.arange(-16.0, 105.0, 0.1), 4)
    p = np.where(t < -1.0, 50.0, 250.0)
    if square:
        p = np.where((t >= 0) & (t < 100), np.where(np.floor(t) % 2 == 0, 150.0, 350.0), p)
    p = np.where(t >= 100.0, 70.0, p)
    tr = pd.DataFrame({"t": t, "power_w": p, "power_instant_w": p})
    d = {"timeline": {"idle": [-16.0, -1.0], "warmup": [-1.0, 0.0], "run": [0.0, 100.0]},
         "provenance": {"gpu_info": {"power_limit_w": 300.0}},
         "idle": {"mean_power_w": 50.0}, "energy": {"mean_power_w": 250.0},
         "measurement_cfg": {"cooldown_s": 5.0}, "spec": {"phase": phase}}
    return d, tr


def test_steps_and_times():
    m = run_metrics(*_run())
    assert m["power_col"] == "power_instant_w" and m["tdp_w"] == 300.0
    assert math.isclose(m["step_on_w"], 200.0) and math.isclose(m["step_off_w"], 180.0)
    assert m["rise_s"] < 0.15 and m["fall_s"] < 0.15 and m["settle_s"] < 0.15
    assert math.isclose(m["post_over_pre"], 70.0 / 50.0)
    assert m["cv_1s"] < 1e-9 and math.isclose(m["par_1s"], 1.0) and m["dp_1s_max_w"] < 1e-9
    assert m["n_bins"] == 100


def test_square_wave_swing_on_1s_bins():
    m = run_metrics(*_run(square=True))
    assert math.isclose(m["dp_1s_max_w"], 200.0)
    assert math.isclose(m["p1_max_w"], 350.0) and math.isclose(m["p1_min_w"], 150.0)
    assert math.isclose(m["par_1s"], 350.0 / 250.0)


def test_open_loop_has_no_fall():
    m = run_metrics(*_run(phase="open"))
    assert math.isnan(m["fall_s"]) and math.isnan(m["post_over_pre"])
    assert m["rise_s"] < 0.15


def test_bin_means_whole_bins_only():
    t = np.arange(0, 2.55, 0.1)
    assert len(bin_means(t, np.ones_like(t), 0.0, 2.5)) == 2


def test_two_stage_drop():
    d, tr = _run()
    tr.loc[(tr.t >= 100.0) & (tr.t < 102.0), ["power_w", "power_instant_w"]] = 100.0  # plateau before the floor
    m = run_metrics(d, tr)
    assert m["fall_s"] < 0.15 and 1.9 < m["settle_s"] < 2.1


def test_tpot_table_and_rank_correlation():
    from jpt.power_dynamics import tpot_table

    rows = [{"exp": "grid", "gpu": "g", "model": "m", "precision": "bf16", "phase": ph, "batch": b, "load": np.nan,
             "tpot_p50_s": 0.01 * (k + 1), "tpot_p90_s": 0.012 * (k + 1), "cv_1s": 0.01 * (k + 1),
             "dp_1s_max_w": 30.0 - 5 * k, "tdp_w": 300.0, "mean_w": 250.0, "n_reps": 3}
            for ph in ("decode", "prefill") for k, b in enumerate([1, 4, 16, 28, 64])]
    tt, rho = tpot_table(pd.DataFrame(rows))
    assert len(tt) == 5 and set(tt.source) == {"closed"}  # prefill cells have no time between output tokens
    assert math.isclose(tt.tpot_p50_ms.iloc[0], 10.0) and math.isclose(tt.dp_1s_pct_tdp.iloc[0], 10.0)
    r = rho.iloc[0]
    assert math.isclose(r.spearman_tpot_cv, 1.0) and math.isclose(r.spearman_tpot_dp, -1.0)

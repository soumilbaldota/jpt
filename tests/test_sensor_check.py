import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from jpt.sensor_check import Load, analyze_step_response


def _make_fake_load(op_sleep_s: float = 0.002, pipeline_depth: int = 4):
    """Construct a Load instance backed by a fake CUDA runtime (no GPU needed)."""
    stats = {"mm": 0, "full_sync": 0, "event_sync": 0, "in_flight": 0, "max_in_flight": 0}

    class FakeEvent:
        def __init__(self, enable_timing=False):
            self.recorded = False

        def record(self):
            self.recorded = True

        def synchronize(self):
            stats["event_sync"] += 1
            stats["in_flight"] = max(0, stats["in_flight"] - 1)
            time.sleep(op_sleep_s)

    def full_sync():
        stats["full_sync"] += 1
        if stats["in_flight"] > 0:
            time.sleep(op_sleep_s * stats["in_flight"])
            stats["in_flight"] = 0

    def fake_mm(a, b, out=None):
        stats["mm"] += 1
        stats["in_flight"] += 1
        stats["max_in_flight"] = max(stats["max_in_flight"], stats["in_flight"])

    fake_torch = SimpleNamespace(
        mm=fake_mm,
        cuda=SimpleNamespace(Event=FakeEvent, synchronize=full_sync),
    )
    load = object.__new__(Load)
    load.torch = fake_torch
    load.pipeline_depth = pipeline_depth
    load.a = load.b = load.c = None
    load.mm_s = op_sleep_s
    return load, stats


def test_busy_pipelines_without_per_op_full_sync():
    load, stats = _make_fake_load(op_sleep_s=0.002, pipeline_depth=4)
    n = load.busy(0.05)
    assert n >= 10
    assert stats["mm"] == n
    # Only one final full synchronize() instead of syncing after every single matmul
    assert stats["full_sync"] == 1
    assert stats["event_sync"] > 0
    assert stats["max_in_flight"] == 4


def test_busy_clamps_depth_on_short_burst():
    load, stats = _make_fake_load(op_sleep_s=0.005, pipeline_depth=4)
    n = load.busy(0.005)
    assert n >= 1
    assert stats["max_in_flight"] == 1
    assert stats["full_sync"] == n


def test_square_tracks_achieved_duty_when_op_overshoots():
    # Single matmul takes 8 ms while target busy is 5 ms (50% of 10 ms) -> achieved_duty > 0.5
    load, _ = _make_fake_load(op_sleep_s=0.008, pipeline_depth=4)
    res = load.square(period=0.010, duration=0.06, duty=0.5)
    assert res["cycles"] >= 3
    assert res["n_matmul"] >= res["cycles"]
    assert 0.55 < res["achieved_duty"] <= 1.0


def test_analyze_step_response_uses_trace_plateaus():
    # Pre-step 55 W -> exponential rise (tau=0.4 s) to 280 W -> exponential fall (tau=0.4 s) to 60 W.
    # Deliberately pass stale test-#1 fallbacks (40 W / 305 W) that would make naive rise_90_s = NaN.
    t = np.linspace(-3.0, 12.0, 1501)
    t_on, t_off = 0.0, 6.0
    tau = 0.4
    p = np.where(
        t < t_on,
        55.0,
        np.where(
            t < t_off,
            55.0 + (280.0 - 55.0) * (1.0 - np.exp(-(t - t_on) / tau)),
            60.0 + (280.0 - 60.0) * np.exp(-(t - t_off) / tau),
        ),
    )
    out = analyze_step_response(t, p, t_on, t_off, fallback_idle=40.0, fallback_busy=305.0)
    assert math.isclose(out["step_idle_w"], 55.0, abs_tol=0.5)
    assert math.isclose(out["step_busy_w"], 280.0, abs_tol=0.5)
    assert math.isclose(out["step_post_idle_w"], 60.0, abs_tol=0.5)
    # 10% -> -tau*ln(0.9) ≈ 0.042 s; 90% -> -tau*ln(0.1) ≈ 0.921 s
    assert abs(out["rise_10_s"] - (-tau * math.log(0.9))) < 0.02
    assert abs(out["rise_90_s"] - (-tau * math.log(0.1))) < 0.02
    assert abs(out["fall_90_s"] - (-tau * math.log(0.9))) < 0.02
    assert abs(out["fall_10_s"] - (-tau * math.log(0.1))) < 0.02


def test_analyze_step_response_on_committed_sensor_traces():
    sensor_dir = Path(__file__).resolve().parents[1] / "results" / "sensor"
    traces = sorted(sensor_dir.glob("*/step_response.csv"))
    assert traces, "expected committed sensor step_response.csv files"
    for f in traces:
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        t_rel, pw = arr[:, 0], arr[:, 1]
        out = analyze_step_response(t_rel, pw, t_on=0.0, t_off=6.0)
        assert np.isfinite(out["rise_10_s"]) and np.isfinite(out["rise_90_s"])
        assert np.isfinite(out["fall_90_s"]) and np.isfinite(out["fall_10_s"])
        assert 0.0 <= out["rise_10_s"] < out["rise_90_s"] < 6.0
        assert 0.0 <= out["fall_90_s"] < out["fall_10_s"] < 6.0

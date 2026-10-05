"""Pure numeric helpers (no GPU dependencies), unit-tested in tests/."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def integrate_power(t: Sequence[float], p: Sequence[float], t0: float, t1: float) -> float:
    """Energy (J) over [t0, t1] from power samples (W) by the trapezoid rule.

    The trace is linearly interpolated at the window edges; outside the sampled
    range the nearest sample is held.
    """
    t = np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(t) == 0 or t1 <= t0:
        return float("nan")
    inside = (t > t0) & (t < t1)
    tt = np.concatenate([[t0], t[inside], [t1]])
    pp = np.concatenate([[np.interp(t0, t, p)], p[inside], [np.interp(t1, t, p)]])
    return float(np.sum((pp[1:] + pp[:-1]) * np.diff(tt)) / 2.0)


def rel_diff(a: float, b: float) -> float:
    """|a - b| / b."""
    if b == 0 or b is None or a is None or math.isnan(a) or math.isnan(b):
        return float("nan")
    return abs(a - b) / abs(b)


def pct(xs: Sequence[float], q: float) -> float:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return float(np.percentile(xs, q)) if xs else float("nan")


def mean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return float(np.mean(xs)) if xs else float("nan")


def time_weighted_concurrency(intervals: Sequence[tuple[float, float]], t0: float, t1: float) -> float:
    """Average number of in-flight requests over [t0, t1]."""
    if t1 <= t0:
        return float("nan")
    busy = sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in intervals)
    return busy / (t1 - t0)


def update_period(t: Sequence[float], v: Sequence[float]) -> float:
    """Median time between changes of a polled sensor value (s)."""
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    if len(t) < 3:
        return float("nan")
    change_t = t[1:][np.diff(v) != 0]
    if len(change_t) < 3:
        return float("nan")
    return float(np.median(np.diff(change_t)))

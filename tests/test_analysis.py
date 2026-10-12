import math

import pandas as pd

from jpt.analyze import factor_ratios, main_effects, shapley
from jpt.published import normalize_row


def _grid(gpu_f={"l4": 1.0, "a6000": 0.5}, prec_f={"bf16": 1.0, "int4": 0.4}, batch_f={1: 1.0, 16: 0.1}):
    rows = []
    for g, a in gpu_f.items():
        for p, b in prec_f.items():
            for n, c in batch_f.items():
                rows.append({"model": "m", "gpu": g, "precision": p, "batch": n, "J": 2.0 * a * b * c})
    return pd.DataFrame(rows)


def test_factor_ratios_multiplicative():
    fr = factor_ratios(_grid(), "J")
    for f, r in {"gpu": 2.0, "precision": 2.5, "batch": 10.0}.items():
        assert all(math.isclose(x, r) for x in fr[fr.factor == f].ratio_worst_over_best)


def test_shapley_recovers_separable_factors():
    sh = shapley(_grid(gpu_f={"a6000": 1.0, "l40s": 0.5}), "J", baseline=("a6000", "bf16", 1))
    row = sh.iloc[0]
    assert math.isclose(row.gpu_factor, 2.0) and math.isclose(row.precision_factor, 2.5)
    assert math.isclose(row.batch_factor, 10.0) and math.isclose(row.total_ratio, 50.0)


def test_main_effects_perfect_fit():
    _, r2 = main_effects(_grid(), "J")
    assert r2 > 0.999


def test_normalization():
    assert normalize_row({"reported_value": "4", "reported_unit": "tokens/J"})[0] == 0.25
    assert normalize_row({"reported_value": "250", "reported_unit": "mJ/token"})[0] == 0.25
    assert normalize_row({"reported_power_w": "100", "reported_tok_per_s": "400"})[0] == 0.25
    assert normalize_row({"reported_value": "0.24", "reported_unit": "Wh/query"})[0] is None

import math

import numpy as np
import pandas as pd

from jpt.analyze import (
    anova_interactions,
    compute_validity,
    decode_split,
    edp_summary,
    factor_ratios,
    main_effects,
    shapley,
    shapley_baseline_sensitivity,
)
from jpt.published import closest_cell, normalize_row


def _grid(gpu_f={"l4": 1.0, "a6000": 0.5}, prec_f={"bf16": 1.0, "int4": 0.4}, batch_f={1: 1.0, 16: 0.1},
          cv=None, n_reps=None):
    rows = []
    for g, a in gpu_f.items():
        for p, b in prec_f.items():
            for n, c in batch_f.items():
                row = {"model": "m", "gpu": g, "precision": p, "batch": n, "J": 2.0 * a * b * c}
                if cv is not None:
                    row["J_cv"] = cv
                    row["J_std"] = row["J"] * cv
                if n_reps is not None:
                    row["n_reps"] = n_reps
                rows.append(row)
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


def test_factor_ratios_sem_and_ci():
    fr = factor_ratios(_grid(cv=0.02, n_reps=4), "J")
    for r in fr.itertuples():
        expected_unc = math.hypot(0.02, 0.02)
        expected_se = expected_unc / math.sqrt(4)
        assert math.isclose(r.ratio_rel_uncertainty, expected_unc, rel_tol=1e-9)
        assert math.isclose(r.ratio_rel_se, expected_se, rel_tol=1e-9)
        assert r.ratio_ci95_low < r.ratio_worst_over_best < r.ratio_ci95_high


def test_shapley_bootstrap_and_sensitivity():
    df = _grid(gpu_f={"a6000": 1.0, "l40s": 0.8}, prec_f={"bf16": 1.0, "int4": 0.4},
               batch_f={1: 1.0, 16: 0.1}, cv=0.01, n_reps=3)
    sh_mc = shapley(df, "J", baseline=("a6000", "bf16", 1), n_boot=500, seed=42)
    row = sh_mc.iloc[0]
    for f in ["gpu", "precision", "batch"]:
        assert row[f"{f}_share_ci95_low"] < row[f"{f}_share_of_log"] < row[f"{f}_share_ci95_high"]
        assert row[f"{f}_factor_ci95_low"] < row[f"{f}_factor"] < row[f"{f}_factor_ci95_high"]
        assert row[f"{f}_share_se"] > 0

    # Nonparametric bootstrap over raw repetitions
    rng = np.random.default_rng(7)
    raw_rows = []
    for r in df.itertuples():
        for rep in range(3):
            raw_rows.append({"model": r.model, "gpu": r.gpu, "precision": r.precision, "batch": r.batch,
                             "phase": "decode", "valid": True,
                             "j_per_output_token": r.J * (1.0 + rng.normal(0.0, 0.01))})
    sh_np = shapley(df, "J", baseline=("a6000", "bf16", 1), n_boot=500, seed=42,
                    runs=pd.DataFrame(raw_rows), run_metric="j_per_output_token")
    assert sh_np.iloc[0]["batch_share_ci95_low"] < sh_np.iloc[0]["batch_share_ci95_high"]

    sens = shapley_baseline_sensitivity(df, "J")
    assert not sens.empty
    assert (sens["batch_share_median"] > sens["precision_share_median"]).all()


def test_decode_split_propagates_se():
    summ = pd.DataFrame([
        {"gpu": "a6000", "model": "m", "precision": "bf16", "phase": "decode", "batch": 4,
         "j_per_output_token_mean": 2.0, "energy_j_mean": 4000.0, "energy_j_std": 40.0,
         "n_requests_mean": 2.0, "n_requests_std": 0.0, "output_tokens_mean": 2000.0,
         "j_per_request_mean": 2000.0, "j_per_request_std": 20.0, "n_reps": 4},
        {"gpu": "a6000", "model": "m", "precision": "bf16", "phase": "prefill", "batch": 4,
         "j_per_output_token_mean": 200.0, "energy_j_mean": 2000.0, "energy_j_std": 20.0,
         "n_requests_mean": 10.0, "n_requests_std": 0.0, "output_tokens_mean": 10.0,
         "j_per_request_mean": 200.0, "j_per_request_std": 10.0, "n_reps": 4},
    ])
    sp = decode_split(summ)
    r = sp.iloc[0]
    assert math.isclose(r.prefill_share, 0.1)
    assert math.isclose(r.decode_only_j_per_output_token, 1.8)
    expected_se = math.hypot(40.0 / 2.0, 2.0 * (10.0 / 2.0)) / 2000.0
    assert math.isclose(r.decode_only_j_per_output_token_se, expected_se, rel_tol=1e-9)
    assert r.prefill_share_se > 0


def test_main_effects_numeric_batch_reference():
    # Without explicit numeric ordering, pd.get_dummies would drop "16" instead of "4".
    df = _grid(gpu_f={"a6000": 1.0, "l40s": 0.8}, prec_f={"bf16": 1.0, "int4": 0.4},
               batch_f={4: 1.0, 16: 0.25, 64: 0.1})
    me, r2 = main_effects(df, "J", batches=[4, 16, 64])
    assert r2 > 0.999
    assert me.attrs["reference_levels"]["batch"] == "4"
    assert me.attrs["reference_levels"]["gpu"] == "a6000"
    assert me.attrs["reference_levels"]["precision"] == "bf16"
    terms = dict(zip(me.term, me.multiplier_vs_reference))
    assert "batch_4" not in terms
    assert math.isclose(terms["batch_16"], 0.25, rel_tol=1e-6)
    assert math.isclose(terms["batch_64"], 0.1, rel_tol=1e-6)


def test_anova_interactions_detects_precision_batch():
    rows = []
    for m, mf in [("m1", 1.0), ("m2", 0.9)]:
        for g, gf in [("a6000", 1.0), ("l40s", 0.85)]:
            for p, pf in [("bf16", 1.0), ("fp8", 0.6), ("int4", 0.35)]:
                for b, bf in [(1, 1.0), (4, 0.28), (16, 0.08), (64, 0.03)]:
                    # Inject a precision x batch interaction: INT4 shrinks its advantage at large batch
                    inter = 1.6 if (p == "int4" and b >= 16) else 1.0
                    rows.append({"model": m, "gpu": g, "precision": p, "batch": b, "J": 5.0 * mf * gf * pf * bf * inter})
    df = pd.DataFrame(rows)
    anova_df, stats = anova_interactions(df, "J")
    assert stats["r2_interactions"] > stats["r2_main"]
    assert stats["r2_interactions"] > 0.999
    pb = anova_df[anova_df.term == "precision:batch"].iloc[0]
    gp = anova_df[anova_df.term == "gpu:precision"].iloc[0]
    assert pb["ss"] > 0.1
    assert gp["ss"] < 1e-10


def test_compute_validity_checks():
    df = pd.DataFrame([
        {"agreement_ok": True, "all_requests_ok": True, "short_run": False, "energy_source": "zeus",
         "zeus_vs_counter": 0.001, "vllm_preemptions": 0, "vllm_prefix_cache_hits": 0,
         "phase": "decode", "batch": 16, "effective_concurrency": 15.8},
        {"agreement_ok": True, "all_requests_ok": True, "short_run": False, "energy_source": "zeus",
         "zeus_vs_counter": 0.08, "vllm_preemptions": 0, "vllm_prefix_cache_hits": 0,
         "phase": "decode", "batch": 16, "effective_concurrency": 15.8},
        {"agreement_ok": True, "all_requests_ok": True, "short_run": False, "energy_source": "zeus",
         "zeus_vs_counter": 0.001, "vllm_preemptions": 2, "vllm_prefix_cache_hits": 0,
         "phase": "decode", "batch": 16, "effective_concurrency": 15.8},
        {"agreement_ok": True, "all_requests_ok": True, "short_run": False, "energy_source": "zeus",
         "zeus_vs_counter": 0.001, "vllm_preemptions": 0, "vllm_prefix_cache_hits": 5,
         "phase": "decode", "batch": 16, "effective_concurrency": 15.8},
        {"agreement_ok": True, "all_requests_ok": True, "short_run": False, "energy_source": "zeus",
         "zeus_vs_counter": 0.001, "vllm_preemptions": 0, "vllm_prefix_cache_hits": 0,
         "phase": "decode", "batch": 16, "effective_concurrency": 12.0},
        {"agreement_ok": True, "all_requests_ok": True, "short_run": False, "energy_source": "zeus",
         "zeus_vs_counter": 0.001, "vllm_preemptions": 0, "vllm_prefix_cache_hits": 0,
         "phase": "prefill", "batch": 16, "effective_concurrency": 8.0},
    ])
    v = compute_validity(df, tolerance=0.05)
    assert list(v["valid"]) == [True, False, False, False, False, True]


def test_edp_summary_separates_edp_and_energy_optima():
    summ = pd.DataFrame([
        {"gpu": "l40s", "model": "m", "precision": "int4", "phase": "decode", "batch": 16, "n_reps": 3,
         "j_per_output_token_mean": 0.22, "j_per_output_token_std": 0.002,
         "tpot_mean_s_mean": 0.012, "tpot_mean_s_std": 0.0001},
        {"gpu": "l40s", "model": "m", "precision": "int4", "phase": "decode", "batch": 64, "n_reps": 3,
         "j_per_output_token_mean": 0.14, "j_per_output_token_std": 0.002,
         "tpot_mean_s_mean": 0.030, "tpot_mean_s_std": 0.0002},
    ])
    edp = edp_summary(summ)
    best_edp = edp[edp.is_edp_best].iloc[0]
    best_e = edp[edp.is_energy_best].iloc[0]
    assert best_edp.batch == 16
    assert best_e.batch == 64
    assert math.isclose(best_edp.edp_j_s, 0.22 * 0.012, rel_tol=1e-9)
    assert best_edp.edp_j_s_se > 0


def test_published_closest_cell_matches_3b_over_8b():
    ours = pd.DataFrame([
        {"gpu": "l40s", "model": "granite-3.3-8b", "precision": "int4", "batch": 28,
         "j_per_output_token_mean": 0.19, "params_b": 8.17},
        {"gpu": "l40s", "model": "qwen2.5-3b", "precision": "int4", "batch": 28,
         "j_per_output_token_mean": 0.075, "params_b": 3.09},
    ])
    pub_3b = {"model": "3B (Granite-8B-Code-Base structure)", "params_b": "3.0",
              "weight_bits": "4.0", "kv_bits": "4.0", "batch": "28.0", "boundary": "card"}
    best, _ = closest_cell(pub_3b, ours)
    assert best.model == "qwen2.5-3b"

    pub_8b = {"model": "granite-3.3-8b-instruct", "params_b": "8.0",
              "weight_bits": "4.0", "kv_bits": "8.0", "batch": "28.0", "boundary": "server"}
    best8, _ = closest_cell(pub_8b, ours)
    assert best8.model == "granite-3.3-8b"

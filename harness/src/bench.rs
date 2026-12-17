//! One measured run = one RunSpec against an already-running server (proposal A.2):
//! idle (model loaded) -> one warmup wave at the run's concurrency -> measured
//! closed-loop window (>= min_duration, whole requests only) -> cooldown.
//! Writes results/raw/<run_id>.json (atomically) and results/traces/<run_id>.csv.gz.
//! The JSON schema is the one src/jpt/analyze.py reads.
//! Open-loop runs (E9): idle -> Poisson arrivals (warmup, fixed measured window, drain) -> cooldown.

use crate::client::{Backend, LoadParams, NoHooks, OpenParams, PromptPool, RequestRecord, WindowHooks, run_load, run_open,
                    tokens_in_window};
use crate::config::{Config, RunSpec};
use crate::meter::{Meter, Window};
use crate::metrics::{mean, pct, time_weighted_concurrency};
use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

struct EnergyHooks<'a> {
    meter: &'a mut Meter,
    w: Option<Window>,
}

impl WindowHooks for EnergyHooks<'_> {
    fn on_start(&mut self) -> f64 {
        let w = self.meter.begin("run");
        let t = w.t0;
        self.w = Some(w);
        t
    }
    fn on_end(&mut self) -> f64 {
        let w = self.w.as_mut().unwrap();
        self.meter.end(w);
        w.t1
    }
}

pub fn summarize_vllm_metrics(samples: &[(f64, BTreeMap<String, f64>)], t0: f64, t1: f64) -> Value {
    let inside: Vec<&(f64, BTreeMap<String, f64>)> = samples.iter().filter(|(t, _)| *t >= t0 && *t <= t1).collect();
    let mut out = Map::new();
    let Some(last) = inside.last() else { return Value::Object(out) };
    let first_present = |names: &[&str]| names.iter().find(|n| last.1.contains_key(**n)).map(|s| s.to_string());
    for (label, names) in [("running", &["vllm:num_requests_running"][..]),
                           ("waiting", &["vllm:num_requests_waiting"][..]),
                           ("kv_usage", &["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"][..])] {
        if let Some(n) = first_present(names) {
            let vals: Vec<f64> = inside.iter().filter_map(|(_, m)| m.get(&n).copied()).collect();
            out.insert(format!("{label}_mean"), mean(&vals).into());
            out.insert(format!("{label}_max"), vals.iter().cloned().fold(f64::NAN, f64::max).into());
        }
    }
    for (label, names) in [("preemptions", &["vllm:num_preemptions_total", "vllm:num_preemptions"][..]),
                           ("prefix_cache_hits", &["vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"][..])] {
        if let Some(n) = first_present(names) {
            let a = inside[0].1.get(&n).copied().unwrap_or(0.0);
            out.insert(label.into(), (last.1[&n] - a).into());
        }
    }
    Value::Object(out)
}

/// NaN/inf -> null, recursively (JSON has no NaN; analyze.py reads null as NaN).
pub fn clean(v: Value) -> Value {
    match v {
        Value::Number(n) if n.as_f64().is_some_and(|x| !x.is_finite()) => Value::Null,
        Value::Array(a) => Value::Array(a.into_iter().map(clean).collect()),
        Value::Object(o) => Value::Object(o.into_iter().map(|(k, v)| (k, clean(v))).collect()),
        x => x,
    }
}

pub fn write_json_atomic(path: &Path, v: &Value) -> Result<()> {
    std::fs::create_dir_all(path.parent().unwrap())?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(v)?)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}

fn f(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or(f64::NAN)
}

pub async fn run_one<B: Backend>(spec: &RunSpec, cfg: &Config, backend: &B, meter: &mut Meter, pool: &PromptPool,
                                 context: &Value, out_dir: &Path) -> Result<Value> {
    let m = &cfg.measurement;
    meter.reset_trace();
    let started_at = chrono::Local::now().to_rfc3339();
    let mut timeline = Map::new();

    // 1) wait for thermal/P-state settle (if configured), then measure idle power
    let settle = meter.wait_until_settled(m.idle_settle_window_s, m.idle_settle_band_w, m.idle_settle_max_s).await;
    let mut w_idle = meter.begin("idle");
    tokio::time::sleep(Duration::from_secs_f64(m.idle_s)).await;
    meter.end(&mut w_idle);
    let idle = meter.summarize(&w_idle);

    // 2) one unmeasured warmup wave at the same concurrency
    let warm_tokens = if spec.phase == "prefill" { 1 } else { m.warmup_output_len.min(spec.output_len) };
    let warm = LoadParams { concurrency: spec.batch as usize, max_tokens: warm_tokens, min_duration_s: 0.0,
                            min_waves: 1, max_waves: 1, fixed_waves: Some(1), scrape_interval_s: 1.0,
                            stagger_s: 0.0, steady_state: false };
    let wr = run_load(backend, pool, &warm, &mut NoHooks).await?;
    let warm_durs: Vec<f64> = wr.records.iter().filter_map(|r| r.t_last.map(|t| t - r.t_send)).collect();
    let warm_req_s = mean(&warm_durs);
    let stagger_s = if spec.batch > 1 && m.stagger_fraction > 0.0 && warm_req_s.is_finite() {
        (warm_req_s * m.stagger_fraction).min(m.min_duration_s * 0.25)
    } else {
        0.0
    };

    // 3) measured window
    let lp = LoadParams { concurrency: spec.batch as usize, max_tokens: spec.output_len,
                          min_duration_s: m.min_duration_s, min_waves: m.min_waves, max_waves: m.max_waves,
                          fixed_waves: None, scrape_interval_s: 1.0, stagger_s,
                          steady_state: m.steady_state_window };
    let mut hooks = EnergyHooks { meter, w: None };
    let lr = run_load(backend, pool, &lp, &mut hooks).await?;
    let w = hooks.w.take().unwrap();
    let meter = hooks.meter;
    let energy = meter.summarize(&w);
    let (ts, te) = (lr.t_start, lr.t_end);
    tokio::time::sleep(Duration::from_secs_f64(m.cooldown_s)).await;
    for (k, (a, b)) in [("idle", (w_idle.t0, w_idle.t1)), ("warmup", (wr.t_start, wr.t_end)), ("run", (ts, te))] {
        timeline.insert(k.into(), json!([a - ts, b - ts]));
    }

    // 4) metrics
    let recs = &lr.records;
    let (out_tok, in_tok, n, all_ok, token_times_exact, chunk_token_mismatches, lat_recs):
        (u64, u64, f64, bool, bool, usize, Vec<&RequestRecord>) = if m.steady_state_window {
        let (ot, it) = tokens_in_window(recs, ts, te);
        let overlapping: Vec<&RequestRecord> = recs.iter()
            .filter(|r| r.t_send <= te && r.t_last.map_or(true, |t| t >= ts))
            .collect();
        let mismatches = overlapping.iter().filter(|r| !r.token_times_exact()).count();
        let exact = mismatches == 0;
        let eq_req = ot as f64 / spec.output_len.max(1) as f64;
        let ok = overlapping.iter().all(|r| r.ok) && exact;
        (ot, it, eq_req, ok, exact, mismatches, overlapping)
    } else {
        let ot: u64 = recs.iter().map(|r| r.output_tokens).sum();
        let it: u64 = recs.iter().map(|r| r.prompt_tokens).sum();
        let mismatches = recs.iter().filter(|r| !r.token_times_exact()).count();
        (ot, it, recs.len() as f64, recs.iter().all(|r| r.ok), mismatches == 0, mismatches, recs.iter().collect())
    };
    let dur = f(&energy, "duration_s");
    let e = f(&energy, "energy_j");
    let p_idle = f(&idle, "mean_power_w");
    let e_active = e - p_idle * dur;
    let ttft: Vec<f64> = lat_recs.iter().filter_map(|r| r.ttft()).collect();
    let tpot: Vec<f64> = lat_recs.iter().filter_map(|r| r.tpot()).collect();
    let tvc = f(&energy, "trace_vs_counter");
    let result = json!({
        "n_requests": recs.len(),
        "waves": recs.iter().map(|r| r.seq).max().map(|x| x + 1),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "steady_state_window": m.steady_state_window,
        "stagger_s": stagger_s,
        "token_times_exact": token_times_exact,
        "chunk_token_mismatches": chunk_token_mismatches,
        "all_requests_ok": all_ok,
        "idle_power_w": p_idle,
        "idle_trace_vs_counter": f(&idle, "trace_vs_counter"),
        "energy_idle_sub_j": e_active,
        "j_per_output_token": e / out_tok as f64,
        "j_per_output_token_idle_sub": e_active / out_tok as f64,
        "j_per_request": e / n,
        "j_per_request_idle_sub": e_active / n,
        "j_per_input_token": e / in_tok as f64,
        "output_tok_per_s": out_tok as f64 / dur,
        "total_tok_per_s": (out_tok + in_tok) as f64 / dur,
        "tok_per_j": out_tok as f64 / e,
        "ttft_mean_s": mean(&ttft), "ttft_p50_s": pct(&ttft, 50.0), "ttft_p90_s": pct(&ttft, 90.0),
        "tpot_mean_s": mean(&tpot), "tpot_p50_s": pct(&tpot, 50.0), "tpot_p90_s": pct(&tpot, 90.0),
        "effective_concurrency": time_weighted_concurrency(
            &recs.iter().map(|r| (r.t_send, r.t_last.unwrap_or(r.t_send))).collect::<Vec<_>>(), ts, te),
        "agreement_ok": tvc.is_finite() && tvc <= m.agreement_tolerance,
        "short_run": dur < if m.steady_state_window { 0.95 * m.min_duration_s } else { m.min_duration_s },
    });
    let mut rec = json!({
        "spec": spec.to_json(),
        "started_at": started_at,
        "config_file": cfg.path,
        "measurement_cfg": m,
        "energy": energy,
        "idle": idle,
        "idle_settle": settle,
        "result": result,
        "vllm_metrics": summarize_vllm_metrics(&lr.metric_samples, ts, te),
        "timeline": timeline,
        "requests": recs.iter().map(|r| {
            let mut v = serde_json::to_value(r).unwrap();
            for k in ["t_send", "t_first", "t_last"] {
                if let Some(x) = v[k].as_f64() { v[k] = (x - ts).into(); }
            }
            v
        }).collect::<Vec<_>>(),
    });
    for (k, v) in context.as_object().cloned().unwrap_or_default() {
        rec[k] = v;
    }
    let rec = clean(rec);
    // trace first: a JSON file is the "run finished" marker for resumption
    meter.save_trace(&out_dir.join("traces").join(format!("{}.csv.gz", spec.run_id())), ts)?;
    write_json_atomic(&out_dir.join("raw").join(format!("{}.json", spec.run_id())), &rec)?;
    Ok(rec)
}

fn request_json(recs: &[RequestRecord], ts: f64) -> Vec<Value> {
    recs.iter().map(|r| {
        let mut v = serde_json::to_value(r).unwrap();
        for k in ["t_send", "t_first", "t_last"] {
            if let Some(x) = v[k].as_f64() { v[k] = (x - ts).into(); }
        }
        v
    }).collect()
}

/// One open-loop run at `spec.rate_rps`. J/output-token = window energy / tokens emitted in
/// the window (by token timestamps); latency statistics are over requests that arrived in it.
pub async fn run_open_one<B: Backend>(spec: &RunSpec, cfg: &Config, backend: &B, meter: &mut Meter, pool: &PromptPool,
                                      context: &Value, out_dir: &Path) -> Result<Value> {
    let m = &cfg.measurement;
    let o = cfg.openloop.as_ref().context("open-loop run without an openloop config")?;
    let rate = spec.rate_rps.context("open-loop spec without a rate")?;
    meter.reset_trace();
    let started_at = chrono::Local::now().to_rfc3339();
    let mut timeline = Map::new();

    let settle = meter.wait_until_settled(m.idle_settle_window_s, m.idle_settle_band_w, m.idle_settle_max_s).await;
    let mut w_idle = meter.begin("idle");
    tokio::time::sleep(Duration::from_secs_f64(m.idle_s)).await;
    meter.end(&mut w_idle);
    let idle = meter.summarize(&w_idle);

    // seed fixed by (workload seed, rep, load): the same arrival times on every GPU
    let seed = cfg.workload.seed ^ (0x0b5e_0000_0000 + spec.rep as u64 * 100_000 + (spec.load.unwrap_or(0.0) * 1e4).round() as u64);
    let op = OpenParams { rate_rps: rate, max_tokens: spec.output_len, warmup_s: o.warmup_s, window_s: o.window_for(rate),
                          max_drain_s: o.max_drain_s, seed, scrape_interval_s: 1.0 };
    let mut hooks = EnergyHooks { meter, w: None };
    let lr = run_open(backend, pool, &op, &mut hooks).await?;
    let w = hooks.w.take().context("measured window never opened")?;
    let meter = hooks.meter;
    let energy = meter.summarize(&w);
    let (ts, te) = (lr.t_start, lr.t_end);
    tokio::time::sleep(Duration::from_secs_f64(m.cooldown_s)).await;
    for (k, (a, b)) in [("idle", (w_idle.t0, w_idle.t1)), ("warmup", (lr.t_arrivals, ts)), ("run", (ts, te)),
                        ("drain", (te, lr.t_drained))] {
        timeline.insert(k.into(), json!([a - ts, b - ts]));
    }

    let recs = &lr.records;
    let (out_tok, in_tok) = tokens_in_window(recs, ts, te);
    let win: Vec<&RequestRecord> = recs.iter().filter(|r| r.t_send >= ts && r.t_send <= te).collect();
    let overlapping: Vec<&RequestRecord> = recs.iter()
        .filter(|r| r.t_send <= te && r.t_last.map_or(true, |t| t >= ts))
        .collect();
    let chunk_token_mismatches = overlapping.iter().filter(|r| !r.token_times_exact()).count();
    let token_times_exact = chunk_token_mismatches == 0;
    let dur = f(&energy, "duration_s");
    let e = f(&energy, "energy_j");
    let p_idle = f(&idle, "mean_power_w");
    let e_active = e - p_idle * dur;
    let ttft: Vec<f64> = win.iter().filter_map(|r| r.ttft()).collect();
    let tpot: Vec<f64> = win.iter().filter_map(|r| r.tpot()).collect();
    let e2e: Vec<f64> = win.iter().filter_map(|r| r.t_last.map(|t| t - r.t_send)).collect();
    let tvc = f(&energy, "trace_vs_counter");
    let result = json!({
        "n_requests": win.len(),
        "n_requests_total": recs.len(),
        "n_aborted_after_window": lr.aborted,
        "drain_timeout": lr.drain_timeout,
        "drain_s": lr.t_drained - te,
        "offered_rps": rate,
        "arrived_rps": win.len() as f64 / dur,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "token_times_exact": token_times_exact,
        "chunk_token_mismatches": chunk_token_mismatches,
        "all_requests_ok": win.iter().all(|r| r.ok) && !lr.drain_timeout && token_times_exact,
        "idle_power_w": p_idle,
        "idle_trace_vs_counter": f(&idle, "trace_vs_counter"),
        "energy_idle_sub_j": e_active,
        "j_per_output_token": e / out_tok as f64,
        "j_per_output_token_idle_sub": e_active / out_tok as f64,
        "j_per_request": e / win.len() as f64,
        "j_per_input_token": e / in_tok as f64,
        "output_tok_per_s": out_tok as f64 / dur,
        "total_tok_per_s": (out_tok + in_tok) as f64 / dur,
        "tok_per_j": out_tok as f64 / e,
        "ttft_mean_s": mean(&ttft), "ttft_p50_s": pct(&ttft, 50.0), "ttft_p90_s": pct(&ttft, 90.0), "ttft_p99_s": pct(&ttft, 99.0),
        "tpot_mean_s": mean(&tpot), "tpot_p50_s": pct(&tpot, 50.0), "tpot_p90_s": pct(&tpot, 90.0), "tpot_p99_s": pct(&tpot, 99.0),
        "e2e_p50_s": pct(&e2e, 50.0), "e2e_p90_s": pct(&e2e, 90.0),
        "effective_concurrency": time_weighted_concurrency(
            &recs.iter().map(|r| (r.t_send, r.t_last.unwrap_or(r.t_send))).collect::<Vec<_>>(), ts, te),
        "agreement_ok": tvc.is_finite() && tvc <= m.agreement_tolerance,
        "short_run": dur < 0.95 * o.window_for(rate),
        "seed": seed,
    });
    let mut rec = json!({
        "spec": spec.to_json(),
        "started_at": started_at,
        "config_file": cfg.path,
        "measurement_cfg": m,
        "openloop_cfg": o,
        "energy": energy,
        "idle": idle,
        "idle_settle": settle,
        "result": result,
        "vllm_metrics": summarize_vllm_metrics(&lr.metric_samples, ts, te),
        "timeline": timeline,
        "requests": request_json(recs, ts),
    });
    for (k, v) in context.as_object().cloned().unwrap_or_default() {
        rec[k] = v;
    }
    let rec = clean(rec);
    meter.save_trace(&out_dir.join("traces").join(format!("{}.csv.gz", spec.run_id())), ts)?;
    write_json_atomic(&out_dir.join("raw").join(format!("{}.json", spec.run_id())), &rec)?;
    Ok(rec)
}

//! Run (model, precision) groups on this machine's GPU. One vLLM server per group; all
//! repetitions, batch sizes and phases run against it (batch order shuffled per rep).
//! Finished runs (a results/raw/<run_id>.json) are skipped, so everything resumes.

use crate::bench::{run_one, run_open_one, write_json_atomic};
use crate::client::{HttpBackend, MockBackend, PromptPool};
use crate::config::{Config, RunSpec, group_specs, open_specs, plan_batches, root, sweep_cells, sweep_specs};
use crate::meter::Meter;
use crate::server::{VllmServer, describe, free_port, max_batch_that_fits};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn log(msg: &str) {
    println!("[{}] {msg}", chrono::Local::now().format("%m-%d %H:%M:%S"));
}

pub fn python() -> String {
    std::env::var("JPT_PY").unwrap_or_else(|_| root().join(".venv/bin/python").display().to_string())
}

pub fn slurm_job_id() -> Option<String> {
    std::env::var("SLURM_JOB_ID").ok()
}

/// Selection of what to run in a group (defaults from the config).
#[derive(Clone)]
pub struct Sel {
    pub batches: Vec<u32>,
    pub phases: Vec<String>,
    pub reps: u32,
    pub force: bool,
}

impl Sel {
    pub fn from_cfg(cfg: &Config) -> Sel {
        Sel { batches: cfg.grid.batches.clone(), phases: cfg.grid.phases.clone(), reps: cfg.measurement.repetitions, force: false }
    }
}

pub fn cap_file(cfg: &Config, out: &Path, gpu: &str, model: &str, prec: &str) -> PathBuf {
    out.join("raw").join(format!("capacity__{}.json", cfg.group_name(gpu, model, prec)))
}

/// Prompt pool file for `input_len`-token prompts (`python -m jpt.workload --lengths ...`).
pub fn prompt_file(cfg: &Config, model: &str, input_len: u32) -> PathBuf {
    let w = &cfg.workload;
    root().join("cache/prompts").join(format!("{model}_{}_{}x{}_s{}.u32", w.prompt_source, cfg.prompt_pool_size(input_len),
                                              input_len, w.seed))
}

/// Closed-loop capacity in requests/s for open-loop rates (E9), from `openloop.rates_file`.
pub fn capacity_rps(cfg: &Config, gpu: &str, model: &str, prec: &str) -> Option<f64> {
    let f = root().join(&cfg.openloop.as_ref()?.rates_file);
    let v: Value = serde_json::from_str(&std::fs::read_to_string(f).ok()?).ok()?;
    v["rates"][gpu][model][prec].as_f64()
}

/// The runs a group does, given its capacity record (written when its server first started).
pub fn plan_specs(cfg: &Config, gpu: &str, model: &str, prec: &str, sel: &Sel, cap: &Value) -> Vec<RunSpec> {
    if sel.phases.iter().any(|p| p == "open") {
        return match cap["capacity_rps"].as_f64() {
            Some(rps) => open_specs(cfg, gpu, model, prec, rps, sel.reps),
            None => vec![],
        };
    }
    if cfg.grid.lengths.is_some() {
        let (cells, _) = sweep_cells(cfg, model, &sel.batches, cap["kv_cache_tokens"].as_u64());
        return sweep_specs(cfg, gpu, model, prec, &cells, &sel.phases, sel.reps);
    }
    let fit = cap["max_batch_fits"].as_u64().map(|x| x as u32);
    let (run_b, _) = plan_batches(&cfg.grid, &sel.batches, fit);
    group_specs(cfg, gpu, model, prec, &run_b, &sel.phases, sel.reps)
}

/// Planned run ids of a group, if its capacity is known; None if never started.
pub fn planned_runs(cfg: &Config, out: &Path, gpu: &str, model: &str, prec: &str, sel: &Sel) -> Option<Vec<String>> {
    let cf = cap_file(cfg, out, gpu, model, prec);
    let cap = serde_json::from_str::<Value>(&std::fs::read_to_string(cf).ok()?).ok()?;
    Some(plan_specs(cfg, gpu, model, prec, sel, &cap).iter().map(|s| s.run_id()).collect())
}

pub fn group_complete(cfg: &Config, out: &Path, gpu: &str, model: &str, prec: &str, sel: &Sel) -> bool {
    planned_runs(cfg, out, gpu, model, prec, sel)
        .is_some_and(|ids| ids.iter().all(|id| out.join("raw").join(format!("{id}.json")).exists()))
}

fn sh(cmd: &str) -> String {
    Command::new("bash").args(["-c", cmd]).output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
}

/// Software / host provenance recorded with every run.
pub fn provenance(meter: &Meter) -> Value {
    let py = python();
    let versions = Command::new(&py).args(["-c", "import json, importlib.metadata as m\nout={}\nfor p in ['vllm','torch','transformers','zeus','nvidia-ml-py','lm_eval','compressed-tensors','flashinfer-python','triton','xformers']:\n    try: out[p]=m.version(p)\n    except Exception: pass\nprint(json.dumps(out))"])
        .output().ok().and_then(|o| serde_json::from_slice::<Value>(&o.stdout).ok()).unwrap_or(json!({}));
    let r = root().display().to_string();
    json!({
        "versions": versions,
        "harness": {"git_commit": sh(&format!("git -C {r} rev-parse HEAD")),
                    "git_dirty": !sh(&format!("git -C {r} status --porcelain -- harness src py configs")).is_empty(),
                    // which files were uncommitted, and the exact binary running this process
                    "dirty_files": sh(&format!("git -C {r} status --porcelain -- harness src py configs")),
                    "binary_sha256": sh(&format!("sha256sum /proc/{}/exe | cut -d' ' -f1", std::process::id())),
                    "crate_version": env!("CARGO_PKG_VERSION")},
        "host": {"hostname": sh("hostname"), "slurm_job_id": slurm_job_id(), "cpu": sh("lscpu | grep 'Model name' | head -1"),
                 "nvidia_smi": sh("nvidia-smi -q -d CLOCK,POWER,PERFORMANCE 2>/dev/null | tail -c 4000"),
                 // GPU interconnect (PCIe / NVLink): matters for tensor-parallel servers (E10)
                 "gpu_topology": sh("nvidia-smi topo -m 2>/dev/null | head -c 3000")},
        "gpu_info": meter.info(),
    })
}

/// All descendants of `pid` (from /proc), including itself.
fn process_tree(pid: u32) -> Vec<u32> {
    let mut parent = vec![];
    if let Ok(rd) = std::fs::read_dir("/proc") {
        for e in rd.flatten() {
            if let Ok(p) = e.file_name().to_string_lossy().parse::<u32>() {
                if let Ok(stat) = std::fs::read_to_string(format!("/proc/{p}/stat")) {
                    if let Some(rest) = stat.rsplit(')').next() {
                        if let Some(pp) = rest.split_whitespace().nth(1).and_then(|x| x.parse::<u32>().ok()) {
                            parent.push((p, pp));
                        }
                    }
                }
            }
        }
    }
    let mut tree = vec![pid];
    let mut i = 0;
    while i < tree.len() {
        let cur = tree[i];
        tree.extend(parent.iter().filter(|(_, pp)| *pp == cur).map(|(p, _)| *p));
        i += 1;
    }
    tree
}

pub enum Outcome {
    Complete,
    Incomplete(usize),
    Skipped(String),
    Failed(String),
}

fn record_failure(out: &Path, group: &str, what: &str) {
    let p = out.join("logs/failures").join(format!("{group}.json"));
    let mut v: Value = std::fs::read_to_string(&p).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(json!({"attempts": []}));
    v["attempts"].as_array_mut().unwrap().push(json!({"time": chrono::Local::now().to_rfc3339(), "job": slurm_job_id(), "error": what}));
    let _ = write_json_atomic(&p, &v);
}

pub fn failure_attempts(out: &Path, group: &str) -> usize {
    std::fs::read_to_string(out.join("logs/failures").join(format!("{group}.json"))).ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| v["attempts"].as_array().map(|a| a.len())).unwrap_or(0)
}

pub enum Engine<'a> {
    Real,
    Mock(&'a MockBackend),
}

/// Run one (model, precision) group to completion (or as far as it gets).
pub async fn run_group(cfg: &Config, engine: &Engine<'_>, meter: &mut Meter, gpu: &str, model: &str, prec: &str,
                       sel: &Sel, out: &Path, prov: &Value) -> Result<Outcome> {
    let group = cfg.group_name(gpu, model, prec);
    if !sel.force && group_complete(cfg, out, gpu, model, prec, sel) {
        log(&format!("skip {group}: all runs present"));
        return Ok(Outcome::Complete);
    }
    let open = sel.phases.iter().any(|p| p == "open");
    let rps = if open {
        match (capacity_rps(cfg, gpu, model, prec), engine) {
            (Some(r), _) => Some(r),
            (None, Engine::Mock(_)) => Some(20.0),
            (None, Engine::Real) => return Ok(Outcome::Skipped(format!("no open-loop rate for {gpu}/{model}/{prec}"))),
        }
    } else {
        None
    };
    let seq_len = cfg.seq_len();
    let mem_gb = meter.src.info()["memory_total_gb"].as_f64().unwrap_or(48.0);
    let mut server: Option<VllmServer> = None;
    let http: Option<HttpBackend>;
    let (fit, server_ctx) = match engine {
        Engine::Mock(_) => {
            http = None;
            (None, json!({"mock": true}))
        }
        Engine::Real => {
            let path = cfg.checkpoint_path(model, prec)?;
            if !path.join("config.json").exists() {
                return Ok(Outcome::Skipped(format!("checkpoint {} missing", path.display())));
            }
            let served = format!("{model}-{prec}");
            let job = slurm_job_id().unwrap_or_else(|| "local".into());
            let exe = match &cfg.server.exe {
                Some(e) => {
                    let p = PathBuf::from(e);
                    if p.is_absolute() { p.display().to_string() } else { root().join(p).display().to_string() }
                }
                None => root().join(".venv/bin/vllm").display().to_string(),
            };
            let mut s = VllmServer::new(&exe, &path.display().to_string(), &served, cfg.server_args(model, prec, mem_gb),
                                        free_port()?, &out.join("logs").join(format!("vllm__{group}__{job}.log")),
                                        cfg.server.startup_timeout_s);
            log(&format!("starting vLLM {model}/{prec} on port {}", s.port));
            if let Err(e) = s.start().await {
                let msg = format!("{e:#}");
                record_failure(out, &group, &msg[msg.len().saturating_sub(3000)..]);
                return Ok(Outcome::Failed(format!("server start: {}", &msg[msg.len().saturating_sub(600)..])));
            }
            let cap = s.capacity();
            let fit = max_batch_that_fits(&cap, seq_len);
            log(&format!("server up in {:.0}s; KV capacity {cap} -> max batch {fit:?}", s.startup_s));
            let mut d = describe(&s, fit);
            let ours = s.pid().map(process_tree).unwrap_or_default();
            let others: Vec<Value> = meter.src.processes().into_iter().filter(|(p, _)| !ours.contains(p))
                .map(|(p, gb)| json!({"pid": p, "used_gb": gb})).collect();
            if !others.is_empty() {
                log(&format!("WARNING: other processes on the GPU: {others:?}"));
            }
            d["other_gpu_processes"] = Value::Array(others);
            http = Some(HttpBackend::new(&s.base_url(), &served));
            server = Some(s);
            (fit, d)
        }
    };
    let kv_tokens = server_ctx["capacity"]["kv_cache_tokens"].as_u64();
    let skipped: Value = if cfg.grid.lengths.is_some() && !open {
        let (_, sk) = sweep_cells(cfg, model, &sel.batches, kv_tokens);
        json!(sk)
    } else {
        json!(plan_batches(&cfg.grid, &sel.batches, fit).1)
    };
    if skipped.as_array().is_some_and(|a| !a.is_empty()) && !open {
        log(&format!("over KV capacity, skipped {skipped}; capacity point {fit:?}"));
    }
    let mut cap = json!({
        "gpu": gpu, "model": model, "precision": prec, "max_batch_fits": fit, "skipped_batches": skipped,
        "server": server_ctx, "gpu_info": prov["gpu_info"]});
    if cfg.experiment != "grid" {
        // only extensions carry these (the main grid's capacity records keep their original schema)
        cap["experiment"] = cfg.experiment.clone().into();
        cap["kv_cache_tokens"] = kv_tokens.into();
        cap["max_model_len"] = cfg.max_model_len(model).into();
        cap["capacity_rps"] = rps.into();
    }
    write_json_atomic(&cap_file(cfg, out, gpu, model, prec), &cap)?;

    let ctx = json!({"server": server_ctx, "provenance": prov});
    let specs = plan_specs(cfg, gpu, model, prec, sel, &cap);
    let mut pools: BTreeMap<u32, PromptPool> = BTreeMap::new();
    for spec in &specs {
        if pools.contains_key(&spec.input_len) {
            continue;
        }
        let n = spec.input_len as usize;
        let pool = match engine {
            Engine::Mock(_) => PromptPool::random(64, n, cfg.workload.seed),
            Engine::Real => PromptPool::load(&prompt_file(cfg, model, spec.input_len), n)?,
        };
        pools.insert(spec.input_len, pool);
    }
    let mut failures = 0usize;
    for spec in &specs {
        let id = spec.run_id();
        if !sel.force && out.join("raw").join(format!("{id}.json")).exists() {
            continue;
        }
        if let Some(s) = server.as_mut() {
            if !s.alive() {
                let tail = s.log_tail(60);
                record_failure(out, &group, &format!("server died:\n{tail}"));
                return Ok(Outcome::Failed("server died".into()));
            }
        }
        log(&format!("run {id}"));
        let pool = &pools[&spec.input_len];
        let res = match (engine, open) {
            (Engine::Mock(be), false) => run_one(spec, cfg, *be, meter, pool, &ctx, out).await,
            (Engine::Mock(be), true) => run_open_one(spec, cfg, *be, meter, pool, &ctx, out).await,
            (Engine::Real, false) => run_one(spec, cfg, http.as_ref().unwrap(), meter, pool, &ctx, out).await,
            (Engine::Real, true) => run_open_one(spec, cfg, http.as_ref().unwrap(), meter, pool, &ctx, out).await,
        };
        match res {
            Ok(rec) => print_run(&rec),
            Err(e) => {
                failures += 1;
                log(&format!("  FAILED {id}: {e:#}"));
                record_failure(out, &group, &format!("{id}: {e:#}"));
                if failures >= 3 {
                    return Ok(Outcome::Failed(format!("{failures} run failures")));
                }
            }
        }
    }
    drop(server);
    if group_complete(cfg, out, gpu, model, prec, sel) {
        Ok(Outcome::Complete)
    } else {
        Ok(Outcome::Incomplete(failures))
    }
}

fn print_run(rec: &Value) {
    let (r, e) = (&rec["result"], &rec["energy"]);
    let g = |v: &Value, k: &str| v[k].as_f64().unwrap_or(f64::NAN);
    let perf = if rec["spec"]["phase"] == "open" {
        format!("{:.4} J/out-tok  {:.2} req/s offered  {:.0} out-tok/s  ttft p90 {:.2}s  tpot p90 {:.1} ms",
                g(r, "j_per_output_token"), g(&rec["spec"], "rate_rps"), g(r, "output_tok_per_s"), g(r, "ttft_p90_s"),
                g(r, "tpot_p90_s") * 1e3)
    } else if rec["spec"]["phase"] == "decode" {
        format!("{:.4} J/out-tok (idle-sub {:.4})  {:.0} out-tok/s  tpot {:.1} ms", g(r, "j_per_output_token"),
                g(r, "j_per_output_token_idle_sub"), g(r, "output_tok_per_s"), g(r, "tpot_mean_s") * 1e3)
    } else {
        format!("{:.3} mJ/prompt-tok  {:.2} J/req  ttft {:.3}s", g(r, "j_per_input_token") * 1e3, g(r, "j_per_request"), g(r, "ttft_mean_s"))
    };
    log(&format!("  {:.0}s  {perf}  {:.0} W (idle {:.0} W)  trace/counter {:.2}%  zeus/counter {:.3}%  conc {:.2}{}",
                 g(e, "duration_s"), g(e, "mean_power_w"), g(r, "idle_power_w"), g(e, "trace_vs_counter") * 100.0,
                 g(e, "zeus_vs_counter") * 100.0, g(r, "effective_concurrency"),
                 if r["agreement_ok"] == true { "" } else { "  ** AGREEMENT FAILED **" }));
}

/// The meter for this machine's GPU(s) (or a mock): `tensor_parallel_size` GPUs from `cuda_index`.
pub fn make_meter(cfg: &Config, mock: Option<&MockBackend>, cuda_index: usize) -> Result<Meter> {
    let dt = cfg.measurement.trace_interval_ms / 1000.0;
    let mut m = match mock {
        Some(be) => Meter::new(std::sync::Arc::new(crate::meter::MockSource::new(be.active.clone())), dt / 10.0, None),
        None => {
            let idx: Vec<usize> = (cuda_index..cuda_index + cfg.server.tensor_parallel_size as usize).collect();
            let mut src = crate::meter::NvmlSource::new_multi(&idx)?;
            src.trace_counter = cfg.measurement.trace_counter;
            let zeus = cfg.measurement.use_zeus.then(|| {
                crate::zeus::Zeus::spawn(&python(), &root().join("py/zeus_sidecar.py").display().to_string(), &idx)
            });
            Meter::new(std::sync::Arc::new(src), dt, zeus)
        }
    };
    m.start();
    Ok(m)
}

/// GPU label used in run ids: the config key ("a6000"), or "a6000x2" for a 2-GPU server.
pub fn gpu_key(cfg: &Config, meter: &Meter, forced: Option<&str>) -> Result<String> {
    let info = meter.src.info();
    let name = info["name"].as_str().unwrap_or("").to_string();
    if name == "MOCK GPU" {
        return Ok(forced.unwrap_or("mock").to_string());
    }
    let mut k = cfg.gpu_key_for(&name).with_context(|| format!("GPU '{name}' matches no entry in config gpus"))?;
    let n = info["n_gpus"].as_u64().unwrap_or(1);
    if n > 1 {
        k = format!("{k}x{n}");
    }
    if let Some(f) = forced {
        anyhow::ensure!(f == k, "--gpu {f} but this machine has '{name}' ({k})");
    }
    Ok(k)
}

/// Shared implementation for `jpt grid`.
pub async fn grid_main(cfg: &Config, models: &[String], precs: &[String], sel: &Sel, out: &Path, mock: bool,
                       forced_gpu: Option<&str>, cuda_index: usize) -> Result<i32> {
    let mock_be = mock.then(MockBackend::new);
    let mut meter = make_meter(cfg, mock_be.as_ref(), cuda_index)?;
    let gpu = gpu_key(cfg, &meter, forced_gpu)?;
    log(&format!("GPU {gpu}: {}", meter.info()));
    let prov = provenance(&meter);
    let engine = match &mock_be { Some(b) => Engine::Mock(b), None => Engine::Real };
    let mut bad = 0;
    for m in models {
        for p in precs {
            let g = cfg.group_name(&gpu, m, p);
            match run_group(cfg, &engine, &mut meter, &gpu, m, p, sel, out, &prov).await? {
                Outcome::Complete => log(&format!("{g}: complete")),
                Outcome::Incomplete(n) => { bad += 1; log(&format!("{g}: incomplete ({n} failures)")) }
                Outcome::Skipped(w) => { bad += 1; log(&format!("{g}: SKIPPED: {w}")) }
                Outcome::Failed(w) => { bad += 1; log(&format!("{g}: FAILED: {w}")) }
            }
        }
    }
    meter.close();
    Ok(if bad > 0 { 1 } else { 0 })
}

pub fn provenance_host() -> String {
    sh("hostname")
}

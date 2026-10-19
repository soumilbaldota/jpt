//! `jpt`: the measurement harness (proposal §7, Appendix A).
//!
//!   jpt grid   --config configs/experiment.yaml [--models ..] [--precisions ..] [--batches ..]
//!   jpt worker --config configs/experiment.yaml          # Slurm: any GPU, claim groups, resume
//!   jpt status                                           # what is done / missing / claimed
//!   jpt meter  --seconds 10                              # NVML sanity check on this GPU
//!   jpt grid   --config configs/smoke.yaml --mock --out /tmp/x   # no GPU, no vLLM

mod bench;
mod client;
mod config;
mod grid;
mod meter;
mod metrics;
mod server;
mod worker;
mod zeus;

use anyhow::Result;
use clap::{Parser, Subcommand};
use config::{Config, root};
use grid::Sel;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "jpt", about = "Joules per token: energy measurement harness")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct Common {
    #[arg(long, default_value = "configs/experiment.yaml")]
    config: String,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, num_args = 1..)]
    models: Option<Vec<String>>,
    #[arg(long, num_args = 1..)]
    precisions: Option<Vec<String>>,
    #[arg(long, num_args = 1..)]
    batches: Option<Vec<u32>>,
    #[arg(long, num_args = 1..)]
    phases: Option<Vec<String>>,
    #[arg(long)]
    reps: Option<u32>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run (model, precision) groups on this machine's GPU.
    Grid {
        #[command(flatten)]
        c: Common,
        #[arg(long)]
        gpu: Option<String>,
        #[arg(long)]
        mock: bool,
        #[arg(long)]
        force: bool,
        #[arg(long, default_value_t = 0)]
        cuda_index: usize,
    },
    /// Slurm worker: claim and run groups for whatever GPU this job has.
    Worker {
        #[command(flatten)]
        c: Common,
        /// Extra precisions appended after the grid's (e.g. int4-kv16 for E5).
        #[arg(long, num_args = 1..)]
        extra_precisions: Option<Vec<String>>,
        #[arg(long, default_value_t = 900.0)]
        min_time_left_s: f64,
        #[arg(long)]
        no_sensor: bool,
    },
    /// Runs done / expected per group, agreement failures, claims.
    Status {
        #[arg(long, default_value = "configs/experiment.yaml")]
        config: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Print NVML readings for a few seconds (sanity check).
    Meter {
        #[arg(long, default_value_t = 5.0)]
        seconds: f64,
    },
}

fn sel(cfg: &Config, c: &Common, force: bool) -> Sel {
    let mut s = Sel::from_cfg(cfg);
    if let Some(b) = &c.batches { s.batches = b.clone(); }
    if let Some(p) = &c.phases { s.phases = p.clone(); }
    if let Some(r) = c.reps { s.reps = r; }
    s.force = force;
    s
}

fn main() -> Result<()> {
    meter::now_s(); // fix the clock origin
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) }; // `jpt status | head` exits quietly
    let cli = Cli::parse();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let code = match cli.cmd {
        Cmd::Grid { c, gpu, mock, force, cuda_index } => {
            let cfg = Config::load(&c.config)?;
            cfg.validate()?;
            let out = c.out.clone().unwrap_or_else(|| root().join("results"));
            let models = c.models.clone().unwrap_or(cfg.grid.models.clone());
            let precs = c.precisions.clone().unwrap_or(cfg.grid.precisions.clone());
            rt.block_on(grid::grid_main(&cfg, &models, &precs, &sel(&cfg, &c, force), &out, mock, gpu.as_deref(), cuda_index))?
        }
        Cmd::Worker { c, extra_precisions, min_time_left_s, no_sensor } => {
            let cfg = Config::load(&c.config)?;
            cfg.validate()?;
            let models = c.models.clone().unwrap_or(cfg.grid.models.clone());
            let mut precs = c.precisions.clone().unwrap_or(cfg.grid.precisions.clone());
            precs.extend(extra_precisions.unwrap_or_default());
            // priority: precision-major within the grid order, so every model gets BF16 first
            let groups = precs.iter().flat_map(|p| models.iter().map(move |m| (m.clone(), p.clone()))).collect();
            let o = worker::WorkerOpts { groups, sel: sel(&cfg, &c, false), out: c.out.clone().unwrap_or_else(|| root().join("results")),
                                         min_time_left_s, sensor: !no_sensor };
            rt.block_on(worker::worker_main(&cfg, &o))?
        }
        Cmd::Status { config, out } => {
            status(&Config::load(&config)?, &out.unwrap_or_else(|| root().join("results")))?;
            0
        }
        Cmd::Meter { seconds } => {
            let src = meter::NvmlSource::new(0)?;
            use meter::PowerSource;
            println!("{}", serde_json::to_string_pretty(&src.info())?);
            let t0 = meter::now_s();
            let c0 = src.counter_j();
            while meter::now_s() - t0 < seconds {
                let s = src.sample();
                println!("t={:7.3}s power={:7.2} W instant={:7.2} W counter={:.0} mJ sm={} MHz temp={} C",
                         s.t - t0, s.power_w, s.power_instant_w, s.energy_mj, s.sm_clock_mhz, s.temp_c);
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
            let dt = meter::now_s() - t0;
            println!("counter mean power over {dt:.1}s: {:.2} W", (src.counter_j() - c0) / dt);
            0
        }
    };
    std::process::exit(code)
}

/// Groups of the config's experiment only (`--config configs/e7_context.yaml` for E7).
fn status(cfg: &Config, out: &std::path::Path) -> Result<()> {
    // (gpu, model, prec) -> [done decode/open, done prefill, agreement failures, not-ok requests]
    let mut done: BTreeMap<(String, String, String), [usize; 4]> = BTreeMap::new();
    let prefix = cfg.exp_prefix();
    let mine = |name: &str| config::experiment_of(name) == cfg.experiment;
    for e in std::fs::read_dir(out.join("raw")).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !name.ends_with(".json") || name.starts_with("capacity__") || !mine(&name) {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(e.path())?) else { continue };
        let s = &v["spec"];
        let k = (s["gpu"].as_str().unwrap_or("").to_string(), s["model"].as_str().unwrap_or("").to_string(),
                 s["precision"].as_str().unwrap_or("").to_string());
        let d = done.entry(k).or_default();
        d[if s["phase"] == "prefill" { 1 } else { 0 }] += 1;
        if v["result"]["agreement_ok"] != true { d[2] += 1; }
        if v["result"]["all_requests_ok"] == false { d[3] += 1; }
    }
    let s = Sel::from_cfg(cfg);
    println!("experiment {} ({})", cfg.experiment, cfg.path);
    println!("{:10} {:16} {:10} {:>9} {:>8} {:>8} {:>6} {:>8}  status", "gpu", "model", "precision", "decode", "prefill",
             "expected", "agree!", "req!ok");
    let mut keys: Vec<_> = done.keys().cloned().collect();
    for e in std::fs::read_dir(out.join("raw")).into_iter().flatten().flatten() {
        let n = e.file_name().to_string_lossy().to_string();
        if let Some(rest) = n.strip_prefix("capacity__").and_then(|r| r.strip_suffix(".json")) {
            if !mine(rest) {
                continue;
            }
            let rest = rest.strip_prefix(&prefix).unwrap_or(rest);
            let p: Vec<&str> = rest.split("__").collect();
            if p.len() == 3 { keys.push((p[0].into(), p[1].into(), p[2].into())); }
        }
    }
    keys.sort();
    keys.dedup();
    for k in keys {
        let d = done.get(&k).copied().unwrap_or_default();
        let planned = grid::planned_runs(cfg, out, &k.0, &k.1, &k.2, &s).map(|v| v.len());
        let complete = grid::group_complete(cfg, out, &k.0, &k.1, &k.2, &s);
        let fails = grid::failure_attempts(out, &cfg.group_name(&k.0, &k.1, &k.2));
        println!("{:10} {:16} {:10} {:>9} {:>8} {:>8} {:>6} {:>8}  {}{}", k.0, k.1, k.2, d[0], d[1],
                 planned.map(|x| x.to_string()).unwrap_or("?".into()), d[2], d[3],
                 if complete { "complete" } else { "incomplete" }, if fails > 0 { format!(" ({fails} failure records)") } else { String::new() });
    }
    println!("\nclaims:");
    for e in std::fs::read_dir(out.join("claims")).into_iter().flatten().flatten() {
        println!("  {} {}", e.file_name().to_string_lossy(), std::fs::read_to_string(e.path()).unwrap_or_default());
    }
    Ok(())
}

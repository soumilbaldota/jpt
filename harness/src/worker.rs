//! Slurm worker: take whatever GPU this job got, then repeatedly claim and run the next
//! unfinished (model, precision) group for that GPU type until nothing is left.
//!
//! Claims are files results/claims/<gpu>__<model>__<precision>.claim created with
//! O_EXCL. A claim is stale when its Slurm job is no longer running (preempted, timed
//! out, crashed); a requeued job re-takes its own claims. After writing a claim the
//! worker waits and reads it back, so two workers recovering the same stale claim
//! cannot both proceed.

use crate::config::{Config, root};
use crate::grid::{Engine, Outcome, Sel, failure_attempts, group_complete, gpu_key, log, make_meter, provenance, python,
                  run_group, slurm_job_id};
use anyhow::Result;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

fn claim_path(out: &Path, name: &str) -> PathBuf {
    out.join("claims").join(format!("{name}.claim"))
}

fn job_running(job: &str) -> bool {
    Command::new("squeue").args(["-h", "-j", job, "-o", "%T"]).output()
        .map(|o| { let s = String::from_utf8_lossy(&o.stdout); s.contains("RUNNING") || s.contains("COMPLETING") })
        .unwrap_or(true) // if squeue fails, be conservative: treat as running
}

fn me() -> String {
    format!("{}:{}", slurm_job_id().unwrap_or_else(|| "local".into()), std::process::id())
}

/// Try to claim `name`. Returns true if this process now owns it.
pub fn try_claim(out: &Path, name: &str) -> Result<bool> {
    let p = claim_path(out, name);
    std::fs::create_dir_all(p.parent().unwrap())?;
    let my_job = slurm_job_id().unwrap_or_else(|| "local".into());
    if let Ok(text) = std::fs::read_to_string(&p) {
        let v: Value = serde_json::from_str(&text).unwrap_or(json!({}));
        let job = v["job"].as_str().unwrap_or("").to_string();
        let stale = job != my_job && !(job != "local" && job_running(&job));
        // Same job id: a requeued job re-takes its claim, unless the owner process is still
        // alive on this host (then it is a live claim, e.g. two workers in one allocation).
        let owner_pid = v["owner"].as_str().and_then(|o| o.rsplit(':').next()).and_then(|p| p.parse::<u32>().ok());
        let owner_alive = v["host"].as_str() == Some(crate::grid::provenance_host().as_str())
            && owner_pid.is_some_and(|p| Path::new(&format!("/proc/{p}")).exists());
        let mine_requeued = job == my_job && my_job != "local" && !owner_alive;
        if !(stale || mine_requeued) {
            return Ok(false);
        }
        log(&format!("claim {name}: taking over from job {job} ({})", if stale { "stale" } else { "requeued" }));
        let _ = std::fs::remove_file(&p);
    }
    let tag = me();
    let body = json!({"job": my_job, "owner": tag, "host": crate::grid::provenance_host(), "time": chrono::Local::now().to_rfc3339()});
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&p) {
        Ok(mut f) => {
            use std::io::Write;
            f.write_all(body.to_string().as_bytes())?;
        }
        Err(_) => return Ok(false),
    }
    std::thread::sleep(std::time::Duration::from_secs(3));
    let back: Value = std::fs::read_to_string(&p).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(json!({}));
    Ok(back["owner"] == tag.as_str())
}

pub fn release(out: &Path, name: &str) {
    let p = claim_path(out, name);
    if let Ok(text) = std::fs::read_to_string(&p) {
        if text.contains(&me()) {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Seconds left in this Slurm job (None outside Slurm).
fn time_left_s() -> Option<f64> {
    let job = slurm_job_id()?;
    let o = Command::new("squeue").args(["-h", "-j", &job, "-o", "%L"]).output().ok()?;
    parse_slurm_time(String::from_utf8_lossy(&o.stdout).trim())
}

pub fn parse_slurm_time(s: &str) -> Option<f64> {
    let (days, rest) = match s.split_once('-') { Some((d, r)) => (d.parse::<f64>().ok()?, r), None => (0.0, s) };
    let parts: Vec<f64> = rest.split(':').map(|x| x.parse::<f64>()).collect::<Result<_, _>>().ok()?;
    let secs = match parts.as_slice() { [h, m, s] => h * 3600.0 + m * 60.0 + s, [m, s] => m * 60.0 + s, [s] => *s, _ => return None };
    Some(days * 86400.0 + secs)
}

fn run_py(args: &[&str], log_name: &str, out: &Path) -> bool {
    let logp = out.join("logs").join(log_name);
    let _ = std::fs::create_dir_all(logp.parent().unwrap());
    let f = std::fs::File::create(&logp).unwrap();
    let st = Command::new(python()).args(args).current_dir(root())
        .stdout(f.try_clone().unwrap()).stderr(f).status();
    matches!(st, Ok(s) if s.success())
}

pub struct WorkerOpts {
    pub groups: Vec<(String, String)>,
    pub sel: Sel,
    pub out: PathBuf,
    pub min_time_left_s: f64,
    pub sensor: bool,
}

pub async fn worker_main(cfg: &Config, o: &WorkerOpts) -> Result<i32> {
    let mut meter = make_meter(cfg, None, 0)?;
    let gpu = gpu_key(cfg, &meter, None)?;
    let info = meter.info();
    log(&format!("worker {} on {gpu}: {info}", me()));
    let uuid = info["uuid"].as_str().unwrap_or("?").to_string();
    let job = slurm_job_id().unwrap_or_else(|| "local".into());

    // E0 sensor characterisation (once per GPU type) and a per-job board fingerprint.
    // Both need the GPU free of vLLM; the meter's sampler only reads NVML.
    if o.sensor {
        let sensor_dir = o.out.join("sensor").join(&gpu);
        let name = format!("sensor__{gpu}");
        if !sensor_dir.join("summary.json").exists() && try_claim(&o.out, &name)? {
            log("running sensor characterisation (E0)");
            let ok = run_py(&["-m", "jpt.sensor_check", "--out", &sensor_dir.display().to_string()],
                            &format!("sensor__{gpu}__{job}.log"), &o.out);
            log(&format!("sensor check {}", if ok { "done" } else { "FAILED" }));
            release(&o.out, &name);
        }
        let fp = o.out.join("boards").join(format!("{gpu}__{}__{job}.json", &uuid[..uuid.len().min(12)]));
        if !fp.exists() {
            let ok = run_py(&["-m", "jpt.sensor_check", "--fingerprint", "--out", &fp.display().to_string()],
                            &format!("fingerprint__{gpu}__{job}.log"), &o.out);
            log(&format!("board fingerprint {}", if ok { "done" } else { "FAILED" }));
            if !ok {
                // A matmul on this GPU failed (e.g. uncorrectable ECC error on ins058): do not let
                // a GPU we cannot trust claim or measure anything.
                log("aborting: GPU failed the fingerprint sanity check");
                meter.close();
                return Ok(2);
            }
        }
    }

    let prov = provenance(&meter);
    let mut ran = 0;
    // groups this worker cannot run (e.g. no open-loop rate for this GPU): do not re-claim them
    let mut skipped = std::collections::HashSet::new();
    'outer: loop {
        for (model, prec) in &o.groups {
            if let Some(left) = time_left_s() {
                if left < o.min_time_left_s {
                    log(&format!("{left:.0}s left in the job; stopping"));
                    break 'outer;
                }
            }
            let name = cfg.group_name(&gpu, model, prec);
            if skipped.contains(&name) || group_complete(cfg, &o.out, &gpu, model, prec, &o.sel)
                || failure_attempts(&o.out, &name) >= 6 {
                continue;
            }
            if !cfg.checkpoint_path(model, prec)?.join("config.json").exists() {
                continue;
            }
            if !try_claim(&o.out, &name)? {
                continue;
            }
            log(&format!("claimed {name}"));
            let res = run_group(cfg, &Engine::Real, &mut meter, &gpu, model, prec, &o.sel, &o.out, &prov).await;
            release(&o.out, &name);
            ran += 1;
            match res? {
                Outcome::Complete => log(&format!("{name}: complete")),
                Outcome::Incomplete(n) => log(&format!("{name}: incomplete ({n} failures)")),
                Outcome::Skipped(w) => {
                    log(&format!("{name}: skipped: {w}"));
                    skipped.insert(name);
                }
                Outcome::Failed(w) => log(&format!("{name}: FAILED: {w}")),
            }
            continue 'outer; // rescan from the top (priority order)
        }
        break;
    }
    log(&format!("worker done ({ran} groups attempted)"));
    meter.close();
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slurm_time() {
        assert_eq!(parse_slurm_time("1-02:03:04"), Some(86400.0 + 7384.0));
        assert_eq!(parse_slurm_time("05:00"), Some(300.0));
        assert_eq!(parse_slurm_time("UNLIMITED"), None);
    }

    #[test]
    fn claims_are_exclusive() {
        let d = tempfile::tempdir().unwrap();
        assert!(try_claim(d.path(), "x").unwrap());
        // same process, not in slurm: a second claim by "local" is not stale -> refused
        assert!(!try_claim(d.path(), "x").unwrap());
        release(d.path(), "x");
        assert!(try_claim(d.path(), "x").unwrap());
    }
}

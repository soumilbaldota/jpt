//! Launch / stop a vLLM OpenAI-compatible server and read what it reports about itself.

use anyhow::{Context, Result, bail};
use regex::Regex;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub struct VllmServer {
    pub exe: String,
    pub model_path: String,
    pub served_name: String,
    pub args: Vec<String>,
    pub port: u16,
    pub log_path: PathBuf,
    pub timeout: Duration,
    child: Option<Child>,
    pub startup_s: f64,
}

/// A free TCP port (bind to 0, read it back, release). Several workers can share a node.
pub fn free_port() -> Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

impl VllmServer {
    pub fn new(exe: &str, model_path: &str, served_name: &str, args: Vec<String>, port: u16,
               log_path: &Path, timeout_s: u64) -> Self {
        VllmServer { exe: exe.into(), model_path: model_path.into(), served_name: served_name.into(), args,
                     port, log_path: log_path.into(), timeout: Duration::from_secs(timeout_s), child: None,
                     startup_s: f64::NAN }
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn command(&self) -> Vec<String> {
        let mut c = vec![self.exe.clone(), "serve".into(), self.model_path.clone(), "--host".into(),
                         "127.0.0.1".into(), "--port".into(), self.port.to_string(),
                         "--served-model-name".into(), self.served_name.clone()];
        c.extend(self.args.iter().cloned());
        c
    }

    pub async fn start(&mut self) -> Result<()> {
        std::fs::create_dir_all(self.log_path.parent().unwrap())?;
        let cmd = self.command();
        let mut log = std::fs::File::create(&self.log_path)?;
        use std::io::Write;
        writeln!(log, "# {}", cmd.join(" "))?;
        let err = log.try_clone()?;
        let child = Command::new(&cmd[0])
            .args(&cmd[1..])
            .env("VLLM_NO_USAGE_STATS", "1")
            .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            .env("HF_HUB_OFFLINE", "1")
            // FlashInfer's top-k/top-p sampler JIT-compiles at startup on some GPUs (needs ninja +
            // nvcc, absent here). Our requests are greedy and never use it; vLLM's own kernels do.
            .env("VLLM_USE_FLASHINFER_SAMPLER", "0")
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(err))
            .process_group(0) // own group: stop() signals vLLM and all its workers
            .spawn()
            .with_context(|| format!("spawning {}", cmd[0]))?;
        self.child = Some(child);
        let t0 = Instant::now();
        let client = reqwest::Client::new();
        while t0.elapsed() < self.timeout {
            if let Some(st) = self.child.as_mut().unwrap().try_wait()? {
                bail!("vLLM exited with {st}:\n{}", self.log_tail(80));
            }
            if let Ok(r) = client.get(format!("{}/health", self.base_url())).timeout(Duration::from_secs(2)).send().await {
                if r.status().is_success() {
                    self.startup_s = t0.elapsed().as_secs_f64();
                    return Ok(());
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        self.stop();
        bail!("vLLM not healthy after {:?}:\n{}", self.timeout, self.log_tail(80))
    }

    pub fn alive(&mut self) -> bool {
        matches!(self.child.as_mut().map(|c| c.try_wait()), Some(Ok(None)))
    }

    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(|c| c.id())
    }

    /// SIGINT to the process group, then SIGKILL after 60 s.
    pub fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let pg = c.id() as i32;
            unsafe { libc::kill(-pg, libc::SIGINT) };
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(60) {
                if let Ok(Some(_)) = c.try_wait() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            unsafe { libc::kill(-pg, libc::SIGKILL) };
            let _ = c.wait();
        }
    }

    pub fn log_text(&self) -> String {
        std::fs::read_to_string(&self.log_path).unwrap_or_default()
    }

    pub fn log_tail(&self, n: usize) -> String {
        let t = self.log_text();
        let lines: Vec<&str> = t.lines().collect();
        lines[lines.len().saturating_sub(n)..].join("\n")
    }

    pub fn capacity(&self) -> Value {
        parse_capacity(&self.log_text())
    }

    pub fn kernel_notes(&self) -> Vec<String> {
        kernel_notes(&self.log_text(), 80)
    }
}

impl Drop for VllmServer {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn parse_capacity(log: &str) -> Value {
    let mut out = serde_json::Map::new();
    let kv = Regex::new(r"GPU KV cache size: ([\d,]+) tokens").unwrap();
    if let Some(c) = kv.captures_iter(log).last() {
        out.insert("kv_cache_tokens".into(), c[1].replace(',', "").parse::<u64>().unwrap().into());
    }
    let mc = Regex::new(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x").unwrap();
    if let Some(c) = mc.captures_iter(log).last() {
        out.insert("max_concurrency_at_len".into(), c[1].replace(',', "").parse::<u64>().unwrap().into());
        out.insert("max_concurrency".into(), c[2].parse::<f64>().unwrap().into());
    }
    Value::Object(out)
}

/// Largest concurrency whose sequences (prompt + output) fit in the KV cache.
pub fn max_batch_that_fits(cap: &Value, seq_len: u32) -> Option<u32> {
    if let Some(t) = cap["kv_cache_tokens"].as_u64() {
        return Some((t / seq_len as u64) as u32);
    }
    match (cap["max_concurrency"].as_f64(), cap["max_concurrency_at_len"].as_f64()) {
        (Some(c), Some(l)) => Some((c * l / seq_len as f64).floor() as u32),
        _ => None,
    }
}

pub fn kernel_notes(log: &str, limit: usize) -> Vec<String> {
    let pat = Regex::new(r"(?i)(marlin|cutlass|machete|fp8|w4a16|w8a8|compressed.tensors|gptq|awq|attention backend|using .*backend|kv cache|cuda graph|native support|quantization|max_num_batched_tokens|chunked prefill|async scheduling)").unwrap();
    log.lines().filter(|l| pat.is_match(l)).take(limit).map(|l| l.trim().to_string()).collect()
}

/// Sum every `vllm:*` sample over its label sets.
pub fn parse_prometheus(text: &str) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        if !line.starts_with("vllm:") {
            continue;
        }
        let name = line.split(['{', ' ']).next().unwrap().to_string();
        if let Some(v) = line.rsplit(' ').next().and_then(|v| v.parse::<f64>().ok()) {
            *out.entry(name).or_insert(0.0) += v;
        }
    }
    out
}

pub fn describe(s: &VllmServer, fit: Option<u32>) -> Value {
    json!({"model_path": s.model_path, "command": s.command(), "startup_s": s.startup_s,
           "env": {"VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "HF_HUB_OFFLINE": "1"},
           "capacity": s.capacity(), "max_batch_fits": fit, "kernel_notes": s.kernel_notes(),
           "log": s.log_path.display().to_string()})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_parsing() {
        let log = "INFO GPU KV cache size: 19,712 tokens\nINFO Maximum concurrency for 2,176 tokens per request: 9.06x";
        let cap = parse_capacity(log);
        assert_eq!(cap["kv_cache_tokens"], 19712);
        assert_eq!(cap["max_concurrency"], 9.06);
        assert_eq!(max_batch_that_fits(&cap, 2048), Some(9));
        assert_eq!(max_batch_that_fits(&json!({}), 2048), None);
    }

    #[test]
    fn prometheus() {
        let m = parse_prometheus("# HELP x\nvllm:num_requests_running{model_name=\"a\"} 3.0\nvllm:num_requests_running{model_name=\"b\"} 1.0\nother 5\n");
        assert_eq!(m["vllm:num_requests_running"], 4.0);
        assert_eq!(m.len(), 1);
    }
}

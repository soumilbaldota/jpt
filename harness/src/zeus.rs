//! Client for py/zeus_sidecar.py: Zeus [16] is a Python library, so it runs in a small
//! sidecar process that opens/closes measurement windows on request (one JSON line each way).

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct Zeus {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    pub version: String,
}

impl Zeus {
    /// `python` is the serve venv interpreter; `gpus` are the CUDA indices Zeus should meter.
    pub fn spawn(python: &str, script: &str, gpus: &[usize]) -> Result<Zeus> {
        let list: Vec<String> = gpus.iter().map(|g| g.to_string()).collect();
        let mut child = Command::new(python)
            .args(["-u", script, "--gpu", &list.join(",")])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawning {python} {script}"))?;
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut z = Zeus { child, stdin, stdout, version: String::new() };
        let hello = z.recv().context("zeus sidecar did not start")?;
        if hello["ok"] != true {
            bail!("zeus sidecar failed: {}", hello["error"]);
        }
        z.version = hello["zeus_version"].as_str().unwrap_or("?").to_string();
        Ok(z)
    }

    fn recv(&mut self) -> Result<Value> {
        let mut line = String::new();
        if self.stdout.read_line(&mut line)? == 0 {
            bail!("zeus sidecar exited");
        }
        Ok(serde_json::from_str(&line)?)
    }

    fn call(&mut self, msg: Value) -> Result<Value> {
        writeln!(self.stdin, "{msg}")?;
        self.stdin.flush()?;
        let r = self.recv()?;
        if r["ok"] != true {
            bail!("zeus: {}", r["error"]);
        }
        Ok(r)
    }

    pub fn begin(&mut self, name: &str) -> Result<()> {
        self.call(json!({"cmd": "begin", "name": name})).map(|_| ())
    }

    /// GPU energy (J) and window duration (s) reported by Zeus, summed over the metered GPU(s).
    pub fn end(&mut self, name: &str) -> Result<(f64, f64)> {
        let r = self.call(json!({"cmd": "end", "name": name}))?;
        let j = r["gpu_energy_j"].as_f64().context("no gpu_energy_j")?;
        let s = r["time_s"].as_f64().unwrap_or(f64::NAN);
        Ok((j, s))
    }

    pub fn close(&mut self) {
        let _ = writeln!(self.stdin, "{}", json!({"cmd": "quit"}));
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

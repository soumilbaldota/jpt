//! Closed-loop load generator: `concurrency` workers, each issuing back-to-back requests.
//! With identical prompt and output lengths the workers stay in lockstep, so the
//! server's running batch equals the concurrency (checked against /metrics).
//! All workers are futures polled by one task: no threads and no CUDA.

use crate::meter::now_s;
use crate::server::parse_prometheus;
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use futures_util::future::join_all;
use serde::Serialize;
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

#[derive(Debug, Clone, Default, Serialize)]
pub struct RequestRecord {
    pub worker: usize,
    pub seq: u32,
    pub t_send: f64,
    pub t_first: Option<f64>,
    pub t_last: Option<f64>,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub chunks: u64,
    pub ok: bool,
    pub error: Option<String>,
}

impl RequestRecord {
    pub fn ttft(&self) -> Option<f64> {
        self.t_first.map(|t| t - self.t_send)
    }
    pub fn tpot(&self) -> Option<f64> {
        match (self.t_first, self.t_last) {
            (Some(a), Some(b)) if self.output_tokens >= 2 => Some((b - a) / (self.output_tokens - 1) as f64),
            _ => None,
        }
    }
}

// ------------------------------------------------------------------ prompts

/// Fixed-length prompts as token ids, made by `python -m jpt.workload` (HF tokenizer).
/// File: little-endian u32, n * len values; metadata in the sibling .json.
pub struct PromptPool {
    prompts: Vec<Vec<u32>>,
    next: Cell<usize>,
}

impl PromptPool {
    pub fn new(prompts: Vec<Vec<u32>>) -> Self {
        assert!(!prompts.is_empty(), "empty prompt pool");
        PromptPool { prompts, next: Cell::new(0) }
    }

    pub fn load(path: &Path, len: usize) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("prompt file {} (run `python -m jpt.workload`)", path.display()))?;
        if bytes.len() % (4 * len) != 0 {
            bail!("{}: size {} is not a multiple of {} tokens", path.display(), bytes.len(), len);
        }
        let ids: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(Self::new(ids.chunks(len).map(|c| c.to_vec()).collect()))
    }

    /// Random token ids (mock mode only).
    pub fn random(n: usize, len: usize, seed: u64) -> Self {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % 30000) as u32 + 100
        };
        Self::new((0..n).map(|_| (0..len).map(|_| next()).collect()).collect())
    }

    pub fn len(&self) -> usize {
        self.prompts.len()
    }

    pub fn next(&self) -> &[u32] {
        let i = self.next.get();
        self.next.set(i + 1);
        &self.prompts[i % self.prompts.len()]
    }
}

// ------------------------------------------------------------------ backends

pub trait Backend {
    async fn request(&self, rec: &mut RequestRecord, prompt: &[u32], max_tokens: u32);
    async fn scrape_metrics(&self) -> Option<BTreeMap<String, f64>>;
}

/// Streams /v1/completions from a vLLM server.
pub struct HttpBackend {
    pub base_url: String,
    pub model: String,
    client: reqwest::Client,
}

impl HttpBackend {
    pub fn new(base_url: &str, model: &str) -> Self {
        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(256)
            .tcp_nodelay(true)
            .build()
            .unwrap();
        HttpBackend { base_url: base_url.into(), model: model.into(), client }
    }
}

/// Feed raw bytes; returns complete `data:` payloads (SSE).
pub fn sse_lines(buf: &mut Vec<u8>, chunk: &[u8]) -> Vec<Vec<u8>> {
    buf.extend_from_slice(chunk);
    let mut out = vec![];
    while let Some(i) = buf.iter().position(|&b| b == b'\n') {
        let line: Vec<u8> = buf.drain(..=i).collect();
        let line = line.trim_ascii();
        if let Some(rest) = line.strip_prefix(b"data:") {
            out.push(rest.trim_ascii().to_vec());
        }
    }
    out
}

impl Backend for HttpBackend {
    async fn request(&self, rec: &mut RequestRecord, prompt: &[u32], max_tokens: u32) {
        let body = json!({
            "model": self.model, "prompt": prompt, "max_tokens": max_tokens, "min_tokens": max_tokens,
            "ignore_eos": true, "temperature": 0.0, "stream": true,
            "stream_options": {"include_usage": true},
        });
        let resp = match self.client.post(format!("{}/v1/completions", self.base_url)).json(&body).send().await {
            Ok(r) => r,
            Err(e) => {
                rec.error = Some(format!("send: {e}"));
                return;
            }
        };
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            rec.error = Some(format!("HTTP {st}: {}", &txt[..txt.len().min(300)]));
            return;
        }
        let mut stream = resp.bytes_stream();
        let mut buf = Vec::new();
        'outer: while let Some(chunk) = stream.next().await {
            let chunk = match chunk {
                Ok(c) => c,
                Err(e) => {
                    rec.error = Some(format!("stream: {e}"));
                    return;
                }
            };
            let now = now_s();
            for data in sse_lines(&mut buf, &chunk) {
                if data == b"[DONE]" {
                    break 'outer;
                }
                let Ok(obj) = serde_json::from_slice::<Value>(&data) else { continue };
                if obj["choices"].as_array().is_some_and(|c| !c.is_empty()) {
                    rec.chunks += 1;
                    rec.t_first.get_or_insert(now);
                    rec.t_last = Some(now);
                }
                if let Some(u) = obj.get("usage").filter(|u| !u.is_null()) {
                    rec.prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(0);
                    rec.output_tokens = u["completion_tokens"].as_u64().unwrap_or(0);
                }
            }
        }
        rec.ok = rec.output_tokens == max_tokens as u64 && rec.prompt_tokens == prompt.len() as u64;
        if !rec.ok && rec.error.is_none() {
            rec.error = Some(format!("token mismatch: prompt {}/{}, out {}/{}", rec.prompt_tokens, prompt.len(),
                                     rec.output_tokens, max_tokens));
        }
    }

    async fn scrape_metrics(&self) -> Option<BTreeMap<String, f64>> {
        let r = self.client.get(format!("{}/metrics", self.base_url)).timeout(Duration::from_secs(5)).send().await.ok()?;
        Some(parse_prometheus(&r.text().await.ok()?))
    }
}

/// In-process stand-in for a batched decoder (tests only). `active` drives MockSource power.
pub struct MockBackend {
    pub active: Arc<AtomicUsize>,
    pub step_s: f64,
    pub prefill_s_per_tok: f64,
}

impl MockBackend {
    pub fn new() -> Self {
        MockBackend { active: Arc::new(AtomicUsize::new(0)), step_s: 0.002, prefill_s_per_tok: 2e-5 }
    }
}

impl Backend for MockBackend {
    async fn request(&self, rec: &mut RequestRecord, prompt: &[u32], max_tokens: u32) {
        let a = self.active.fetch_add(1, Ordering::SeqCst) as f64 + 1.0;
        tokio::time::sleep(Duration::from_secs_f64(self.prefill_s_per_tok * prompt.len() as f64 * (1.0 + a / 8.0))).await;
        for _ in 0..max_tokens {
            let now = now_s();
            rec.chunks += 1;
            rec.t_first.get_or_insert(now);
            rec.t_last = Some(now);
            let a = self.active.load(Ordering::SeqCst) as f64;
            tokio::time::sleep(Duration::from_secs_f64(self.step_s * (1.0 + a / 32.0))).await;
        }
        rec.prompt_tokens = prompt.len() as u64;
        rec.output_tokens = max_tokens as u64;
        rec.ok = true;
        self.active.fetch_sub(1, Ordering::SeqCst);
    }

    async fn scrape_metrics(&self) -> Option<BTreeMap<String, f64>> {
        let a = self.active.load(Ordering::SeqCst) as f64;
        Some(BTreeMap::from([("vllm:num_requests_running".into(), a), ("vllm:num_requests_waiting".into(), 0.0)]))
    }
}

// ------------------------------------------------------------------ closed loop

pub trait WindowHooks {
    fn on_start(&mut self) -> f64;
    fn on_end(&mut self) -> f64;
}

/// No energy window (warmup).
pub struct NoHooks;
impl WindowHooks for NoHooks {
    fn on_start(&mut self) -> f64 {
        now_s()
    }
    fn on_end(&mut self) -> f64 {
        now_s()
    }
}

pub struct LoadParams {
    pub concurrency: usize,
    pub max_tokens: u32,
    pub min_duration_s: f64,
    pub min_waves: u32,
    pub max_waves: u32,
    pub fixed_waves: Option<u32>,
    pub scrape_interval_s: f64,
}

pub struct LoadResult {
    pub records: Vec<RequestRecord>,
    pub metric_samples: Vec<(f64, BTreeMap<String, f64>)>,
    pub t_start: f64,
    pub t_end: f64,
}

/// Run the closed loop. The number of waves (requests per worker) is fixed when the first
/// request of any worker completes: ceil(min_duration / first_request_time), clamped to
/// [min_waves, max_waves]. Every worker then issues exactly that many, so the batch stays
/// full except for the short tail at the end, and the window holds only whole requests.
pub async fn run_load<B: Backend>(backend: &B, pool: &PromptPool, p: &LoadParams,
                                  hooks: &mut dyn WindowHooks) -> Result<LoadResult> {
    let records: RefCell<Vec<RequestRecord>> = RefCell::new(vec![]);
    let samples: RefCell<Vec<(f64, BTreeMap<String, f64>)>> = RefCell::new(vec![]);
    let rounds: Cell<Option<u32>> = Cell::new(p.fixed_waves);
    let exited = Cell::new(false);
    // Workers whose first request has completed. The wave count is estimated from the first
    // FULL wave: in compute-bound prefill vLLM serves a wave's prompts one after another, so
    // the first completion (1/B of the wave) would overestimate the waves needed B-fold.
    let first_done = Cell::new(0usize);
    let max_seq_started = Cell::new(0u32);
    let failed: RefCell<Option<String>> = RefCell::new(None);
    let done = tokio::sync::Notify::new();

    let t_start = hooks.on_start();
    let worker = |w: usize| {
        let (records, rounds, exited, failed) = (&records, &rounds, &exited, &failed);
        let (first_done, max_seq_started) = (&first_done, &max_seq_started);
        async move {
            let mut k = 0u32;
            loop {
                if failed.borrow().is_some() {
                    break;
                }
                if let Some(r) = rounds.get() {
                    if k >= r {
                        // The first worker to finish its last wave may extend everyone's wave count
                        // if the window is still short (later requests were faster than the first).
                        // No worker has exited yet, so all still issue the same number of requests.
                        let el = now_s() - t_start;
                        if p.fixed_waves.is_none() && !exited.get() && el < p.min_duration_s && r < p.max_waves {
                            let need = (p.min_duration_s / (el / k as f64)).ceil() as u32;
                            rounds.set(Some(need.max(r + 1).min(p.max_waves)));
                            continue;
                        }
                        exited.set(true);
                        break;
                    }
                }
                let prompt = pool.next().to_vec();
                let mut rec = RequestRecord { worker: w, seq: k, t_send: now_s(), ..Default::default() };
                max_seq_started.set(max_seq_started.get().max(k));
                backend.request(&mut rec, &prompt, p.max_tokens).await;
                if let Some(e) = &rec.error {
                    failed.borrow_mut().get_or_insert(e.clone());
                }
                records.borrow_mut().push(rec);
                k += 1;
                if k == 1 {
                    first_done.set(first_done.get() + 1);
                }
                if rounds.get().is_none() && first_done.get() == p.concurrency {
                    let wave = now_s() - t_start;
                    let n = (p.min_duration_s / wave).ceil().max(p.min_waves as f64).min(p.max_waves as f64) as u32;
                    // never fewer than a request some worker has already started
                    rounds.set(Some(n.max(max_seq_started.get() + 1)));
                }
            }
        }
    };
    let workers = async {
        join_all((0..p.concurrency).map(worker)).await;
        let t_end = hooks.on_end();
        done.notify_one();
        t_end
    };
    let scraper = async {
        loop {
            if let Some(m) = backend.scrape_metrics().await {
                samples.borrow_mut().push((now_s(), m));
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs_f64(p.scrape_interval_s)) => {}
                _ = done.notified() => break,
            }
        }
    };
    let (t_end, ()) = tokio::join!(workers, scraper);
    if let Some(e) = failed.into_inner() {
        bail!("request failed: {e}");
    }
    Ok(LoadResult { records: records.into_inner(), metric_samples: samples.into_inner(), t_start, t_end })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_parsing_handles_split_chunks() {
        let mut buf = vec![];
        assert!(sse_lines(&mut buf, b"data: {\"a\":").is_empty());
        let out = sse_lines(&mut buf, b"1}\n\ndata: [DONE]\n");
        assert_eq!(out, vec![b"{\"a\":1}".to_vec(), b"[DONE]".to_vec()]);
        assert!(buf.is_empty());
    }

    #[test]
    fn closed_loop_keeps_batch_full_and_whole_requests() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let be = MockBackend::new();
        let pool = PromptPool::random(16, 32, 0);
        let p = LoadParams { concurrency: 4, max_tokens: 16, min_duration_s: 0.3, min_waves: 2, max_waves: 1000,
                             fixed_waves: None, scrape_interval_s: 0.05 };
        let r = rt.block_on(run_load(&be, &pool, &p, &mut NoHooks)).unwrap();
        let waves = r.records.iter().map(|x| x.seq).max().unwrap() + 1;
        assert!(waves >= 2);
        assert_eq!(r.records.len() as u32, 4 * waves); // every worker issues the same number
        assert!(r.records.iter().all(|x| x.ok && x.output_tokens == 16));
        assert!(r.t_end - r.t_start >= 0.3);
        assert!(!r.metric_samples.is_empty());
    }

    /// Compute-bound prefill: the server handles one request at a time, so a wave of B
    /// requests takes B x the first one. The window must be ~min_duration, not B x longer.
    #[test]
    fn serialized_server_does_not_overshoot() {
        struct Serial(tokio::sync::Mutex<()>);
        impl Backend for Serial {
            async fn request(&self, rec: &mut RequestRecord, prompt: &[u32], max_tokens: u32) {
                let _g = self.0.lock().await;
                tokio::time::sleep(Duration::from_millis(20)).await;
                let now = now_s();
                rec.t_first = Some(now);
                rec.t_last = Some(now);
                rec.prompt_tokens = prompt.len() as u64;
                rec.output_tokens = max_tokens as u64;
                rec.ok = true;
            }
            async fn scrape_metrics(&self) -> Option<BTreeMap<String, f64>> {
                None
            }
        }
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let be = Serial(tokio::sync::Mutex::new(()));
        let pool = PromptPool::random(8, 8, 0);
        let p = LoadParams { concurrency: 8, max_tokens: 1, min_duration_s: 0.6, min_waves: 2, max_waves: 100000,
                             fixed_waves: None, scrape_interval_s: 0.05 };
        let r = rt.block_on(run_load(&be, &pool, &p, &mut NoHooks)).unwrap();
        let dur = r.t_end - r.t_start;
        assert!(dur >= 0.6 && dur < 1.0, "window {dur}");
        let waves = r.records.iter().map(|x| x.seq).max().unwrap() + 1;
        assert_eq!(r.records.len() as u32, 8 * waves);
    }

    /// First request slow, the rest fast: the window must still reach min_duration with
    /// every worker issuing the same number of requests.
    #[test]
    fn window_extends_when_later_requests_are_faster() {
        struct Slowfirst(MockBackend, Cell<bool>);
        impl Backend for Slowfirst {
            async fn request(&self, rec: &mut RequestRecord, prompt: &[u32], max_tokens: u32) {
                if !self.1.replace(true) {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
                self.0.request(rec, prompt, max_tokens).await
            }
            async fn scrape_metrics(&self) -> Option<BTreeMap<String, f64>> {
                None
            }
        }
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let be = Slowfirst(MockBackend::new(), Cell::new(false));
        let pool = PromptPool::random(8, 8, 0);
        let p = LoadParams { concurrency: 1, max_tokens: 2, min_duration_s: 0.5, min_waves: 1, max_waves: 100000,
                             fixed_waves: None, scrape_interval_s: 0.05 };
        let r = rt.block_on(run_load(&be, &pool, &p, &mut NoHooks)).unwrap();
        assert!(r.t_end - r.t_start >= 0.5, "window {}", r.t_end - r.t_start);
        assert!(r.records.len() > 4);
    }
}

//! Closed-loop load generator: `concurrency` workers, each issuing back-to-back requests.
//! With identical prompt and output lengths the workers stay in lockstep, so the
//! server's running batch equals the concurrency (checked against /metrics).
//! Open-loop generator (E9): Poisson arrivals at a fixed rate, independent of completions.
//! All workers are futures polled by one task: no threads and no CUDA.

use crate::config::SplitMix64;
use crate::meter::now_s;
use crate::server::parse_prometheus;
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use futures_util::future::join_all;
use futures_util::stream::FuturesUnordered;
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
    /// Arrival time of every streamed chunk (one token each); open-loop windows count tokens
    /// by time. Not written to the JSON.
    #[serde(skip)]
    pub token_times: Vec<f64>,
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
    /// True when every generated token arrived in its own SSE chunk (required for exact
    /// timestamp-based open-loop window accounting in `tokens_in_window`).
    pub fn token_times_exact(&self) -> bool {
        self.token_times.len() as u64 == self.output_tokens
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
                    rec.token_times.push(now);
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
            rec.token_times.push(now);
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
    /// Spread initial worker launches across [0, stagger_s) to avoid synchronized prefill spikes.
    pub stagger_s: f64,
    /// Measure an interior steady-state window: open after all workers are active and close
    /// before draining in-flight requests, eliminating ramp-up and tail-drain bias.
    pub steady_state: bool,
}

pub struct LoadResult {
    pub records: Vec<RequestRecord>,
    pub metric_samples: Vec<(f64, BTreeMap<String, f64>)>,
    pub t_start: f64,
    pub t_end: f64,
}

/// Run the closed loop.
///
/// In whole-wave mode (`steady_state == false`), the number of waves (requests per worker) is
/// fixed when the first full wave completes: ceil(min_duration / wave_time), clamped to
/// [min_waves, max_waves], so every worker issues the same count and the window holds only whole
/// requests.
///
/// In steady-state mode (`steady_state == true`), workers launch (optionally staggered across
/// `stagger_s`), the energy window opens only once all `concurrency` workers are actively in
/// flight, and closes after `min_duration_s` *before* workers stop issuing and drain—keeping
/// concurrency pinned at `B` across the entire measured window.
pub async fn run_load<B: Backend>(backend: &B, pool: &PromptPool, p: &LoadParams,
                                  hooks: &mut dyn WindowHooks) -> Result<LoadResult> {
    let records: RefCell<Vec<RequestRecord>> = RefCell::new(vec![]);
    let samples: RefCell<Vec<(f64, BTreeMap<String, f64>)>> = RefCell::new(vec![]);
    let failed: RefCell<Option<String>> = RefCell::new(None);
    let done = tokio::sync::Notify::new();

    if p.steady_state {
        let stop_issuing = Cell::new(false);
        let started = Cell::new(0usize);
        let all_active = tokio::sync::Notify::new();
        let workers_done = tokio::sync::Notify::new();
        let worker = |w: usize| {
            let (records, failed, stop_issuing, started) = (&records, &failed, &stop_issuing, &started);
            let all_active = &all_active;
            async move {
                if p.stagger_s > 0.0 && p.concurrency > 1 {
                    let delay = p.stagger_s * (w as f64) / (p.concurrency as f64);
                    if delay > 0.0 {
                        tokio::time::sleep(Duration::from_secs_f64(delay)).await;
                    }
                }
                let mut k = 0u32;
                loop {
                    if failed.borrow().is_some() || stop_issuing.get() {
                        break;
                    }
                    let prompt = pool.next().to_vec();
                    let mut rec = RequestRecord { worker: w, seq: k, t_send: now_s(), ..Default::default() };
                    if k == 0 {
                        let s = started.get() + 1;
                        started.set(s);
                        if s == p.concurrency {
                            all_active.notify_one();
                        }
                    }
                    backend.request(&mut rec, &prompt, p.max_tokens).await;
                    if let Some(e) = &rec.error {
                        failed.borrow_mut().get_or_insert(e.clone());
                    }
                    records.borrow_mut().push(rec);
                    k += 1;
                }
            }
        };
        let workers = async {
            join_all((0..p.concurrency).map(worker)).await;
            workers_done.notify_one();
            done.notify_one();
        };
        let window_ctrl = async {
            tokio::select! {
                biased;
                _ = all_active.notified() => {}
                _ = workers_done.notified() => return (f64::NAN, f64::NAN),
            }
            let ts = hooks.on_start();
            tokio::select! {
                biased;
                _ = workers_done.notified() => {
                    let te = hooks.on_end();
                    return (ts, te);
                }
                _ = tokio::time::sleep(Duration::from_secs_f64(p.min_duration_s)) => {}
            }
            let te = hooks.on_end();
            stop_issuing.set(true);
            (ts, te)
        };
        let scraper = async {
            loop {
                let m = tokio::select! {
                    biased;
                    _ = done.notified() => break,
                    m = backend.scrape_metrics() => m,
                };
                if let Some(m) = m {
                    samples.borrow_mut().push((now_s(), m));
                }
                tokio::select! {
                    biased;
                    _ = done.notified() => break,
                    _ = tokio::time::sleep(Duration::from_secs_f64(p.scrape_interval_s)) => {}
                }
            }
        };
        let ((), (t_start, t_end), ()) = tokio::join!(workers, window_ctrl, scraper);
        if let Some(e) = failed.into_inner() {
            bail!("request failed: {e}");
        }
        return Ok(LoadResult { records: records.into_inner(), metric_samples: samples.into_inner(), t_start, t_end });
    }

    let rounds: Cell<Option<u32>> = Cell::new(p.fixed_waves);
    let exited = Cell::new(false);
    // Workers whose first request has completed. The wave count is estimated from the first
    // FULL wave: in compute-bound prefill vLLM serves a wave's prompts one after another, so
    // the first completion (1/B of the wave) would overestimate the waves needed B-fold.
    let first_done = Cell::new(0usize);
    let max_seq_started = Cell::new(0u32);

    let t_start = hooks.on_start();
    let worker = |w: usize| {
        let (records, rounds, exited, failed) = (&records, &rounds, &exited, &failed);
        let (first_done, max_seq_started) = (&first_done, &max_seq_started);
        async move {
            if p.stagger_s > 0.0 && p.concurrency > 1 {
                let delay = p.stagger_s * (w as f64) / (p.concurrency as f64);
                if delay > 0.0 {
                    tokio::time::sleep(Duration::from_secs_f64(delay)).await;
                }
            }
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

// ------------------------------------------------------------------ open loop

pub struct OpenParams {
    pub rate_rps: f64,
    pub max_tokens: u32,
    pub warmup_s: f64,
    pub window_s: f64,
    pub max_drain_s: f64,
    pub seed: u64,
    pub scrape_interval_s: f64,
}

pub struct OpenResult {
    /// Every finished request (arrived during warmup, window or drain).
    pub records: Vec<RequestRecord>,
    pub metric_samples: Vec<(f64, BTreeMap<String, f64>)>,
    pub t_arrivals: f64,
    /// Measured window.
    pub t_start: f64,
    pub t_end: f64,
    pub t_drained: f64,
    /// Requests still in flight when the drain stopped (arrived after the window, or timed out).
    pub aborted: usize,
    /// Some request that arrived in the window had not finished after max_drain_s.
    pub drain_timeout: bool,
}

/// Poisson arrivals (exponential gaps, SplitMix64 with `seed`) from t_arrivals. The energy
/// window is [t_arrivals + warmup_s, + window_s]. Arrivals continue after the window until
/// every request that arrived before its end has finished, so all tokens emitted inside the
/// window are counted; requests still running then are dropped (vLLM aborts them).
/// Metrics scraping runs concurrently so slow `/metrics` responses never perturb arrivals
/// or delay window edges.
pub async fn run_open<B: Backend>(backend: &B, pool: &PromptPool, p: &OpenParams,
                                  hooks: &mut dyn WindowHooks) -> Result<OpenResult> {
    anyhow::ensure!(p.rate_rps > 0.0, "open loop needs a positive rate");
    let samples: RefCell<Vec<(f64, BTreeMap<String, f64>)>> = RefCell::new(vec![]);
    let done = tokio::sync::Notify::new();

    let driver = async {
        let mut rng = SplitMix64(p.seed);
        let mut gap = move || -rng.unit().ln() / p.rate_rps;
        let t_arrivals = now_s();
        let (t_open, t_close) = (t_arrivals + p.warmup_s, t_arrivals + p.warmup_s + p.window_s);
        let mut next = t_arrivals + gap();
        let (mut t_start, mut t_end) = (f64::NAN, f64::NAN);
        let mut records: Vec<RequestRecord> = vec![];
        let mut inflight = FuturesUnordered::new();
        let mut seq = 0u32;
        // requests started before the window closed (seq < this) must finish before we stop
        let mut n_before_end: Option<u32> = None;
        let mut done_before_end = 0u32;
        let mut failed: Option<String> = None;
        let mut drain_timeout = false;
        let start_req = |seq: u32, prompt: Vec<u32>| async move {
            let mut rec = RequestRecord { worker: 0, seq, t_send: now_s(), ..Default::default() };
            backend.request(&mut rec, &prompt, p.max_tokens).await;
            rec
        };
        loop {
            if failed.is_some() {
                break;
            }
            let now = now_s();
            if t_start.is_nan() && now >= t_open {
                t_start = hooks.on_start();
            }
            if t_start.is_finite() && t_end.is_nan() && now >= t_close {
                t_end = hooks.on_end();
                n_before_end = Some(seq);
                done_before_end = records.iter().filter(|r| r.seq < seq).count() as u32;
            }
            if let Some(n) = n_before_end {
                if done_before_end >= n {
                    break;
                }
                if now - t_end > p.max_drain_s {
                    drain_timeout = true;
                    break;
                }
            }
            while now_s() >= next {
                inflight.push(start_req(seq, pool.next().to_vec()));
                seq += 1;
                next += gap();
            }
            let mut wake = next;
            if t_start.is_nan() {
                wake = wake.min(t_open);
            } else if t_end.is_nan() {
                wake = wake.min(t_close);
            }
            let sleep = tokio::time::sleep(Duration::from_secs_f64((wake - now_s()).max(0.0)));
            tokio::select! {
                Some(rec) = inflight.next(), if !inflight.is_empty() => {
                    if let Some(e) = &rec.error {
                        failed.get_or_insert(e.clone());
                    }
                    if n_before_end.is_some_and(|n| rec.seq < n) {
                        done_before_end += 1;
                    }
                    records.push(rec);
                }
                _ = sleep => {}
            }
        }
        let aborted = inflight.len();
        drop(inflight);
        let t_drained = now_s();
        done.notify_one();
        (records, t_arrivals, t_start, t_end, t_drained, aborted, drain_timeout, failed)
    };

    let scraper = async {
        loop {
            let m = tokio::select! {
                biased;
                _ = done.notified() => break,
                m = backend.scrape_metrics() => m,
            };
            if let Some(m) = m {
                samples.borrow_mut().push((now_s(), m));
            }
            tokio::select! {
                biased;
                _ = done.notified() => break,
                _ = tokio::time::sleep(Duration::from_secs_f64(p.scrape_interval_s)) => {}
            }
        }
    };

    let ((mut records, t_arrivals, t_start, t_end, t_drained, aborted, drain_timeout, failed), ()) =
        tokio::join!(driver, scraper);
    if let Some(e) = failed {
        bail!("request failed: {e}");
    }
    records.sort_by_key(|r| r.seq);
    Ok(OpenResult { records, metric_samples: samples.into_inner(), t_arrivals, t_start, t_end, t_drained, aborted,
                    drain_timeout })
}

/// Output tokens emitted in [t0, t1] and prompt tokens of requests whose first token came in it.
pub fn tokens_in_window(records: &[RequestRecord], t0: f64, t1: f64) -> (u64, u64) {
    let out = records.iter().map(|r| r.token_times.iter().filter(|&&t| t >= t0 && t <= t1).count() as u64).sum();
    let inp = records.iter().filter(|r| r.t_first.is_some_and(|t| t >= t0 && t <= t1)).map(|r| r.prompt_tokens).sum();
    (out, inp)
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
                             fixed_waves: None, scrape_interval_s: 0.05, stagger_s: 0.0, steady_state: false };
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
                             fixed_waves: None, scrape_interval_s: 0.05, stagger_s: 0.0, steady_state: false };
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
                             fixed_waves: None, scrape_interval_s: 0.05, stagger_s: 0.0, steady_state: false };
        let r = rt.block_on(run_load(&be, &pool, &p, &mut NoHooks)).unwrap();
        assert!(r.t_end - r.t_start >= 0.5, "window {}", r.t_end - r.t_start);
        assert!(r.records.len() > 4);
    }

    /// Open loop at a fixed rate: arrivals are independent of completions, every request that
    /// arrived in the window finishes, and the window's token count matches the token times.
    #[test]
    fn open_loop_poisson_window_and_drain() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let be = MockBackend::new();
        let pool = PromptPool::random(16, 8, 0);
        let p = OpenParams { rate_rps: 40.0, max_tokens: 8, warmup_s: 0.2, window_s: 0.6, max_drain_s: 5.0, seed: 7,
                             scrape_interval_s: 0.05 };
        let r = rt.block_on(run_open(&be, &pool, &p, &mut NoHooks)).unwrap();
        assert!(!r.drain_timeout);
        assert!((r.t_end - r.t_start - 0.6).abs() < 0.05, "window {}", r.t_end - r.t_start);
        let in_window: Vec<_> = r.records.iter().filter(|x| x.t_send >= r.t_start && x.t_send <= r.t_end).collect();
        // ~24 expected arrivals in 0.6 s at 40/s
        assert!(in_window.len() >= 10 && in_window.len() <= 45, "{} arrivals", in_window.len());
        assert!(r.records.iter().all(|x| x.ok && x.token_times.len() == 8));
        // every request sent before the window closed has finished
        let max_seq = r.records.iter().filter(|x| x.t_send <= r.t_end).map(|x| x.seq).max().unwrap();
        assert_eq!(r.records.iter().filter(|x| x.seq <= max_seq).count() as u32, max_seq + 1);
        let (out, _) = tokens_in_window(&r.records, r.t_start, r.t_end);
        assert!(out > 0 && out <= r.records.len() as u64 * 8);
        // same seed, same gaps
        let mut a = SplitMix64(7);
        let mut b = SplitMix64(7);
        assert_eq!(a.unit(), b.unit());
    }

    /// Slow /metrics scrapes must not stall open-loop arrivals or stretch the measured window.
    #[test]
    fn open_loop_slow_scraper_does_not_block_window() {
        struct SlowScrape(MockBackend);
        impl Backend for SlowScrape {
            async fn request(&self, rec: &mut RequestRecord, prompt: &[u32], max_tokens: u32) {
                self.0.request(rec, prompt, max_tokens).await
            }
            async fn scrape_metrics(&self) -> Option<BTreeMap<String, f64>> {
                tokio::time::sleep(Duration::from_millis(400)).await;
                self.0.scrape_metrics().await
            }
        }
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let be = SlowScrape(MockBackend::new());
        let pool = PromptPool::random(16, 8, 0);
        let p = OpenParams { rate_rps: 30.0, max_tokens: 4, warmup_s: 0.1, window_s: 0.35, max_drain_s: 2.0, seed: 11,
                             scrape_interval_s: 0.05 };
        let r = rt.block_on(run_open(&be, &pool, &p, &mut NoHooks)).unwrap();
        assert!(!r.drain_timeout);
        let dur = r.t_end - r.t_start;
        assert!((dur - 0.35).abs() < 0.08, "window stretched by slow scraper: {dur}");
        let in_window = r.records.iter().filter(|x| x.t_send >= r.t_start && x.t_send <= r.t_end).count();
        assert!(in_window >= 4, "too few arrivals: {in_window}");
    }

    #[test]
    fn token_times_exact_detects_coalesced_chunks() {
        let mut rec = RequestRecord { output_tokens: 4, token_times: vec![1.0, 2.0, 3.0, 4.0], ..Default::default() };
        assert!(rec.token_times_exact());
        rec.token_times.pop(); // coalesced: 3 chunks for 4 tokens
        assert!(!rec.token_times_exact());
        rec.token_times.extend([4.0, 5.0]); // extra trailing empty chunk: 5 chunks for 4 tokens
        assert!(!rec.token_times_exact());
    }

    #[test]
    fn closed_loop_steady_state_and_stagger_pin_concurrency() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let be = MockBackend::new();
        let pool = PromptPool::random(16, 8, 0);
        let p = LoadParams { concurrency: 6, max_tokens: 32, min_duration_s: 0.35, min_waves: 2, max_waves: 1000,
                             fixed_waves: None, scrape_interval_s: 0.05, stagger_s: 0.08, steady_state: true };
        let r = rt.block_on(run_load(&be, &pool, &p, &mut NoHooks)).unwrap();
        let dur = r.t_end - r.t_start;
        assert!(dur >= 0.33 && dur < 0.55, "unexpected steady-state window dur={dur}");

        // Initial worker launches were staggered across [0, stagger_s)
        let t0 = r.records.iter().find(|x| x.worker == 0 && x.seq == 0).unwrap().t_send;
        let t5 = r.records.iter().find(|x| x.worker == 5 && x.seq == 0).unwrap().t_send;
        assert!(t5 - t0 >= 0.04, "expected staggered launch, got dt={}", t5 - t0);

        // Concurrency stays pinned near B=6 across [t_start, t_end] (MockBackend sleeps 1 step after
        // t_last, so theoretical max for 32 tokens is 6 * 31/32 = 5.81).
        let intervals: Vec<(f64, f64)> = r.records.iter().map(|x| (x.t_send, x.t_last.unwrap())).collect();
        let eff = crate::metrics::time_weighted_concurrency(&intervals, r.t_start, r.t_end);
        assert!(eff >= 5.65, "expected pinned concurrency near 6, got {eff}");

        // Compare against whole-wave mode with the same stagger: ramp-up + tail drain lowers concurrency.
        let p_wave = LoadParams { steady_state: false, ..p };
        let rw = rt.block_on(run_load(&be, &pool, &p_wave, &mut NoHooks)).unwrap();
        let w_intervals: Vec<(f64, f64)> = rw.records.iter().map(|x| (x.t_send, x.t_last.unwrap())).collect();
        let eff_wave = crate::metrics::time_weighted_concurrency(&w_intervals, rw.t_start, rw.t_end);
        assert!(eff > eff_wave, "expected steady-state ({eff}) > whole-wave ({eff_wave})");

        let (out, _) = tokens_in_window(&r.records, r.t_start, r.t_end);
        assert!(out > 0);
        assert!(r.records.iter().all(|x| x.ok && x.token_times_exact()));
    }
}

//! GPU energy measurement (proposal A.1, A.3).
//!
//! Three views of every window:
//!   * Zeus [16] window energy through a Python sidecar (headline when available),
//!   * the raw NVML total-energy counter read at the window edges,
//!   * a 100 ms trace of `nvmlDeviceGetPowerUsage` integrated over the window
//!     (plus the instantaneous-power field where the driver exposes it).
//! This process never creates a CUDA context: NVML is out-of-band.
//! All timestamps are seconds on one monotonic clock (`now_s`).

use crate::metrics::{integrate_power, max, mean, rel_diff};
use crate::zeus::Zeus;
use anyhow::{Context, Result, bail};
use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use nvml_wrapper::enums::device::{SampleValue, UsedGpuMemory};
use nvml_wrapper::structs::device::FieldId;
use nvml_wrapper::sys_exports::field_id::NVML_FI_DEV_POWER_INSTANT;
use serde::Serialize;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

static ORIGIN: OnceLock<Instant> = OnceLock::new();
static NVML: OnceLock<Nvml> = OnceLock::new();

/// Seconds since process start on the monotonic clock shared by every timestamp.
pub fn now_s() -> f64 {
    ORIGIN.get_or_init(Instant::now).elapsed().as_secs_f64()
}

pub fn nvml() -> Result<&'static Nvml> {
    if let Some(n) = NVML.get() {
        return Ok(n);
    }
    let n = Nvml::init().context("NVML init failed (no NVIDIA driver / GPU visible?)")?;
    Ok(NVML.get_or_init(|| n))
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Sample {
    pub t: f64,
    pub power_w: f64,
    pub power_instant_w: f64,
    pub energy_mj: f64,
    pub sm_clock_mhz: f64,
    pub mem_clock_mhz: f64,
    pub temp_c: f64,
    pub mem_used_gb: f64,
    pub util_gpu: f64,
}

pub const TRACE_FIELDS: &str = "t,power_w,power_instant_w,energy_mj,sm_clock_mhz,mem_clock_mhz,temp_c,mem_used_gb,util_gpu";

/// Where samples and counter readings come from (NVML, or a synthetic source in tests).
pub trait PowerSource: Send + Sync + 'static {
    fn sample(&self) -> Sample;
    fn counter_j(&self) -> f64;
    fn info(&self) -> Value;
    fn processes(&self) -> Vec<(u32, f64)> {
        vec![]
    }
}

// ------------------------------------------------------------------ NVML source

/// One GPU, or the GPUs of one tensor-parallel server (E10): energy and power are summed.
pub struct NvmlSource {
    pub indices: Vec<u32>,
    pub uuids: Vec<String>,
    instant_ok: AtomicBool,
    /// Read the energy counter in trace samples (window edges always read it).
    pub trace_counter: bool,
}

/// NVML index of the GPU this job was given. NVML ignores CUDA_VISIBLE_DEVICES; under
/// Slurm cgroups NVML usually sees only the allocated GPU. Otherwise match CVD.
pub fn resolve_index(cuda_index: usize) -> Result<u32> {
    let n = nvml()?;
    let count = n.device_count()?;
    if count == 0 {
        bail!("NVML sees no GPUs");
    }
    let cvd: Vec<String> = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default()
        .split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    if let Some(e) = cvd.get(cuda_index) {
        if e.starts_with("GPU-") || e.starts_with("MIG-") {
            for i in 0..count {
                if n.device_by_index(i)?.uuid()?.starts_with(e.as_str()) {
                    return Ok(i);
                }
            }
        } else if let Ok(i) = e.parse::<u32>() {
            if count > 1 && i < count {
                return Ok(i);
            }
        }
    }
    Ok(if (cuda_index as u32) < count { cuda_index as u32 } else { 0 })
}

impl NvmlSource {
    pub fn new(cuda_index: usize) -> Result<Self> {
        Self::new_multi(&[cuda_index])
    }

    pub fn new_multi(cuda_indices: &[usize]) -> Result<Self> {
        let (mut indices, mut uuids) = (vec![], vec![]);
        for &ci in cuda_indices {
            let index = resolve_index(ci)?;
            anyhow::ensure!(!indices.contains(&index), "CUDA index {ci} maps to NVML index {index} twice (fewer GPUs than requested?)");
            let d = nvml()?.device_by_index(index).context("device handle")?;
            uuids.push(d.uuid()?);
            d.total_energy_consumption().context("energy counter not supported on this GPU")?;
            indices.push(index);
        }
        let s = NvmlSource { indices, uuids, instant_ok: AtomicBool::new(true), trace_counter: false };
        let names: Vec<String> = s.devs().iter().map(|d| d.name().unwrap_or_default()).collect();
        anyhow::ensure!(names.iter().all(|n| n == &names[0]), "mixed GPU types in one server: {names:?}");
        Ok(s)
    }

    fn devs(&self) -> Vec<nvml_wrapper::Device<'static>> {
        self.indices.iter().map(|&i| nvml().unwrap().device_by_index(i).expect("device handle")).collect()
    }

    fn device_info(&self, d: &nvml_wrapper::Device<'static>, index: u32, uuid: &str) -> Value {
        let n = nvml().unwrap();
        let s = |r: Result<String, _>| r.map(Value::from).unwrap_or_else(|e: nvml_wrapper::error::NvmlError| format!("n/a ({e})").into());
        let u = |r: Result<u32, nvml_wrapper::error::NvmlError>| r.map(Value::from).unwrap_or(Value::Null);
        let cc = d.cuda_compute_capability().map(|c| format!("{}.{}", c.major, c.minor)).unwrap_or_default();
        json!({
            "nvml_index": index,
            "name": s(d.name()),
            "uuid": uuid,
            "driver": s(n.sys_driver_version()),
            "cuda_driver_version": n.sys_cuda_driver_version().ok(),
            "memory_total_gb": d.memory_info().map(|m| m.total as f64 / 1e9).ok(),
            "power_limit_w": d.enforced_power_limit().map(|p| p as f64 / 1000.0).ok(),
            "power_default_limit_w": d.power_management_limit_default().map(|p| p as f64 / 1000.0).ok(),
            "max_sm_clock_mhz": u(d.max_clock_info(Clock::SM)),
            "max_mem_clock_mhz": u(d.max_clock_info(Clock::Memory)),
            "vbios": s(d.vbios_version()),
            "compute_capability": cc,
            "power_instant_supported": self.instant_ok.load(Ordering::Relaxed),
            "trace_counter": self.trace_counter,
        })
    }
}

fn nan_on_err<T: Into<f64>>(r: Result<T, nvml_wrapper::error::NvmlError>) -> f64 {
    r.map(Into::into).unwrap_or(f64::NAN)
}

fn sample_one(d: &nvml_wrapper::Device<'static>, instant_ok: &AtomicBool, trace_counter: bool) -> Sample {
    let t = now_s();
    let power_w = nan_on_err(d.power_usage()) / 1000.0;
    let mut power_instant_w = f64::NAN;
    if instant_ok.load(Ordering::Relaxed) {
        match d.field_values_for(&[FieldId(NVML_FI_DEV_POWER_INSTANT)]) {
            Ok(v) => match v.into_iter().next().and_then(|s| s.ok()).map(|s| s.value) {
                Some(Ok(SampleValue::U32(x))) => power_instant_w = x as f64 / 1000.0,
                Some(Ok(SampleValue::U64(x))) => power_instant_w = x as f64 / 1000.0,
                _ => instant_ok.store(false, Ordering::Relaxed),
            },
            Err(_) => instant_ok.store(false, Ordering::Relaxed),
        }
    }
    Sample {
        t,
        power_w,
        power_instant_w,
        energy_mj: if trace_counter { d.total_energy_consumption().map(|e| e as f64).unwrap_or(f64::NAN) } else { f64::NAN },
        sm_clock_mhz: nan_on_err(d.clock_info(Clock::SM)),
        mem_clock_mhz: nan_on_err(d.clock_info(Clock::Memory)),
        temp_c: nan_on_err(d.temperature(TemperatureSensor::Gpu)),
        mem_used_gb: d.memory_info().map(|m| m.used as f64 / 1e9).unwrap_or(f64::NAN),
        util_gpu: d.utilization_rates().map(|u| u.gpu as f64).unwrap_or(f64::NAN),
    }
}

impl PowerSource for NvmlSource {
    /// Several GPUs: power, energy and memory are summed; clocks and utilisation averaged;
    /// temperature is the hottest board.
    fn sample(&self) -> Sample {
        let devs = self.devs();
        let mut ss: Vec<Sample> = devs.iter().map(|d| sample_one(d, &self.instant_ok, self.trace_counter)).collect();
        if ss.len() == 1 {
            return ss.pop().unwrap();
        }
        let sum = |f: fn(&Sample) -> f64| ss.iter().map(f).sum::<f64>();
        let avg = |f: fn(&Sample) -> f64| sum(f) / ss.len() as f64;
        Sample {
            t: ss[0].t,
            power_w: sum(|x| x.power_w),
            power_instant_w: sum(|x| x.power_instant_w),
            energy_mj: sum(|x| x.energy_mj),
            sm_clock_mhz: avg(|x| x.sm_clock_mhz),
            mem_clock_mhz: avg(|x| x.mem_clock_mhz),
            temp_c: ss.iter().map(|x| x.temp_c).fold(f64::NAN, f64::max),
            mem_used_gb: sum(|x| x.mem_used_gb),
            util_gpu: avg(|x| x.util_gpu),
        }
    }

    fn counter_j(&self) -> f64 {
        self.devs().iter().map(|d| d.total_energy_consumption().map(|e| e as f64 / 1000.0).unwrap_or(f64::NAN)).sum()
    }

    /// The first GPU's fields (memory_total_gb is per GPU); a TP server adds n_gpus + devices.
    fn info(&self) -> Value {
        let devs = self.devs();
        let mut v = self.device_info(&devs[0], self.indices[0], &self.uuids[0]);
        if devs.len() > 1 {
            v["n_gpus"] = devs.len().into();
            v["uuid"] = self.uuids.join(",").into();
            v["devices"] = devs.iter().zip(&self.indices).zip(&self.uuids)
                .map(|((d, &i), u)| self.device_info(d, i, u)).collect::<Vec<_>>().into();
        }
        v
    }

    fn processes(&self) -> Vec<(u32, f64)> {
        self.devs().iter().flat_map(|d| d.running_compute_processes().unwrap_or_default()).map(|p| {
            let gb = match p.used_gpu_memory { UsedGpuMemory::Used(b) => b as f64 / 1e9, _ => f64::NAN };
            (p.pid, gb)
        }).collect()
    }
}

// ------------------------------------------------------------------ mock source

/// Synthetic power: idle + k * active requests (saturating). Laptop/CI tests only.
pub struct MockSource {
    pub active: Arc<std::sync::atomic::AtomicUsize>,
    state: Mutex<(f64, f64)>, // (energy J, last t)
}

impl MockSource {
    pub fn new(active: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        MockSource { active, state: Mutex::new((0.0, now_s())) }
    }
    fn power(&self) -> f64 {
        let a = self.active.load(Ordering::Relaxed) as f64;
        20.0 + 50.0 * (a / 8.0).min(1.0) + 2.0 * a.sqrt()
    }
    fn advance(&self) -> f64 {
        let mut s = self.state.lock().unwrap();
        let t = now_s();
        s.0 += self.power() * (t - s.1);
        s.1 = t;
        s.0
    }
}

impl PowerSource for MockSource {
    fn sample(&self) -> Sample {
        let e = self.advance();
        let p = self.power();
        Sample { t: now_s(), power_w: p, power_instant_w: p, energy_mj: e * 1000.0, sm_clock_mhz: 1500.0,
                 mem_clock_mhz: 6000.0, temp_c: 50.0, mem_used_gb: 10.0, util_gpu: 90.0 }
    }
    fn counter_j(&self) -> f64 {
        self.advance()
    }
    fn info(&self) -> Value {
        json!({"name": "MOCK GPU", "uuid": "mock", "driver": "mock", "nvml_index": -1, "memory_total_gb": 48.0})
    }
}

// ------------------------------------------------------------------ meter

#[derive(Debug, Clone, Copy, Serialize)]
pub struct SettleResult {
    pub waited_s: f64,
    pub settled: bool,
    pub start_power_w: f64,
    pub end_power_w: f64,
    pub end_temp_c: f64,
}

/// True when `samples` span at least 80% of `window_s` (at least 3 finite samples) ending at
/// `now`, and peak-to-peak board power stayed within `band_w`.
pub fn power_settled(samples: &[Sample], now: f64, window_s: f64, band_w: f64) -> bool {
    if window_s <= 0.0 || band_w < 0.0 {
        return true;
    }
    let cutoff = now - window_s;
    let win: Vec<(f64, f64)> = samples.iter()
        .filter(|s| s.t >= cutoff && s.power_w.is_finite())
        .map(|s| (s.t, s.power_w))
        .collect();
    if win.len() < 3 {
        return false;
    }
    let span = win.last().unwrap().0 - win.first().unwrap().0;
    if span < 0.8 * window_s {
        return false;
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(_, p) in &win {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (hi - lo) <= band_w
}

#[derive(Debug, Clone)]
pub struct Window {
    pub name: String,
    pub t0: f64,
    pub t1: f64,
    c0: f64,
    pub counter_j: f64,
    pub zeus_j: f64,
    pub zeus_s: f64,
}

pub struct Meter {
    pub src: Arc<dyn PowerSource>,
    samples: Arc<Mutex<Vec<Sample>>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
    interval_s: f64,
    pub zeus: Option<Zeus>,
    pub zeus_error: Option<String>,
}

impl Meter {
    pub fn new(src: Arc<dyn PowerSource>, interval_s: f64, zeus: Option<Result<Zeus>>) -> Meter {
        let (zeus, zeus_error) = match zeus {
            Some(Ok(z)) => (Some(z), None),
            Some(Err(e)) => (None, Some(format!("{e:#}"))),
            None => (None, Some("disabled".into())),
        };
        Meter { src, samples: Arc::new(Mutex::new(vec![])), stop: Arc::new(AtomicBool::new(false)),
                handle: None, interval_s, zeus, zeus_error }
    }

    /// Start the background sampler (fixed-rate schedule, no drift accumulation).
    pub fn start(&mut self) {
        let (src, samples, stop, dt) = (self.src.clone(), self.samples.clone(), self.stop.clone(), self.interval_s);
        self.handle = Some(std::thread::spawn(move || {
            let mut next = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                let s = src.sample();
                samples.lock().unwrap().push(s);
                next += Duration::from_secs_f64(dt);
                let now = Instant::now();
                if next > now {
                    std::thread::sleep(next - now);
                } else {
                    next = now; // fell behind (should not happen at 100 ms): resync
                }
            }
        }));
    }

    pub fn close(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if let Some(z) = self.zeus.as_mut() {
            z.close();
        }
    }

    pub fn info(&self) -> Value {
        let mut v = self.src.info();
        v["zeus"] = self.zeus.is_some().into();
        v["zeus_error"] = self.zeus_error.clone().into();
        v["zeus_version"] = self.zeus.as_ref().map(|z| z.version.clone()).into();
        v
    }

    pub fn reset_trace(&self) {
        self.samples.lock().unwrap().clear();
    }

    /// Wait up to `max_wait_s` for GPU board power to stabilize within `band_w` over a trailing
    /// `window_s`, preventing thermal/fan/P-state carryover from the preceding run into `idle_s`.
    pub async fn wait_until_settled(&self, window_s: f64, band_w: f64, max_wait_s: f64) -> SettleResult {
        let latest = || self.samples.lock().unwrap().last().copied();
        let init = latest().unwrap_or_else(|| self.src.sample());
        if max_wait_s <= 0.0 || window_s <= 0.0 {
            return SettleResult { waited_s: 0.0, settled: true, start_power_w: init.power_w,
                                  end_power_w: init.power_w, end_temp_c: init.temp_c };
        }
        let t0 = now_s();
        let poll = Duration::from_secs_f64(self.interval_s.clamp(0.02, 0.25));
        let mut settled = false;
        loop {
            let now = now_s();
            {
                let s = self.samples.lock().unwrap();
                if power_settled(&s, now, window_s, band_w) {
                    settled = true;
                    break;
                }
            }
            if now - t0 >= max_wait_s {
                break;
            }
            tokio::time::sleep(poll).await;
        }
        let end = latest().unwrap_or_else(|| self.src.sample());
        SettleResult { waited_s: now_s() - t0, settled, start_power_w: init.power_w,
                       end_power_w: end.power_w, end_temp_c: end.temp_c }
    }

    pub fn begin(&mut self, name: &str) -> Window {
        // Order symmetrically with `end`: Zeus sidecar IPC first, then NVML counter and clock.
        // Any constant IPC reply latency cancels out of both `t1 - t0` and `c1 - c0`.
        if let Some(z) = self.zeus.as_mut() {
            if let Err(e) = z.begin(name) {
                self.zeus_error = Some(format!("begin: {e:#}"));
            }
        }
        let c0 = self.src.counter_j();
        let t0 = now_s();
        Window { name: name.into(), t0, t1: f64::NAN, c0, counter_j: f64::NAN, zeus_j: f64::NAN, zeus_s: f64::NAN }
    }

    pub fn end(&mut self, w: &mut Window) {
        if let Some(z) = self.zeus.as_mut() {
            match z.end(&w.name) {
                Ok((j, s)) => {
                    w.zeus_j = j;
                    w.zeus_s = s;
                }
                Err(e) => self.zeus_error = Some(format!("end: {e:#}")),
            }
        }
        w.counter_j = self.src.counter_j() - w.c0;
        w.t1 = now_s();
    }

    pub fn summarize(&self, w: &Window) -> Value {
        let s = self.samples.lock().unwrap();
        let t: Vec<f64> = s.iter().map(|x| x.t).collect();
        let p: Vec<f64> = s.iter().map(|x| x.power_w).collect();
        let pi: Vec<f64> = s.iter().map(|x| x.power_instant_w).collect();
        let inside: Vec<&Sample> = s.iter().filter(|x| x.t >= w.t0 && x.t <= w.t1).collect();
        let col = |f: fn(&Sample) -> f64| inside.iter().map(|x| f(x)).collect::<Vec<f64>>();
        let dur = w.t1 - w.t0;
        let trace_j = integrate_power(&t, &p, w.t0, w.t1);
        let trace_inst_j = if pi.iter().any(|x| x.is_finite()) { integrate_power(&t, &pi, w.t0, w.t1) } else { f64::NAN };
        let use_zeus = w.zeus_j.is_finite();
        let primary = if use_zeus { w.zeus_j } else { w.counter_j };
        let primary_dur = if use_zeus && w.zeus_s.is_finite() && w.zeus_s > 0.0 { w.zeus_s } else { dur };
        json!({
            "duration_s": dur,
            "zeus_duration_s": w.zeus_s,
            "energy_j": primary,
            "energy_source": if use_zeus { "zeus" } else { "nvml_counter" },
            "zeus_j": w.zeus_j,
            "counter_j": w.counter_j,
            "trace_j": trace_j,
            "trace_instant_j": trace_inst_j,
            "trace_vs_counter": rel_diff(trace_j, w.counter_j),
            "trace_instant_vs_counter": rel_diff(trace_inst_j, w.counter_j),
            "zeus_vs_counter": rel_diff(w.zeus_j, w.counter_j),
            "mean_power_w": if primary_dur > 0.0 { primary / primary_dur } else { f64::NAN },
            "max_power_w": max(&col(|x| x.power_w)),
            "mean_sm_clock_mhz": mean(&col(|x| x.sm_clock_mhz)),
            "mean_mem_clock_mhz": mean(&col(|x| x.mem_clock_mhz)),
            "mean_temp_c": mean(&col(|x| x.temp_c)),
            "max_temp_c": max(&col(|x| x.temp_c)),
            "peak_mem_used_gb": max(&col(|x| x.mem_used_gb)),
            "mean_util_gpu": mean(&col(|x| x.util_gpu)),
            "n_trace_samples": inside.len(),
        })
    }

    /// Write the trace as gzip CSV with times relative to `t_ref`.
    pub fn save_trace(&self, path: &Path, t_ref: f64) -> Result<()> {
        std::fs::create_dir_all(path.parent().unwrap())?;
        let tmp = path.with_extension("tmp");
        {
            let f = std::fs::File::create(&tmp)?;
            let mut gz = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            writeln!(gz, "{TRACE_FIELDS}")?;
            for s in self.samples.lock().unwrap().iter() {
                writeln!(gz, "{:.4},{},{},{},{},{},{},{:.4},{}", s.t - t_ref, s.power_w, s.power_instant_w,
                         s.energy_mj, s.sm_clock_mhz, s.mem_clock_mhz, s.temp_c, s.mem_used_gb, s.util_gpu)?;
            }
            gz.finish()?;
        }
        std::fs::rename(tmp, path)?;
        Ok(())
    }
}

impl Drop for Meter {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn summarize_uses_zeus_duration_for_mean_power() {
        let src = Arc::new(MockSource::new(Arc::new(AtomicUsize::new(0))));
        let meter = Meter::new(src, 0.1, None);
        let w = Window { name: "run".into(), t0: 1.0, t1: 11.2, c0: 0.0, counter_j: 204.0,
                         zeus_j: 200.0, zeus_s: 10.0 };
        let s = meter.summarize(&w);
        assert!((s["duration_s"].as_f64().unwrap() - 10.2).abs() < 1e-9);
        assert!((s["zeus_duration_s"].as_f64().unwrap() - 10.0).abs() < 1e-9);
        assert!((s["mean_power_w"].as_f64().unwrap() - 20.0).abs() < 1e-9);

        let w_nvml = Window { name: "run".into(), t0: 1.0, t1: 11.0, c0: 0.0, counter_j: 250.0,
                              zeus_j: f64::NAN, zeus_s: f64::NAN };
        let s_nvml = meter.summarize(&w_nvml);
        assert_eq!(s_nvml["energy_source"].as_str(), Some("nvml_counter"));
        assert!((s_nvml["mean_power_w"].as_f64().unwrap() - 25.0).abs() < 1e-9);
    }

    fn mk_sample(t: f64, p: f64) -> Sample {
        Sample { t, power_w: p, power_instant_w: p, energy_mj: f64::NAN, sm_clock_mhz: 1500.0,
                 mem_clock_mhz: 6000.0, temp_c: 45.0, mem_used_gb: 10.0, util_gpu: 0.0 }
    }

    #[test]
    fn power_settled_requires_flat_span() {
        // Too short a span (< 80% of 5.0 s)
        let short = vec![mk_sample(0.0, 20.0), mk_sample(1.0, 20.0), mk_sample(2.0, 20.0)];
        assert!(!power_settled(&short, 2.0, 5.0, 2.0));

        // Still cooling down (peak-to-peak > 2 W)
        let cooling: Vec<Sample> = (0..=50).map(|i| mk_sample(i as f64 * 0.1, 40.0 - 0.3 * i as f64)).collect();
        assert!(!power_settled(&cooling, 5.0, 5.0, 2.0));

        // Flat within 2 W over full 5 s window
        let flat: Vec<Sample> = (0..=50).map(|i| mk_sample(i as f64 * 0.1, 20.0 + (i % 2) as f64 * 0.5)).collect();
        assert!(power_settled(&flat, 5.0, 5.0, 2.0));
    }

    #[test]
    fn wait_until_settled_converges_after_cooling() {
        struct CoolingSource {
            t_start: f64,
        }
        impl PowerSource for CoolingSource {
            fn sample(&self) -> Sample {
                let t = now_s();
                let el = t - self.t_start;
                let p = if el < 0.15 { 100.0 - 500.0 * el } else { 20.0 };
                mk_sample(t, p)
            }
            fn counter_j(&self) -> f64 { 0.0 }
            fn info(&self) -> Value { json!({"name": "COOLING MOCK"}) }
        }
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let src = Arc::new(CoolingSource { t_start: now_s() });
        let mut meter = Meter::new(src, 0.01, None);
        meter.start();
        let res = rt.block_on(meter.wait_until_settled(0.15, 2.0, 2.0));
        meter.close();
        assert!(res.settled, "expected settle, got {res:?}");
        assert!(res.waited_s >= 0.25 && res.waited_s < 1.5, "waited_s={}", res.waited_s);
        assert!((res.end_power_w - 20.0).abs() <= 1.0, "end_power_w={}", res.end_power_w);
    }
}

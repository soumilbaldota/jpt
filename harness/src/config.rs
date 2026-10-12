//! Experiment configuration: the same YAML files the Python tools read
//! (`configs/*.yaml`, with `base:` inheritance), run specs and run ids.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_yaml::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Repository root: $JPT_ROOT, else the parent of the crate directory.
pub fn root() -> PathBuf {
    std::env::var_os("JPT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf())
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Workload {
    pub input_len: u32,
    pub output_len: u32,
    pub prompt_source: String,
    pub prompt_pool: u32,
    pub seed: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Measurement {
    pub min_duration_s: f64,
    pub min_waves: u32,
    pub max_waves: u32,
    pub warmup_output_len: u32,
    pub idle_s: f64,
    pub cooldown_s: f64,
    pub trace_interval_ms: f64,
    pub repetitions: u32,
    pub agreement_tolerance: f64,
    pub use_zeus: bool,
    /// Also read the energy counter in every trace sample. Off by default: on the RTX A6000
    /// (driver 575) frequent counter reads made the counter under-report (src/jpt/counter_test.py).
    #[serde(default)]
    pub trace_counter: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Server {
    pub port: u16,
    pub gpu_memory_utilization: f64,
    pub max_model_len: u32,
    pub max_num_seqs: u32,
    pub max_num_batched_tokens: u32,
    pub startup_timeout_s: u64,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Model {
    pub path: String,
    pub hf_id: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Precision {
    pub checkpoint: String,
    pub weight_bits: u32,
    pub kv_bits: u32,
    #[serde(default)]
    pub vllm_args: Vec<String>,
    /// Overrides server.gpu_memory_utilization (E6 memory-cap ablation).
    #[serde(default)]
    pub gpu_memory_gb: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Gpu {
    #[serde(rename = "match")]
    pub name_match: String,
    pub memory_gb: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Grid {
    pub models: Vec<String>,
    pub precisions: Vec<String>,
    pub batches: Vec<u32>,
    pub phases: Vec<String>,
    pub skip_over_capacity: bool,
    pub include_capacity_point: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Config {
    pub workload: Workload,
    pub measurement: Measurement,
    pub server: Server,
    pub models: BTreeMap<String, Model>,
    pub precisions: BTreeMap<String, Precision>,
    pub gpus: BTreeMap<String, Gpu>,
    pub grid: Grid,
    #[serde(skip)]
    pub path: String,
}

fn merge(base: &mut Value, over: Value) {
    match (base, over) {
        (Value::Mapping(b), Value::Mapping(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(bv) if bv.is_mapping() && v.is_mapping() => merge(bv, v),
                    _ => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

fn load_value(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut v: Value = serde_yaml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let base = v.as_mapping_mut().and_then(|m| m.remove("base"));
    if let Some(Value::String(b)) = base {
        let mut merged = load_value(&path.parent().unwrap_or(Path::new(".")).join(b))?;
        merge(&mut merged, v);
        v = merged;
    }
    Ok(v)
}

impl Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Config> {
        let mut p = path.as_ref().to_path_buf();
        if !p.is_absolute() && !p.exists() {
            p = root().join(&p);
        }
        let mut cfg: Config = serde_yaml::from_value(load_value(&p)?)
            .with_context(|| format!("config schema in {}", p.display()))?;
        cfg.path = p.display().to_string();
        Ok(cfg)
    }

    pub fn seq_len(&self) -> u32 {
        self.workload.input_len + self.workload.output_len
    }

    /// Local path vLLM serves for (model, precision).
    pub fn checkpoint_path(&self, model: &str, precision: &str) -> Result<PathBuf> {
        let m = self.models.get(model).with_context(|| format!("unknown model {model}"))?;
        let p = self.precisions.get(precision).with_context(|| format!("unknown precision {precision}"))?;
        let s = if p.checkpoint == "base" { m.path.clone() } else { p.checkpoint.replace("{model}", model) };
        let pb = PathBuf::from(s);
        Ok(if pb.is_absolute() { pb } else { root().join(pb) })
    }

    pub fn server_args(&self, precision: &str, gpu_memory_total_gb: f64) -> Vec<String> {
        let s = &self.server;
        let p = &self.precisions[precision];
        let util = match p.gpu_memory_gb {
            Some(gb) => gb / gpu_memory_total_gb,
            None => s.gpu_memory_utilization,
        };
        let mut a: Vec<String> = vec![
            "--max-model-len".into(), s.max_model_len.to_string(),
            "--max-num-seqs".into(), s.max_num_seqs.to_string(),
            "--max-num-batched-tokens".into(), s.max_num_batched_tokens.to_string(),
            "--gpu-memory-utilization".into(), format!("{util:.4}"),
        ];
        a.extend(p.vllm_args.iter().cloned());
        a.extend(s.extra_args.iter().cloned());
        a
    }

    /// Config key whose `match` occurs in the NVML name as a whole word, so "L4" does not
    /// match "L40S" and "L40" does not match "L40S"; the longest match wins.
    pub fn gpu_key_for(&self, device_name: &str) -> Option<String> {
        let whole_word = |pat: &str| {
            device_name.match_indices(pat).any(|(i, _)| {
                let after = device_name[i + pat.len()..].chars().next();
                let before = device_name[..i].chars().last();
                !after.is_some_and(|c| c.is_alphanumeric()) && !before.is_some_and(|c| c.is_alphanumeric())
            })
        };
        let mut keys: Vec<_> = self.gpus.iter().filter(|(_, g)| whole_word(&g.name_match)).collect();
        keys.sort_by_key(|(_, g)| std::cmp::Reverse(g.name_match.len()));
        keys.first().map(|(k, _)| (*k).clone())
    }

    pub fn validate(&self) -> Result<()> {
        for m in &self.grid.models {
            if !self.models.contains_key(m) {
                bail!("grid model {m} not in models");
            }
        }
        for p in &self.grid.precisions {
            if !self.precisions.contains_key(p) {
                bail!("grid precision {p} not in precisions");
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RunSpec {
    pub gpu: String,
    pub model: String,
    pub precision: String,
    pub phase: String,
    pub batch: u32,
    pub rep: u32,
    pub input_len: u32,
    pub output_len: u32,
}

impl RunSpec {
    pub fn new(cfg: &Config, gpu: &str, model: &str, precision: &str, phase: &str, batch: u32, rep: u32) -> Self {
        RunSpec {
            gpu: gpu.into(),
            model: model.into(),
            precision: precision.into(),
            phase: phase.into(),
            batch,
            rep,
            input_len: cfg.workload.input_len,
            output_len: if phase == "decode" { cfg.workload.output_len } else { 1 },
        }
    }

    pub fn run_id(&self) -> String {
        format!("{}__{}__{}__{}__b{:03}__r{}", self.gpu, self.model, self.precision, self.phase, self.batch, self.rep)
    }

    pub fn to_json(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).unwrap();
        v["run_id"] = self.run_id().into();
        v
    }
}

/// SplitMix64: a tiny, fully specified PRNG so the shuffle never depends on a crate version.
struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Batch order for one repetition, shuffled so thermal drift is not aliased onto batch size.
pub fn batch_order(batches: &[u32], rep: u32) -> Vec<u32> {
    let mut b = batches.to_vec();
    let mut rng = SplitMix64(1000 + rep as u64);
    for i in (1..b.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        b.swap(i, j);
    }
    b
}

/// Split requested batches into (to_run, skipped_over_capacity); add the capacity point if asked.
pub fn plan_batches(grid: &Grid, batches: &[u32], fit: Option<u32>) -> (Vec<u32>, Vec<u32>) {
    let Some(fit) = fit else { return (batches.to_vec(), vec![]) };
    if !grid.skip_over_capacity {
        return (batches.to_vec(), vec![]);
    }
    let mut run: Vec<u32> = batches.iter().copied().filter(|&b| b <= fit).collect();
    let skipped: Vec<u32> = batches.iter().copied().filter(|&b| b > fit).collect();
    if !skipped.is_empty() && grid.include_capacity_point && fit >= 1 && !run.contains(&fit) {
        run.push(fit);
    }
    (run, skipped)
}

/// Every run of one (gpu, model, precision) group, in execution order.
pub fn group_specs(cfg: &Config, gpu: &str, model: &str, precision: &str, batches: &[u32],
                   phases: &[String], reps: u32) -> Vec<RunSpec> {
    let mut v = vec![];
    for r in 0..reps {
        for b in batch_order(batches, r) {
            for ph in phases {
                v.push(RunSpec::new(cfg, gpu, model, precision, ph, b, r));
            }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config::load(root().join("configs/experiment.yaml")).unwrap()
    }

    #[test]
    fn loads_and_inherits() {
        let c = cfg();
        c.validate().unwrap();
        let s = Config::load(root().join("configs/smoke.yaml")).unwrap();
        assert_eq!(s.workload.input_len, 32);
        assert_eq!(s.server.max_num_seqs, c.server.max_num_seqs); // inherited
    }

    #[test]
    fn run_ids_unique_and_prefill_len() {
        let c = cfg();
        let phases = c.grid.phases.clone();
        let specs = group_specs(&c, "a6000", "granite-3.3-8b", "bf16", &c.grid.batches, &phases, 3);
        assert_eq!(specs.len(), 5 * 2 * 3);
        let ids: std::collections::HashSet<_> = specs.iter().map(|s| s.run_id()).collect();
        assert_eq!(ids.len(), specs.len());
        assert!(specs.iter().filter(|s| s.phase == "prefill").all(|s| s.output_len == 1));
        assert_eq!(specs[0].run_id().split("__").count(), 6);
    }

    #[test]
    fn shuffle_is_a_permutation_and_differs_by_rep() {
        let b = [1, 4, 16, 28, 64];
        let o0 = batch_order(&b, 0);
        let mut s = o0.clone();
        s.sort();
        assert_eq!(s, b);
        assert!((0..3).map(|r| batch_order(&b, r)).collect::<std::collections::HashSet<_>>().len() > 1);
        assert_eq!(batch_order(&b, 2), batch_order(&b, 2));
    }

    #[test]
    fn capacity_planning() {
        let c = cfg();
        assert_eq!(plan_batches(&c.grid, &[1, 4, 16, 28, 64], Some(9)), (vec![1, 4, 9], vec![16, 28, 64]));
        assert_eq!(plan_batches(&c.grid, &[1, 4, 16], Some(70)), (vec![1, 4, 16], vec![]));
        assert_eq!(plan_batches(&c.grid, &[1, 4], None), (vec![1, 4], vec![]));
    }

    #[test]
    fn gpu_key_longest_match() {
        let c = cfg();
        assert_eq!(c.gpu_key_for("NVIDIA L40S").as_deref(), Some("l40s"));
        assert_eq!(c.gpu_key_for("NVIDIA L40").as_deref(), Some("l40"));
        assert_eq!(c.gpu_key_for("NVIDIA RTX A6000").as_deref(), Some("a6000"));
        assert_eq!(c.gpu_key_for("NVIDIA RTX PRO 6000 Blackwell Server Edition").as_deref(), Some("rtxpro6000"));
        assert_eq!(c.gpu_key_for("NVIDIA H100 PCIe").as_deref(), Some("h100"));
        assert_eq!(c.gpu_key_for("NVIDIA L4").as_deref(), Some("l4"));
        assert_eq!(c.gpu_key_for("Tesla V100"), None);
    }
}

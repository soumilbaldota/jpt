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
    /// Wait up to this many seconds for GPU power to settle before opening the idle window (0 disables).
    #[serde(default)]
    pub idle_settle_max_s: f64,
    /// Trailing window length (s) over which board power must stay flat to count as settled.
    #[serde(default = "default_settle_window")]
    pub idle_settle_window_s: f64,
    /// Allowed peak-to-peak power band (W) over `idle_settle_window_s` to count as settled.
    #[serde(default = "default_settle_band")]
    pub idle_settle_band_w: f64,
    /// Spread closed-loop worker launches across `stagger_fraction * warmup_req_s` (0 disables).
    #[serde(default)]
    pub stagger_fraction: f64,
    /// Measure an interior steady-state window in closed-loop runs (open once all workers are
    /// active, close before draining in-flight requests) to remove ramp-up and tail-drain bias.
    #[serde(default)]
    pub steady_state_window: bool,
}

fn default_settle_window() -> f64 {
    5.0
}

fn default_settle_band() -> f64 {
    2.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Server {
    pub port: u16,
    pub gpu_memory_utilization: f64,
    /// Clamped per model to `models.<m>.max_context` (E7 asks for more than Llama-3 has).
    pub max_model_len: u32,
    pub max_num_seqs: u32,
    pub max_num_batched_tokens: u32,
    pub startup_timeout_s: u64,
    #[serde(default)]
    pub extra_args: Vec<String>,
    /// GPUs per server (E10). The meter sums every GPU the server uses.
    #[serde(default = "one")]
    pub tensor_parallel_size: u32,
    #[serde(default)]
    pub exe: Option<String>,
}

fn one() -> u32 {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Model {
    pub path: String,
    pub hf_id: String,
    /// The model's trained context (config.json max_position_embeddings).
    #[serde(default)]
    pub max_context: Option<u32>,
    /// Checkpoints served from node-local disk per precision (`python -m jpt.stage`).
    #[serde(default)]
    pub stage: BTreeMap<String, Stage>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Stage {
    pub repo: String,
    pub revision: String,
}

/// Node-local directory for staged checkpoints (same rule as src/jpt/stage.py).
pub fn stage_root() -> PathBuf {
    std::env::var_os("JPT_STAGE").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("/local/jpt-stage-{}", std::env::var("USER").unwrap_or_else(|_| "user".into()))))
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
    /// (input, output) token pairs (E7/E8). Default: the workload's single pair.
    #[serde(default)]
    pub lengths: Option<Vec<[u32; 2]>>,
}

/// Open-loop (Poisson) arrivals, E9. Phase "open" runs one spec per load level.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OpenLoop {
    /// Offered load as a fraction of the closed-loop capacity (requests/s at the largest batch).
    pub loads: Vec<f64>,
    /// JSON {gpu: {model: {precision: requests_per_s}}} written by `python -m jpt.openloop`.
    pub rates_file: String,
    /// Arrivals run this long before the measured window opens (queue reaches steady state).
    pub warmup_s: f64,
    /// Minimum measured window; stretched at low rates to hold `min_window_arrivals` expected
    /// arrivals (the window's token count is Poisson: CV ~ 1/sqrt(arrivals)).
    pub window_s: f64,
    #[serde(default)]
    pub min_window_arrivals: f64,
    /// After the window, arrivals continue until every request that arrived in it has finished.
    pub max_drain_s: f64,
}

impl OpenLoop {
    pub fn window_for(&self, rate_rps: f64) -> f64 {
        self.window_s.max(self.min_window_arrivals / rate_rps)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Config {
    /// "grid" (E3, E5, E6: run ids without a prefix) or an extension tag such as "e7".
    #[serde(default = "grid_tag")]
    pub experiment: String,
    pub workload: Workload,
    pub measurement: Measurement,
    pub server: Server,
    pub models: BTreeMap<String, Model>,
    pub precisions: BTreeMap<String, Precision>,
    pub gpus: BTreeMap<String, Gpu>,
    pub grid: Grid,
    #[serde(default)]
    pub openloop: Option<OpenLoop>,
    #[serde(skip)]
    pub path: String,
}

fn grid_tag() -> String {
    "grid".into()
}

/// Experiment of a run id or group name: extensions start with "e<digits>__", the main
/// grid's start with a GPU key.
pub fn experiment_of(name: &str) -> &str {
    match name.split_once("__") {
        Some((t, _)) if t.len() > 1 && t.starts_with('e') && t[1..].chars().all(|c| c.is_ascii_digit()) => t,
        _ => "grid",
    }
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

    /// Prefix of run ids, capacity files, claims and failure records ("" for the main grid).
    pub fn exp_prefix(&self) -> String {
        if self.experiment == "grid" { String::new() } else { format!("{}__", self.experiment) }
    }

    pub fn group_name(&self, gpu: &str, model: &str, precision: &str) -> String {
        format!("{}{gpu}__{model}__{precision}", self.exp_prefix())
    }

    pub fn max_model_len(&self, model: &str) -> u32 {
        let ctx = self.models.get(model).and_then(|m| m.max_context).unwrap_or(u32::MAX);
        self.server.max_model_len.min(ctx)
    }

    /// (input, output) pairs this model can serve under the experiment's max_model_len.
    pub fn length_pairs(&self, model: &str) -> Vec<(u32, u32)> {
        let all = match &self.grid.lengths {
            Some(v) => v.iter().map(|p| (p[0], p[1])).collect(),
            None => vec![(self.workload.input_len, self.workload.output_len)],
        };
        let max = self.max_model_len(model);
        all.into_iter().filter(|(i, o)| i + o <= max).collect()
    }

    /// Prompts per pool of `input_len`-token prompts: the grid's pool for prompts up to the
    /// workload length, then a fixed token budget (64 prompts of 32K tokens, ...).
    pub fn prompt_pool_size(&self, input_len: u32) -> u32 {
        let w = &self.workload;
        let budget = w.prompt_pool as u64 * w.input_len as u64;
        ((budget / input_len as u64) as u32).clamp(16, w.prompt_pool)
    }

    /// Local path vLLM serves for (model, precision).
    pub fn checkpoint_path(&self, model: &str, precision: &str) -> Result<PathBuf> {
        let m = self.models.get(model).with_context(|| format!("unknown model {model}"))?;
        let p = self.precisions.get(precision).with_context(|| format!("unknown precision {precision}"))?;
        if let Some(st) = m.stage.get(precision) {
            return Ok(stage_root().join(format!("{}@{}", st.repo.replace('/', "__"), &st.revision[..12])));
        }
        let s = if p.checkpoint == "base" { m.path.clone() } else { p.checkpoint.replace("{model}", model) };
        let pb = PathBuf::from(s);
        Ok(if pb.is_absolute() { pb } else { root().join(pb) })
    }

    pub fn server_args(&self, model: &str, precision: &str, gpu_memory_total_gb: f64) -> Vec<String> {
        let s = &self.server;
        let p = &self.precisions[precision];
        let util = match p.gpu_memory_gb {
            Some(gb) => gb / gpu_memory_total_gb,
            None => s.gpu_memory_utilization,
        };
        let mut a: Vec<String> = vec![
            "--max-model-len".into(), self.max_model_len(model).to_string(),
            "--max-num-seqs".into(), s.max_num_seqs.to_string(),
            "--max-num-batched-tokens".into(), s.max_num_batched_tokens.to_string(),
            "--gpu-memory-utilization".into(), format!("{util:.4}"),
        ];
        if s.tensor_parallel_size > 1 {
            a.extend(["--tensor-parallel-size".into(), s.tensor_parallel_size.to_string()]);
        }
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
        if self.experiment != "grid" && experiment_of(&self.exp_prefix()) != self.experiment {
            bail!("experiment tag must be 'grid' or e<digits>, got {}", self.experiment);
        }
        if self.grid.phases.iter().any(|p| p == "open") && self.grid.phases.len() > 1 {
            bail!("phase 'open' cannot be mixed with closed-loop phases in one experiment");
        }
        if self.experiment == "grid" && self.grid.lengths.is_some() {
            bail!("grid.lengths needs an experiment tag (run ids of the main grid carry no lengths)");
        }
        if self.grid.phases.iter().any(|p| p == "open") && self.openloop.is_none() {
            bail!("phase 'open' needs an openloop section");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSpec {
    pub gpu: String,
    pub model: String,
    pub precision: String,
    pub phase: String,
    pub batch: u32,
    pub rep: u32,
    pub input_len: u32,
    pub output_len: u32,
    #[serde(default = "grid_tag")]
    pub exp: String,
    /// Open loop only: offered load (fraction of capacity) and the Poisson rate it maps to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_rps: Option<f64>,
}

impl RunSpec {
    pub fn new(cfg: &Config, gpu: &str, model: &str, precision: &str, phase: &str, batch: u32, rep: u32) -> Self {
        Self::with_lengths(cfg, gpu, model, precision, phase, batch, rep, cfg.workload.input_len, cfg.workload.output_len)
    }

    /// `output_len` is the decode length; prefill runs always generate 1 token.
    #[allow(clippy::too_many_arguments)]
    pub fn with_lengths(cfg: &Config, gpu: &str, model: &str, precision: &str, phase: &str, batch: u32, rep: u32,
                        input_len: u32, output_len: u32) -> Self {
        RunSpec {
            gpu: gpu.into(),
            model: model.into(),
            precision: precision.into(),
            phase: phase.into(),
            batch,
            rep,
            input_len,
            output_len: if phase == "prefill" { 1 } else { output_len },
            exp: cfg.experiment.clone(),
            load: None,
            rate_rps: None,
        }
    }

    pub fn run_id(&self) -> String {
        let base = format!("{}__{}__{}__{}", self.gpu, self.model, self.precision, self.phase);
        if self.exp == "grid" {
            return format!("{base}__b{:03}__r{}", self.batch, self.rep);
        }
        match self.load {
            // load in units of 1e-4 (1/32 -> l00313)
            Some(l) => format!("{}__{base}__l{:05}__r{}", self.exp, (l * 1e4).round() as u32, self.rep),
            None => format!("{}__{base}__b{:03}__i{:05}_o{:04}__r{}", self.exp, self.batch, self.input_len, self.output_len,
                            self.rep),
        }
    }

    pub fn to_json(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).unwrap();
        v["run_id"] = self.run_id().into();
        v
    }
}

/// SplitMix64: a tiny, fully specified PRNG so the shuffle never depends on a crate version.
pub struct SplitMix64(pub u64);
impl SplitMix64 {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl SplitMix64 {
    /// Uniform in (0, 1].
    pub fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }
}

/// Fisher-Yates with SplitMix64(1000 + rep).
fn shuffled<T: Clone>(items: &[T], rep: u32) -> Vec<T> {
    let mut b = items.to_vec();
    let mut rng = SplitMix64(1000 + rep as u64);
    for i in (1..b.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        b.swap(i, j);
    }
    b
}

/// Batch order for one repetition, shuffled so thermal drift is not aliased onto batch size.
pub fn batch_order(batches: &[u32], rep: u32) -> Vec<u32> {
    shuffled(batches, rep)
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

/// Closed-loop cells (batch, input, output) of a length sweep: every pair at every batch whose
/// sequences fit in the KV cache (`kv_tokens`, None = no limit known). No capacity point:
/// the sweep compares the same batches across lengths.
pub fn sweep_cells(cfg: &Config, model: &str, batches: &[u32], kv_tokens: Option<u64>) -> (Vec<(u32, u32, u32)>, Vec<(u32, u32, u32)>) {
    let (mut run, mut skipped) = (vec![], vec![]);
    for (i, o) in cfg.length_pairs(model) {
        for &b in batches {
            let fits = kv_tokens.is_none_or(|t| b as u64 * (i + o) as u64 <= t) || !cfg.grid.skip_over_capacity;
            if fits { run.push((b, i, o)) } else { skipped.push((b, i, o)) }
        }
    }
    (run, skipped)
}

/// Runs of a length sweep in execution order: the cells are shuffled per repetition; a
/// prefill run (input, 1 token) is added once per (batch, input).
pub fn sweep_specs(cfg: &Config, gpu: &str, model: &str, precision: &str, cells: &[(u32, u32, u32)],
                   phases: &[String], reps: u32) -> Vec<RunSpec> {
    let mut v = vec![];
    for r in 0..reps {
        let mut prefilled = std::collections::HashSet::new();
        for (b, i, o) in shuffled(cells, r) {
            for ph in phases {
                if ph == "prefill" && !prefilled.insert((b, i)) {
                    continue;
                }
                v.push(RunSpec::with_lengths(cfg, gpu, model, precision, ph, b, r, i, o));
            }
        }
    }
    v
}

/// Open-loop runs: every load level per repetition (order shuffled per repetition).
pub fn open_specs(cfg: &Config, gpu: &str, model: &str, precision: &str, capacity_rps: f64, reps: u32) -> Vec<RunSpec> {
    let loads = cfg.openloop.as_ref().map(|o| o.loads.clone()).unwrap_or_default();
    let mut v = vec![];
    for r in 0..reps {
        for l in shuffled(&loads, r) {
            let mut s = RunSpec::new(cfg, gpu, model, precision, "open", 0, r);
            s.load = Some(l);
            s.rate_rps = Some(l * capacity_rps);
            v.push(s);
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

    #[test]
    fn experiment_tags() {
        assert_eq!(experiment_of("e7__a6000__granite-3.3-8b__bf16__decode__b001__i00128_o1024__r0"), "e7");
        assert_eq!(experiment_of("a6000__granite-3.3-8b__bf16__decode__b001__r0"), "grid");
        assert_eq!(experiment_of("l40s__llama-3-8b__int4-kv16"), "grid");
        assert_eq!(experiment_of("e__x"), "grid");
        let mut c = cfg();
        c.grid.lengths = Some(vec![[128, 1024]]);
        assert!(c.validate().is_err(), "the main grid cannot carry lengths");
        c.experiment = "ctx".into();
        assert!(c.validate().is_err(), "tags are e<digits>");
        c.experiment = "e7".into();
        c.validate().unwrap();
    }

    #[test]
    fn context_sweep_plan() {
        let c = Config::load(root().join("configs/e7_context.yaml")).unwrap();
        c.validate().unwrap();
        assert_eq!(c.max_model_len("granite-3.3-8b"), 66560);
        assert_eq!(c.max_model_len("llama-3-8b"), 8192);
        assert_eq!(c.length_pairs("granite-3.3-8b").len(), 10);
        assert_eq!(c.length_pairs("llama-3-8b").iter().map(|p| p.0).max(), Some(4096));
        assert!(c.server_args("llama-3-8b", "bf16", 48.0).windows(2).any(|w| w[0] == "--max-model-len" && w[1] == "8192"));
        // L40S Granite BF16 KV capacity (results/raw/capacity__l40s__granite-3.3-8b__bf16.json)
        let (cells, skipped) = sweep_cells(&c, "granite-3.3-8b", &c.grid.batches, Some(152_928));
        let max_in = |b: u32| cells.iter().filter(|x| x.0 == b).map(|x| x.1).max().unwrap();
        assert_eq!((max_in(1), max_in(16), max_in(64)), (65536, 8192, 1024));
        assert_eq!(cells.len() + skipped.len(), 30);
        let specs = sweep_specs(&c, "l40s", "granite-3.3-8b", "bf16", &cells, &c.grid.phases, 3);
        assert_eq!(specs.len(), 3 * 2 * cells.len()); // one prefill per (batch, input): inputs are distinct here
        let ids: std::collections::HashSet<_> = specs.iter().map(|s| s.run_id()).collect();
        assert_eq!(ids.len(), specs.len());
        let d = specs.iter().find(|s| s.phase == "decode" && s.input_len == 4096 && s.batch == 16 && s.rep == 2).unwrap();
        assert_eq!(d.run_id(), "e7__l40s__granite-3.3-8b__bf16__decode__b016__i04096_o1024__r2");
        let pf = specs.iter().find(|s| s.phase == "prefill" && s.input_len == 65536).unwrap();
        assert_eq!((pf.output_len, pf.batch), (1, 1));
        // the shuffle differs by repetition, and resumption depends only on the capacity
        let order = |r: u32| specs.iter().filter(|s| s.rep == r).map(|s| (s.batch, s.input_len)).collect::<Vec<_>>();
        assert_ne!(order(0), order(1));
        assert_eq!(sweep_specs(&c, "l40s", "granite-3.3-8b", "bf16", &cells, &c.grid.phases, 3), specs);
    }

    #[test]
    fn output_sweep_shares_one_prefill_input() {
        let c = Config::load(root().join("configs/e8_output.yaml")).unwrap();
        let (cells, _) = sweep_cells(&c, "llama-3-8b", &c.grid.batches, None);
        assert_eq!(cells.len(), 18);
        let mut phases = c.grid.phases.clone();
        phases.push("prefill".into());
        let specs = sweep_specs(&c, "a6000", "llama-3-8b", "bf16", &cells, &phases, 1);
        assert_eq!(specs.iter().filter(|s| s.phase == "prefill").count(), 3); // (b, 1024) for b in 1, 16, 64
    }

    #[test]
    fn open_loop_plan() {
        let c = Config::load(root().join("configs/e9_openloop.yaml")).unwrap();
        c.validate().unwrap();
        let specs = open_specs(&c, "a6000", "llama-3-8b", "bf16", 2.0, 3);
        assert_eq!(specs.len(), 6 * 3);
        let s = specs.iter().find(|s| s.load == Some(0.0625) && s.rep == 1).unwrap();
        assert_eq!(s.run_id(), "e9__a6000__llama-3-8b__bf16__open__l00625__r1");
        assert_eq!(s.rate_rps, Some(0.125));
        let o = c.openloop.as_ref().unwrap();
        assert_eq!(o.window_for(0.125), 384.0); // 48 arrivals at 0.125/s
        assert_eq!(o.window_for(2.0), 180.0);
        let ids: std::collections::HashSet<_> = specs.iter().map(|s| s.run_id()).collect();
        assert_eq!(ids.len(), specs.len());
        let mut bad = c.clone();
        bad.grid.phases = vec!["open".into(), "decode".into()];
        assert!(bad.validate().is_err());
    }

    #[test]
    fn tensor_parallel_args() {
        let c = Config::load(root().join("configs/e10_tp.yaml")).unwrap();
        let a = c.server_args("qwen3-30b-a3b", "bf16", 48.0);
        assert!(a.windows(2).any(|w| w[0] == "--tensor-parallel-size" && w[1] == "2"));
        assert!(!cfg().server_args("llama-3-8b", "bf16", 48.0).contains(&"--tensor-parallel-size".to_string()));
        // the main grid's arguments are unchanged (max_model_len 2,176)
        assert!(cfg().server_args("granite-3.3-8b", "bf16", 48.0).windows(2).any(|w| w[0] == "--max-model-len" && w[1] == "2176"));
    }

    #[test]
    fn prompt_pools() {
        let c = cfg();
        assert_eq!(c.prompt_pool_size(1024), 2048); // the main grid's pool
        assert_eq!(c.prompt_pool_size(128), 2048);
        assert_eq!(c.prompt_pool_size(65536), 32);
        assert_eq!(c.prompt_pool_size(1 << 20), 16);
    }
}

//! Hugging Face `config.json` -> normalized ModelSpec.
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Deserialize)]
struct RawLayerQuant {
    quant_algo: String,
    group_size: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct RawQuant {
    quant_method: Option<String>,
    quant_algo: Option<String>,
    bits: Option<u32>,
    /// GPTQ uses -1 for per-channel scales, so this must be signed.
    group_size: Option<i64>,
    /// ModelOpt `MIXED_PRECISION`: module path -> that module's scheme. Kept as raw JSON and read
    /// only during format detection, so `--format` can override a map this parser would reject.
    quantized_layers: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    #[serde(default)]
    architectures: Vec<String>,
    model_type: Option<String>,
    hidden_size: u32,
    intermediate_size: Option<u32>,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: Option<u32>,
    head_dim: Option<u32>,
    vocab_size: u32,
    #[serde(default = "default_eps")]
    rms_norm_eps: f64,
    rope_theta: Option<f64>,
    max_position_embeddings: Option<u32>,
    #[serde(default)]
    tie_word_embeddings: bool,
    // MoE (names differ across families)
    #[serde(alias = "num_local_experts", alias = "n_routed_experts")]
    num_experts: Option<u32>,
    num_experts_per_tok: Option<u32>,
    moe_intermediate_size: Option<u32>,
    n_shared_experts: Option<u32>,
    shared_expert_intermediate_size: Option<u32>,
    /// Whether the top-k routing weights are renormalized to sum to 1.
    norm_topk_prob: Option<bool>,
    /// Raw JSON, decoded only during format detection: with `--format` it is never interpreted,
    /// so malformed quantization metadata cannot block an override.
    quantization_config: Option<serde_json::Value>,
    rope_scaling: Option<serde_json::Value>,
    /// Newer HF configs put `rope_theta`, `rope_type` and partial-rotary fields here.
    rope_parameters: Option<serde_json::Value>,
    partial_rotary_factor: Option<f64>,
    attention_bias: Option<bool>,
    /// Present only on MLA models (DeepSeek V2/V3), which this engine does not plan.
    kv_lora_rank: Option<u32>,
    /// Per-layer attention kind on hybrid models (`linear_attention` / `full_attention`).
    layer_types: Option<Vec<String>>,
}
fn default_eps() -> f64 { 1e-6 }
fn is_zero(x: &u32) -> bool { *x == 0 }

/// Fields only the `qwen4_exp` (Qwen3.8 Flash Next) hybrid carries. All are required for it.
#[derive(Debug, Deserialize)]
struct RawHybrid {
    /// Checked by `hybrid_errors` from the raw body; kept here so its type is checked and the gap
    /// report's unread-key walk counts it as read.
    #[allow(dead_code)]
    full_attention_interval: Option<u32>,
    // Gated DeltaNet (linear attention)
    linear_num_key_heads: Option<u32>,
    linear_num_value_heads: Option<u32>,
    linear_key_head_dim: Option<u32>,
    linear_value_head_dim: Option<u32>,
    linear_conv_kernel_dim: Option<u32>,
    // Sparse full attention (QSA) and its indexer
    output_gate_type: Option<String>,
    indexer_n_heads: Option<u32>,
    indexer_head_dim: Option<u32>,
    indexer_kv_heads: Option<u32>,
    indexer_compress_ratio: Option<u32>,
    indexer_budget: Option<u32>,
    // HyperConnection residual
    hc_count: Option<u32>,
    hc_lowrank: Option<u32>,
    // Per-layer n-gram embedding
    ple_layer_ids: Option<Vec<u32>>,
    ple_embed_dim: Option<u32>,
    ple_conv_kernel_size: Option<u32>,
    ngram_size: Option<u32>,
    heads_per_ngram: Option<u32>,
    ngram_vocab_size_base: Option<u64>,
    split_ngram_parts: Option<u32>,
    make_ngram_vocab_size_divisible_by: Option<u32>,
    // Multi-token prediction draft layers (also given as `mtp.num_hidden_layers`)
    mtp_num_hidden_layers: Option<u32>,
    mtp: Option<RawMtp>,
    // Whether MTP drafts after the first in a round reuse the first draft's indexer selection
    // (vLLM's `index_share_for_mtp_iteration`). When absent, vLLM's `Qwen4ExpTextConfig` defaults
    // it to true; `speculation::choose` applies that default (design D6).
    index_share_for_mtp_iteration: Option<bool>,
    // Keys with one implemented value, each checked by `hybrid_errors` from the raw body: kept here
    // so their types are checked and the gap report's unread-key walk counts them as read.
    #[allow(dead_code)]
    hidden_act: Option<String>,
    #[allow(dead_code)]
    mamba_ssm_dtype: Option<String>,
    #[allow(dead_code)]
    mtp_use_dedicated_embeddings: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RawMtp {
    num_hidden_layers: Option<u32>,
    // Checked by `hybrid_errors` from the raw body, as `RawHybrid`'s single-value keys.
    #[allow(dead_code)]
    hybrid: Option<bool>,
    #[allow(dead_code)]
    layer_types: Option<Vec<String>>,
    #[allow(dead_code)]
    mtp_use_hidden_state_from_layer: Option<serde_json::Value>,
    #[allow(dead_code)]
    rope_theta: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub enum WeightFormat {
    Bf16,
    /// 4-bit weights, bf16 activations, one bf16 scale per `group` weights.
    W4A16 { group: u32 },
    /// NVFP4: e2m1 weights + e4m3 scale per 16 elements (+ fp32 tensor scale).
    Nvfp4,
    /// NVFP4 storage used weight-only (ModelOpt `W4A16_NVFP4`): same bytes as NVFP4, but the
    /// activations stay BF16 in every phase (no static activation scale to quantize them with).
    Nvfp4WeightOnly,
    /// MXFP8: e4m3 weights + a power-of-two (UE8M0) scale per 32 elements.
    Mxfp8,
}

impl WeightFormat {
    /// Average bytes per weight element including scales.
    pub fn bytes_per_elem(&self) -> f64 {
        match self {
            WeightFormat::Bf16 => 2.0,
            WeightFormat::W4A16 { group } => 0.5 + 2.0 / *group as f64,
            WeightFormat::Nvfp4 | WeightFormat::Nvfp4WeightOnly => 0.5 + 1.0 / 16.0,
            WeightFormat::Mxfp8 => 1.0 + 1.0 / 32.0,
        }
    }
}

/// Per-module weight formats from a ModelOpt `MIXED_PRECISION` checkpoint. Modules absent from
/// the map are BF16 (or F32 for norms and state parameters).
#[derive(Debug, Clone, Default, Serialize)]
#[serde(transparent)]
pub struct FormatMap {
    pub modules: BTreeMap<String, WeightFormat>,
}

/// Prefixes under which a checkpoint may place its language model's modules.
pub const TEXT_PREFIXES: [&str; 5] = ["", "model.", "model.language_model.", "language_model.", "language_model.model."];

/// A module path with any language-model prefix removed (`model.language_model.layers.0.x` ->
/// `layers.0.x`). Paths of other towers keep their tower name (`model.visual.x` -> `visual.x`).
pub fn strip_text_prefix(path: &str) -> &str {
    for p in ["model.language_model.", "language_model.model.", "language_model.", "model."] {
        if let Some(r) = path.strip_prefix(p) {
            return r;
        }
    }
    path
}

impl FormatMap {
    pub fn is_empty(&self) -> bool { self.modules.is_empty() }
    /// Format of the module at exactly `path`, if the map lists it.
    pub fn get(&self, path: &str) -> Option<WeightFormat> { self.modules.get(path).copied() }
}

/// RoPE frequency scaling. Only Llama 3's scheme is implemented; others are rejected at parse time.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub enum RopeScaling {
    Llama3 { factor: f64, low_freq_factor: f64, high_freq_factor: f64, original_max_pos: u32 },
}

#[derive(Debug, Clone, Serialize)]
pub struct Moe {
    pub num_experts: u32,
    pub experts_per_tok: u32,
    pub expert_intermediate: u32,
    pub shared_experts: u32,
    /// Total width of the shared expert(s); 0 without shared experts.
    #[serde(skip_serializing_if = "is_zero")]
    pub shared_intermediate: u32,
    /// The top-k softmax weights are divided by their sum. Explicit in the config, else the
    /// family's default as vLLM routes it: Mixtral always (softmax over the selected logits),
    /// Qwen3-Next and Qwen3.8 Flash Next yes (`getattr(config, "norm_topk_prob", True)`), other
    /// families HF's default, no.
    pub norm_topk_prob: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum LayerKind {
    /// Gated DeltaNet: recurrent linear attention with a fixed-size state.
    LinearAttention,
    /// Sparse full attention (QSA): each query reads indexer-selected positions.
    FullAttention,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gdn {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
}

impl Gdn {
    /// `in_proj_qkv` output: q and k (key heads) plus v (value heads).
    pub fn qkv_dim(&self) -> u32 { 2 * self.key_heads * self.key_head_dim + self.value_heads * self.value_head_dim }
    pub fn value_dim(&self) -> u32 { self.value_heads * self.value_head_dim }
    /// FP32 recurrent state: one key_dim x value_dim matrix per value head.
    pub fn state_bytes(&self) -> u64 { self.value_heads as u64 * self.key_head_dim as u64 * self.value_head_dim as u64 * 4 }
    /// BF16 conv1d state: the previous `conv_kernel - 1` inputs of every `in_proj_qkv` channel.
    pub fn conv_state_bytes(&self) -> u64 { self.qkv_dim() as u64 * (self.conv_kernel as u64 - 1) * 2 }
}

#[derive(Debug, Clone, Serialize)]
pub struct Qsa {
    /// `q_proj` also emits a per-element output gate (sigmoid), doubling its rows.
    pub output_gate: bool,
    pub indexer_heads: u32,
    pub indexer_head_dim: u32,
    pub indexer_kv_heads: u32,
    pub compress_ratio: u32,
    pub budget: u32,
}

impl Qsa {
    /// Positions one query attends to: `budget` selected positions plus the trailing tokens of a
    /// compression group that is not complete yet.
    pub fn selected_positions(&self) -> u32 { self.budget + self.compress_ratio - 1 }
    /// `index_qk_proj` output: indexer queries plus indexer keys.
    pub fn index_qk_dim(&self) -> u32 { (self.indexer_heads + self.indexer_kv_heads) * self.indexer_head_dim }
}

#[derive(Debug, Clone, Serialize)]
pub struct HyperConnection {
    /// Residual streams; the residual state is `streams * hidden` wide.
    pub streams: u32,
    /// Width of each mixer's low-rank projection.
    pub lowrank: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Ple {
    pub layer_ids: Vec<u32>,
    #[serde(skip)]
    pub eos_token: Option<u32>,
    pub embed_dim: u32,
    pub conv_kernel: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub vocab_base: u64,
    /// Shards the table is stored in (`split_ngram_parts`); the loader needs it, the planner doesn't.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_parts: Option<u32>,
    /// The per-head table sizes sum to a multiple of this before splitting
    /// (`make_ngram_vocab_size_divisible_by`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vocab_multiple: Option<u32>,
    /// Table rows as checked in a checkpoint (shards x rows per shard), when known; the budget then
    /// prices the table at this size instead of `heads * vocab_base`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checked_rows: Option<u64>,
}

impl Ple {
    /// One head set per n-gram order 2..=ngram_size.
    pub fn heads(&self) -> u32 { (self.ngram_size - 1) * self.heads_per_ngram }
    pub fn head_dim(&self) -> u32 { self.embed_dim / self.heads() }
    /// Table rows: as checked in a checkpoint when known, else `heads * vocab_base`. The
    /// checkpoint's per-head tables are prime-sized near `vocab_base` and padded, so the true count
    /// differs by a few parts per million.
    pub fn table_rows(&self) -> u64 { self.checked_rows.unwrap_or(self.heads() as u64 * self.vocab_base) }
}

#[derive(Debug, Clone, Serialize)]
pub struct Mrope {
    pub partial_rotary_factor: f64,
    pub sections: Vec<u32>,
    pub interleaved: bool,
}

impl Mrope {
    /// The leading dimensions of each head that RoPE rotates (see [`rotary_dim`]).
    pub fn rotary_dim(&self, head_dim: u32) -> u32 { rotary_dim(head_dim, self.partial_rotary_factor) }
}

/// The leading dimensions of a head that RoPE rotates, as transformers computes them:
/// `int(head_dim * partial_rotary_factor)`, the product in f64 and truncated toward zero.
/// `tests/rope_golden.rs` checks it against transformers' own rotary module.
pub fn rotary_dim(head_dim: u32, partial_rotary_factor: f64) -> u32 { (head_dim as f64 * partial_rotary_factor) as u32 }

#[derive(Debug, Clone, Serialize)]
pub struct Hybrid {
    pub schedule: Vec<LayerKind>,
    pub gdn: Gdn,
    pub qsa: Qsa,
    pub hc: HyperConnection,
    pub ple: Ple,
    pub mrope: Mrope,
    pub mtp_layers: u32,
    /// The checkpoint's `index_share_for_mtp_iteration` as written: whether MTP drafts after the
    /// first in a round reuse the first draft's indexer selection. `None` when the config does not
    /// set it (then absent from plan.json); `speculation::choose` then shares, as vLLM does.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub mtp_index_share: Option<bool>,
}

impl Hybrid {
    pub fn count(&self, k: LayerKind) -> u32 { self.schedule.iter().filter(|&&x| x == k).count() as u32 }
    /// Mixers per token: one before attention and one before the MLP in every layer, plus a final
    /// mixer (without injection) before `lm_head`.
    pub fn hc_mixers(&self) -> u32 { 2 * self.schedule.len() as u32 + 1 }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub arch: String,
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub rope_scaling: Option<RopeScaling>,
    pub max_pos: u32,
    pub tie_embeddings: bool,
    pub moe: Option<Moe>,
    /// Format of every weight not listed in `formats` (all weights when `formats` is empty).
    pub weights: WeightFormat,
    /// Per-module formats of a mixed-precision checkpoint.
    #[serde(skip_serializing_if = "FormatMap::is_empty")]
    pub formats: FormatMap,
    /// Per-head RMSNorm on q and k before RoPE (Qwen3). Not generated yet.
    pub qk_norm: bool,
    /// Bias on the q/k/v projections (Qwen2, some Llama variants). Not generated yet.
    pub qkv_bias: bool,
    /// The checkpoint declares ModelOpt MIXED_PRECISION, whatever format the planner was told to
    /// use. Loading refuses such checkpoints even when `--format` overrode the planning format.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub declared_mixed: bool,
    /// Hybrid linear/sparse-attention layout (Qwen3.8 Flash Next). Planned, not generated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<Hybrid>,
    /// `formats` resolved onto a checkpoint's modules (`resolve_modules`). With it, the planner
    /// prices each module by the entries that cover it in that checkpoint; without it (planning
    /// from a config alone), by path matching.
    #[serde(skip)]
    pub resolved: Option<crate::modules::ResolvedFormats>,
}

// Rejection messages shared by `ModelSpec::from_json` (which stops at the first) and the gap
// report (`crate::gaps`, which collects them all), so the two always say the same thing.
pub(crate) const MLA_UNSUPPORTED: &str = "MLA attention (kv_lora_rank, DeepSeek V2/V3 style) is not supported";
pub(crate) const QUANT_CONFLICT: &str =
    "config.json declares different quantization_config values at the top level and in text_config; pass --format to override";
pub(crate) const DENSE_MIXED_UNSUPPORTED: &str =
    "modelopt MIXED_PRECISION is supported only for qwen4_exp (Qwen3.8 Flash Next) so far; dense planning does not read per-module formats yet. Pass --format to override";

/// The head-count rejection, with the key it names. Zero heads divides evenly by any KV count, so
/// it is refused first: every derived dimension divides by it.
pub(crate) fn heads_error(heads: u32, kv_heads: u32) -> Option<(&'static str, String)> {
    if heads == 0 {
        return Some(("num_attention_heads", "num_attention_heads must be positive, got 0".into()));
    }
    (kv_heads == 0 || !heads.is_multiple_of(kv_heads))
        .then(|| ("num_key_value_heads", format!("heads ({heads}) not divisible by kv_heads ({kv_heads})")))
}

pub(crate) fn partial_rotary_error(f: f64) -> String {
    format!("partial_rotary_factor {f} is not supported: the generated RoPE rotates the whole head")
}

pub(crate) fn rotary_type_error(path: &str, v: &serde_json::Value) -> String {
    format!("{path} {v} is not a number, so the rotated share of the head is unknown")
}

/// `partial_rotary_factor` where parsing reads it: the top level (already typed by `RawConfig`),
/// else `rope_parameters`. A nested value that isn't a number is refused rather than ignored,
/// which would silently rotate the whole head.
fn rotary_factor(top: Option<f64>, rp: Option<&serde_json::Value>) -> Result<Option<f64>> {
    if top.is_some() {
        return Ok(top);
    }
    const PATH: &str = "rope_parameters.partial_rotary_factor";
    match rp.and_then(|p| p.get("partial_rotary_factor")).filter(|x| !x.is_null()) {
        None => Ok(None),
        Some(x) => x.as_f64().map(Some).with_context(|| rotary_type_error(PATH, x)),
    }
}

/// Families with q/k per-head RMSNorm, by architecture or `model_type` (an export can drop either).
pub(crate) fn has_qk_norm(model_type: Option<&str>, arch: &str) -> bool {
    arch.starts_with("Qwen3") || model_type.is_some_and(|t| t.starts_with("qwen3"))
}

/// Families whose q/k/v projections carry a bias when `attention_bias` doesn't say.
pub(crate) fn default_qkv_bias(model_type: Option<&str>, arch: &str) -> bool {
    arch.starts_with("Qwen2") || model_type.is_some_and(|t| t.starts_with("qwen2"))
}

pub(crate) fn linear_attention_error(model_type: &str) -> String {
    format!("hybrid linear-attention model {model_type:?} is not supported (only qwen4_exp, Qwen3.8 Flash Next)")
}

pub(crate) fn is_qwen4(model_type: &str) -> bool { model_type == "qwen4_exp_text" || model_type == "qwen4_exp" }

/// Whether a config is a `qwen4_exp` model, so it takes the hybrid path: by `model_type` when it
/// has one, else by its first architecture (the same order the gap report names the family by).
pub(crate) fn is_qwen4_config(model_type: Option<&str>, arch: Option<&str>) -> bool {
    match model_type {
        Some(t) => is_qwen4(t),
        None => arch.is_some_and(|a| a.starts_with("Qwen4Exp")),
    }
}

pub(crate) fn layer_kind(t: &str) -> Result<LayerKind> {
    match t {
        "linear_attention" => Ok(LayerKind::LinearAttention),
        "full_attention" => Ok(LayerKind::FullAttention),
        other => bail!("layer type {other:?} is not supported (linear_attention, full_attention)"),
    }
}

/// One step of a path into config.json: an object key or an array index. Paths stay structured so
/// a key holding a literal `.` (`"vendor.mode"`) is never taken for a nested one.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Seg {
    Key(String),
    Index(usize),
}

/// What one reader's walk over a config body skipped, and its error if the walk stopped early (a
/// type mismatch ends it, so `paths` may then miss keys it never reached).
pub(crate) struct Skipped {
    pub paths: BTreeSet<Vec<Seg>>,
    pub err: Option<String>,
}

/// The keys of a flattened config body (see [`text_config`]) that each reader skips: first the
/// fields every model goes through (`RawConfig`), then the `qwen4_exp` hybrid fields
/// (`RawHybrid`).
pub(crate) fn ignored_paths(body: &serde_json::Value) -> (Skipped, Skipped) {
    fn walk(p: &serde_ignored::Path, out: &mut Vec<Seg>) {
        use serde_ignored::Path;
        match p {
            Path::Root => {}
            Path::Seq { parent, index } => { walk(parent, out); out.push(Seg::Index(*index)); }
            Path::Map { parent, key } => { walk(parent, out); out.push(Seg::Key(key.clone())); }
            // `Option` and newtype wrappers add a level that is not a key in the JSON.
            Path::Some { parent } | Path::NewtypeStruct { parent } | Path::NewtypeVariant { parent } => walk(parent, out),
        }
    }
    fn skipped<T: serde::de::DeserializeOwned>(body: &serde_json::Value) -> Skipped {
        let mut paths = BTreeSet::new();
        let err = serde_ignored::deserialize::<_, _, T>(body, |p| { let mut v = Vec::new(); walk(&p, &mut v); paths.insert(v); })
            .err().map(|e| e.to_string());
        Skipped { paths, err }
    }
    (skipped::<RawConfig>(body), skipped::<RawHybrid>(body))
}

/// The parameters Hugging Face's RoPE schemes define (`rope_type` and each scheme's own). A RoPE
/// object [`parse_rope_scaling`] rejects is covered by that rejection for these keys only.
const ROPE_SCHEME_KEYS: [&str; 14] = [
    "rope_type", "type", "factor", "original_max_position_embeddings", "attention_factor", "beta_fast", "beta_slow",
    "short_factor", "long_factor", "low_freq_factor", "high_freq_factor", "mscale", "mscale_all_dim", "truncate",
];

/// Keys inside `rope_scaling` and `rope_parameters` that parsing doesn't read. The struct walk in
/// [`ignored_paths`] takes both as raw JSON, so it counts them as read whole. `hybrid` (the config
/// takes the `qwen4_exp` reader) adds the keys only that reader takes. A copy in `rope_parameters`
/// of a key the top level shadows counts as read when the two agree. In a RoPE object
/// [`parse_rope_scaling`] rejects, only keys no RoPE scheme defines are listed: the rejection
/// covers the scheme's own.
pub(crate) fn rope_ignored(body: &serde_json::Value, hybrid: bool) -> Vec<Vec<Seg>> {
    let present = |k: &str| body.get(k).filter(|v| !v.is_null());
    let scaling = if present("rope_scaling").is_some() { "rope_scaling" } else { "rope_parameters" };
    let same = |a: &serde_json::Value, b: &serde_json::Value| a == b || a.as_f64().is_some_and(|x| b.as_f64() == Some(x));
    let mut out = Vec::new();
    for key in ["rope_scaling", "rope_parameters"] {
        let Some(v) = present(key) else { continue };
        let Some(obj) = v.as_object() else {
            // Not an object, so no reader takes anything from it.
            out.push(vec![Seg::Key(key.into())]);
            continue;
        };
        let mut read = BTreeSet::new();
        if key == scaling {
            let (parsed, keys) = rope_scaling_reads(v);
            read.extend(keys);
            if parsed.is_err() {
                read.extend(ROPE_SCHEME_KEYS);
            }
        }
        if key == "rope_parameters" {
            // `from_json` reads these here only when the top level doesn't set them.
            for k in ["rope_theta", "partial_rotary_factor"] {
                if present(k).is_none_or(|top| obj.get(k).is_some_and(|x| same(x, top))) {
                    read.insert(k);
                }
            }
            if hybrid {
                read.extend(["mrope_section", "mrope_interleaved"]);
            }
        }
        out.extend(obj.keys().filter(|k| !read.contains(k.as_str())).map(|k| vec![Seg::Key(key.into()), Seg::Key(k.clone())]));
    }
    out
}

pub(crate) fn parse_rope_scaling(v: &Option<serde_json::Value>) -> Result<Option<RopeScaling>> {
    let Some(v) = v.as_ref().filter(|v| !v.is_null()) else { return Ok(None) };
    rope_scaling_reads(v).0
}

/// [`parse_rope_scaling`] on a present value, with the keys it read: `rope_type` wins over the
/// legacy `type`, which is then never read.
fn rope_scaling_reads(v: &serde_json::Value) -> (Result<Option<RopeScaling>>, BTreeSet<&'static str>) {
    let read = std::cell::RefCell::new(BTreeSet::new());
    let get = |k: &'static str| { read.borrow_mut().insert(k); v.get(k) };
    let kind = get("rope_type").or_else(|| get("type")).and_then(|t| t.as_str()).unwrap_or("default");
    let num = |k: &'static str| get(k).and_then(|x| x.as_f64()).with_context(|| format!("rope_scaling.{k} missing"));
    let parsed = (|| match kind {
        "default" => Ok(None),
        "llama3" => Ok(Some(RopeScaling::Llama3 {
            factor: num("factor")?,
            low_freq_factor: num("low_freq_factor")?,
            high_freq_factor: num("high_freq_factor")?,
            original_max_pos: num("original_max_position_embeddings")? as u32,
        })),
        other => bail!("rope_scaling type {other:?} is not supported yet (only llama3)"),
    })();
    (parsed, read.into_inner())
}

/// One `MIXED_PRECISION` entry. Group sizes are fixed by each scheme, so any other size is an error.
fn layer_format(module: &str, q: &RawLayerQuant) -> Result<WeightFormat> {
    let (fmt, group) = match q.quant_algo.as_str() {
        "NVFP4" => (WeightFormat::Nvfp4, 16),
        "W4A16_NVFP4" => (WeightFormat::Nvfp4WeightOnly, 16),
        "MXFP8" => (WeightFormat::Mxfp8, 32),
        other => bail!("module {module}: quant_algo {other:?} is not supported in MIXED_PRECISION (NVFP4, W4A16_NVFP4, MXFP8)"),
    };
    if let Some(g) = q.group_size {
        ensure!(g == group, "module {module}: {} with group_size {g} is not supported (expected {group})", q.quant_algo);
    }
    Ok(fmt)
}

pub(crate) fn detect_format(q: &Option<serde_json::Value>) -> Result<(WeightFormat, FormatMap)> {
    let Some(q) = q.as_ref().filter(|v| !v.is_null()) else { return Ok((WeightFormat::Bf16, FormatMap::default())) };
    let q: RawQuant = serde_json::from_value(q.clone())
        .context("quantization_config is malformed; pass --format to override")?;
    let method = q.quant_method.as_deref().unwrap_or("");
    let uniform = |f| Ok((f, FormatMap::default()));
    match (method, q.quant_algo.as_deref(), q.bits) {
        ("nvfp4", _, _) | ("modelopt", Some("NVFP4"), _) => uniform(WeightFormat::Nvfp4),
        ("modelopt", Some("MIXED_PRECISION"), _) => {
            let raw = q.quantized_layers.as_ref().and_then(|m| m.as_object()).filter(|m| !m.is_empty())
                .context("modelopt MIXED_PRECISION without a quantized_layers map; pass --format to override")?;
            let mut layers: BTreeMap<String, RawLayerQuant> = BTreeMap::new();
            for (module, v) in raw {
                let lq = serde_json::from_value(v.clone())
                    .with_context(|| format!("quantized_layers entry {module}: expected {{\"quant_algo\": ..., \"group_size\": ...}}; pass --format to override"))?;
                layers.insert(module.clone(), lq);
            }
            let layers = &layers;
            let mut map = FormatMap::default();
            // Two paths for one module (with and without a language-model prefix) must agree.
            let mut by_module: BTreeMap<&str, (&str, WeightFormat)> = BTreeMap::new();
            for (module, lq) in layers {
                let f = layer_format(module, lq)?;
                if let Some((other, g)) = by_module.insert(strip_text_prefix(module), (module, f)) {
                    ensure!(g == f, "quantized_layers lists {other} as {g:?} and {module} as {f:?}: conflicting formats for one module");
                }
                map.modules.insert(module.clone(), f);
            }
            Ok((WeightFormat::Bf16, map))
        }
        ("modelopt", algo, _) => bail!("modelopt quant_algo {algo:?} is not supported (NVFP4 or MIXED_PRECISION); pass --format to override"),
        ("gptq" | "awq", _, Some(4)) => match q.group_size.unwrap_or(128) {
            g if g > 0 => uniform(WeightFormat::W4A16 { group: g as u32 }),
            g => bail!("{method} group_size {g} (per-channel scales) is not supported; pass --format to override"),
        },
        _ => bail!("quantization_config {method:?} (bits {:?}) is not supported; pass --format to override", q.bits),
    }
}

/// Multimodal configs nest the language model under `text_config`. Its fields win; the top level
/// supplies what only it carries (the checkpoint's quantization and architecture names).
/// Returns the flattened body, plus the top-level `quantization_config` when it differs from a
/// non-null nested one. That conflict is an error only for format detection, so a format override
/// can still parse the config; the caller decides.
pub(crate) fn text_config(v: serde_json::Value) -> Result<(serde_json::Value, Option<serde_json::Value>)> {
    let serde_json::Value::Object(mut top) = v else { bail!("config.json is not a JSON object") };
    let Some(tc) = top.remove("text_config") else { return Ok((serde_json::Value::Object(top), None)) };
    let serde_json::Value::Object(mut text) = tc else { bail!("text_config is not a JSON object") };
    let mut quant_conflict = None;
    for k in ["quantization_config", "architectures"] {
        let Some(x) = top.remove(k).filter(|x| !x.is_null()) else { continue };
        match text.get(k) {
            None | Some(serde_json::Value::Null) => { text.insert(k.into(), x); }
            Some(nested) if *nested == x => {}
            Some(_) if k == "quantization_config" => quant_conflict = Some(x),
            Some(_) => bail!("config.json declares different {k} values at the top level and in text_config"),
        }
    }
    // The nested text config owns the model family and the text EOS used for PLE padding.
    for k in ["model_type", "eos_token_id"] {
        if text.get(k).is_none_or(|x| x.is_null()) {
            if let Some(value) = top.remove(k).filter(|x| !x.is_null()) {
                text.insert(k.into(), value);
            }
        }
    }
    Ok((serde_json::Value::Object(text), quant_conflict))
}

fn need<T>(v: Option<T>, field: &str) -> Result<T> {
    v.with_context(|| missing_field(field))
}

pub fn missing_field(field: &str) -> String {
    format!("qwen4_exp config is missing {field}")
}

fn positive_error(field: &str) -> String {
    format!("qwen4_exp config field {field} must be positive, got 0")
}

/// Collects [`hybrid_errors`]: each item is a path in the flattened body and parsing's message.
struct HybridErrors<'a> {
    body: &'a serde_json::Value,
    out: Vec<(String, String)>,
}

impl<'a> HybridErrors<'a> {
    fn get(&self, path: &str) -> Option<&'a serde_json::Value> {
        path.split('.').try_fold(self.body, |v, k| v.get(k)).filter(|v| !v.is_null())
    }
    fn push(&mut self, path: impl Into<String>, msg: String) {
        self.out.push((path.into(), msg));
    }
    /// Refuses an explicit null, which [`Self::get`] can't tell from an absent key.
    fn refuse_null(&mut self, path: &str) {
        if path.split('.').try_fold(self.body, |v, k| v.get(k)).is_some_and(|v| v.is_null()) {
            self.push(path, format!("{path} null is not supported: leave the key out or give it a value"));
        }
    }
    /// A present `RawHybrid` field's value, or `None` when it is absent or of the wrong type. A
    /// wrong type is an item of its own, with the message `RawHybrid` deserialization gives, so it
    /// is reported even when parsing stops before it reaches that deserialization.
    fn opt<T: serde::de::DeserializeOwned>(&mut self, path: &str) -> Option<T> {
        let v = self.get(path)?;
        match serde_json::from_value(v.clone()) {
            Ok(x) => Some(x),
            Err(err) => {
                self.push(path, format!("parsing qwen4_exp fields: {err}"));
                None
            }
        }
    }
    fn need<T: serde::de::DeserializeOwned>(&mut self, path: &str) -> Option<T> {
        if self.get(path).is_none() {
            self.push(path, missing_field(path));
        }
        self.opt(path)
    }
    fn positive(&mut self, path: &str, v: Option<u32>) -> Option<u32> {
        if v == Some(0) {
            self.push(path, positive_error(path));
            return None;
        }
        v
    }
    fn dim(&mut self, path: &str) -> Option<u32> {
        let v = self.need(path);
        self.positive(path, v)
    }
    fn opt_dim(&mut self, path: &str) -> Option<u32> {
        let v = self.opt(path);
        self.positive(path, v)
    }
}

/// Every check `parse_hybrid` makes on the `qwen4_exp` fields, in its order, each run wherever its
/// own inputs are present and valid: a missing required field, a zero dimension and each value
/// rule is an item of its own, as (path in the flattened body, parsing's message). Parsing stops
/// at the first; the gap report lists them all. `layers` and `head_dim` are `None` when the fields
/// they come from don't parse.
pub(crate) fn hybrid_errors(body: &serde_json::Value, layers: Option<u32>, head_dim: Option<u32>) -> Vec<(String, String)> {
    let mut e = HybridErrors { body, out: Vec::new() };
    // `layer_types` belongs to `RawConfig`, so it is read raw. Its length is checked on the array
    // itself: a bad entry (the report names each one) doesn't hide a wrong count.
    let types = match e.get("layer_types") {
        None => {
            e.push("layer_types", missing_field("layer_types"));
            None
        }
        Some(v) => {
            if !v.is_array() {
                e.push("layer_types", "layer_types must be a list of layer type names".into());
            }
            v.as_array()
        }
    };
    if let (Some(t), Some(n)) = (types, layers) {
        if t.len() as u32 != n {
            e.push("layer_types", format!("layer_types has {} entries but num_hidden_layers is {n}", t.len()));
        }
    }
    match e.opt::<u32>("full_attention_interval") {
        Some(0) => e.push("full_attention_interval", "full_attention_interval must be positive, got 0".into()),
        Some(n) => {
            // Each recognized entry against its own position, so one bad entry hides no other.
            let want = |i: usize| if (i as u32 + 1).is_multiple_of(n) { LayerKind::FullAttention } else { LayerKind::LinearAttention };
            let kinds = types.into_iter().flatten().enumerate().filter_map(|(i, t)| Some((i, layer_kind(t.as_str()?).ok()?)));
            for (i, k) in kinds.filter(|&(i, k)| k != want(i)).collect::<Vec<_>>() {
                e.push(format!("layer_types[{i}]"), format!("layer {i} is {k:?}, but full_attention_interval {n} puts {:?} there", want(i)));
            }
        }
        None => {}
    }
    // Read where parsing reads it: the top level, else rope_parameters. A value that isn't a number
    // is refused at its own path (a wrong type at the top level also fails `RawConfig`).
    let (path, raw) = match e.get("partial_rotary_factor") {
        Some(v) => ("partial_rotary_factor", Some(v)),
        None => ("rope_parameters.partial_rotary_factor", e.get("rope_parameters.partial_rotary_factor")),
    };
    let factor = match raw {
        None => {
            e.push("partial_rotary_factor", missing_field("partial_rotary_factor"));
            None
        }
        Some(v) => {
            let f = v.as_f64();
            if f.is_none() {
                e.push(path, rotary_type_error(path, v));
            }
            f
        }
    };
    // Parsing treats an mrope_section that isn't a list of counts as missing.
    let sections = e.get("rope_parameters.mrope_section").and_then(|s| serde_json::from_value::<Vec<u32>>(s.clone()).ok());
    if sections.is_none() {
        e.push("rope_parameters.mrope_section", missing_field("rope_parameters.mrope_section"));
    }
    if let (Some(hd), Some(f), Some(s)) = (head_dim, factor, &sections) {
        let rotary = rotary_dim(hd, f);
        let covered = 2 * s.iter().map(|&x| x as u64).sum::<u64>();
        if covered != rotary as u64 {
            e.push("rope_parameters.mrope_section", format!("mrope_section {s:?} covers {covered} dims, but partial_rotary_factor {f} rotates {rotary} of {hd}"));
        }
    }
    let layer_ids = e.need::<Vec<u32>>("ple_layer_ids");
    let embed_dim = e.dim("ple_embed_dim");
    e.dim("ple_conv_kernel_size");
    let ngram_size = e.dim("ngram_size");
    let heads_per_ngram = e.dim("heads_per_ngram");
    let vocab_base = e.need::<u64>("ngram_vocab_size_base");
    e.opt_dim("split_ngram_parts");
    e.opt_dim("make_ngram_vocab_size_divisible_by");
    // (ngram_size - 1) * heads_per_ngram, then times the base, checked before either is used.
    match (ngram_size, heads_per_ngram) {
        (Some(n), _) if n < 2 => e.push("ngram_size", format!("ngram_size {n} must be at least 2 (orders 2..=ngram_size)")),
        (Some(n), Some(h)) => match (n - 1).checked_mul(h) {
            None => e.push("heads_per_ngram", format!("{} n-gram orders times heads_per_ngram {h} overflows the PLE head count", n - 1)),
            Some(heads) => {
                if let Some(b) = vocab_base.filter(|&b| (heads as u64).checked_mul(b).is_none()) {
                    e.push("ngram_vocab_size_base", format!("ngram_vocab_size_base {b} times {heads} PLE heads overflows a 64-bit row count"));
                }
                if let Some(d) = embed_dim.filter(|d| d % heads != 0) {
                    e.push("ple_embed_dim", format!("PLE embed_dim {d} is not divisible into {heads} heads (orders 2..={n})"));
                }
            }
        },
        _ => {}
    }
    // The planner charges one PLE application and one table per token; other placements are not
    // modelled, so they are rejected rather than mis-budgeted.
    if let Some(ids) = &layer_ids {
        if ids.len() != 1 {
            e.push("ple_layer_ids", format!("ple_layer_ids {ids:?}: exactly one PLE layer is supported"));
        }
        for &l in ids.iter().filter(|&&l| layers.is_some_and(|n| l >= n)) {
            e.push("ple_layer_ids", format!("ple_layer_ids names layer {l}, but there are {}", layers.unwrap_or(0)));
        }
    }
    // An mtp that isn't an object hides its child fields; its own type error is a record.
    if let Some(m) = e.get("mtp").filter(|m| !m.is_object()) {
        if let Err(err) = serde_json::from_value::<RawMtp>(m.clone()) {
            e.push("mtp", format!("parsing qwen4_exp fields: {err}"));
        }
    }
    let (flat_mtp, nested_mtp) = (e.opt::<u32>("mtp_num_hidden_layers"), e.opt::<u32>("mtp.num_hidden_layers"));
    if let (Some(a), Some(b)) = (flat_mtp, nested_mtp) {
        if a != b {
            e.push("mtp_num_hidden_layers", format!("mtp_num_hidden_layers {a} disagrees with mtp.num_hidden_layers {b}"));
        }
    }
    if let Some(gate) = e.need::<String>("output_gate_type").filter(|g| g != "sigmoid") {
        e.push("output_gate_type", format!("output_gate_type {gate:?} is not supported (sigmoid)"));
    }
    // The MTP budget resolves one set of formats for the draft layer; more layers could each carry
    // their own, so they are rejected until they are budgeted per layer.
    let mtp_layers = flat_mtp.or(nested_mtp).unwrap_or(0);
    if mtp_layers > 1 {
        let path = if flat_mtp.is_some() { "mtp_num_hidden_layers" } else { "mtp.num_hidden_layers" };
        e.push(path, format!("{mtp_layers} MTP layers: at most one MTP layer is planned so far"));
    }
    single_value_errors(&mut e, mtp_layers);
    for f in ["linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "indexer_n_heads", "indexer_head_dim", "indexer_kv_heads", "indexer_compress_ratio", "indexer_budget", "hc_count", "hc_lowrank"]
    {
        e.dim(f);
    }
    e.out
}

/// The keys with one implemented value (SHA-946). Each accepts the value the kernels implement,
/// and absence only where the absent default is that value; any other value is an error naming
/// the key and the value.
fn single_value_errors(e: &mut HybridErrors, mtp_layers: u32) {
    // An explicit null is not absence for these (SHA-1538). transformers (`ecff27c`,
    // `Qwen4ExpTextConfig`) refuses a null hidden_act, and neither it nor vLLM (`b923a4f`) reads the
    // MTP keys for this model type, so nothing says what null asks for. The other two are handled
    // below: null is a missing mamba_ssm_dtype, and mtp_use_hidden_state_from_layer's implemented
    // value.
    for path in ["hidden_act", "mtp_use_dedicated_embeddings", "mtp.hybrid", "mtp.layer_types", "mtp.rope_theta"] {
        e.refuse_null(path);
    }
    // The routed and shared experts' gate is SiLU (`silu_mul_bf16`, `SILU_MUL` in codegen). The
    // Gated DeltaNet output gate is `output_gate_type`'s, not this key's. Absent, `qwen4_exp`
    // defaults it to "silu" (mlx-vlm 0.7.9 `ModelArgs`).
    if let Some(act) = e.opt::<String>("hidden_act").filter(|a| a != "silu") {
        e.push("hidden_act", format!("hidden_act {act:?} is not supported (silu)"));
    }
    // The Gated DeltaNet recurrent state is FP32 (`gdn_recurrence`). vLLM sizes its state cache
    // from this key; absent, the cache keeps the model dtype (BF16), so absence is refused too.
    if let Some(d) = e.need::<String>("mamba_ssm_dtype").filter(|d| d != "float32") {
        e.push("mamba_ssm_dtype", format!("mamba_ssm_dtype {d:?} is not supported: the Gated DeltaNet state is float32"));
    }
    // The MTP layer reads the model's own `embed_tokens` (`mtp_input_norm`); there is no MTP table.
    if e.opt::<bool>("mtp_use_dedicated_embeddings") == Some(true) {
        e.push("mtp_use_dedicated_embeddings", "mtp_use_dedicated_embeddings true is not supported: \
            the MTP layer reads the model's embed_tokens".into());
    }
    // The MTP layer is built as the shipped checkpoint's: a HyperConnection layer over the
    // residual streams with sparse full attention and an MoE, one per `mtp.num_hidden_layers`.
    if e.opt::<bool>("mtp.hybrid") == Some(false) {
        e.push("mtp.hybrid", "mtp.hybrid false is not supported: the MTP layer is built as the hybrid one (true)".into());
    }
    if let Some(t) = e.opt::<Vec<String>>("mtp.layer_types") {
        if t.len() != mtp_layers as usize || t.iter().any(|k| k != "full_attention") {
            e.push("mtp.layer_types", format!(
                "mtp.layer_types {t:?} is not supported: each of the {mtp_layers} MTP layer(s) is a full_attention (sparse attention) layer"));
        }
    }
    // The MTP layer takes the last layer's residual streams (`MixFinal`'s output), which is what
    // null asks for; another layer's hidden state is not wired.
    if let Some(l) = e.get("mtp.mtp_use_hidden_state_from_layer") {
        e.push("mtp.mtp_use_hidden_state_from_layer", format!(
            "mtp.mtp_use_hidden_state_from_layer {l} is not supported: the MTP layer takes the last layer's hidden state (null)"));
    }
    // The MTP layer's attention runs the model's one `qsa_qk_norm_rope_kv_append`, whose
    // frequencies come from the model's rope_theta. Compared as f64, the precision both are used at.
    let main = main_rope_theta(e.body);
    if let Some(t) = e.opt::<f64>("mtp.rope_theta").filter(|&t| t != main) {
        e.push("mtp.rope_theta", format!("mtp.rope_theta {t} is not supported: the MTP layer rotates with the model's rope_theta {main}"));
    }
}

/// The model's RoPE base as `ModelSpec` resolves it: the top level, else `rope_parameters`, else
/// 10,000.
fn main_rope_theta(body: &serde_json::Value) -> f64 {
    body.get("rope_theta").and_then(|x| x.as_f64())
        .or_else(|| body.get("rope_parameters").and_then(|p| p.get("rope_theta")).and_then(|x| x.as_f64()))
        .unwrap_or(10_000.0)
}

/// A required dimension: present and positive (zero would divide by zero or underflow later).
fn dim(v: Option<u32>, field: &str) -> Result<u32> {
    let x = need(v, field)?;
    ensure!(x > 0, positive_error(field));
    Ok(x)
}

fn parse_hybrid(r: &RawConfig, body: &serde_json::Value, head_dim: u32, partial_rotary: Option<f64>) -> Result<Option<Hybrid>> {
    let model_type = r.model_type.as_deref().unwrap_or("unknown");
    let qwen4 = is_qwen4_config(r.model_type.as_deref(), r.architectures.first().map(String::as_str));
    // A qwen4_exp model always takes the hybrid path, even with no linear-attention layers: its
    // HyperConnection, PLE and gated sparse attention exist in every variant, and the dense
    // kernels implement none of them.
    let types = match (&r.layer_types, qwen4) {
        (Some(t), _) => t,
        (None, true) => bail!(missing_field("layer_types")),
        (None, false) => return Ok(None),
    };
    let schedule = types.iter().map(|t| layer_kind(t)).collect::<Result<Vec<_>>>()?;
    if !qwen4 {
        ensure!(schedule.iter().all(|&k| k == LayerKind::FullAttention), "{}", linear_attention_error(model_type));
        return Ok(None);
    }
    ensure!(schedule.len() as u32 == r.num_hidden_layers,
        "layer_types has {} entries but num_hidden_layers is {}", schedule.len(), r.num_hidden_layers);
    let h: RawHybrid = serde_json::from_value(body.clone()).context("parsing qwen4_exp fields")?;
    // Every value rule lives in `hybrid_errors`, which the gap report also runs; the reads below
    // only take the values it has checked.
    if let Some((_, e)) = hybrid_errors(body, Some(r.num_hidden_layers), Some(head_dim)).into_iter().next() {
        bail!(e);
    }
    let rp = r.rope_parameters.as_ref();
    let factor = need(partial_rotary, "partial_rotary_factor")?;
    let sections: Vec<u32> = rp.and_then(|p| p.get("mrope_section")).and_then(|s| serde_json::from_value(s.clone()).ok())
        .with_context(|| missing_field("rope_parameters.mrope_section"))?;
    let ple = Ple {
        layer_ids: need(h.ple_layer_ids, "ple_layer_ids")?,
        eos_token: body.get("eos_token_id")
            .and_then(|value| value.as_array().and_then(|list| list.first()).unwrap_or(value).as_u64())
            .and_then(|id| u32::try_from(id).ok()),
        embed_dim: dim(h.ple_embed_dim, "ple_embed_dim")?,
        conv_kernel: dim(h.ple_conv_kernel_size, "ple_conv_kernel_size")?,
        ngram_size: dim(h.ngram_size, "ngram_size")?,
        heads_per_ngram: dim(h.heads_per_ngram, "heads_per_ngram")?,
        vocab_base: need(h.ngram_vocab_size_base, "ngram_vocab_size_base")?,
        split_parts: h.split_ngram_parts.map(|x| dim(Some(x), "split_ngram_parts")).transpose()?,
        vocab_multiple: h.make_ngram_vocab_size_divisible_by.map(|x| dim(Some(x), "make_ngram_vocab_size_divisible_by")).transpose()?,
        checked_rows: None,
    };
    let nested_mtp = h.mtp.as_ref().and_then(|m| m.num_hidden_layers);
    need(h.output_gate_type, "output_gate_type")?;
    let mtp_layers = h.mtp_num_hidden_layers.or(nested_mtp).unwrap_or(0);
    Ok(Some(Hybrid {
        schedule,
        gdn: Gdn {
            key_heads: dim(h.linear_num_key_heads, "linear_num_key_heads")?,
            value_heads: dim(h.linear_num_value_heads, "linear_num_value_heads")?,
            key_head_dim: dim(h.linear_key_head_dim, "linear_key_head_dim")?,
            value_head_dim: dim(h.linear_value_head_dim, "linear_value_head_dim")?,
            conv_kernel: dim(h.linear_conv_kernel_dim, "linear_conv_kernel_dim")?,
        },
        qsa: Qsa {
            output_gate: true,
            indexer_heads: dim(h.indexer_n_heads, "indexer_n_heads")?,
            indexer_head_dim: dim(h.indexer_head_dim, "indexer_head_dim")?,
            indexer_kv_heads: dim(h.indexer_kv_heads, "indexer_kv_heads")?,
            compress_ratio: dim(h.indexer_compress_ratio, "indexer_compress_ratio")?,
            budget: dim(h.indexer_budget, "indexer_budget")?,
        },
        hc: HyperConnection { streams: dim(h.hc_count, "hc_count")?, lowrank: dim(h.hc_lowrank, "hc_lowrank")? },
        ple,
        mrope: Mrope {
            partial_rotary_factor: factor,
            sections,
            interleaved: rp.and_then(|p| p.get("mrope_interleaved")).and_then(|b| b.as_bool()).unwrap_or(false),
        },
        mtp_layers,
        mtp_index_share: h.index_share_for_mtp_iteration,
    }))
}

/// Format-map rules the hybrid planner relies on.
pub(crate) fn check_hybrid_formats(formats: &FormatMap, mtp_layers: u32) -> Result<()> {
    match hybrid_format_errors(formats, mtp_layers).into_iter().next() {
        Some(e) => bail!(e),
        None => Ok(()),
    }
}

/// Every break of [`check_hybrid_formats`]'s rules, in its order; parsing stops at the first and
/// the gap report lists them all.
pub(crate) fn hybrid_format_errors(formats: &FormatMap, mtp_layers: u32) -> Vec<String> {
    let mut out = Vec::new();
    for path in formats.modules.keys() {
        // HyperConnection mixers are planned as BF16 GEMVs (down merged with the injection rows).
        if path.contains("hyper_connection") {
            out.push(format!("quantized_layers lists {path}: quantized HyperConnection weights are not planned yet (they are BF16 in the planner)"));
        }
    }
    // With one MTP layer, every `mtp.layers.<n>.<module>` entry names that layer's module, so
    // duplicate entries (the checkpoint lists the experts under two indices) must agree.
    if mtp_layers == 1 {
        let mut seen: BTreeMap<&str, (&str, WeightFormat)> = BTreeMap::new();
        for (path, f) in &formats.modules {
            let Some(rest) = path.strip_prefix("mtp.layers.") else { continue };
            let Some((_, module)) = rest.split_once('.') else { continue };
            if let Some((other, g)) = seen.insert(module, (path, *f)).filter(|&(_, g)| g != *f) {
                out.push(format!("quantized_layers lists {other} as {g:?} and {path} as {f:?}: conflicting formats for the one MTP layer"));
            }
        }
    }
    out
}

/// The PLE table's shards, before anything is built per declared shard: `split_ngram_parts` of
/// them when configured (a count far beyond the checkpoint's fails here, not after listing every
/// shard), else at least one; numbered `shard_0..` with no gap, each a module at its exact path
/// (codex-review of #18).
fn check_table_shards(t: &crate::modules::ModuleTable, table: &str, parts: Option<u32>) -> Result<()> {
    let shards = t.children(table);
    let n = parts.map_or(shards.len(), |p| p as usize);
    // A shard name is `shard_<j>` with `j` a canonical index below the count.
    let index = |c: &str| c.strip_prefix("shard_").and_then(|j| j.parse::<usize>().ok().filter(|&j| j < n && format!("shard_{j}") == c));
    let extra: Vec<String> = shards.iter().filter(|c| index(c).is_none()).map(|c| format!("{table}.{c}")).collect();
    let have: BTreeSet<usize> = shards.iter().filter_map(|c| index(c)).collect();
    // Missing shards are listed only when few could be: a count far beyond the checkpoint's is
    // reported by number, never enumerated.
    let missing = n - have.len();
    let listed: Vec<String> = if missing <= 8 { (0..n).filter(|j| !have.contains(j)).map(|j| format!("{table}.shard_{j}")).collect() } else { vec![] };
    let what = match parts {
        Some(p) => format!("split_ngram_parts is {p}, so the PLE table must hold shard_0..shard_{}", p.saturating_sub(1)),
        None => "the PLE table must hold shards shard_0, shard_1, ... with no gap".to_string(),
    };
    ensure!(n > 0, "{what}, but {table} holds none");
    ensure!(extra.is_empty(), "{what}; the checkpoint also holds {}{}", extra.iter().take(8).cloned().collect::<Vec<_>>().join(", "),
        if extra.len() > 8 { format!(" (and {} more)", extra.len() - 8) } else { String::new() });
    ensure!(missing == 0, "{what}; the checkpoint lacks {}", if listed.is_empty() { format!("{missing} of them") } else { listed.join(", ") });
    let hollow: Vec<String> = shards.iter().map(|c| format!("{table}.{c}")).filter(|m| !t.contains(m)).collect();
    ensure!(hollow.is_empty(), "the PLE table shard(s) {} hold no tensors of their own, only modules under them", hollow.join(", "));
    Ok(())
}

/// The PLE table's own path holds only its shared global scale (`weight_scale_2`, NVFP4), never
/// required there: any other tensor at the root (for example a `weight`) shares the scalar's
/// module, so module checks alone would accept it unpriced (codex-review fp:347106d738b2 on #18).
fn check_table_root(names: &[&str], table: &str) -> Result<()> {
    let mut extra: Vec<&str> = names.iter().copied()
        .filter(|n| n.rsplit_once('.').is_some_and(|(m, leaf)| crate::modules::canonical(m) == table && leaf != "weight_scale_2"))
        .collect();
    extra.sort_unstable();
    ensure!(extra.is_empty(), "the PLE table's own path {table} may hold only its shared weight_scale_2, but the checkpoint also has {}",
        extra.join(", "));
    Ok(())
}

/// Every layer's routed experts are numbered `0..num_experts`. The live members are counted
/// before anything is built per declared expert, so a declared count far beyond the checkpoint's
/// fails with a bounded error instead of allocating entries for every declared expert
/// (codex-review fp:d0f47806a572 on #18). Extra members are refused later, by name.
fn check_expert_counts(t: &crate::modules::ModuleTable, h: &Hybrid, n: u32) -> Result<()> {
    let groups = (0..h.schedule.len()).map(|i| format!("layers.{i}.mlp.experts")).chain((0..h.mtp_layers).map(|i| format!("mtp.layers.{i}.mlp.experts")));
    for g in groups {
        let have = t.children(&g).into_iter()
            .filter(|c| c.parse::<u32>().is_ok_and(|x| x < n && x.to_string() == *c))
            .count() as u64;
        ensure!(have == n as u64, "config.json declares {n} routed experts per layer, but the checkpoint holds {have} of them under {g} ({} missing)", n as u64 - have);
    }
    Ok(())
}

impl ModelSpec {
    pub fn from_json(text: &str, override_fmt: Option<WeightFormat>) -> Result<Self> {
        let (body, quant_conflict) = text_config(serde_json::from_str(text).context("parsing config.json")?)?;
        if override_fmt.is_none() {
            ensure!(quant_conflict.is_none(), QUANT_CONFLICT);
        }
        let r: RawConfig = serde_json::from_value(body.clone()).context("parsing config.json")?;
        let kv_heads = r.num_key_value_heads.unwrap_or(r.num_attention_heads);
        if r.kv_lora_rank.is_some() {
            bail!(MLA_UNSUPPORTED);
        }
        if let Some((_, e)) = heads_error(r.num_attention_heads, kv_heads) {
            bail!(e);
        }
        let head_dim = r.head_dim.unwrap_or_else(|| r.hidden_size / r.num_attention_heads);
        let rp = r.rope_parameters.as_ref();
        let partial_rotary = rotary_factor(r.partial_rotary_factor, rp)?;
        let hybrid = parse_hybrid(&r, &body, head_dim, partial_rotary)?;
        if hybrid.is_none() {
            if let Some(f) = partial_rotary.filter(|&f| f != 1.0) {
                bail!(partial_rotary_error(f));
            }
        }
        let moe = match (r.num_experts, r.num_experts_per_tok) {
            (Some(e), Some(k)) if e > 1 => {
                ensure!((1..=e).contains(&k), "num_experts_per_tok {k} must be between 1 and num_experts ({e})");
                let expert_intermediate = r.moe_intermediate_size.or(r.intermediate_size)
                    .context("MoE model without moe_intermediate_size")?;
                let shared_intermediate = r.shared_expert_intermediate_size
                    .unwrap_or(r.n_shared_experts.unwrap_or(0) * expert_intermediate);
                let family = r.model_type.as_deref().unwrap_or("");
                let norm_topk_prob = if family == "mixtral" {
                    true
                } else {
                    r.norm_topk_prob.unwrap_or(hybrid.is_some() || family == "qwen3_next")
                };
                Some(Moe {
                    num_experts: e,
                    experts_per_tok: k,
                    expert_intermediate,
                    shared_experts: r.n_shared_experts.unwrap_or(u32::from(shared_intermediate > 0)),
                    shared_intermediate,
                    norm_topk_prob,
                })
            }
            _ => None,
        };
        // An explicit --format wins, so an unrecognized quantization_config is not fatal then. It
        // replaces detection entirely, including a mixed-precision map.
        let (weights, formats) = match override_fmt {
            Some(f) => (f, FormatMap::default()),
            None => detect_format(&r.quantization_config)?,
        };
        if let Some(h) = &hybrid {
            check_hybrid_formats(&formats, h.mtp_layers)?;
        }
        // Only the hybrid planner reads per-module formats; a dense plan would treat every listed
        // module as the default format, so a dense mixed-precision checkpoint is rejected.
        ensure!(formats.is_empty() || hybrid.is_some(), DENSE_MIXED_UNSUPPORTED);
        let arch = r.architectures.first().cloned().unwrap_or_else(|| "unknown".into());
        let rope_theta = r.rope_theta
            .or_else(|| rp.and_then(|p| p.get("rope_theta")).and_then(|x| x.as_f64()))
            .unwrap_or(10_000.0);
        // Read from the raw strings, independently of format detection, so an override never
        // hides that the checkpoint itself is mixed precision.
        // Either level declaring mixed precision is enough: an override never hides it.
        if r.tie_word_embeddings {
            // A tied head is the embedding matrix: entries for both must agree.
            // Every spelling of either name (`lm_head`, `model.lm_head`, ...) names the one matrix.
            let mut seen: Option<(&String, WeightFormat)> = None;
            for (k, f) in formats.modules.iter().filter(|(k, _)| matches!(strip_text_prefix(k), "lm_head" | "embed_tokens")) {
                if let Some((other, g)) = seen {
                    ensure!(g == *f, "quantized_layers lists {other} as {g:?} and {k} as {f:?}, but the head is tied to the embedding: one matrix has one format");
                }
                seen = Some((k, *f));
            }
        }
        let is_mixed = |q: &serde_json::Value| {
            q.get("quant_method").and_then(|v| v.as_str()) == Some("modelopt")
                && q.get("quant_algo").and_then(|v| v.as_str()) == Some("MIXED_PRECISION")
        };
        let declared_mixed = r.quantization_config.as_ref().is_some_and(is_mixed) || quant_conflict.as_ref().is_some_and(is_mixed);
        Ok(ModelSpec {
            declared_mixed,
            qk_norm: has_qk_norm(r.model_type.as_deref(), &arch),
            qkv_bias: r.attention_bias.unwrap_or(default_qkv_bias(r.model_type.as_deref(), &arch)),
            rope_scaling: parse_rope_scaling(if r.rope_scaling.is_some() { &r.rope_scaling } else { &r.rope_parameters })?,
            arch,
            hidden: r.hidden_size,
            intermediate: r.intermediate_size.unwrap_or(4 * r.hidden_size),
            layers: r.num_hidden_layers,
            heads: r.num_attention_heads,
            kv_heads,
            head_dim,
            vocab: r.vocab_size,
            rms_eps: r.rms_norm_eps,
            rope_theta,
            max_pos: r.max_position_embeddings.unwrap_or(8192),
            tie_embeddings: r.tie_word_embeddings,
            moe,
            weights,
            formats,
            hybrid,
            resolved: None,
        })
    }

    /// Resolves `formats` onto the modules of a checkpoint, given its tensor names: each entry
    /// applies to the modules at or under its path, entries that cover one module must agree, and
    /// entries that cover none are reported as unused instead of matching by pattern.
    ///
    /// For a hybrid model it also checks what the planner relies on: the checkpoint's MTP layer
    /// indices are exactly the configured ones, the PLE lives at one path, every group the planner
    /// prices as one format (a layer's routed experts, the PLE table, the MTP experts) has one
    /// format, every module the plan prices exists at its exact path, and a tied head isn't given a
    /// format other than the embedding's (codex-review of #17).
    pub fn resolve_modules<'a>(&mut self, names: impl IntoIterator<Item = &'a str>) -> Result<()> {
        // A failed resolution leaves the spec as it was: an earlier checkpoint's formats and
        // checked table rows still price it (codex-review of #18).
        let prev = self.resolved.take();
        let prev_rows = self.hybrid.as_mut().and_then(|h| h.ple.checked_rows.take());
        let out = self.resolve_onto(names);
        if out.is_err() {
            self.resolved = prev;
            if let Some(h) = &mut self.hybrid {
                h.ple.checked_rows = prev_rows;
            }
        }
        out
    }

    /// `resolve_modules` without the restore on failure. On success the new formats replace the
    /// old ones and rows checked in another checkpoint are gone; this checkpoint's own tensor check
    /// sets them again.
    fn resolve_onto<'a>(&mut self, names: impl IntoIterator<Item = &'a str>) -> Result<()> {
        let names: Vec<&str> = names.into_iter().collect();
        let table = crate::modules::ModuleTable::from_tensor_names(names.iter().copied());
        let r = crate::modules::resolve(&self.formats, table)?;
        let mut ple = None;
        if let Some(h) = &self.hybrid {
            // Canonical decimal indices only: the planner looks layers up as `mtp.layers.<n>`, so a
            // `mtp.layers.00` beside `mtp.layers.0` would otherwise pass as index 0 and be ignored.
            let live: BTreeSet<u32> = r.table.children("mtp.layers").into_iter()
                .map(|n| n.parse::<u32>().ok().filter(|i| i.to_string() == n)
                    .with_context(|| format!("the checkpoint has MTP modules under mtp.layers.{n}, which is not a canonical layer index")))
                .collect::<Result<_>>()?;
            let want: BTreeSet<u32> = (0..h.mtp_layers).collect();
            ensure!(live == want, "the checkpoint holds MTP layer(s) {live:?}, but the config has {} MTP layer(s) ({want:?}); the draft layers can't be priced unambiguously", h.mtp_layers);
            // One PLE module and one table, so one table is priced (codex-review of #17).
            let p = crate::inventory::ple_paths(&r.table, h)?;
            check_table_shards(&r.table, &p.table(), h.ple.split_parts)?;
            check_table_root(&names, &p.table())?;
            if let Some(e) = &self.moe {
                check_expert_counts(&r.table, h, e.num_experts)?;
            }
            let mut groups: Vec<String> = (0..h.schedule.len()).map(|i| format!("layers.{i}.mlp.experts")).collect();
            groups.extend((0..h.mtp_layers).map(|i| format!("mtp.layers.{i}.mlp.experts")));
            groups.push(p.table());
            for g in &groups {
                let fs = r.group_formats(g, self.weights);
                ensure!(fs.len() <= 1, "the planner prices {g} as one format, but the checkpoint's modules there have {}; mixed formats inside one group are not supported",
                    fs.iter().map(|(f, n)| format!("{f:?} ({n} modules)")).collect::<Vec<_>>().join(" and "));
            }
            ple = Some(p);
        }
        if self.tie_embeddings {
            let (head, embed) = (r.format_at("lm_head", self.weights), r.format_at("embed_tokens", WeightFormat::Bf16));
            if let (Some(h), Some(e)) = (head, embed) {
                ensure!(h == e, "the head is tied to the embedding, but the checkpoint gives lm_head {h:?} and embed_tokens {e:?}; one matrix has one format");
            }
        }
        // Every module the plan prices must exist at its exact path: a projection missing from the
        // checkpoint is an error, never priced from whatever is stored under it (codex-review of
        // #17). Each module's tensors, dtypes and shapes are checked when the checkpoint is loaded.
        // `resolve_modules` restores the previous formats if this check fails.
        self.resolved = Some(r);
        if let Some(ple) = ple {
            self.check_modules(&ple)?;
        }
        if let Some(h) = &mut self.hybrid {
            h.ple.checked_rows = None;
        }
        Ok(())
    }

    fn check_modules(&self, ple: &crate::inventory::PlePaths) -> Result<()> {
        let Some(r) = &self.resolved else { return Ok(()) };
        let f = crate::plan::Formats::new(self);
        let wants = crate::inventory::hybrid(self, &f, &crate::inventory::Layout { ple: ple.clone(), table_rows: None })?;
        let mut planned: BTreeSet<String> = wants.iter().filter_map(|w| w.name.rsplit_once('.').map(|(m, _)| m.to_owned())).collect();
        let missing: Vec<&str> = planned.iter().map(String::as_str).filter(|m| !r.table.contains(m)).collect();
        ensure!(missing.is_empty(), "the checkpoint has no tensors for {} module(s) the plan needs: {}{}", missing.len(),
            missing.iter().take(8).copied().collect::<Vec<_>>().join(", "), if missing.len() > 8 { format!(" (and {} more)", missing.len() - 8) } else { String::new() });
        // Every module under a group is a planned one: an extra expert, a tensor kept inside an
        // expert or at the experts' own path, or an extra table shard would be covered by the
        // group's entries, and so counted as used, without being budgeted (codex-review of #18).
        let Some(h) = &self.hybrid else { return Ok(()) };
        let table = ple.table();
        if h.ple.split_parts.is_none() {
            // No configured count: the shards `check_table_shards` found, each at its exact path.
            planned.extend(r.table.children(&table).into_iter().map(|c| format!("{table}.{c}")));
        }
        // The table's own path may hold its shared scalars (an NVFP4 global scale) in any format.
        planned.insert(table.clone());
        let mut groups: Vec<String> = vec![table];
        if self.moe.is_some() {
            groups.extend((0..h.schedule.len()).map(|i| format!("layers.{i}.mlp.experts")));
            groups.extend((0..h.mtp_layers).map(|i| format!("mtp.layers.{i}.mlp.experts")));
        }
        for g in &groups {
            let extra: Vec<&str> = r.table.covered(g).filter(|m| !planned.contains(*m)).collect();
            ensure!(extra.is_empty(), "the checkpoint holds {} module(s) under {g} that the plan doesn't price: {}{}", extra.len(),
                extra.iter().take(8).copied().collect::<Vec<_>>().join(", "), if extra.len() > 8 { format!(" (and {} more)", extra.len() - 8) } else { String::new() });
        }
        Ok(())
    }

    pub fn gqa_group(&self) -> u32 { self.heads / self.kv_heads }
    pub fn q_dim(&self) -> u32 { self.heads * self.head_dim }
    pub fn kv_dim(&self) -> u32 { self.kv_heads * self.head_dim }
    /// Fused QKV projection output width.
    pub fn qkv_dim(&self) -> u32 { self.q_dim() + 2 * self.kv_dim() }
    /// KV-cache bytes per token across all layers (bf16 cache).
    pub fn kv_bytes_per_token(&self) -> u64 { 2 * self.layers as u64 * self.kv_dim() as u64 * 2 }
}

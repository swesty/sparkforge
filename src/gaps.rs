//! The gap report behind `sparkforge gaps` (spec `model-config`): every reason a config can't be
//! planned, not only the first one ordinary parsing stops at, and every config key the parser
//! doesn't read. The model-onboarding harness turns it into the agents' first task list.
//!
//! Unread keys come from the parser's own structs (`serde_ignored` over `RawConfig` and
//! `RawHybrid`), so the list can't drift from what the parser actually reads.
use crate::config::{self, LayerKind, ModelSpec};
use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GapKind {
    /// No shipped config covers this model family, so nothing has checked the planner against it.
    UnknownFamily,
    /// A feature or value ordinary parsing refuses.
    Rejected,
    /// A feature ordinary parsing accepts but the generated kernels don't implement (a plan note).
    Flagged,
    /// A key the parser doesn't read and that isn't on the decode-neutral list.
    Unread,
    /// A section outside sparkforge's scope (the vision tower), reported once.
    OutOfScope,
}

impl GapKind {
    pub fn as_str(self) -> &'static str {
        match self {
            GapKind::UnknownFamily => "unknown_family",
            GapKind::Rejected => "rejected",
            GapKind::Flagged => "flagged",
            GapKind::Unread => "unread",
            GapKind::OutOfScope => "out_of_scope",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Gap {
    pub kind: GapKind,
    /// Dotted path in config.json (`text_config.final_logit_softcapping`), or empty when ordinary
    /// parsing failed for a reason that names no single key.
    pub path: String,
    pub value: Value,
    pub reason: String,
}

#[derive(Debug, Serialize)]
pub struct Report {
    /// `model_type` when the config has one, else its first architecture.
    pub family: String,
    pub supported_family: bool,
    /// Whether ordinary parsing (`ModelSpec::from_json` with no format override) succeeds.
    pub parses: bool,
    /// False when the parser's walk stopped at a type mismatch, so later keys weren't checked.
    pub unread_complete: bool,
    pub gaps: Vec<Gap>,
}

impl Report {
    pub fn paths(&self, kind: GapKind) -> Vec<&str> {
        self.gaps.iter().filter(|g| g.kind == kind).map(|g| g.path.as_str()).collect()
    }
}

/// Families with a shipped config under `configs/` and GB10 `verify` coverage, by `model_type`
/// (when a config has one) or architecture. Other families may still parse, since the dense path
/// accepts any `model_type`, but nothing has checked that the planner's math is theirs.
pub const SUPPORTED_MODEL_TYPES: [&str; 4] = ["llama", "qwen3_moe", "qwen4_exp", "qwen4_exp_text"];
pub const SUPPORTED_ARCHITECTURES: [&str; 3] = ["LlamaForCausalLM", "Qwen3MoeForCausalLM", "Qwen4ExpForConditionalGeneration"];

/// Keys the parser doesn't read because they don't change decode. Keys ending in `_token_id` are
/// neutral too: the tokenizer and generation config own them. Anything that could change the
/// math belongs in the parser (read, or rejected), never on this list.
pub const DECODE_NEUTRAL: [(&str, &str); 9] = [
    ("torch_dtype", "checkpoint metadata: the loader takes every tensor's dtype from the safetensors header"),
    ("dtype", "checkpoint metadata: the loader takes every tensor's dtype from the safetensors header"),
    ("transformers_version", "metadata"),
    ("attention_dropout", "training only"),
    ("initializer_range", "training only"),
    ("router_aux_loss_coef", "training only"),
    ("output_router_logits", "training only"),
    ("use_cache", "a framework runtime switch; sparkforge always keeps a KV cache"),
    ("language_model_only", "whether a framework loads the vision tower, which is out of scope"),
];

const OUT_OF_SCOPE: [(&str, &str); 1] = [("vision_config", "the vision tower: sparkforge plans text decode only")];

fn neutral(key: &str) -> bool {
    key.ends_with("_token_id") || DECODE_NEUTRAL.iter().any(|(k, _)| *k == key)
}

fn out_of_scope(key: &str) -> Option<&'static str> {
    OUT_OF_SCOPE.iter().find(|(k, _)| *k == key).map(|(_, why)| *why)
}

/// `p` or one of its dotted ancestors is in `set`.
fn covered(p: &str, set: &BTreeSet<String>) -> bool {
    set.contains(p) || p.match_indices('.').any(|(i, _)| set.contains(&p[..i]))
}

/// Paths no reader reads: skipped (directly or through an ancestor) by every reader, keeping only
/// the outermost path of each skipped subtree.
fn unread_paths(readers: &[&BTreeSet<String>]) -> Vec<String> {
    let all: BTreeSet<&String> = readers.iter().flat_map(|s| s.iter()).collect();
    let kept: BTreeSet<&str> = all.into_iter().filter(|p| readers.iter().all(|s| covered(p, s))).map(String::as_str).collect();
    kept.iter().filter(|p| !p.match_indices('.').any(|(i, _)| kept.contains(&p[..i]))).map(|p| p.to_string()).collect()
}

fn lookup<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(v, |v, k| v.get(k))
}

struct Gaps(Vec<Gap>);

impl Gaps {
    fn push(&mut self, kind: GapKind, path: String, value: Option<&Value>, reason: String) {
        self.0.push(Gap { kind, path, value: value.cloned().unwrap_or(Value::Null), reason });
    }
}

/// Builds the gap report for one config.json. It fails only when the text isn't a JSON object;
/// everything else the parser would refuse becomes a record.
pub fn report(text: &str) -> Result<Report> {
    let raw: Value = serde_json::from_str(text).context("parsing config.json")?;
    let top: Map<String, Value> = raw.as_object().context("config.json is not a JSON object")?.clone();
    let nested: Option<Map<String, Value>> = top.get("text_config").and_then(Value::as_object).cloned();
    let mut g = Gaps(Vec::new());

    let (body, quant_conflict) = match config::text_config(raw.clone()) {
        Ok(x) => x,
        Err(e) => {
            g.push(GapKind::Rejected, "text_config".into(), top.get("text_config"), format!("{e:#}"));
            (raw.clone(), None)
        }
    };
    // A key of the flattened body lives under `text_config` when the config nests one and that
    // key came from it; the keys merged in from the top level keep their own path.
    let at = |k: &str| match &nested {
        Some(n) if n.contains_key(k.split(['.', '[']).next().unwrap_or(k)) => format!("text_config.{k}"),
        _ => k.to_string(),
    };
    let get = |k: &str| body.get(k).filter(|v| !v.is_null());
    let u32_of = |k: &str| get(k).and_then(Value::as_u64).and_then(|x| u32::try_from(x).ok());

    let model_type = get("model_type").and_then(Value::as_str);
    let arch = get("architectures").and_then(|a| a.get(0)).and_then(Value::as_str);
    let family = model_type.or(arch).unwrap_or("unknown").to_string();
    let supported_family = match model_type {
        Some(t) => SUPPORTED_MODEL_TYPES.contains(&t),
        None => arch.is_some_and(|a| SUPPORTED_ARCHITECTURES.contains(&a)),
    };
    let hybrid = model_type.is_some_and(config::is_qwen4);
    if !supported_family {
        let key = if model_type.is_some() { "model_type" } else { "architectures" };
        g.push(GapKind::UnknownFamily, at(key), get(key),
            format!("no shipped config covers {family:?}, so nothing has checked that the planner's math matches this family"));
    }

    // Each rejection ordinary parsing can stop at, checked independently.
    if get("kv_lora_rank").is_some() {
        g.push(GapKind::Rejected, at("kv_lora_rank"), get("kv_lora_rank"), config::MLA_UNSUPPORTED.into());
    }
    if let Some(heads) = u32_of("num_attention_heads") {
        let kv = u32_of("num_key_value_heads").unwrap_or(heads);
        if let Some(e) = config::kv_heads_error(heads, kv) {
            g.push(GapKind::Rejected, at("num_key_value_heads"), get("num_key_value_heads"), e);
        }
    }
    let rope_key = if get("rope_scaling").is_some() { "rope_scaling" } else { "rope_parameters" };
    if let Some(v) = get(rope_key) {
        if let Err(e) = config::parse_rope_scaling(&Some(v.clone())) {
            g.push(GapKind::Rejected, at(rope_key), Some(v), format!("{e:#}"));
        }
    }
    if quant_conflict.is_some() {
        g.push(GapKind::Rejected, "quantization_config".into(), top.get("quantization_config"), config::QUANT_CONFLICT.into());
    }
    match config::detect_format(&get("quantization_config").cloned()) {
        Err(e) => g.push(GapKind::Rejected, at("quantization_config"), get("quantization_config"), format!("{e:#}")),
        Ok((_, map)) if !map.is_empty() && !hybrid => {
            g.push(GapKind::Rejected, at("quantization_config"), get("quantization_config"), config::DENSE_MIXED_UNSUPPORTED.into());
        }
        Ok(_) => {}
    }
    if !hybrid {
        let nested_factor = get("rope_parameters").and_then(|p| p.get("partial_rotary_factor"));
        let (key, factor) = match get("partial_rotary_factor") {
            Some(v) => ("partial_rotary_factor", Some(v)),
            None => ("rope_parameters.partial_rotary_factor", nested_factor),
        };
        if let Some(f) = factor.and_then(Value::as_f64).filter(|&f| f != 1.0) {
            g.push(GapKind::Rejected, at(key), factor, config::partial_rotary_error(f));
        }
    }
    if let Some(types) = get("layer_types").and_then(Value::as_array) {
        let mut linear = false;
        for (i, t) in types.iter().enumerate() {
            match t.as_str().map(config::layer_kind) {
                Some(Ok(k)) => linear |= k == LayerKind::LinearAttention,
                Some(Err(e)) => g.push(GapKind::Rejected, at(&format!("layer_types[{i}]")), Some(t), e.to_string()),
                None => g.push(GapKind::Rejected, at(&format!("layer_types[{i}]")), Some(t), "a layer type must be a string".into()),
            }
        }
        if linear && !hybrid {
            g.push(GapKind::Rejected, at("layer_types"), get("layer_types"), config::linear_attention_error(model_type.unwrap_or("unknown")));
        }
    }

    // Accepted, but not generated: the plan reports these as notes (dense models only).
    if !hybrid {
        let arch = arch.unwrap_or("unknown");
        if arch.starts_with("Qwen3") {
            g.push(GapKind::Flagged, at("architectures"), get("architectures"), crate::plan::QK_NORM_NOTE.into());
        }
        match get("attention_bias").and_then(Value::as_bool) {
            Some(true) => g.push(GapKind::Flagged, at("attention_bias"), get("attention_bias"), crate::plan::QKV_BIAS_NOTE.into()),
            None if arch.starts_with("Qwen2") => g.push(GapKind::Flagged, at("architectures"), get("architectures"), crate::plan::QKV_BIAS_NOTE.into()),
            _ => {}
        }
    }

    // Ordinary parsing's own verdict. Its first failure is one of the records above unless it
    // failed for a reason no independent check covers (a missing qwen4_exp field, for example).
    let parses = match ModelSpec::from_json(text, None) {
        Ok(_) => true,
        Err(e) => {
            let msg = format!("{e:#}");
            if !g.0.iter().any(|x| x.kind == GapKind::Rejected && x.reason == msg) {
                g.push(GapKind::Rejected, String::new(), None, msg);
            }
            false
        }
    };

    // Keys no reader reads. An unsupported family is checked against every reader, so a key any
    // supported family reads doesn't count as unread.
    let ((dense, dense_err), hybrid_skipped) = config::ignored_paths(&body);
    let readers: Vec<&BTreeSet<String>> = if hybrid || !supported_family { vec![&dense, &hybrid_skipped] } else { vec![&dense] };
    let unread_reason = if supported_family {
        "sparkforge's config parser doesn't read this key, so the plan ignores whatever it means"
    } else {
        "no supported family's parser reads this key, so the plan would ignore whatever it means"
    };
    for p in unread_paths(&readers) {
        let simple = !p.contains(['.', '[']);
        if simple && neutral(&p) {
            continue;
        }
        match out_of_scope(&p).filter(|_| simple) {
            Some(why) => g.push(GapKind::OutOfScope, at(&p), lookup(&body, &p), why.into()),
            None => g.push(GapKind::Unread, at(&p), lookup(&body, &p), unread_reason.into()),
        }
    }
    // With a text_config, the parser reads only it plus the keys merged in from the top level, so
    // every other top-level key is dropped unless text_config repeats it with the same value.
    if let Some(n) = &nested {
        for (k, v) in &top {
            if matches!(k.as_str(), "text_config" | "quantization_config" | "architectures" | "model_type")
                || n.get(k) == Some(v) || neutral(k)
            {
                continue;
            }
            match out_of_scope(k) {
                Some(why) => g.push(GapKind::OutOfScope, k.clone(), Some(v), why.into()),
                None => g.push(GapKind::Unread, k.clone(), Some(v),
                    "a top-level key beside text_config: the parser reads the language model's fields only from text_config".into()),
            }
        }
    }

    let unread_complete = dense_err.as_deref().is_none_or(|e| e.starts_with("missing field"));
    Ok(Report { family, supported_family, parses, unread_complete, gaps: g.0 })
}

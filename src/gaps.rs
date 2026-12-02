//! The gap report behind `sparkforge gaps` (spec `model-config`): every reason a config can't be
//! planned, not only the first one ordinary parsing stops at, and every config key the parser
//! doesn't read. The model-onboarding harness turns it into the agents' first task list.
//!
//! Unread keys come from the parser's own structs (`serde_ignored` over `RawConfig` and
//! `RawHybrid`), so the list can't drift from what the parser actually reads.
use crate::config::{self, LayerKind, ModelSpec, Seg};
use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::path::Path;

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

    /// Whether a record of this kind blocks planning (spec `model-config`): an unknown family, a
    /// rejection and an unread key do; a flagged feature the planner accepts and an out-of-scope
    /// section are informational.
    pub fn blocks(self) -> bool {
        !matches!(self, GapKind::Flagged | GapKind::OutOfScope)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Gap {
    pub kind: GapKind,
    /// Whether this record blocks planning ([`GapKind::blocks`]).
    pub blocking: bool,
    /// Dotted path in config.json (`text_config.final_logit_softcapping`), or empty when ordinary
    /// parsing failed for a reason that names no single key. A key holding `.`, `[`, `]` or `"`
    /// is written as a JSON string in brackets (`["vendor.mode"]`), so no two keys share a path.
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

/// A path as [`Gap::path`] writes it: plain keys joined by `.`, indices as `[i]`, and any other key
/// as a JSON string in brackets.
fn render(p: &[Seg]) -> String {
    let mut s = String::new();
    for seg in p {
        match seg {
            Seg::Key(k) if !k.is_empty() && !k.contains(['.', '[', ']', '"']) => {
                if !s.is_empty() {
                    s.push('.');
                }
                s.push_str(k);
            }
            Seg::Key(k) => s.push_str(&format!("[{}]", Value::from(k.as_str()))),
            Seg::Index(i) => s.push_str(&format!("[{i}]")),
        }
    }
    s
}

/// `p` or one of its ancestors is in `set`.
fn covered(p: &[Seg], set: &BTreeSet<Vec<Seg>>) -> bool {
    (1..=p.len()).any(|n| set.contains(&p[..n]))
}

/// Paths no reader reads: skipped (directly or through an ancestor) by every reader, keeping only
/// the outermost path of each skipped subtree.
fn unread_paths(readers: &[&BTreeSet<Vec<Seg>>]) -> Vec<Vec<Seg>> {
    let all: BTreeSet<&Vec<Seg>> = readers.iter().flat_map(|s| s.iter()).collect();
    let kept: BTreeSet<&[Seg]> = all.into_iter().filter(|p| readers.iter().all(|s| covered(p, s))).map(Vec::as_slice).collect();
    kept.iter().filter(|p| !(1..p.len()).any(|n| kept.contains(&p[..n]))).map(|p| p.to_vec()).collect()
}

/// [`lookup`] for a path written in code (`rope_parameters.mrope_section`, `layer_types[2]`).
fn lookup_dotted<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(v, |v, k| match k.split_once('[') {
        Some((k, i)) => v.get(k)?.get(i.trim_end_matches(']').parse::<usize>().ok()?),
        None => v.get(k),
    })
}

fn lookup<'a>(v: &'a Value, path: &[Seg]) -> Option<&'a Value> {
    path.iter().try_fold(v, |v, seg| match seg {
        Seg::Key(k) => v.get(k.as_str()),
        Seg::Index(i) => v.get(*i),
    })
}

struct Gaps(Vec<Gap>);

impl Gaps {
    fn push(&mut self, kind: GapKind, path: String, value: Option<&Value>, reason: String) {
        self.0.push(Gap { kind, blocking: kind.blocks(), path, value: value.cloned().unwrap_or(Value::Null), reason });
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
    let at_path = |p: &[Seg]| match (&nested, p.first()) {
        (Some(n), Some(Seg::Key(k))) if n.contains_key(k) => render(&[&[Seg::Key("text_config".into())], p].concat()),
        _ => render(p),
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
    // The same dispatch parsing uses, so an architecture-only Qwen4 config is checked as hybrid.
    let hybrid = config::is_qwen4_config(model_type, arch);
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
        if let Some((key, e)) = config::heads_error(heads, kv) {
            g.push(GapKind::Rejected, at(key), get(key), e);
        }
    }
    // Parsing stops at the first qwen4_exp field it refuses; each missing field and each broken
    // value rule is a record of its own, at the path the parser reads it from (inside text_config
    // when the config nests one).
    if hybrid {
        let heads = u32_of("num_attention_heads").filter(|&h| h > 0);
        let head_dim = u32_of("head_dim").or_else(|| Some(u32_of("hidden_size")? / heads?));
        for (p, msg) in config::hybrid_errors(&body, u32_of("num_hidden_layers"), head_dim) {
            let value = lookup_dotted(&body, &p);
            let path = if nested.is_some() { format!("text_config.{p}") } else { p };
            g.push(GapKind::Rejected, path, value, msg);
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
        Ok((_, map)) if hybrid => {
            let mtp = get("mtp_num_hidden_layers").or_else(|| get("mtp").and_then(|m| m.get("num_hidden_layers")));
            let mtp_layers = mtp.and_then(Value::as_u64).and_then(|x| u32::try_from(x).ok()).unwrap_or(0);
            for e in config::hybrid_format_errors(&map, mtp_layers) {
                g.push(GapKind::Rejected, at("quantization_config"), get("quantization_config"), e);
            }
        }
        Ok(_) => {}
    }
    if !hybrid {
        // A null counts as absent, as in parsing.
        let nested_factor = get("rope_parameters").and_then(|p| p.get("partial_rotary_factor")).filter(|v| !v.is_null());
        let (key, factor) = match get("partial_rotary_factor") {
            Some(v) => ("partial_rotary_factor", Some(v)),
            None => ("rope_parameters.partial_rotary_factor", nested_factor),
        };
        match factor.map(|v| (v, v.as_f64())) {
            Some((_, Some(f))) if f != 1.0 => g.push(GapKind::Rejected, at(key), factor, config::partial_rotary_error(f)),
            Some((v, None)) => g.push(GapKind::Rejected, at(key), factor, config::rotary_type_error(key, v)),
            _ => {}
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
        // Parsing's own family rules, by architecture or model_type; the record points at whichever
        // of the two names the family.
        let arch = arch.unwrap_or("unknown");
        let family_key = |prefix: &str| if arch.starts_with(prefix) { "architectures" } else { "model_type" };
        if config::has_qk_norm(model_type, arch) {
            let k = family_key("Qwen3");
            g.push(GapKind::Flagged, at(k), get(k), crate::plan::QK_NORM_NOTE.into());
        }
        match get("attention_bias").and_then(Value::as_bool) {
            Some(true) => g.push(GapKind::Flagged, at("attention_bias"), get("attention_bias"), crate::plan::QKV_BIAS_NOTE.into()),
            None if config::default_qkv_bias(model_type, arch) => {
                let k = family_key("Qwen2");
                g.push(GapKind::Flagged, at(k), get(k), crate::plan::QKV_BIAS_NOTE.into());
            }
            _ => {}
        }
    }

    // Ordinary parsing's own verdict. Its first failure is one of the records above unless it
    // failed for a reason no independent check covers (a wrong-typed `RawConfig` field, for example).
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

    // Keys the readers this config goes through don't read: the dense fields, plus the qwen4_exp
    // ones on the hybrid path. A key only the other path reads has no effect on this config, so
    // it counts as unread (for an unsupported family too, which takes the dense path unless it is
    // a Qwen4 model).
    let (dense, hybrid_skipped) = config::ignored_paths(&body);
    let readers: Vec<&BTreeSet<Vec<Seg>>> = if hybrid { vec![&dense.paths, &hybrid_skipped.paths] } else { vec![&dense.paths] };
    let unread_reason = if supported_family {
        "sparkforge's config parser doesn't read this key, so the plan ignores whatever it means"
    } else {
        "the parser path this config takes doesn't read this key, so the plan would ignore whatever it means"
    };
    // The RoPE objects are raw JSON to the struct walk, so their unread keys come separately.
    for p in unread_paths(&readers).into_iter().chain(config::rope_ignored(&body, hybrid)) {
        let simple = match p.as_slice() {
            [Seg::Key(k)] => Some(k.as_str()),
            _ => None,
        };
        if simple.is_some_and(neutral) {
            continue;
        }
        match simple.and_then(out_of_scope) {
            Some(why) => g.push(GapKind::OutOfScope, at_path(&p), lookup(&body, &p), why.into()),
            None => g.push(GapKind::Unread, at_path(&p), lookup(&body, &p), unread_reason.into()),
        }
    }
    // With a text_config, the parser reads only it plus the keys merged in from the top level, so
    // every other top-level key is dropped unless text_config repeats it with the same value and
    // the parser reads that copy (an unread copy is already a record, and so is the dropped one).
    if let Some(n) = &nested {
        for (k, v) in &top {
            let nested_path = render(&[Seg::Key("text_config".into()), Seg::Key(k.clone())]);
            let nested_read = !g.0.iter().any(|x| matches!(x.kind, GapKind::Unread | GapKind::OutOfScope) && x.path == nested_path);
            // Token IDs are the tokenizer's, except the EOS id the hybrid path pads PLE with: it
            // comes from text_config, so a different top-level one is dropped.
            let eos_dropped = hybrid && k == "eos_token_id" && !v.is_null() && n.get(k).is_some_and(|x| !x.is_null() && x != v);
            if matches!(k.as_str(), "text_config" | "quantization_config" | "architectures" | "model_type")
                || (n.get(k) == Some(v) && nested_read) || (neutral(k) && !eos_dropped)
            {
                continue;
            }
            let path = render(&[Seg::Key(k.clone())]);
            if eos_dropped {
                g.push(GapKind::Unread, path, Some(v), format!(
                    "a top-level eos_token_id beside text_config's {}: PLE padding uses text_config's, so this one is dropped", n[k]));
                continue;
            }
            match out_of_scope(k) {
                Some(why) => g.push(GapKind::OutOfScope, path, Some(v), why.into()),
                None => g.push(GapKind::Unread, path, Some(v),
                    "a top-level key beside text_config: the parser reads the language model's fields only from text_config".into()),
            }
        }
    }

    // A walk that stopped early never reached the keys after the mismatch, so they can't be told
    // apart from keys it read. A missing field is reported only after the whole walk.
    let unread_complete = dense.err.as_deref().is_none_or(|e| e.starts_with("missing field"))
        && (!hybrid || hybrid_skipped.err.is_none());
    Ok(Report { family, supported_family, parses, unread_complete, gaps: g.0 })
}

/// Whether two paths name one file (after symlinks, and across hard links). A path that doesn't
/// exist names no file.
fn same_file(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(x), Ok(y)) => (x.dev(), x.ino()) == (y.dev(), y.ino()),
        _ => false,
    }
}

/// The permission bits a report replacing one with mode `old` gets: the same bits when the new file
/// has the old one's group, else only the owner's (group and other bits set for one group would
/// apply to another audience).
#[doc(hidden)]
pub fn replacement_mode(old: u32, same_group: bool) -> u32 {
    if same_group { old & 0o777 } else { old & 0o700 }
}

/// Writes the report as JSON to `dest` (`gaps --json`) without ever writing through `dest`: the
/// JSON goes to a new file in the same directory, and a rename then replaces the path `dest`
/// itself. A symlink put there is replaced, not followed, and a failed write leaves the previous
/// report as it was. A `dest` that names the config (the same path, a symlink or a hard link) is
/// refused, checked on the final path just before the rename.
pub fn write_json(r: &Report, dest: &Path, config: &Path) -> Result<()> {
    let json = serde_json::to_string_pretty(r)? + "\n";
    publish(dest, config, |f| std::io::Write::write_all(f, json.as_bytes()), || {})
}

/// [`write_json`]'s steps, with seams for tests: `write` fills the staging file, and
/// `before_rename` runs after the identity check, just before the rename.
#[doc(hidden)]
pub fn publish(dest: &Path, config: &Path, write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    before_rename: impl FnOnce()) -> Result<()>
{
    let name = dest.file_name().with_context(|| format!("--json {} names no file", dest.display()))?;
    let dir = dest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    // A fresh name each try; create_new never opens an existing file or follows a link. The file
    // starts owner-only (the report repeats unread config values verbatim), so the rename never
    // widens access: a new report stays 0600, and a replaced one keeps its own group and permission
    // bits ([`replacement_mode`]).
    let (tmp, mut f) = (0u32..).find_map(|n| {
        let tmp = dir.join(format!(".{}.{}.{n}.tmp", name.to_string_lossy(), std::process::id()));
        match std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp) {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
            r => Some(r.map(|f| (tmp, f)).with_context(|| format!("creating a staging file in {}", dir.display()))),
        }
    }).expect("an unbounded range")?;
    let out = (|| {
        if let Some(m) = std::fs::symlink_metadata(dest).ok().filter(|m| m.is_file()) {
            use std::os::unix::fs::MetadataExt;
            let staged = f.metadata().with_context(|| format!("reading {}", tmp.display()))?.gid();
            // Group bits mean something only for the group they were set for: take the old
            // report's group, or keep owner-only bits when this user can't.
            let same_group = staged == m.gid() || std::os::unix::fs::fchown(&f, None, Some(m.gid())).is_ok();
            let keep = std::fs::Permissions::from_mode(replacement_mode(m.permissions().mode(), same_group));
            f.set_permissions(keep).with_context(|| format!("setting the permissions of {}", tmp.display()))?;
        }
        write(&mut f).and_then(|()| f.sync_all()).with_context(|| format!("writing {}", tmp.display()))?;
        anyhow::ensure!(!same_file(config, dest), "--json {} is the config {}; refusing to overwrite it", dest.display(), config.display());
        before_rename();
        std::fs::rename(&tmp, dest).with_context(|| format!("replacing {}", dest.display()))
    })();
    if out.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    out
}

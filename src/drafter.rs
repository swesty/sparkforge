//! The DFlash2 drafter for speculative decoding (OpenSpec change `add-dflash2-drafter`): a small
//! model that drafts a whole block of tokens in one pass, from the target model's hidden states and
//! its last token. It has its own config, plan, checkpoint and CUDA module, and uses the target's
//! embedding and `lm_head`.
pub mod codegen;
pub mod pass;
pub mod plan;
pub mod recorded;
pub mod reference;
pub mod score_records;
pub mod weights;

use crate::config::ModelSpec;
use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use serde_json::{Map, Value};

/// The most rows one block runs: the anchor token and up to 7 masks.
pub const MAX_BLOCK_ROWS: u32 = crate::plan::MAX_VERIFY_ROWS;
/// The most tokens one block drafts.
pub const MAX_DRAFTS: u32 = MAX_BLOCK_ROWS - 1;

/// What a drafter's `config.json` says, in the terms its kernels are planned in.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DrafterSpec {
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub max_pos: u32,
    /// A row at position q attends to positions above q - `window`.
    pub window: u32,
    /// Layers of the target it was trained on, and the zero-based ones whose output it reads.
    pub target_layers: u32,
    pub taps: Vec<u32>,
    /// Rows of the block it was trained on, the anchor included.
    pub trained_block: u32,
    pub mask_token: u32,
    /// Channels that share one convolution delta.
    pub conv_group: u32,
    pub selector_rank: u32,
    pub top_k: u32,
}

/// One JSON object being read. Every key read is taken out, so what is left at the end was not
/// read, and [`Keys::finish`] refuses it.
struct Keys {
    at: &'static str,
    map: Map<String, Value>,
}

impl Keys {
    fn path(&self, key: &str) -> String { format!("{}{key}", self.at) }

    fn take(&mut self, key: &str) -> Option<Value> { self.map.remove(key).filter(|v| !v.is_null()) }

    fn uint(&mut self, key: &str) -> Result<u32> {
        let v = self.take(key).with_context(|| format!("the drafter config has no {}", self.path(key)))?;
        let n = v.as_u64().and_then(|n| u32::try_from(n).ok()).with_context(|| format!("the drafter config's {} is {v}, not a whole number", self.path(key)))?;
        ensure!(n > 0, "the drafter config's {} must be positive", self.path(key));
        Ok(n)
    }

    fn float(&mut self, key: &str) -> Result<f64> {
        let v = self.take(key).with_context(|| format!("the drafter config has no {}", self.path(key)))?;
        let f = v.as_f64().with_context(|| format!("the drafter config's {} is {v}, not a number", self.path(key)))?;
        ensure!(f.is_finite() && f > 0.0, "the drafter config's {} must be positive, got {f}", self.path(key));
        Ok(f)
    }

    /// Refuses the setting `key` unless it is one of `ok`. `default` is what the reference
    /// implementation takes when the key is absent or null.
    fn only(&mut self, key: &str, default: Value, ok: &[Value]) -> Result<()> {
        let v = self.take(key).unwrap_or(default);
        // 1 and 1.0 are the same setting.
        let same = |a: &Value| *a == v || matches!((a.as_f64(), v.as_f64()), (Some(x), Some(y)) if x == y);
        ensure!(ok.iter().any(same), "the drafter config sets {}: {v}, which the drafter's kernels do not compute (supported: {})",
            self.path(key), ok.iter().map(Value::to_string).collect::<Vec<_>>().join(" or "));
        Ok(())
    }

    /// Refuses any key that was neither read nor listed in `inert` (settings with no effect on what
    /// the drafter computes).
    fn finish(self, inert: &[&str]) -> Result<()> {
        if let Some((k, v)) = self.map.iter().find(|(k, v)| !v.is_null() && !inert.contains(&k.as_str())) {
            bail!("the drafter config sets {}{k}: {v}, a setting the drafter's kernels do not know", self.at);
        }
        Ok(())
    }
}

impl DrafterSpec {
    /// Reads a DFlash2 checkpoint's `config.json`. A setting that would change the math and has no
    /// kernel here is an error naming it and its value, and so is any key this does not know.
    pub fn from_json(text: &str) -> Result<Self> {
        let Value::Object(map) = serde_json::from_str(text).context("parsing the drafter config")? else {
            bail!("the drafter config is not a JSON object");
        };
        let mut c = Keys { at: "", map };
        let arch = c.take("architectures").unwrap_or(Value::Null);
        ensure!(arch == serde_json::json!(["DFlash2DraftModel"]), "the drafter config's architectures is {arch}; only [\"DFlash2DraftModel\"] is supported");
        c.only("model_type", Value::Null, &["qwen3".into()])?;
        c.only("dtype", "bfloat16".into(), &["bfloat16".into()])?;
        c.only("torch_dtype", "bfloat16".into(), &["bfloat16".into()])?;
        c.only("hidden_act", Value::Null, &["silu".into()])?;
        c.only("attention_bias", false.into(), &[false.into()])?;
        c.only("tie_word_embeddings", false.into(), &[false.into()])?;
        // Absent, the reference makes a sliding-attention layer causal.
        c.only("is_causal", true.into(), &[false.into()])?;
        c.only("use_sliding_window", true.into(), &[true.into()])?;

        let mut rope = Keys { at: "rope_parameters.", map: match c.take("rope_parameters") {
            Some(Value::Object(m)) => m,
            other => bail!("the drafter config's rope_parameters is {}, not an object", other.unwrap_or(Value::Null)),
        } };
        let rope_theta = rope.float("rope_theta")?;
        rope.only("rope_type", "default".into(), &["default".into()])?;
        rope.finish(&[])?;

        let mut d = Keys { at: "dflash_config.", map: match c.take("dflash_config") {
            Some(Value::Object(m)) => m,
            other => bail!("the drafter config's dflash_config is {}, not an object", other.unwrap_or(Value::Null)),
        } };
        d.only("conv_kernel_size", Value::Null, &[2.into()])?;
        d.only("input_embedding_scale", 1.into(), &[1.into()])?;
        d.only("output_multiplier", 1.into(), &[1.into()])?;
        d.only("final_logit_softcapping", 0.into(), &[0.into()])?;
        let taps = match d.take("target_layer_ids") {
            Some(Value::Array(ids)) => ids.iter().map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok())
                .with_context(|| format!("dflash_config.target_layer_ids holds {v}, not a layer number"))).collect::<Result<Vec<u32>>>()?,
            other => bail!("dflash_config.target_layer_ids is {}, not a list", other.unwrap_or(Value::Null)),
        };

        let layers = c.uint("num_hidden_layers")?;
        let kinds = c.take("layer_types").context("the drafter config has no layer_types")?;
        let kinds = kinds.as_array().with_context(|| format!("the drafter config's layer_types is {kinds}, not a list"))?;
        ensure!(kinds.len() == layers as usize, "the drafter config lists {} layer_types for {layers} layers", kinds.len());
        if let Some((i, k)) = kinds.iter().enumerate().find(|(_, k)| *k != "sliding_attention") {
            bail!("the drafter config sets layer_types[{i}]: {k}; its attention kernel computes only \"sliding_attention\"");
        }
        let s = DrafterSpec {
            hidden: c.uint("hidden_size")?,
            intermediate: c.uint("intermediate_size")?,
            layers,
            heads: c.uint("num_attention_heads")?,
            kv_heads: c.uint("num_key_value_heads")?,
            head_dim: c.uint("head_dim")?,
            vocab: c.uint("vocab_size")?,
            rms_eps: c.float("rms_norm_eps")?,
            rope_theta,
            max_pos: c.uint("max_position_embeddings")?,
            window: c.uint("sliding_window")?,
            target_layers: c.uint("num_target_layers")?,
            taps,
            trained_block: d.uint("block_size")?,
            mask_token: d.uint("mask_token_id")?,
            conv_group: d.uint("conv_group_size")?,
            selector_rank: d.uint("selector_rank")?,
            top_k: d.uint("selector_top_k")?,
        };
        d.finish(&[])?;
        c.finish(&["attention_dropout", "bos_token_id", "eos_token_id", "pad_token_id", "initializer_range", "max_window_layers",
            "transformers_version", "use_cache"])?;
        s.check_shape()?;
        Ok(s)
    }

    /// The shapes the drafter's kernels take.
    fn check_shape(&self) -> Result<()> {
        ensure!(self.kv_heads.checked_mul(4) == Some(self.heads), "the drafter's attention kernel serves 4 query heads per KV head, not {} heads over {}", self.heads, self.kv_heads);
        ensure!(self.head_dim == 128, "the drafter's attention kernel computes heads of 128, not head_dim {}", self.head_dim);
        for (key, v) in [("hidden_size", self.hidden), ("intermediate_size", self.intermediate), ("selector_rank", self.selector_rank), ("conv_group_size", self.conv_group)] {
            ensure!(v.is_multiple_of(8), "the drafter's kernels read 8 values at a time, and {key} {v} is not a multiple of 8");
        }
        ensure!(self.hidden.is_multiple_of(self.conv_group), "conv_group_size {} does not divide hidden_size {}", self.conv_group, self.hidden);
        ensure!(self.top_k <= 32 && self.top_k <= self.vocab, "selector_top_k {} is above the 32 candidates the selector kernels keep", self.top_k);
        ensure!(self.mask_token < self.vocab, "mask_token_id {} is outside the vocabulary of {}", self.mask_token, self.vocab);
        ensure!(!self.taps.is_empty() && self.taps.windows(2).all(|w| w[0] < w[1]), "dflash_config.target_layer_ids {:?} is not an increasing list", self.taps);
        ensure!(self.window >= MAX_BLOCK_ROWS, "the drafter config's sliding_window {} is shorter than a block of {MAX_BLOCK_ROWS} rows, and every row must see the whole block", self.window);
        // Element counts are 32-bit in the plan and in the kernels.
        let (rows, window) = (MAX_BLOCK_ROWS, ("sliding_window", self.window.max(2 * MAX_BLOCK_ROWS)));
        let (heads, taps) = (2 * self.head_dim, self.taps.len() as u32);
        for (per, settings) in [
            (taps, vec![window, ("hidden_size", self.hidden)]),
            (heads, vec![window, ("num_hidden_layers", self.layers), ("num_key_value_heads", self.kv_heads)]),
            (rows * heads, vec![("num_attention_heads", self.heads)]),
            (rows * 2, vec![("intermediate_size", self.intermediate)]),
            (rows * 4, vec![("hidden_size", self.hidden)]),
            (rows, vec![("vocab_size", self.vocab)]),
        ] {
            // Twice the product: the ring holds two blocks past its window, no more than another window.
            let values = settings.iter().try_fold(2 * per, |n, s| n.checked_mul(s.1));
            let named = settings.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(" x ");
            ensure!(values.is_some_and(|n| n <= i32::MAX as u32), "the drafter config's {named} is more than a 32-bit count of values holds");
        }
        Ok(())
    }

    /// Refuses a target the drafter was not trained on, naming both values of what differs.
    pub fn check_target(&self, target: &ModelSpec) -> Result<()> {
        for (what, own, theirs) in [("hidden size", self.hidden, target.hidden), ("vocabulary", self.vocab, target.vocab), ("target layer count", self.target_layers, target.layers)] {
            ensure!(own == theirs, "the drafter does not fit {}: its {what} is {own}, the target's is {theirs}", target.arch);
        }
        if let Some(t) = self.taps.iter().find(|&&t| t >= target.layers) {
            bail!("the drafter reads target layer {t}, but {} has layers 0 to {}", target.arch, target.layers - 1);
        }
        ensure!(target.hybrid.is_some(), "the drafter reads HyperConnection streams, which {} does not have", target.arch);
        Ok(())
    }

    pub fn group(&self) -> u32 { self.heads / self.kv_heads }
    pub fn q_dim(&self) -> u32 { self.heads * self.head_dim }
    pub fn kv_dim(&self) -> u32 { self.kv_heads * self.head_dim }
    /// Groups of channels that share a convolution delta.
    pub fn conv_groups(&self) -> u32 { self.hidden / self.conv_group }
    /// Outputs of a convolution's kernel projection: 2 sides x 2 taps x groups.
    pub fn conv_deltas(&self) -> u32 { 4 * self.conv_groups() }
    /// Values of one position's concatenated taps.
    pub fn tap_width(&self) -> u32 { self.taps.len() as u32 * self.hidden }
}

/// How many rows a block runs and how many tokens it drafts. They are separate: rows attend to later
/// rows, so a longer block can draft better first tokens than a shorter one (design D2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BlockShape {
    pub rows: u32,
    pub drafts: u32,
}

impl BlockShape {
    /// `drafts` tokens from a block of `rows`, by default one row more than the drafts.
    pub fn new(drafts: u32, rows: Option<u32>) -> Result<Self> {
        let rows = rows.unwrap_or(drafts.saturating_add(1));
        ensure!((1..=MAX_DRAFTS).contains(&drafts) && (2..=MAX_BLOCK_ROWS).contains(&rows) && drafts < rows,
            "{drafts} drafts from a block of {rows} rows is not supported: a block has 2 to {MAX_BLOCK_ROWS} rows and drafts 1 to {MAX_DRAFTS} tokens, at most one fewer than its rows");
        Ok(BlockShape { rows, drafts })
    }
}

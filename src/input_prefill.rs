//! A prompt chunk through Flash Next's input stages (OpenSpec change `add-input-prefill`): the token
//! embedding, and the PLE stage (row decode, key and value projections, the gated causal
//! convolution and its history ring). Buffers are raw device ranges, because a chunk's values live
//! in one arena; every range is checked before the first launch.
use crate::plan::InputPrefillPlan;
use anyhow::{ensure, Result};

/// A device range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub ptr: u64,
    pub bytes: u64,
}

/// Where a stage writes `[tokens][K]` output rows. Each form has a kernel of its own.
#[derive(Debug, Clone, Copy)]
pub enum Rows {
    Bf16(Span),
    /// For an MXFP8 GEMM: E4M3 values `[tokens][K]` and UE8M0 scales `[tokens][K / 32]`, the bytes that
    /// `quant_mx8_rows` makes of the BF16 form.
    Mx8([Span; 2]),
}

impl Rows {
    /// The written buffers of a call whose output has `n` values.
    pub(crate) fn uses(self, n: u64) -> Vec<Use> {
        match self {
            Rows::Bf16(out) => vec![Use("the output", out, n * 2, 16, true)],
            Rows::Mx8([values, scales]) => vec![Use("the quantized output", values, n, 16, true), Use("the output's scales", scales, n / crate::mx8::BLOCK as u64, 1, true)],
        }
    }
}

/// The embedding's buffers.
#[derive(Debug, Clone, Copy)]
pub struct EmbedChunk {
    /// BF16 `[vocab][H]`, and the chunk's I32 token ids.
    pub table: Span,
    pub token_ids: Span,
    /// I32 token ids by position, written at the chunk's positions.
    pub history: Span,
    /// BF16 `[tokens][S][H]`, written.
    pub wide: Span,
}

/// The PLE module's weights, as the checkpoint stores them.
#[derive(Debug, Clone, Copy)]
pub struct PleWeights {
    pub global_scale: Span,
    pub key: Span,
    pub value: Span,
    pub query_norm: Span,
    pub key_norm: Span,
    pub conv_norm: Span,
    pub filter: Span,
}

/// The pending block output that the PLE stage first adds to the residual.
#[derive(Debug, Clone, Copy)]
pub struct Pending {
    /// BF16 `[tokens][H]`.
    pub block: Span,
    /// BF16, `S` values at the start of each of `tokens` rows of `stride` elements.
    pub injection: Span,
    pub stride: u32,
}

/// The PLE stage's buffers. `embedding`, `key`, `value` and `tail` are scratch.
#[derive(Debug, Clone, Copy)]
pub struct PleChunk {
    /// The packed table rows in the reader's order: every token's values, then every token's scales.
    pub rows: Span,
    /// BF16 `[tokens][S][H]`.
    pub state: Span,
    pub pending: Option<Pending>,
    pub embedding: Span,
    pub key: Span,
    pub value: Span,
    /// The convolution's history ring, read and written, and its replacement rows.
    pub history: Span,
    pub tail: Span,
    /// BF16 `[tokens][S][H]`, written. Not `state`: a block reads rows that another block finishes.
    pub out: Span,
}

/// What `ple_prefill_rows` reads to copy a chunk's PLE rows from the resident table (SHA-1458).
#[derive(Debug, Clone, Copy)]
pub struct PleRowTables {
    /// I32 token ids by position, as [`EmbedChunk::history`]: the chunk's and every one before it.
    pub history: Span,
    /// The hash's I64 multipliers (one per n-gram order and one for the token), each head's I64 row
    /// count and first global row, and each shard's weight and scale addresses.
    pub multipliers: Span,
    pub sizes: Span,
    pub offsets: Span,
    pub shard_weights: Span,
    pub shard_scales: Span,
}

/// The PLE table's shape that sizes [`PleRowTables`]: n-gram heads, n-gram size and shards.
#[derive(Debug, Clone, Copy)]
pub struct PleShape {
    pub heads: u32,
    pub ngram: u32,
    pub shards: u32,
}

/// [`check_embed`] for `ple_prefill_rows` writing the chunk's packed rows to `rows`.
pub fn check_rows(plan: &InputPrefillPlan, shape: PleShape, x: &PleRowTables, rows: Span, start: u32, tokens: u32) -> Result<()> {
    let u = u64::from;
    let (t, emb) = (u(tokens), u(plan.embed));
    ensure!(shape.heads > 0 && shape.ngram >= 2 && shape.shards > 0, "PLE shape {shape:?} has no rows to copy");
    check(tokens, start, plan.tokens, &[
        Use("the token history", x.history, (u(start) + t) * 4, 4, false),
        Use("the hash multipliers", x.multipliers, u(shape.ngram) * 8, 8, false),
        Use("the head sizes", x.sizes, u(shape.heads) * 8, 8, false),
        Use("the head offsets", x.offsets, u(shape.heads) * 8, 8, false),
        Use("the shard weights", x.shard_weights, u(shape.shards) * 8, 8, false),
        Use("the shard scales", x.shard_scales, u(shape.shards) * 8, 8, false),
        Use("the packed rows", rows, t * (emb / 2 + emb / 16), 16, true),
    ])
}

/// One buffer of a call: its name, range, the bytes the call uses, its alignment and whether it is written.
pub(crate) struct Use(pub &'static str, pub Span, pub u64, pub u64, pub bool);

/// Fails unless a chunk of `tokens` tokens (at most `most`) from position `start` can use `uses`.
pub(crate) fn check(tokens: u32, start: u32, most: u32, uses: &[Use]) -> Result<()> {
    ensure!((1..=most).contains(&tokens), "a chunk of {tokens} tokens is not in 1..={most}");
    ensure!(start.checked_add(tokens).is_some_and(|end| end <= i32::MAX as u32), "{tokens} tokens from position {start} pass the last position");
    for &Use(name, span, need, align, _) in uses {
        ensure!(span.bytes >= need, "{name} holds {} bytes; {tokens} tokens need {need}", span.bytes);
        ensure!(span.ptr != 0 && span.ptr.is_multiple_of(align), "{name} at {:#x} is not {align}-byte aligned", span.ptr);
        ensure!(span.ptr.checked_add(need).is_some(), "{name} at {:#x} passes the end of memory", span.ptr);
    }
    for (i, a) in uses.iter().enumerate().filter(|(_, u)| u.4) {
        for (_, b) in uses.iter().enumerate().filter(|&(j, _)| j != i) {
            ensure!(a.1.ptr + a.2 <= b.1.ptr || b.1.ptr + b.2 <= a.1.ptr, "{} is written and overlaps {}", a.0, b.0);
        }
    }
    Ok(())
}

/// Fails unless every buffer holds `tokens` tokens from position `start`, is aligned for the
/// kernel, and no written buffer overlaps another.
pub fn check_embed(plan: &InputPrefillPlan, x: &EmbedChunk, start: u32, tokens: u32) -> Result<()> {
    let (t, row) = (u64::from(tokens), u64::from(plan.hidden) * 2);
    check(tokens, start, plan.tokens, &[
        // An id can name any row, so all of the table is in use.
        Use("the embedding table", x.table, x.table.bytes.max(row), 16, false),
        Use("the token ids", x.token_ids, t * 4, 4, false),
        Use("the token history", x.history, (u64::from(start) + t) * 4, 4, true),
        Use("the embedded rows", x.wide, t * row * u64::from(plan.streams), 16, true),
    ])
}

/// [`check_embed`] for the PLE stage.
pub fn check_ple(plan: &InputPrefillPlan, w: &PleWeights, x: &PleChunk, start: u32, tokens: u32) -> Result<()> {
    let u = u64::from;
    let (t, h, s, emb) = (u(tokens), u(plan.hidden), u(plan.streams), u(plan.embed));
    let wide = s * h;
    let mut uses = vec![
        Use("the global scale", w.global_scale, 4, 4, false),
        Use("the key projection", w.key, wide * emb * 2, 16, false),
        Use("the value projection", w.value, h * emb * 2, 16, false),
        Use("the query norm", w.query_norm, wide * 4, 16, false),
        Use("the key norm", w.key_norm, wide * 4, 16, false),
        Use("the convolution norm", w.conv_norm, wide * 4, 16, false),
        Use("the convolution filter", w.filter, wide * u(plan.taps) * 2, 16, false),
        Use("the packed rows", x.rows, t * (emb / 2 + emb / 16), 4, false),
        Use("the residual", x.state, t * wide * 2, 16, false),
        Use("the decoded rows", x.embedding, t * emb * 2, 16, true),
        Use("the keys", x.key, t * wide * 2, 16, true),
        Use("the values", x.value, t * h * 2, 16, true),
        Use("the history ring", x.history, plan.ring_bytes(), 16, true),
        Use("the ring's new rows", x.tail, plan.ring_bytes(), 16, true),
        Use("the output", x.out, t * wide * 2, 16, true),
    ];
    if let Some(p) = &x.pending {
        ensure!(p.stride >= plan.streams && p.stride <= i32::MAX as u32, "injection rows of {} values cannot hold {} streams", p.stride, plan.streams);
        uses.push(Use("the pending block output", p.block, t * h * 2, 16, false));
        uses.push(Use("the injection", p.injection, (t.saturating_sub(1) * u(p.stride) + s) * 2, 2, false));
    }
    check(tokens, start, plan.tokens, &uses)
}

#[cfg(feature = "cuda")]
pub use device::InputPrefill;

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::codegen::{Generated, KernelEntry, INPUT_PREFILL_KERNELS};
    use crate::plan::{GemmTile, Plan};
    use crate::runtime::Engine;
    use anyhow::Context;
    use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

    /// The input prefill kernels of one plan, loaded.
    pub struct InputPrefill<'a> {
        pub(crate) plan: &'a InputPrefillPlan,
        engine: &'a Engine,
        kernels: [(&'a KernelEntry, &'a CudaFunction); INPUT_PREFILL_KERNELS.len()],
        /// `ple_prefill_rows`, where the plan generates it, and the table shape it was generated for.
        rows: Option<(&'a KernelEntry, &'a CudaFunction, PleShape)>,
    }

    impl<'a> InputPrefill<'a> {
        /// Fails unless `g` is what `p` generates, `e` compiled it, and `p` plans the input stages.
        pub fn new(p: &'a Plan, g: &'a Generated, e: &'a Engine) -> Result<Self> {
            crate::prefill::check_origin(p, g, e)?;
            let plan = p.input_prefill.as_ref().context("the plan has no input prefill")?;
            let found = INPUT_PREFILL_KERNELS.iter().map(|name| {
                let entry = g.kernels.iter().find(|k| k.entry == *name && k.status == "generated").with_context(|| format!("{name} was not generated"))?;
                Ok((entry, e.func(name).with_context(|| format!("{name} is not loaded"))?))
            }).collect::<Result<Vec<_>>>()?;
            let rows = match g.kernels.iter().find(|k| k.entry == "ple_prefill_rows" && k.status == "generated") {
                Some(entry) => {
                    let ple = &p.model.hybrid.as_ref().context("ple_prefill_rows needs a hybrid model")?.ple;
                    let shards = ple.split_parts.context("ple_prefill_rows needs split_ngram_parts")?;
                    let shape = PleShape { heads: ple.heads(), ngram: ple.ngram_size, shards };
                    Some((entry, e.func("ple_prefill_rows").context("ple_prefill_rows is not loaded")?, shape))
                }
                None => None,
            };
            Ok(Self { plan, engine: e, kernels: found.try_into().ok().expect("one per name"), rows })
        }

        /// The table shape `ple_prefill_rows` was generated for, or `None` when the plan has no such kernel.
        pub fn row_shape(&self) -> Option<PleShape> {
            self.rows.map(|(_, _, shape)| shape)
        }

        /// Copies the packed PLE rows of the chunk at positions `start..start + tokens` from the
        /// resident table into `rows`, in [`PleChunk::rows`]' layout. `x.history` must already hold
        /// those positions' ids ([`InputPrefill::embed`] writes the chunk's).
        ///
        /// # Safety
        ///
        /// Every range must be live device memory of the engine's context until the launch has
        /// finished, and the tables must describe a table resident in that memory: each shard
        /// address must hold its shard's rows, and the sizes and offsets the table's heads.
        pub unsafe fn rows(&self, x: &PleRowTables, rows: Span, start: u32, tokens: u32) -> Result<()> {
            let (k, f, shape) = self.rows.context("the plan does not generate ple_prefill_rows")?;
            check_rows(self.plan, shape, x, rows, start, tokens)?;
            let (start, tokens) = (start as i32, tokens as i32);
            let config = LaunchConfig { grid_dim: k.grid.into(), block_dim: (k.block, 1, 1), shared_mem_bytes: k.dyn_smem };
            unsafe {
                self.engine.stream().launch_builder(f).arg(&x.history.ptr).arg(&start).arg(&x.multipliers.ptr).arg(&x.sizes.ptr).arg(&x.offsets.ptr)
                    .arg(&x.shard_weights.ptr).arg(&x.shard_scales.ptr).arg(&rows.ptr).arg(&tokens).launch(config)?
            };
            Ok(())
        }

        fn config(&self, kernel: usize, grid: [u32; 3]) -> LaunchConfig {
            let k = self.kernels[kernel].0;
            LaunchConfig { grid_dim: grid.into(), block_dim: (k.block, 1, 1), shared_mem_bytes: k.dyn_smem }
        }

        /// Embeds the chunk's tokens at positions `start..start + tokens` and records their ids.
        ///
        /// # Safety
        ///
        /// Every range must be live device memory of the engine's context until the launch has
        /// finished, and every token id must be a row of the table.
        pub unsafe fn embed(&self, x: &EmbedChunk, start: u32, tokens: u32) -> Result<()> {
            check_embed(self.plan, x, start, tokens)?;
            let (k, f) = self.kernels[0];
            let (start, tokens) = (start as i32, tokens as i32);
            unsafe {
                self.engine.stream().launch_builder(f).arg(&x.table.ptr).arg(&x.token_ids.ptr).arg(&start).arg(&x.history.ptr).arg(&x.wide.ptr).arg(&tokens)
                    .launch(self.config(0, k.grid))?
            };
            Ok(())
        }

        /// The whole PLE stage for the chunk at positions `start..start + tokens`.
        ///
        /// # Safety
        ///
        /// Every range must be live device memory of the engine's context until the launches have
        /// finished.
        pub unsafe fn ple(&self, w: &PleWeights, x: &PleChunk, start: u32, tokens: u32) -> Result<()> {
            check_ple(self.plan, w, x, start, tokens)?;
            unsafe {
                self.gather(w, x, tokens)?;
                self.project(false, w, x, tokens)?;
                self.project(true, w, x, tokens)?;
                self.apply(w, x, start, tokens)?;
                self.commit(x, start, tokens)
            }
        }

        // The stage's launches, for `verify` to time one by one. Each relies on `check_ple`.

        pub(crate) unsafe fn gather(&self, w: &PleWeights, x: &PleChunk, tokens: u32) -> Result<()> {
            let (k, f) = self.kernels[1];
            let tokens = tokens as i32;
            unsafe {
                self.engine.stream().launch_builder(f).arg(&x.rows.ptr).arg(&w.global_scale.ptr).arg(&x.embedding.ptr).arg(&tokens).launch(self.config(1, k.grid))?
            };
            Ok(())
        }

        /// The key projection, or the value projection.
        pub(crate) unsafe fn project(&self, value: bool, w: &PleWeights, x: &PleChunk, tokens: u32) -> Result<()> {
            let (i, tile, weight, out): (_, &GemmTile, _, _) = if value { (3, &self.plan.value, w.value, x.value) } else { (2, &self.plan.key, w.key, x.key) };
            let grid = crate::prefill::grid(tile, tokens as usize);
            let tokens = tokens as i32;
            unsafe {
                self.engine.stream().launch_builder(self.kernels[i].1).arg(&x.embedding.ptr).arg(&weight.ptr).arg(&out.ptr).arg(&tokens)
                    .launch(self.config(i, [grid, 1, 1]))?
            };
            Ok(())
        }

        pub(crate) unsafe fn apply(&self, w: &PleWeights, x: &PleChunk, start: u32, tokens: u32) -> Result<()> {
            let (k, f) = self.kernels[4];
            let (start, tokens) = (start as i32, tokens as i32);
            let (block, injection, stride) = x.pending.map_or((0, 0, 0), |p| (p.block.ptr, p.injection.ptr, p.stride as i32));
            unsafe {
                self.engine.stream().launch_builder(f).arg(&x.state.ptr).arg(&block).arg(&injection).arg(&stride).arg(&x.key.ptr).arg(&x.value.ptr)
                    .arg(&w.query_norm.ptr).arg(&w.key_norm.ptr).arg(&w.conv_norm.ptr).arg(&w.filter.ptr).arg(&start).arg(&x.history.ptr).arg(&x.tail.ptr)
                    .arg(&x.out.ptr).arg(&tokens).launch(self.config(4, k.grid))?
            };
            Ok(())
        }

        pub(crate) unsafe fn commit(&self, x: &PleChunk, start: u32, tokens: u32) -> Result<()> {
            let (k, f) = self.kernels[5];
            let (start, tokens) = (start as i32, tokens as i32);
            unsafe { self.engine.stream().launch_builder(f).arg(&x.tail.ptr).arg(&start).arg(&x.history.ptr).arg(&tokens).launch(self.config(5, k.grid))? };
            Ok(())
        }
    }
}

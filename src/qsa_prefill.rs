//! Flash Next's sparse attention over a prompt chunk (OpenSpec change `add-prefill-attention`),
//! between the input and output projections: the K/V append and the index's queries and compressed
//! keys, each token's selected groups, then the gated attention. A chunk leaves the four caches as
//! decode would. Every buffer is checked before the first launch.
use crate::input_prefill::{check, Rows, Span, Use};
use crate::plan::QsaPrefillPlan;
use anyhow::{ensure, Result};
use std::collections::BTreeSet;

/// One layer's norm weights, BF16.
#[derive(Debug, Clone, Copy)]
pub struct QsaWeights {
    /// `[head_dim]`.
    pub q_norm: Span,
    pub k_norm: Span,
    /// `[index_head_dim]`.
    pub index_q_norm: Span,
    pub index_k_norm: Span,
}

/// One layer's caches, which decode continues from.
#[derive(Debug, Clone, Copy)]
pub struct QsaCaches {
    /// BF16 `[compress_ratio][index_head_dim]`, read and written.
    pub raw_ring: Span,
    /// BF16 `[groups][index_head_dim]`, read, and written for the groups that the chunk completes.
    pub compressed: Span,
    /// E4M3 `[positions][kv_heads][head_dim]`, read, and written at the chunk's positions.
    pub keys: Span,
    pub values: Span,
}

/// A chunk's own buffers. The last four before `out` are scratch, sized by [`QsaPrefillPlan::scratch`].
#[derive(Debug, Clone, Copy)]
pub struct QsaChunk {
    /// BF16 `[tokens][projection_width]`, as the `qsa_in_proj` GEMM writes it.
    pub projection: Span,
    pub index_queries: Span,
    pub rope: Span,
    pub list: Span,
    pub counts: Span,
    /// `[tokens][heads x head_dim]`, written: the `qsa_o_proj` GEMM's input.
    pub out: Rows,
}

/// The buffers of a chunk's cache writes alone ([`QsaPrefill::append`]), sized as [`QsaChunk`]'s.
#[derive(Debug, Clone, Copy)]
pub struct QsaAppend {
    pub projection: Span,
    /// Scratch.
    pub index_queries: Span,
    pub rope: Span,
}

impl QsaChunk {
    pub(crate) fn appended(&self) -> QsaAppend {
        QsaAppend { projection: self.projection, index_queries: self.index_queries, rope: self.rope }
    }
}

/// Fails unless every buffer holds `tokens` tokens from position `start`, is aligned for the kernels,
/// no written buffer overlaps another, and the chunk ends within the model's positions. `ring` is the
/// raw key ring's slot count the kernels were generated for (`codegen::qsa_prefill_ring`).
pub fn check_qsa(plan: &QsaPrefillPlan, ring: u32, w: &QsaWeights, caches: &QsaCaches, x: &QsaChunk, start: u32, tokens: u32) -> Result<()> {
    let [_, _, list, counts] = plan.scratch(tokens.min(plan.tokens)).map(|(_, bytes)| bytes);
    let mut rest = vec![
        Use("the group lists", x.list, list, 16, true),
        Use("the group counts", x.counts, counts, 4, true),
    ];
    rest.extend(x.out.uses(u64::from(tokens) * u64::from(plan.heads * plan.head_dim)));
    check_uses(plan, ring, w, caches, &x.appended(), start, tokens, rest)
}

/// [`check_qsa`] for the cache writes alone.
pub fn check_append(plan: &QsaPrefillPlan, ring: u32, w: &QsaWeights, caches: &QsaCaches, x: &QsaAppend, start: u32, tokens: u32) -> Result<()> {
    check_uses(plan, ring, w, caches, x, start, tokens, vec![])
}

#[allow(clippy::too_many_arguments)]
fn check_uses(plan: &QsaPrefillPlan, ring: u32, w: &QsaWeights, caches: &QsaCaches, x: &QsaAppend, start: u32, tokens: u32, rest: Vec<Use>) -> Result<()> {
    let u = u64::from;
    let (t, end) = (u(tokens), u(start) + u(tokens));
    ensure!(ring >= plan.compress_ratio, "a raw key ring of {ring} slots holds less than a group of {}", plan.compress_ratio);
    ensure!(end <= u(plan.positions()), "{tokens} tokens from position {start} pass the model's {} positions", plan.positions());
    let (d, id) = (u(plan.head_dim), u(plan.index_head_dim));
    // Scratch sizes are of a chunk within the plan; `check` refuses the others.
    let [queries, rope, ..] = plan.scratch(tokens.min(plan.tokens)).map(|(_, bytes)| bytes);
    let cache = end * u(plan.kv_heads) * d;
    // A chunk that ends before the first group is complete uses no compressed key.
    let compressed = (end / u(plan.compress_ratio)).max(1) * id * 2;
    let mut uses = vec![
        Use("the query norm", w.q_norm, d * 2, 8, false),
        Use("the key norm", w.k_norm, d * 2, 2, false),
        Use("the index query norm", w.index_q_norm, id * 2, 2, false),
        Use("the index key norm", w.index_k_norm, id * 2, 2, false),
        Use("the projection", x.projection, t * u(plan.projection_width) * 2, 16, false),
        Use("the raw key ring", caches.raw_ring, u(ring) * id * 2, 2, true),
        Use("the compressed keys", caches.compressed, compressed, 16, true),
        Use("the key cache", caches.keys, cache, 16, true),
        Use("the value cache", caches.values, cache, 16, true),
        Use("the index queries", x.index_queries, queries, 16, true),
        Use("the rotary table", x.rope, rope, 16, true),
    ];
    uses.extend(rest);
    check(tokens, start, plan.tokens, &uses)
}

/// Fails unless `entries`, the list of one block with `live` tokens, names each group once and gives each a
/// mask of tokens the block has.
pub fn check_list(entries: &[u32], live: u32) -> Result<()> {
    let mut seen = BTreeSet::new();
    for e in entries {
        let (group, mask) = (e >> 16, e & 0xffff);
        ensure!(seen.insert(group), "group {group} is listed twice");
        ensure!(mask != 0, "group {group} is listed for no token");
        ensure!(mask >> live == 0, "group {group} has mask {mask:#x}, the block has {live} tokens");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub use device::QsaPrefill;

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::codegen::{Generated, KernelEntry, QSA_PREFILL_ATTENTION_MX8_KERNEL, QSA_PREFILL_KERNELS};
    use crate::plan::Plan;
    use crate::runtime::Engine;
    use anyhow::Context;
    use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

    /// The QSA prefill kernels of one plan, loaded.
    pub struct QsaPrefill<'a> {
        pub(crate) plan: &'a QsaPrefillPlan,
        /// Slots of the raw key ring the kernels index (`codegen::qsa_prefill_ring`).
        pub(crate) ring: u32,
        engine: &'a Engine,
        /// [`QSA_PREFILL_KERNELS`], then the attention that writes MXFP8.
        kernels: [(&'a KernelEntry, &'a CudaFunction); QSA_PREFILL_KERNELS.len() + 1],
    }

    impl<'a> QsaPrefill<'a> {
        /// Fails unless `g` is what `p` generates, `e` compiled it, and `p` plans the stage.
        pub fn new(p: &'a Plan, g: &'a Generated, e: &'a Engine) -> Result<Self> {
            crate::prefill::check_origin(p, g, e)?;
            let plan = p.qsa_prefill.as_ref().context("the plan has no QSA prefill")?;
            let found = QSA_PREFILL_KERNELS.into_iter().chain([QSA_PREFILL_ATTENTION_MX8_KERNEL]).map(|name| {
                let entry = g.kernels.iter().find(|k| k.entry == name && k.status == "generated").with_context(|| format!("{name} was not generated"))?;
                anyhow::Ok((entry, e.func(name).with_context(|| format!("{name} is not loaded"))?))
            }).collect::<Result<Vec<_>>>()?;
            Ok(Self { plan, ring: crate::codegen::qsa_prefill_ring(p), engine: e, kernels: found.try_into().ok().expect("one per name") })
        }

        /// One layer's attention over a chunk's `tokens` tokens from position `start`.
        ///
        /// # Safety
        ///
        /// Every range must be live device memory of the engine's context until the launches have
        /// finished, and the caches must hold every position before `start`.
        pub unsafe fn attention(&self, w: &QsaWeights, caches: &QsaCaches, x: &QsaChunk, start: u32, tokens: u32) -> Result<()> {
            check_qsa(self.plan, self.ring, w, caches, x, start, tokens)?;
            unsafe {
                self.prep(w, caches, &x.appended(), start, tokens)?;
                self.select(caches, x, start, tokens)?;
                self.attend(w, caches, x, start, tokens)
            }
        }

        /// The cache writes of [`QsaPrefill::attention`] alone: K/V, the raw key ring and the compressed keys.
        ///
        /// # Safety
        ///
        /// As for [`QsaPrefill::attention`].
        pub unsafe fn append(&self, w: &QsaWeights, caches: &QsaCaches, x: &QsaAppend, start: u32, tokens: u32) -> Result<()> {
            check_append(self.plan, self.ring, w, caches, x, start, tokens)?;
            unsafe { self.prep(w, caches, x, start, tokens) }
        }

        // The launches, for `verify` to run one by one. Each relies on `check_qsa` or `check_append`.

        fn config(k: &KernelEntry, grid: [u32; 3]) -> LaunchConfig {
            LaunchConfig { grid_dim: grid.into(), block_dim: (k.block, 1, 1), shared_mem_bytes: k.dyn_smem }
        }

        pub(crate) unsafe fn prep(&self, w: &QsaWeights, caches: &QsaCaches, x: &QsaAppend, start: u32, tokens: u32) -> Result<()> {
            let (k, f) = self.kernels[0];
            let (first, count) = (start as i32, tokens as i32);
            unsafe {
                self.engine.stream().launch_builder(f).arg(&x.projection.ptr).arg(&w.k_norm.ptr).arg(&w.index_q_norm.ptr).arg(&w.index_k_norm.ptr).arg(&first)
                    .arg(&caches.raw_ring.ptr).arg(&caches.compressed.ptr).arg(&caches.keys.ptr).arg(&caches.values.ptr).arg(&x.index_queries.ptr).arg(&x.rope.ptr)
                    .arg(&count).launch(Self::config(k, [k.grid[0].min(tokens), 1, 1]))?
            };
            Ok(())
        }

        pub(crate) unsafe fn select(&self, caches: &QsaCaches, x: &QsaChunk, start: u32, tokens: u32) -> Result<()> {
            let (k, f) = self.kernels[1];
            let (first, count) = (start as i32, tokens as i32);
            unsafe {
                self.engine.stream().launch_builder(f).arg(&x.index_queries.ptr).arg(&caches.compressed.ptr).arg(&first).arg(&x.list.ptr).arg(&x.counts.ptr)
                    .arg(&count).launch(Self::config(k, [self.plan.blocks(tokens), 1, 1]))?
            };
            Ok(())
        }

        pub(crate) unsafe fn attend(&self, w: &QsaWeights, caches: &QsaCaches, x: &QsaChunk, start: u32, tokens: u32) -> Result<()> {
            let (k, f) = self.kernels[if matches!(x.out, Rows::Mx8(_)) { 3 } else { 2 }];
            let (first, count) = (start as i32, tokens as i32);
            let mut b = self.engine.stream().launch_builder(f);
            b.arg(&x.projection.ptr).arg(&w.q_norm.ptr).arg(&x.rope.ptr).arg(&caches.keys.ptr).arg(&caches.values.ptr).arg(&x.list.ptr).arg(&x.counts.ptr).arg(&first);
            match &x.out {
                Rows::Bf16(out) => b.arg(&out.ptr),
                Rows::Mx8([values, scales]) => b.arg(&values.ptr).arg(&scales.ptr),
            };
            unsafe { b.arg(&count).launch(Self::config(k, [self.plan.blocks(tokens), self.plan.kv_heads, 1]))? };
            Ok(())
        }
    }
}

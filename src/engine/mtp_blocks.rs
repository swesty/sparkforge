//! The MTP prefill over blocks of prompt positions (SHA-1433), after the prompt went in as chunks.
//!
//! Nothing reads the MTP layer's output at a prompt position: the first round starts from the
//! target's streams at P - 1. So a block computes only what the layer's four caches hold: the input
//! fusion, the attention mixer without its injection, the attention input projection and the cache
//! writes. The BF16 products are GEMMs ([`crate::plan::MtpPrefillPlan`]); the mixer and the cache
//! writes are the target's prompt-chunk kernels on the MTP layer's weights and caches, whose shapes
//! are the same. The products sum in another order than decode's GEMVs, so a cache can differ from
//! the per-token one in the last bits, as the target's own caches do after a chunk.
use crate::input_prefill::Span;
use crate::plan::Plan;
use anyhow::{Context, Result};

/// The scratch of one block, by name, as ranges of one allocation. Two buffers of streams serve four
/// values: `fc_hidden` reads the normalized streams from `a` into `b`, the fused input goes back to
/// `a`, and the mixer's combined state to `b`.
#[derive(Debug, Clone)]
pub struct BlockScratch {
    parts: Vec<(&'static str, u64, u64)>,
    bytes: u64,
}

impl BlockScratch {
    /// For blocks of `tokens` positions.
    pub fn new(plan: &Plan, tokens: u32) -> Result<Self> {
        let hc = plan.hc_prefill.as_ref().context("the MTP prefill's blocks need a mixer prefill plan")?;
        let qsa = plan.qsa_prefill.as_ref().context("the MTP prefill's blocks need a sparse-attention prefill plan")?;
        let (t, h, s) = (u64::from(tokens), u64::from(hc.hidden), u64::from(hc.streams));
        let [queries, rope, ..] = qsa.scratch(tokens).map(|(_, bytes)| bytes);
        let (mut parts, mut bytes) = (vec![], 0u64);
        for (name, size) in [
            ("a", t * s * h * 2),
            ("b", t * s * h * 2),
            ("embedding", t * h * 2),
            ("e", t * h * 2),
            ("factors", t * s * 4),
            ("partials", hc.partial_bytes(tokens)),
            ("activated", t * u64::from(hc.lowrank) * 2),
            ("mixed", t * h * 2),
            ("projection", t * u64::from(qsa.projection_width) * 2),
            ("index_queries", queries),
            ("rope", rope),
        ] {
            parts.push((name, bytes, size));
            bytes = (bytes + size).next_multiple_of(256);
        }
        Ok(Self { parts, bytes })
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The part `name` of an allocation at `base`.
    pub fn span(&self, base: u64, name: &str) -> Result<Span> {
        let &(_, at, bytes) = self.parts.iter().find(|p| p.0 == name).with_context(|| format!("a block has no scratch {name}"))?;
        Ok(Span { ptr: base + at, bytes })
    }
}

/// Positions of a block of a `prompt`-token prompt's MTP prefill, which covers positions
/// 0..prompt - 2; `None` when the plan has no block prefill or the prompt no position for it.
fn block_tokens(plan: &Plan, prompt: u32) -> Option<u32> {
    let x = plan.mtp.as_ref()?.prefill.as_ref()?;
    Some(x.tokens.min(prompt.saturating_sub(1))).filter(|&t| t > 0)
}

/// Device bytes the block prefill of a `prompt`-token prompt allocates: a block's scratch and the
/// prompt's token ids. The prompt chunk's own memory is free by then.
pub fn block_bytes(plan: &Plan, prompt: u32) -> Result<u64> {
    let Some(tokens) = block_tokens(plan, prompt) else { return Ok(0) };
    Ok(BlockScratch::new(plan, tokens)?.bytes() + u64::from(prompt) * 4)
}

#[cfg(feature = "cuda")]
pub use device::MtpBlocks;

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use anyhow::ensure;
    use crate::codegen::{Generated, KernelEntry};
    use crate::engine::binding::Buffer;
    use crate::engine::memory::{DecodeMemory, DeviceMemory};
    use crate::engine::program::{DecodeProgram, MtpPart, Stage};
    use crate::hc_prefill::{DownWeights, HcPrefill, MixerChunk, MixerWeights};
    use crate::input_prefill::Rows;
    use crate::prefill::{gemm_raw, Buf, Gemm};
    use crate::qsa_prefill::{QsaAppend, QsaCaches, QsaPrefill, QsaWeights};
    use crate::runtime::Engine;
    use cudarc::driver::{CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};

    /// The MTP layer's block prefill over one loaded decode memory. It holds no device memory of its
    /// own between runs.
    pub struct MtpBlocks<'a> {
        engine: &'a Engine,
        plan: &'a Plan,
        norm: (&'a KernelEntry, &'a CudaFunction),
        add: (&'a KernelEntry, &'a CudaFunction),
        fc: Gemm<'a>,
        qsa_in_proj: Gemm<'a>,
        mixers: HcPrefill<'a>,
        qsa: QsaPrefill<'a>,
        table: Span,
        embedding_norm: Span,
        hidden_norm: Span,
        fc_embedding: Span,
        fc_hidden: Span,
        mixer: MixerWeights,
        in_proj: Span,
        attention: QsaWeights,
        caches: QsaCaches,
    }

    impl<'a> MtpBlocks<'a> {
        /// `None` when the plan has no block prefill. `generated` must be what `engine` compiled for
        /// `program`'s plan, and `device` what `memory` allocated on the engine's stream.
        pub fn new(
            engine: &'a Engine, generated: &'a Generated, program: &DecodeProgram<'a>, memory: &DecodeMemory, device: &DeviceMemory,
        ) -> Result<Option<Self>> {
            let (plan, s) = (program.plan, engine.stream());
            if plan.mtp.as_ref().is_none_or(|m| m.prefill.is_none()) {
                return Ok(None);
            }
            ensure!(std::sync::Arc::ptr_eq(device.arena.stream(), s), "the decode memory was allocated on another stream than the MTP prefill launches on");
            let kernel = |name: &str| {
                let entry = generated.kernels.iter().find(|k| k.entry == name && k.status == "generated").with_context(|| format!("{name} was not generated"))?;
                anyhow::Ok((entry, engine.func(name).with_context(|| format!("{name} is not loaded"))?))
            };
            let weight = |buffer: Buffer| -> Result<Span> {
                let name = buffer.checkpoint_name().context("an MTP weight has no name")?;
                let i = memory.weights().buffers.iter().position(|b| b.name == name).with_context(|| format!("missing weight {name}"))?;
                let b = &device.weights.buffers[i];
                Ok(Span { ptr: b.device_ptr(s).0, bytes: b.len() as u64 })
            };
            let arena = device.arena.device_ptr(s).0;
            let layer = |name| -> Result<Span> {
                let range = memory.arena().range(Buffer::Layer(program.mtp_layer(), name))?;
                Ok(Span { ptr: arena + range.start, bytes: range.end - range.start })
            };
            let of = |part, name| weight(Buffer::Weight(Stage::Mtp { part, rows: 1 }, name));
            use MtpPart::{Input, MixAttention, Qsa};
            Ok(Some(Self {
                engine,
                plan,
                norm: kernel("mtp_input_norm")?,
                add: kernel("mtp_input_add")?,
                fc: Gemm::new(plan, generated, engine, "mtp_fc")?,
                qsa_in_proj: Gemm::find(plan, generated, engine, "mtp_qsa_in_proj")?,
                // Not the target's one pass: the caches are held to one position at a time's.
                mixers: HcPrefill::exact(plan, generated, engine)?,
                qsa: QsaPrefill::new(plan, generated, engine)?,
                table: weight(Buffer::ModelWeight("embed_tokens.weight"))?,
                embedding_norm: of(Input, "pre_fc_norm_embedding.weight")?,
                hidden_norm: of(Input, "pre_fc_norm_hidden.weight")?,
                fc_embedding: of(Input, "fc_embedding.weight")?,
                fc_hidden: of(Input, "fc_hidden.weight")?,
                // The injection is the next mixer's, which does not run.
                mixer: MixerWeights {
                    norm: layer("attn_hc_norm")?,
                    down: DownWeights::Bf16 { down: of(MixAttention, "input_mix_weight_down.weight")?, inject: None, weights: None },
                    up: of(MixAttention, "input_mix_weight_up.weight")?,
                },
                in_proj: weight(Buffer::Packed(Stage::Mtp { part: Qsa, rows: 1 }, "in_proj.weight"))?,
                attention: QsaWeights {
                    q_norm: of(Qsa, "q_norm.weight")?,
                    k_norm: of(Qsa, "k_norm.weight")?,
                    index_q_norm: of(Qsa, "indexer.q_layernorm.weight")?,
                    index_k_norm: of(Qsa, "indexer.k_layernorm.weight")?,
                },
                caches: QsaCaches { raw_ring: layer("qsa_raw_ring")?, compressed: layer("qsa_compressed_keys")?, keys: layer("qsa_k")?, values: layer("qsa_v")? },
            }))
        }

        /// Queues the MTP layer's cache entries of positions 0..P - 2 of the P-token `prompt`, from every
        /// position's final streams at `streams`. The scratch is freed on the stream, after the work.
        ///
        /// # Safety
        ///
        /// `streams` must be live device memory of `prompt.len()` rows of `[streams][hidden]` BF16 until
        /// the queued work has run, nothing else may use the decode memory until then, its MTP norms must
        /// be widened, and every token must be below the vocabulary.
        pub unsafe fn run(&self, prompt: &[u32], streams: u64) -> Result<()> {
            let positions = u32::try_from(prompt.len())?.saturating_sub(1);
            let Some(block) = block_tokens(self.plan, positions + 1) else { return Ok(()) };
            let s = self.engine.stream();
            let layout = BlockScratch::new(self.plan, block)?;
            let memory = s.alloc_zeros::<u8>(usize::try_from(layout.bytes())?)?;
            // Position p takes the token at p + 1.
            let tokens = s.memcpy_stod(&prompt[1..])?;
            let (base, ids) = (memory.device_ptr(s).0, tokens.device_ptr(s).0);
            for start in (0..positions).step_by(block as usize) {
                let count = block.min(positions - start);
                // SAFETY: the caller's; the layout holds `block` positions, and `ids` every position's token.
                unsafe { self.block(&layout, base, ids, streams, start, count) }.with_context(|| format!("the MTP prefill's block at {start}"))?;
            }
            Ok(())
        }

        /// One block: positions `start..start + count`.
        unsafe fn block(&self, layout: &BlockScratch, base: u64, ids: u64, streams: u64, start: u32, count: u32) -> Result<()> {
            let s = self.engine.stream();
            let hc = self.mixers.plan;
            let (hidden, per) = (u64::from(hc.hidden), hc.streams);
            let at = |name| layout.span(base, name);
            let (a, b, embedding, e, mixed, projection) = (at("a")?, at("b")?, at("embedding")?, at("e")?, at("mixed")?, at("projection")?);
            let buf = |x: Span| Buf { ptr: x.ptr, len: (x.bytes / 2) as usize };
            let grid = |k: &KernelEntry| LaunchConfig { grid_dim: (k.grid[0], count, 1), block_dim: (k.block, 1, 1), shared_mem_bytes: k.dyn_smem };
            let (tokens, target) = (ids + u64::from(start) * 4, streams + u64::from(start) * u64::from(per) * hidden * 2);
            // SAFETY: the caller's; each kernel's output is no buffer that the same kernel reads.
            unsafe {
                let (k, f) = self.norm;
                s.launch_builder(f).arg(&self.table.ptr).arg(&tokens).arg(&target).arg(&self.embedding_norm.ptr).arg(&self.hidden_norm.ptr)
                    .arg(&embedding.ptr).arg(&a.ptr).launch(grid(k))?;
                gemm_raw(s, &self.fc, buf(embedding), buf(self.fc_embedding), buf(e), count as usize)?;
                gemm_raw(s, &self.fc, buf(a), buf(self.fc_hidden), buf(b), (count * per) as usize)?;
                let (k, f) = self.add;
                s.launch_builder(f).arg(&b.ptr).arg(&e.ptr).arg(&a.ptr).launch(grid(k))?;
                self.mixers.mixer(&self.mixer, &MixerChunk {
                    state: a, state_tiled: false, pending: None, held: None, state_out: Some(b), out_tiled: false, factors: at("factors")?, partials: at("partials")?, activated: at("activated")?,
                    injection_out: None, out: Rows::Bf16(mixed),
                }, count)?;
                gemm_raw(s, &self.qsa_in_proj, buf(mixed), buf(self.in_proj), buf(projection), count as usize)?;
                self.qsa.append(&self.attention, &self.caches, &QsaAppend { projection, index_queries: at("index_queries")?, rope: at("rope")? }, start, count)
            }
        }
    }
}

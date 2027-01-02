//! Runs one prompt chunk on the device: every stage in decode order over all of the chunk's tokens,
//! then, after the prompt's last chunk, the final mixer and the head on its last row.
//!
//! A chunk writes the state that decode keeps (caches, recurrent states, histories, the header) in
//! decode's own arena, so decode continues from it as if it had ingested the tokens itself. The values
//! that stages hand to each other are in the chunk's own memory ([`ChunkPlan::values`]), where row t is
//! the buffer that decode uses for token t. That lets the final mixer and the head run on the chunk's
//! last row with their decode kernels ([`ChunkBuffers::decode_args`]).
//!
//! Each chunk is captured as one CUDA graph at its own token count and launched once (inference-engine
//! design decision 5).
use super::{
    arena::Arena,
    binding::{BoundDecode, Buffer, Launch},
    memory::DecodeMemory,
    prefill::ChunkPlan,
    program::{DecodeProgram, Stage},
};
use crate::gdn_prefill::{GdnChunk, GdnWeights};
use crate::hc_prefill::{self, DownWeights, MixerChunk, MixerWeights, PackedRows};
use crate::input_prefill::{EmbedChunk, Pending, PleChunk, PleWeights, Rows, Span};
use crate::qsa_prefill::{QsaCaches, QsaChunk, QsaWeights};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

/// One of the two MXFP8 projections around a GDN or QSA stage's own kernel: `out` = `input` · Wᵀ.
#[derive(Debug, Clone, Copy)]
pub struct Projection {
    /// E4M3 values `[tokens][K]` and scales `[tokens][K / 32]`, as the kernel before it wrote them.
    pub input: [Span; 2],
    /// The weight's values `[N][K]` and scales `[N][K / 32]`.
    pub weight: [Span; 2],
    /// BF16 `[tokens][N]`, written.
    pub out: Span,
}

/// The values and the scales of a chunk value in MXFP8 ([`crate::mx8::rows_bytes`]).
fn quantized(both: Span) -> [Span; 2] {
    let block = crate::mx8::BLOCK as u64;
    let values = both.bytes / (block + 1) * block;
    [Span { ptr: both.ptr, bytes: values }, Span { ptr: both.ptr + values, bytes: both.bytes - values }]
}

/// Device addresses of everything a chunk's launches name.
pub struct ChunkBuffers<'a> {
    program: &'a DecodeProgram<'a>,
    bound: &'a BoundDecode<'a>,
    chunk: &'a ChunkPlan,
    arena: &'a Arena,
    arena_base: u64,
    values_base: u64,
    weights: BTreeMap<&'a str, Span>,
}

impl<'a> ChunkBuffers<'a> {
    /// `weights` are the loaded buffers in the load plan's order, `arena_base` and `values_base` the
    /// addresses of the decode arena and of the chunk's values.
    pub fn new(
        program: &'a DecodeProgram<'a>, bound: &'a BoundDecode<'a>, memory: &'a DecodeMemory, chunk: &'a ChunkPlan,
        arena_base: u64, values_base: u64, weights: &[Span],
    ) -> Result<Self> {
        bound.require_complete()?;
        for item in &program.stages {
            ensure!(bound.launches.iter().any(|l| l.stage == item.stage), "the bindings have no launch for {:?}: they are another program's", item.stage);
        }
        let plans = &memory.weights().buffers;
        ensure!(plans.len() == weights.len(), "{} weights are loaded, the plan has {}", weights.len(), plans.len());
        let mut named = BTreeMap::new();
        for (plan, &span) in plans.iter().zip(weights) {
            ensure!(plan.bytes == span.bytes, "{} holds {} bytes, the plan has {}", plan.name, span.bytes, plan.bytes);
            ensure!(named.insert(plan.name.as_str(), span).is_none(), "duplicate weight {}", plan.name);
        }
        Ok(Self { program, bound, chunk, arena: memory.arena(), arena_base, values_base, weights: named })
    }

    /// The buffer that decode's `entry` launch in `stage` binds as `name`.
    fn bound_as(&self, stage: Stage, entry: &str, name: &str) -> Result<Buffer> {
        let launch = self.bound.launches.iter().find(|l| l.stage == stage && l.kernel.entry == entry)
            .with_context(|| format!("{stage:?} has no {entry} launch"))?;
        let i = launch.kernel.args.iter().position(|&a| a == name).with_context(|| format!("{entry} has no argument {name}"))?;
        Ok(launch.args[i])
    }

    fn weight(&self, name: &str) -> Result<Span> {
        self.weights.get(name).copied().with_context(|| format!("missing weight {name}"))
    }

    /// A whole buffer: a weight, all rows of a chunk value, or a buffer of the decode arena.
    pub fn span(&self, buffer: Buffer) -> Result<Span> {
        if let Some(name) = buffer.checkpoint_name() {
            return self.weight(&name);
        }
        let (base, range) = match buffer {
            Buffer::View(stage, "down", _) => (self.values_base, self.chunk.injection(stage)?),
            Buffer::Output(..) => (self.values_base, self.chunk.values().range(buffer)?),
            _ => (self.arena_base, self.arena.range(buffer)?),
        };
        Ok(Span { ptr: base.checked_add(range.start).context("a device address overflows")?, bytes: range.end - range.start })
    }

    /// The pointers of a launch of the final mixer or the head that works on token `row` of the chunk:
    /// that row of the values that chunk stages hand on, and decode's own buffer for everything else.
    pub fn decode_args(&self, launch: &Launch<'_>, row: u32) -> Result<Vec<u64>> {
        ensure!(matches!(launch.stage, Stage::MixFinal | Stage::Head), "{:?} does not run with decode's kernels in a chunk", launch.stage);
        ensure!(row < self.chunk.tokens(), "row {row} is outside a chunk of {} tokens", self.chunk.tokens());
        let streams = self.program.plan.model.hybrid.as_ref().context("a prompt chunk needs a hybrid model")?.hc.streams;
        launch.args.iter().map(|&arg| {
            let row_bytes = match arg {
                Buffer::Null => return Ok(0),
                Buffer::View(stage, "down", _) if self.chunk.injection(stage).is_ok() => u64::from(streams) * 2,
                Buffer::Output(..) if self.chunk.values().range(arg).is_ok() => {
                    u64::try_from(self.program.arena_bytes_for(launch, arg, 1, 1)?.context("a stage output has no size")?)?
                }
                _ if arg.checkpoint_name().is_some() => return Ok(self.span(arg)?.ptr),
                _ => return Ok(self.arena_base + self.arena.range(arg)?.start),
            };
            let (span, at) = (self.span(arg)?, u64::from(row) * row_bytes);
            ensure!(at + row_bytes <= span.bytes, "row {row} of {arg:?} passes its {} bytes: the chunk was planned for another model", span.bytes);
            Ok(span.ptr + at)
        }).collect()
    }

    /// Where the host writes the chunk's I32 token ids.
    pub fn token_ids(&self) -> Result<Span> {
        self.span(Buffer::Output(Stage::Embed, "token_ids"))
    }

    pub fn embed(&self) -> Result<EmbedChunk> {
        let arg = |name| self.span(self.bound_as(Stage::Embed, "embed_gather", name)?);
        Ok(EmbedChunk { table: arg("table")?, token_ids: self.token_ids()?, history: arg("history")?, wide: arg("wide")? })
    }

    /// The PLE stage, with the chunk's packed table rows at `rows`.
    pub fn ple(&self, stage: Stage, rows: Span) -> Result<(PleWeights, PleChunk)> {
        let apply = |name| self.bound_as(stage, "ple_conv_norm_apply", name);
        let arg = |name| self.span(apply(name)?);
        let own = |name| self.span(Buffer::Output(stage, name));
        let weights = PleWeights {
            global_scale: self.span(self.bound_as(stage, "ple_ngram_gather", "global_scale")?)?,
            key: self.span(self.bound_as(stage, "gemv_ple_key_proj", "W")?)?,
            value: self.span(self.bound_as(stage, "gemv_ple_value_proj", "W")?)?,
            query_norm: arg("query_norm")?, key_norm: arg("key_norm")?, conv_norm: arg("conv_norm")?, filter: arg("filter")?,
        };
        let pending = match apply("block")? {
            Buffer::Null => None,
            block => {
                let stride = self.program.plan.model.hybrid.as_ref().context("PLE needs a hybrid model")?.hc.streams;
                Some(Pending { block: self.span(block)?, injection: arg("injection")?, stride })
            }
        };
        Ok((weights, PleChunk {
            rows, state: arg("state")?, pending, embedding: own("embedding")?, key: own("key")?, value: own("value")?,
            history: arg("history")?, tail: own("tail")?, out: arg("out")?,
        }))
    }

    /// One of the two mixers of a layer.
    pub fn mixer(&self, stage: Stage) -> Result<(MixerWeights, MixerChunk)> {
        const DOWN: &str = "gemv_hc_down_inject";
        let arg = |name: &'static str| self.span(self.bound_as(stage, DOWN, name)?);
        let own = |name| self.span(Buffer::Output(stage, name));
        let one_pass = self.program.plan.hc_prefill.as_ref().context("a prompt chunk needs a mixer prefill plan")?.one_pass;
        let down = if self.bound_as(stage, DOWN, "W_down").is_ok() {
            DownWeights::Bf16 { down: arg("W_down")?, inject: Some(arg("W_inject")?), weights: one_pass.then(|| own("weights")).transpose()? }
        } else {
            let packed = |[rows, table, escapes]: [&'static str; 3]| anyhow::Ok(PackedRows { rows: arg(rows)?, table: arg(table)?, escapes: arg(escapes)? });
            DownWeights::Packed {
                down: packed(["P_down", "table_down", "escapes_down"])?,
                inject: Some(packed(["P_inject", "table_inject", "escapes_inject"])?),
                weights: own("weights")?,
            }
        };
        let weights = MixerWeights { norm: arg("norm_weight")?, down, up: self.span(self.bound_as(stage, "gemv_hc_up", "W_up")?)? };
        let pending = |stage| anyhow::Ok(match self.bound_as(stage, DOWN, "block_output")? {
            Buffer::Null => None,
            block => Some(hc_prefill::Pending { block: self.span(block)?, injection: self.span(self.bound_as(stage, DOWN, "injection")?)? }),
        });
        // Behind a mixer that stored no streams, this one starts from what that one read.
        let before = self.chunk.held_for(stage);
        let state = self.bound_as(before.unwrap_or(stage), DOWN, "state")?;
        let (rows, injection) = (own("down")?, self.span(Buffer::View(stage, "down", 0))?);
        let out = self.span(self.bound_as(stage, "gemv_hc_up", "out")?)?;
        let state_tiled = matches!(state, Buffer::Output(from, _) if self.chunk.tiled(from));
        Ok((weights, MixerChunk {
            state: self.span(state)?, state_tiled, pending: pending(stage)?, held: before.map(pending).transpose()?.flatten(),
            state_out: if self.chunk.holds(stage) { None } else { Some(arg("state_out")?) }, out_tiled: self.chunk.tiled(stage), factors: own("factors")?, partials: own("partials")?,
            activated: Span { ptr: rows.ptr, bytes: injection.ptr - rows.ptr }, injection_out: Some(injection),
            out: if matches!(stage, Stage::MixAttention { .. }) { Rows::Mx8(quantized(out)) } else { Rows::Bf16(out) },
        }))
    }

    /// The projection that decode's `gemv` computes, whose input is a chunk value in MXFP8.
    fn projection(&self, stage: Stage, gemv: &str) -> Result<Projection> {
        let arg = |name| self.span(self.bound_as(stage, gemv, name)?);
        Ok(Projection {
            input: quantized(arg("x")?),
            weight: [arg("W")?, arg("S")?],
            out: arg("y")?,
        })
    }

    /// A GDN stage: its input projection, its own kernel and its output projection.
    pub fn gdn(&self, stage: Stage) -> Result<([Projection; 2], GdnWeights, GdnChunk)> {
        let conv = |name| self.span(self.bound_as(stage, "gemv_gdn_in_proj", name)?);
        let arg = |name| self.span(self.bound_as(stage, "gdn_recurrence", name)?);
        let around = [self.projection(stage, "gemv_gdn_in_proj")?, self.projection(stage, "gemv_gdn_out_proj")?];
        Ok((around, GdnWeights { conv: conv("conv_w")?, a_log: arg("A_log")?, dt_bias: arg("dt_bias")?, norm: arg("norm_w")? }, GdnChunk {
            projection: arg("in")?, conv_state: conv("conv_in")?, conv_tail: self.span(Buffer::Output(stage, "conv_tail"))?,
            state: arg("state_in")?, y: Rows::Mx8(quantized(arg("y")?)),
        }))
    }

    /// A QSA stage: its input projection, its own kernels and its output projection.
    pub fn qsa(&self, stage: Stage) -> Result<([Projection; 2], QsaWeights, QsaCaches, QsaChunk)> {
        let index = |name| self.span(self.bound_as(stage, "qsa_index_prep", name)?);
        let append = |name| self.span(self.bound_as(stage, "qsa_qk_norm_rope_kv_append", name)?);
        let own = |name| self.span(Buffer::Output(stage, name));
        let around = [self.projection(stage, "gemv_qsa_in_proj")?, self.projection(stage, "gemv_qsa_o_proj")?];
        Ok((
            around,
            QsaWeights { q_norm: append("qw")?, k_norm: append("kw")?, index_q_norm: index("q_w")?, index_k_norm: index("k_w")? },
            QsaCaches { raw_ring: index("raw_ring")?, compressed: index("comp")?, keys: append("keys")?, values: append("values")? },
            QsaChunk {
                projection: append("projection")?, index_queries: own("index_queries")?, rope: own("rope")?, list: own("list")?, counts: own("counts")?,
                out: Rows::Mx8(quantized(self.span(self.bound_as(stage, "qsa_sparse_attention", "out")?)?)),
            },
        ))
    }

    /// The MoE layer's input and output rows.
    pub fn moe(&self, stage: Stage) -> Result<(Span, Span)> {
        Ok((self.span(self.bound_as(stage, "moe_router", "x")?)?, self.span(self.bound_as(stage, "moe_mixed_down", "out")?)?))
    }
}

/// Where [`ChunkRunner::final_streams`] writes a prompt's final streams for the MTP prefill (task 5.5;
/// design D7), and its scratch. Every part is BF16.
#[derive(Debug, Clone, Copy)]
pub struct StreamsOut {
    /// `[positions][streams][hidden]`: each prompt position's combined state, as decode's final
    /// mixer writes it to `Output(MixFinal, "wide")`.
    pub streams: Span,
    /// `[chunk tokens][YS]`: the chunk's injections at the stride `hc_down_pre_m8` reads.
    pub injections: Span,
    /// `[8][streams][hidden]`: the pre-pass's normalized streams, which nothing reads.
    pub normalized: Span,
}

/// Rows of `hc_down_pre_m8`, the pre-pass [`ChunkRunner::final_streams`] runs.
pub const STREAM_ROWS: u32 = 8;

impl StreamsOut {
    /// One token's final streams and one token's injections at YS, in bytes.
    fn row_bytes(program: &DecodeProgram<'_>) -> Result<(u64, u64)> {
        let m = &program.plan.model;
        let h = m.hybrid.as_ref().context("the final streams need a hybrid model")?;
        Ok((u64::from(h.hc.streams) * u64::from(m.hidden) * 2, u64::from(crate::codegen::hc_down_stride(program.plan)) * 2))
    }

    /// The three parts' bytes for a prompt of `prompt` tokens in chunks of `chunk`: the streams,
    /// the injections and the normalized scratch.
    pub fn sizes(program: &DecodeProgram<'_>, chunk: &ChunkPlan, prompt: u32) -> Result<[u64; 3]> {
        let (row, ys) = Self::row_bytes(program)?;
        Ok([u64::from(prompt) * row, u64::from(chunk.tokens()) * ys, u64::from(STREAM_ROWS) * row])
    }

    /// The bytes [`Self::sizes`] adds up to.
    pub fn bytes(program: &DecodeProgram<'_>, chunk: &ChunkPlan, prompt: u32) -> Result<u64> {
        Self::sizes(program, chunk, prompt)?.into_iter().try_fold(0u64, |a, b| a.checked_add(b)).context("the final streams' bytes overflow")
    }
}

#[cfg(feature = "cuda")]
pub use device::ChunkRunner;

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::codegen::Generated;
    use crate::engine::{memory::DeviceMemory, prefill::chunks};
    use crate::gdn_prefill::GdnPrefill;
    use crate::hc_prefill::HcPrefill;
    use crate::input_prefill::{InputPrefill, PleRowTables};
    use crate::moe_prefill::{self, Combine, DeviceRoutes, GroupedLayer, LayerExperts, LayerWeights, MoePrefillScratch, SharedKernels, SharedWeights};
    use crate::prefill::{mx8_gemm, Mx8Gemm, Mx8View};
    use crate::qsa_prefill::QsaPrefill;
    use crate::runtime::Engine;
    use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
    use cudarc::driver::{result, sys, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
    use std::ops::Range;
    use std::sync::Arc;

    /// Part of an allocation as a typed slice, for launchers that take one. It never frees the memory.
    struct Borrowed<T>(Option<CudaSlice<T>>);

    impl<T> Borrowed<T> {
        /// # Safety
        ///
        /// `span` must stay live device memory of `stream`'s context while the slice is in use.
        unsafe fn new(stream: &Arc<CudaStream>, span: Span) -> Self {
            Self(Some(unsafe { stream.upgrade_device_ptr(span.ptr, span.bytes as usize / size_of::<T>()) }))
        }

        fn get(&self) -> &CudaSlice<T> {
            self.0.as_ref().expect("held until dropped")
        }

        fn get_mut(&mut self) -> &mut CudaSlice<T> {
            self.0.as_mut().expect("held until dropped")
        }
    }

    impl<T> Drop for Borrowed<T> {
        fn drop(&mut self) {
            if let Some(slice) = self.0.take() {
                slice.leak();
            }
        }
    }

    /// Runs prompt chunks over a loaded model's decode memory. It holds the chunk's own memory, so
    /// dropping it after the prompt gives that back.
    pub struct ChunkRunner<'a> {
        engine: &'a Engine,
        buffers: ChunkBuffers<'a>,
        input: InputPrefill<'a>,
        mixers: HcPrefill<'a>,
        gdn: GdnPrefill<'a>,
        qsa: QsaPrefill<'a>,
        /// The input and output projections of GDN, then of QSA.
        projections: [[Mx8Gemm<'a>; 2]; 2],
        shared: SharedKernels<'a>,
        /// By layer: the routed experts, the router and shared gate, and the shared expert.
        experts: Vec<(GroupedLayer<'a, CudaSlice<u8>>, [&'a CudaSlice<u8>; 2], SharedWeights<'a>)>,
        scratch: MoePrefillScratch,
        combine: Combine,
        rows: CudaSlice<u8>,
        /// The tables `ple_prefill_rows` reads, once [`ChunkRunner::read_rows_on_device`] is called:
        /// the chunks' PLE rows then come from the resident table, not from the caller.
        device_rows: Option<(PleRowTables, CudaSlice<u8>)>,
        /// `hc_down_pre_m8`'s grid and block, when the plan has it (speculation, task 5.5).
        pre: Option<([u32; 3], u32)>,
        /// The memory `buffers` points into.
        _values: CudaSlice<u8>,
    }

    impl<'a> ChunkRunner<'a> {
        /// Allocates the chunk's memory and checks every layer's routed experts. `generated` must be what
        /// `engine` compiled for `program`'s plan, and `device` what `memory` allocated on the engine's stream,
        /// which cannot be the context's default one.
        pub fn new(
            engine: &'a Engine, generated: &'a Generated, program: &'a DecodeProgram<'a>, bound: &'a BoundDecode<'a>,
            memory: &'a DecodeMemory, device: &'a DeviceMemory, chunk: &'a ChunkPlan,
        ) -> Result<Self> {
            let (plan, s) = (program.plan, engine.stream());
            ensure!(device.arena.len() as u64 == memory.arena().bytes(), "the decode arena does not match its plan");
            ensure!(Arc::ptr_eq(device.arena.stream(), s) && device.weights.buffers.iter().all(|b| Arc::ptr_eq(b.stream(), s)),
                "the decode memory was allocated on another stream than the chunk kernels launch on");
            chunk.require_complete()?;
            let (input, mixers) = (InputPrefill::new(plan, generated, engine)?, HcPrefill::new(plan, generated, engine)?);
            let (gdn, qsa) = (GdnPrefill::new(plan, generated, engine)?, QsaPrefill::new(plan, generated, engine)?);
            let gemm = |linear| Mx8Gemm::new(plan, generated, engine, linear);
            let projections = [[gemm("gdn_in_proj")?, gemm("gdn_out_proj")?], [gemm("qsa_in_proj")?, gemm("qsa_o_proj")?]];
            let shared = SharedKernels::new(plan, generated, engine)?;
            let layer = plan.moe_layer_prefill.as_ref().context("a prompt chunk needs a MoE-layer prefill plan")?;
            // Decode's plan, by which the shared expert's buffers were loaded.
            let loaded = plan.moe_layer.as_ref().context("a prompt chunk needs decode's MoE layer plan")?;
            let grouped = plan.moe_prefill.as_ref().context("a prompt chunk needs a grouped MoE prefill plan")?;

            let values = s.alloc_zeros::<u8>(usize::try_from(chunk.values().bytes())?)?;
            let rows = s.alloc_zeros::<u8>(chunk.tokens() as usize * packed_row_bytes(program)?)?;
            let weights: Vec<_> = device.weights.buffers.iter().map(|b| Span { ptr: b.device_ptr(s).0, bytes: b.len() as u64 }).collect();
            let buffers = ChunkBuffers::new(program, bound, memory, chunk, device.arena.device_ptr(s).0, values.device_ptr(s).0, &weights)?;

            let by_name: BTreeMap<_, _> = memory.weights().buffers.iter().map(|b| b.name.as_str()).zip(&device.weights.buffers).collect();
            let mut experts = vec![];
            for stage in program.stages.iter().map(|item| item.stage) {
                let Stage::Moe { layer } = stage else { continue };
                ensure!(layer as usize == experts.len(), "MoE layer {layer} is out of order");
                let find = |buffer: Buffer| -> Result<&'a CudaSlice<u8>> {
                    let name = buffer.checkpoint_name().context("a MoE weight has no name")?;
                    by_name.get(name.as_str()).copied().with_context(|| format!("missing weight {name}"))
                };
                let weight = |name| find(Buffer::Weight(stage, name));
                let packed = |name| find(Buffer::Packed(stage, name));
                let name = format!("layers.{layer}.mlp");
                let w = LayerExperts {
                    gate_up_weight: weight("experts.gate_up.weight")?, gate_up_scale: weight("experts.gate_up.scale")?,
                    down_weight: weight("experts.down.weight")?, down_scale: weight("experts.down.scale")?,
                    weight_scale_2: weight("experts.weight_scale_2")?, input_scale: weight("experts.input_scale")?,
                };
                let expert = SharedWeights {
                    hidden: loaded.hidden, inter: loaded.inter,
                    gate_up_weight: packed("shared_gate_up.weight")?, gate_up_scale: packed("shared_gate_up.weight_scale")?,
                    down_weight: weight("shared_expert.down_proj.weight")?, down_scale: weight("shared_expert.down_proj.weight_scale")?,
                };
                experts.push((GroupedLayer::read_back(s, grouped, &name, &w)?, [weight("gate.weight")?, weight("shared_expert_gate.weight")?], expert));
            }
            let mut scratch = MoePrefillScratch::new(s, layer, grouped, false)?;
            // The first layer call would allocate it, inside a capture.
            scratch.routes = Some(DeviceRoutes::empty(s, layer, grouped)?);
            let pre_entry = crate::codegen::hc_down_pre_entry(STREAM_ROWS);
            let pre = generated.kernels.iter().find(|k| k.entry == pre_entry && k.status == "generated").map(|k| (k.grid, k.block));
            let mut runner = Self { engine, buffers, input, mixers, gdn, qsa, projections, shared, experts, scratch, combine: Combine::Atomic, rows, device_rows: None, pre, _values: values };
            runner.set_combine(chunk.combine())?;
            Ok(runner)
        }

        /// Chooses how the chunks after this call add the routed experts' rows: as the chunk plan says ([`ChunkPlan::combine`])
        /// unless it is called.
        /// [`Combine::Ordered`] adds them in the same order in every run, and holds one F32 row per routed row
        /// (1.68 GB for Flash Next at 16K). If it fails, the runner keeps a mode that it has the memory for.
        pub fn set_combine(&mut self, mode: Combine) -> Result<()> {
            if mode == self.combine {
                return Ok(());
            }
            let s = self.engine.stream();
            // A queued chunk may still use the rows that this frees.
            s.synchronize()?;
            // Atomic needs no rows, so it holds until they are there.
            self.combine = Combine::Atomic;
            self.scratch.down_rows = None;
            if mode == Combine::Ordered {
                let l = self.buffers.program.plan.moe_layer_prefill.as_ref().context("a prompt chunk needs a MoE-layer prefill plan")?;
                self.scratch.down_rows = Some(s.alloc_zeros(l.tokens as usize * l.topk as usize * l.hidden as usize)?);
            }
            self.combine = mode;
            Ok(())
        }

        /// Copies each later chunk's packed PLE rows on the device from the table resident in `memory`
        /// (`ple_prefill_rows`), so [`ChunkRunner::ingest`] no longer calls its `gather` and a chunk takes
        /// no rows from the caller (SHA-1458). `memory` and `device` must be the ones this runner was made
        /// with, and `hash` the model's. Fails, changing nothing, unless the table is resident and the plan
        /// generates the kernel for it.
        pub fn read_rows_on_device(&mut self, memory: &DecodeMemory, device: &DeviceMemory, hash: &crate::engine::ple::PleHash<'_>) -> Result<()> {
            let plan = memory.weights();
            ensure!(plan.mode == crate::load_plan::PleMode::Resident, "the PLE table is on disk, so its rows cannot be copied on the device");
            let shape = self.input.row_shape().context("the plan does not generate ple_prefill_rows for this PLE table")?;
            let table = &plan.ple_table;
            ensure!(table.heads.len() == shape.heads as usize && table.shards.len() == shape.shards as usize && hash.multipliers().len() == shape.ngram as usize,
                "the PLE table ({} heads, {} shards, {} multipliers) is not the shape ple_prefill_rows was generated for ({shape:?})",
                table.heads.len(), table.shards.len(), hash.multipliers().len());
            let embed = self.input.plan.embed as usize;
            ensure!(table.shards.iter().all(|s| s.len() == 2) && table.row_bytes == [embed / 2 / shape.heads as usize, embed / 16 / shape.heads as usize],
                "ple_prefill_rows copies an NVFP4 table (a weight and a scale tensor per shard, {} and {} bytes a head row), not row bytes {:?}",
                embed / 2 / shape.heads as usize, embed / 16 / shape.heads as usize, table.row_bytes);
            let s = self.engine.stream();
            // A shard tensor's device address, as `DecodeGraph::tensor_address` finds it.
            let address = |name: &str| -> Result<u64> {
                for (buffer, slice) in plan.buffers.iter().zip(&device.weights.buffers) {
                    if let Some(i) = buffer.pieces.iter().position(|p| matches!(p, crate::load_plan::Piece::Tensor(t) if t == name)) {
                        return Ok(slice.device_ptr(s).0 + buffer.offsets[i]);
                    }
                }
                anyhow::bail!("the PLE shard {name} is not a loaded tensor")
            };
            // Five tables of 8-byte words: multipliers, head sizes, head offsets, shard weights, shard scales
            // (`memory::row_table_bytes`, which admission counts).
            let mut words: Vec<Vec<u64>> = vec![
                hash.multipliers().iter().map(|&m| m as u64).collect(),
                table.heads.iter().map(|&(_, n)| n).collect(),
                table.heads.iter().map(|&(first, _)| first).collect(),
            ];
            for part in 0..2 {
                words.push(table.shards.iter().map(|shard| address(&shard[part])).collect::<Result<_>>()?);
            }
            let bytes: Vec<u8> = words.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
            let tables = s.memcpy_stod(&bytes)?;
            let base = tables.device_ptr(s).0;
            let mut at = base;
            let mut span = |n: usize| {
                let span = Span { ptr: at, bytes: n as u64 * 8 };
                at += span.bytes;
                span
            };
            let [multipliers, sizes, offsets, shard_weights, shard_scales] = [0, 1, 2, 3, 4].map(|i| span(words[i].len()));
            let history = self.buffers.embed()?.history;
            // Only once the tables are on the device: a failure leaves the runner gathering on the host.
            s.synchronize()?;
            self.device_rows = Some((PleRowTables { history, multipliers, sizes, offsets, shard_weights, shard_scales }, tables));
            Ok(())
        }

        /// Whether chunks copy their PLE rows on the device ([`ChunkRunner::read_rows_on_device`]).
        pub fn rows_on_device(&self) -> bool {
            self.device_rows.is_some()
        }

        /// Zeroes the decode memory's state: no position is ingested, and every header field is zero.
        ///
        /// # Safety
        ///
        /// Nothing else may use the decode memory until the work queued here has finished.
        pub unsafe fn clear(&mut self) -> Result<()> {
            let (ptr, bytes) = (self.buffers.arena_base, usize::try_from(self.buffers.arena.bytes())?);
            // SAFETY: the arena is `bytes` long (checked in `new`) and nothing else uses it.
            unsafe { sys::cuMemsetD8Async(ptr, 0, bytes, self.engine.stream().cu_stream()) }.result().context("clearing the decode state")
        }

        /// Writes the start of a header field, such as the sampler's seed.
        pub fn write_header(&mut self, name: &'static str, bytes: &[u8]) -> Result<()> {
            let field = self.buffers.span(Buffer::Header(name))?;
            ensure!(bytes.len() as u64 <= field.bytes, "{} bytes do not fit the header field {name} of {}", bytes.len(), field.bytes);
            // SAFETY: the field is live and holds the bytes.
            unsafe { self.upload(field.ptr, bytes) }?;
            Ok(self.engine.stream().synchronize()?)
        }

        /// The header's token once the queued work is done: after a prompt's last chunk, the first
        /// output token.
        pub fn token(&self) -> Result<u32> {
            let field = self.buffers.span(Buffer::Header("token"))?;
            let mut token = [0u32];
            self.engine.stream().synchronize()?;
            // SAFETY: the field is live and holds a U32, and nothing queued writes it any more.
            unsafe { result::memcpy_dtoh_sync(&mut token, field.ptr) }.context("reading the first output token")?;
            Ok(token[0])
        }

        /// Ingests a whole prompt from position 0, a planned chunk at a time. `gather` fills the packed
        /// PLE rows of the tokens in a range ([`ChunkRunner::run`]). A chunk's launch returns before the
        /// GPU is done, so `gather` for the next chunk runs beside it. After
        /// [`ChunkRunner::read_rows_on_device`], `gather` is never called.
        ///
        /// # Safety
        ///
        /// As for [`ChunkRunner::run`] with a `start` of 0.
        pub unsafe fn ingest(&mut self, prompt: &[u32], gather: impl FnMut(Range<usize>, &mut [u8]) -> Result<()>) -> Result<()> {
            // SAFETY: the caller's.
            unsafe { self.ingest_with(prompt, gather, |_, _| Ok(())) }
        }

        /// [`ChunkRunner::ingest`], also queuing every position's final streams into `out` after its
        /// chunk ([`ChunkRunner::final_streams`]), for the MTP prefill (task 5.5).
        ///
        /// # Safety
        ///
        /// As for [`ChunkRunner::ingest`], and `out` as for [`ChunkRunner::final_streams`] with a
        /// prompt of `prompt.len()` tokens.
        pub unsafe fn ingest_streams(&mut self, prompt: &[u32], gather: impl FnMut(Range<usize>, &mut [u8]) -> Result<()>, out: &StreamsOut) -> Result<()> {
            // SAFETY: the caller's; `after` runs before the next chunk overwrites the values.
            unsafe { self.ingest_with(prompt, gather, |runner, chunk| runner.final_streams(u32::try_from(chunk.start)?, u32::try_from(chunk.len())?, out)) }
        }

        /// [`ChunkRunner::ingest`], calling `after` with each chunk's positions once the chunk is
        /// queued and before the next one is.
        ///
        /// # Safety
        ///
        /// As for [`ChunkRunner::ingest`], and `after` must not write memory that the chunks use.
        pub unsafe fn ingest_with(
            &mut self, prompt: &[u32], gather: impl FnMut(Range<usize>, &mut [u8]) -> Result<()>,
            after: impl FnMut(&Self, Range<usize>) -> Result<()>,
        ) -> Result<()> {
            // SAFETY: the caller's.
            unsafe { self.ingest_staged(prompt, gather, |_, _, _| Ok(()), after) }
        }

        /// [`ChunkRunner::ingest_with`], also calling `staged` with a chunk's positions once each of its stages is
        /// recorded, as [`ChunkRunner::run_with`] does.
        ///
        /// # Safety
        ///
        /// As for [`ChunkRunner::ingest_with`] and [`ChunkRunner::run_with`].
        pub unsafe fn ingest_staged(
            &mut self, prompt: &[u32], mut gather: impl FnMut(Range<usize>, &mut [u8]) -> Result<()>,
            mut staged: impl FnMut(&Range<usize>, Stage, &ChunkBuffers<'_>) -> Result<()>,
            mut after: impl FnMut(&Self, Range<usize>) -> Result<()>,
        ) -> Result<()> {
            let chunks = chunks(prompt.len(), self.buffers.chunk.tokens() as usize)?;
            // With the rows on the device, a chunk takes none from the host.
            let row = if self.rows_on_device() { 0 } else { packed_row_bytes(self.buffers.program)? };
            let mut rows = vec![0; chunks[0].len() * row];
            for chunk in chunks {
                let rows = &mut rows[..chunk.len() * row];
                if row > 0 {
                    gather(chunk.clone(), rows)?;
                }
                // SAFETY: the caller's, and the chunks before this one left the state of `chunk.start` positions.
                unsafe {
                    self.run_with(&prompt[chunk.clone()], u32::try_from(chunk.start)?, rows, chunk.end == prompt.len(), |stage, buffers| staged(&chunk, stage, buffers))?
                };
                after(self, chunk)?;
            }
            Ok(())
        }

        /// Ingests `tokens` at positions `start..`, whose packed PLE rows are `rows` (every token's
        /// values, then every token's scales). If they end the prompt (`last`), it also computes the
        /// logits of the last position and the first output token. The header's position is then the
        /// number of positions ingested, as after as many decode steps.
        ///
        /// It captures the chunk as one graph and launches it. It waits for the work queued before it and
        /// for its own uploads, so both slices are free again when it returns, but not for the graph.
        ///
        /// # Safety
        ///
        /// The decode memory must hold the state of exactly `start` ingested positions, nothing else may
        /// use it until the work queued here has finished, and it must be what this runner was made with.
        /// After an error the decode memory may hold part of the chunk's state, so it must be cleared
        /// ([`ChunkRunner::clear`]) before another chunk or decode step.
        pub unsafe fn run(&mut self, tokens: &[u32], start: u32, rows: &[u8], last: bool) -> Result<()> {
            // SAFETY: the caller's.
            unsafe { self.run_with(tokens, start, rows, last, |_, _| Ok(())) }
        }

        /// [`ChunkRunner::run`], calling `after` once each stage's kernels are recorded. What `after` queues on the engine's
        /// stream is recorded behind them, so a check can copy the stage's buffers, which later stages reuse, within the graph.
        ///
        /// # Safety
        ///
        /// As for [`ChunkRunner::run`], and `after` must not wait for the stream or write memory that the chunk uses.
        pub unsafe fn run_with(
            &mut self, tokens: &[u32], start: u32, rows: &[u8], last: bool, after: impl FnMut(Stage, &ChunkBuffers<'_>) -> Result<()>,
        ) -> Result<()> {
            let count = self.check(tokens, rows)?;
            let s = self.engine.stream().clone();
            // The capture comes before the wait for the uploads, beside the chunk that still runs.
            // Relaxed is more than the launchers' address checks need now: `check_accessible` makes only queries that a
            // thread-local capture allows, as `tests/prefill_graph_gpu.rs` shows for the MoE layer.
            s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).context("begin prompt chunk graph capture")?;
            // SAFETY: the caller's; the launches are recorded, not run.
            let queued = unsafe { self.stages(start, count, last, after) };
            let graph = s.end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
            queued?;
            let graph = graph.context("end prompt chunk graph capture")?.context("the prompt chunk recorded no work")?;
            // SAFETY: `check` compared both lengths with the ranges.
            unsafe { self.upload_chunk(tokens, rows) }?;
            // Dropping a graph that still runs frees it once it is done.
            graph.launch().context("launching the prompt chunk graph")
        }

        /// [`ChunkRunner::run`] without a graph, calling `after` once each stage's kernels are queued. A
        /// check can then read the stage's buffers, which later stages reuse, after synchronizing the stream.
        ///
        /// # Safety
        ///
        /// As for [`ChunkRunner::run`], and `after` must not write memory that the chunk uses.
        pub unsafe fn run_watched(
            &mut self, tokens: &[u32], start: u32, rows: &[u8], last: bool, after: impl FnMut(Stage, &ChunkBuffers<'_>) -> Result<()>,
        ) -> Result<()> {
            let count = self.check(tokens, rows)?;
            // SAFETY: `check` compared both lengths with the ranges, and the rest is the caller's.
            unsafe {
                self.upload_chunk(tokens, rows)?;
                self.stages(start, count, last, after)
            }
        }

        /// After the chunk of `count` tokens at positions `start..` ([`ChunkRunner::run`]), queues each
        /// row's final streams into `out.streams` at its position (task 5.5; design D7): the
        /// combined state that decode's final mixer writes as `state_out`, from `hc_down_pre_m8` over
        /// groups of 8 rows (the last group ends at the chunk's last row, so rows may be written twice
        /// with the same bits) after one 2D copy that puts the chunk's `[tokens][streams]` injections
        /// at stride YS. A chunk of fewer than 8 rows runs [`ChunkRunner::final_streams_by_row`].
        ///
        /// # Safety
        ///
        /// The chunk's values must still hold that chunk (no later chunk has run), and `out` must be
        /// live device memory of [`StreamsOut::sizes`] for a prompt of at least `start + count` tokens.
        pub unsafe fn final_streams(&self, start: u32, count: u32, out: &StreamsOut) -> Result<()> {
            if count < STREAM_ROWS {
                return unsafe { self.final_streams_by_row(start, count, out) };
            }
            let (grid, block) = self.pre.with_context(|| format!("the plan has no {}", crate::codegen::hc_down_pre_entry(STREAM_ROWS)))?;
            let (launch, at) = self.final_down()?;
            let (row, ys) = StreamsOut::row_bytes(self.buffers.program)?;
            let m = &self.buffers.program.plan.model;
            let streams = u64::from(m.hybrid.as_ref().context("a hybrid model")?.hc.streams);
            let [first, second] = [0, 1].map(|r| self.buffers.decode_args(launch, r));
            let (first, second) = (first?, second?);
            // Rows of the state, the block output and the injections lie at the strides the pre-pass reads.
            for (name, stride) in [("state", row), ("block_output", u64::from(m.hidden) * 2), ("injection", streams * 2)] {
                let i = at(name)?;
                ensure!(first[i] != 0 && second[i] - first[i] == stride, "the chunk's {name} rows are not {stride} bytes apart");
            }
            ensure!(out.streams.bytes >= u64::from(start + count) * row && out.injections.bytes >= u64::from(count) * ys
                && out.normalized.bytes >= u64::from(STREAM_ROWS) * row, "the final streams' buffers are too small for {} positions", start + count);
            let s = self.engine.stream();
            // Every field is named: `CUmemorytype` has no zero variant, so an all-zero descriptor
            // (`..std::mem::zeroed()`) is invalid and Rust aborts on building it.
            let copy = sys::CUDA_MEMCPY2D {
                srcXInBytes: 0,
                srcY: 0,
                srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                srcHost: std::ptr::null(),
                srcDevice: first[at("injection")?],
                srcArray: std::ptr::null_mut(),
                srcPitch: usize::try_from(streams * 2)?,
                dstXInBytes: 0,
                dstY: 0,
                dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                dstHost: std::ptr::null_mut(),
                dstDevice: out.injections.ptr,
                dstArray: std::ptr::null_mut(),
                dstPitch: usize::try_from(ys)?,
                WidthInBytes: usize::try_from(streams * 2)?,
                Height: count as usize,
            };
            // SAFETY: both ranges are live and hold `count` rows (checked above and in `decode_args`).
            unsafe { sys::cuMemcpy2DAsync_v2(&copy, s.cu_stream()) }.result().context("restriding the chunk's injections")?;
            let function = self.engine.func(&crate::codegen::hc_down_pre_entry(STREAM_ROWS)).context("hc_down_pre_m8 is not loaded")?;
            let config = LaunchConfig { grid_dim: grid.into(), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
            let norm = first[at("norm_weight")?];
            let mut r0 = 0;
            while r0 < count {
                let r = r0.min(count - STREAM_ROWS);
                let r64 = u64::from(r);
                let args = [first[at("state")?] + r64 * row, first[at("block_output")?] + r64 * u64::from(m.hidden) * 2,
                    out.injections.ptr + r64 * ys, norm, out.streams.ptr + u64::from(start + r) * row, out.normalized.ptr];
                let mut b = s.launch_builder(function);
                for a in &args {
                    b.arg(a);
                }
                // SAFETY: rows r..r + 8 lie in the chunk's values and in `out` (checked above).
                unsafe { b.launch(config) }.with_context(|| format!("hc_down_pre_m8 on rows {r}.."))?;
                r0 += STREAM_ROWS;
            }
            Ok(())
        }

        /// [`ChunkRunner::final_streams`] by decode's final mixer, row after row, each row's
        /// `state_out` copied to its position: the reference, and the path for a chunk of fewer than
        /// 8 rows. Decode's final-mixer outputs are left holding the last row's.
        ///
        /// # Safety
        ///
        /// As for [`ChunkRunner::final_streams`].
        pub unsafe fn final_streams_by_row(&self, start: u32, count: u32, out: &StreamsOut) -> Result<()> {
            let (launch, at) = self.final_down()?;
            let (row, _) = StreamsOut::row_bytes(self.buffers.program)?;
            ensure!(out.streams.bytes >= u64::from(start + count) * row, "the final streams' buffer is too small for {} positions", start + count);
            let s = self.engine.stream();
            for r in 0..count {
                unsafe { self.decode_stage(Stage::MixFinal, r)? };
                let from = self.buffers.decode_args(launch, r)?[at("state_out")?];
                // SAFETY: both ranges hold one row (checked above and in `decode_args`).
                unsafe { sys::cuMemcpyDtoDAsync_v2(out.streams.ptr + u64::from(start + r) * row, from, usize::try_from(row)?, s.cu_stream()) }
                    .result().with_context(|| format!("copying row {r}'s final streams"))?;
            }
            Ok(())
        }

        /// Decode's final-mixer down launch, and the position of each of its arguments by name.
        fn final_down(&self) -> Result<(&Launch<'_>, impl Fn(&str) -> Result<usize> + '_)> {
            let launch = self.buffers.bound.launches.iter().find(|l| l.stage == Stage::MixFinal && l.kernel.entry.starts_with("gemv_hc_down_final"))
                .context("the decode program has no final-mixer down")?;
            let at = move |name: &str| launch.kernel.args.iter().position(|&a| a == name).with_context(|| format!("{} has no argument {name}", launch.kernel.entry));
            Ok((launch, at))
        }

        /// The number of `tokens`, if they and their packed PLE `rows` can be a chunk.
        fn check(&self, tokens: &[u32], rows: &[u8]) -> Result<u32> {
            let (program, chunk) = (self.buffers.program, self.buffers.chunk);
            let count = u32::try_from(tokens.len())?;
            ensure!((1..=chunk.tokens()).contains(&count), "a chunk of {count} tokens is not in 1..={}", chunk.tokens());
            ensure!(tokens.iter().all(|&t| t < program.plan.model.vocab), "a token is past the vocabulary of {}", program.plan.model.vocab);
            let need = if self.rows_on_device() { 0 } else { tokens.len() * packed_row_bytes(program)? };
            ensure!(rows.len() == need, "{count} tokens need {need} bytes of packed PLE rows from the host, got {}", rows.len());
            Ok(count)
        }

        /// The device's copy of the chunk's packed PLE rows.
        fn packed(&self) -> Span {
            Span { ptr: self.rows.device_ptr(self.engine.stream()).0, bytes: self.rows.len() as u64 }
        }

        /// Queues a copy of `values` to `ptr`. The caller waits for the stream before `values` changes.
        ///
        /// # Safety
        ///
        /// `ptr` must be live device memory of at least as many values.
        unsafe fn upload<T>(&self, ptr: u64, values: &[T]) -> Result<()> {
            let s = self.engine.stream();
            let queued = unsafe { result::memcpy_htod_async(ptr, values, s.cu_stream()) };
            if queued.is_err() {
                // An earlier copy may still be reading another source.
                s.synchronize()?;
            }
            Ok(queued?)
        }

        /// Copies a chunk's tokens and packed PLE rows to the device and waits until they are there.
        ///
        /// # Safety
        ///
        /// [`ChunkRunner::check`] must have passed on them.
        unsafe fn upload_chunk(&self, tokens: &[u32], rows: &[u8]) -> Result<()> {
            let ids = self.buffers.token_ids()?;
            // SAFETY: both ranges hold the longest chunk's.
            unsafe {
                self.upload(ids.ptr, tokens)?;
                if !rows.is_empty() {
                    self.upload(self.packed().ptr, rows)?;
                }
            }
            self.engine.stream().synchronize().context("copying a prompt chunk to the device")
        }

        /// Queues the stages of a chunk of `count` tokens whose ids and rows are on the device.
        ///
        /// # Safety
        ///
        /// As for [`ChunkRunner::run_watched`].
        unsafe fn stages(&mut self, start: u32, count: u32, last: bool, mut after: impl FnMut(Stage, &ChunkBuffers<'_>) -> Result<()>) -> Result<()> {
            let (program, packed) = (self.buffers.program, self.packed());
            for stage in program.stages.iter().map(|item| item.stage) {
                match stage {
                    Stage::MixFinal | Stage::Head => {}
                    Stage::Embed => unsafe { self.input.embed(&self.buffers.embed()?, start, count)? },
                    Stage::Ple { .. } => {
                        if let Some((tables, _)) = &self.device_rows {
                            // SAFETY: the tables name the resident table (`read_rows_on_device`), and the
                            // embedding, queued before, wrote the chunk's ids into the history.
                            unsafe { self.input.rows(tables, packed, start, count)? }
                        }
                        let (w, x) = self.buffers.ple(stage, packed)?;
                        unsafe { self.input.ple(&w, &x, start, count)? }
                    }
                    Stage::MixAttention { .. } | Stage::MixMoe { .. } => {
                        let (w, x) = self.buffers.mixer(stage)?;
                        unsafe { self.mixers.mixer(&w, &x, count)? }
                    }
                    Stage::Gdn { .. } => {
                        let ([before, after], w, x) = self.buffers.gdn(stage)?;
                        let [first, second] = &self.projections[0];
                        unsafe {
                            self.project(first, &before, count)?;
                            self.gdn.run(&w, &x, count)?;
                            self.project(second, &after, count)?
                        }
                    }
                    Stage::Qsa { .. } => {
                        let ([before, after], w, caches, x) = self.buffers.qsa(stage)?;
                        let [first, second] = &self.projections[1];
                        unsafe {
                            self.project(first, &before, count)?;
                            self.qsa.attention(&w, &caches, &x, start, count)?;
                            self.project(second, &after, count)?
                        }
                    }
                    Stage::Moe { layer } => unsafe { self.moe(stage, layer as usize, count)? },
                    // The MTP layer's stages are bound by `bind_mtp`, never listed in the target's program.
                    Stage::Mtp { .. } => anyhow::bail!("a prompt chunk has no MTP stage to run: {stage:?}"),
                }
                after(stage, &self.buffers)?;
            }
            if last {
                // The sampler moves the position past the last one.
                self.set_position(start + count - 1)?;
                for stage in [Stage::MixFinal, Stage::Head] {
                    unsafe { self.decode_stage(stage, count - 1)? };
                }
            } else {
                self.set_position(start + count)?;
            }
            Ok(())
        }

        /// Multiplies `p`'s input rows by its weight.
        ///
        /// # Safety
        ///
        /// `p`'s ranges must be live device memory with nothing else using the written ones.
        unsafe fn project(&self, gemm: &Mx8Gemm<'_>, p: &Projection, tokens: u32) -> Result<()> {
            let (s, tokens) = (self.engine.stream(), tokens as usize);
            // SAFETY: the caller's; the chunk plan gives the input and the output, which this stage needs
            // together, different bytes.
            let mut out = unsafe { Borrowed::<u16>::new(s, p.out) };
            let [input, weight] = [p.input, p.weight].map(|m| m.map(|span| unsafe { Borrowed::<u8>::new(s, span) }));
            fn view(m: &[Borrowed<u8>; 2]) -> Mx8View<'_> {
                Mx8View { values: m[0].get().as_view(), scales: m[1].get().as_view() }
            }
            mx8_gemm(s, gemm, &view(&input), &view(&weight), &mut out.get_mut().as_view_mut(), tokens)
        }

        unsafe fn moe(&mut self, stage: Stage, layer: usize, tokens: u32) -> Result<()> {
            let plan = self.buffers.program.plan;
            let (l, g) = plan.moe_layer_prefill.as_ref().zip(plan.moe_prefill.as_ref()).context("a prompt chunk needs the MoE prefill plans")?;
            let (x, out) = self.buffers.moe(stage)?;
            let s = self.engine.stream();
            // SAFETY: both ranges are in the runner's own memory, and hold different live values.
            let (x, mut out) = unsafe { (Borrowed::new(s, x), Borrowed::new(s, out)) };
            let (experts, [router, gate], shared) = &self.experts[layer];
            let w = LayerWeights { router, gate, shared: *shared, experts };
            moe_prefill::layer(self.engine, l, g, &self.shared, &w, x.get(), tokens, &mut self.scratch, out.get_mut(), self.combine)
        }

        /// `stage`'s decode launches on token `row` of the chunk.
        unsafe fn decode_stage(&self, stage: Stage, row: u32) -> Result<()> {
            for launch in self.buffers.bound.launches.iter().filter(|l| l.stage == stage) {
                let kernel = launch.kernel;
                let function = self.engine.func(&kernel.entry).with_context(|| format!("{} is not loaded", kernel.entry))?;
                let args = self.buffers.decode_args(launch, row)?;
                let config = LaunchConfig { grid_dim: kernel.grid.into(), block_dim: (kernel.block, 1, 1), shared_mem_bytes: kernel.dyn_smem };
                let mut builder = self.engine.stream().launch_builder(function);
                for arg in &args {
                    builder.arg(arg);
                }
                unsafe { builder.launch(config) }.with_context(|| format!("launching {} on row {row}", kernel.entry))?;
            }
            Ok(())
        }

        fn set_position(&self, position: u32) -> Result<()> {
            let header = self.buffers.span(Buffer::Header("position"))?;
            // SAFETY: the header field holds 8 bytes of the live decode arena.
            unsafe { sys::cuMemsetD32Async(header.ptr, position, 1, self.engine.stream().cu_stream()) }.result().context("setting the position")
        }
    }

    /// Bytes of one token's packed PLE rows.
    fn packed_row_bytes(program: &DecodeProgram<'_>) -> Result<usize> {
        let ple = &program.plan.model.hybrid.as_ref().context("PLE needs a hybrid model")?.ple;
        Ok(ple.embed_dim as usize * 9 / 16)
    }
}

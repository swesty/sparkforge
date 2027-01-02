//! Rounds whose drafts come from a separate DFlash2 checkpoint (`crate::drafter`; OpenSpec change
//! `draft-with-dflash2-in-generate`, whose design is cited here).
//!
//! P is `Header("position")`, the first position the target has not processed, and `Header("token")` the
//! pending token there. Before a round the drafter's cache holds every position below P in its window. In order:
//!
//! 1. **Draft.** The block, anchored at the pending token, writes k drafts to `Wide(Embed, "drafts")`.
//! 2. **Verify, accept, select**, as in an MTP round ([`super::round`]).
//! 3. **Context** (D1, D2). The taps average the streams the verify pass left for its k + 1 rows, and their keys
//!    and values go to the drafter's cache at P.., the first row position of the pass. The rows past the accepted
//!    ones are written too; the next block's own rows overwrite them before it reads any.
//!
//! With a plan of several draft counts ([`crate::plan::Plan::with_draft_counts`]; OpenSpec change `choose-draft-count-per-round`)
//! there is also a graph a count, 2 and 3 above over that count's rows and then 1 for the next round, always all the drafts.
//! The host reads how sure the drafter is of them before it replays the next one ([`crate::speculation::run_chosen_rounds`]).
//!
//! The drafter reads and writes the target's buffers directly (D3), so no launch copies between the models. The
//! prompt fills the cache with its last `window` positions, from its chunks or one step at a time (D5).
use super::binding::{BoundDecode, Buffer};
use super::program::{DecodeProgram, Stage};
use crate::codegen::Generated;
use crate::drafter::plan::DrafterPlan;
use crate::plan::DRAFT_HEAD;
use anyhow::{bail, Context, Result};

/// Where a drafter's launches meet the target's memory.
#[derive(Debug, Clone)]
pub struct Places {
    /// For each tap, the stage whose `wide` output is the tapped layer's streams with its whole output added.
    pub taps: Vec<Stage>,
    /// The drafter's buffers that are the target's, by their names in the drafter's plan.
    pub shared: [(&'static str, Buffer); 4],
    /// The arguments of the head's GEMV before `x`; `Null` for one its kernel does not read.
    pub head: Vec<Buffer>,
}

/// The drafter's `context_position`, for a verify pass of `rows` rows: the pass's first row position.
pub(crate) fn context_position(rows: u32) -> Buffer { Buffer::Wide(Stage::Embed, "positions", rows) }

impl DecodeProgram<'_> {
    /// Drafts and verify rows of a round with a block drafter.
    fn block_rows(&self) -> Result<u32> {
        Ok(self.plan.block_drafts.context("the plan is not for a separate drafter (Plan::with_block_drafter)")? + 1)
    }

    /// Where `drafter`, planned beside this program's plan, meets its memory. Refuses a tapped layer whose streams
    /// no later mixer stores with its output added.
    pub fn drafter_places(&self, drafter: &DrafterPlan) -> Result<Places> {
        use Buffer::{Header, Null, Packed, Weight, Wide};
        let taps = drafter.spec.taps.iter().map(|&layer| {
            let at = self.stages.iter().position(|s| s.stage == Stage::Moe { layer }).with_context(|| format!("the target has no layer {layer}"))?;
            match self.stages.get(at + 1).map(|s| s.stage) {
                Some(stage @ Stage::MixAttention { .. }) => Ok(stage),
                Some(Stage::Ple { .. }) => bail!("the drafter taps target layer {layer}, right before the PLE layer, which adds its own output to the streams in the same step"),
                _ => bail!("the drafter taps target layer {layer}, the last one, whose streams prompt chunks do not store"),
            }
        }).collect::<Result<_>>()?;
        let rows = self.block_rows()?;
        let head = |name| Packed(Stage::Head, name);
        let head = if drafter.head == DRAFT_HEAD {
            vec![head("lm_head.weight.nvfp4"), head("lm_head.weight.nvfp4_scale"), head("lm_head.weight.nvfp4_gscale"), Null]
        } else if self.plan.gemv.iter().any(|g| g.linear == "lm_head" && g.bf12) {
            vec![head("lm_head.weight.bf12"), head("lm_head.weight.bf12_table"), head("lm_head.weight.bf12_escapes")]
        } else {
            vec![Weight(Stage::Head, if self.plan.model.tie_embeddings { "embed_tokens.weight" } else { "lm_head.weight" })]
        };
        let shared = [("anchor", Header("token")), ("position", Header("position")), ("context_position", context_position(rows)), ("drafts", Wide(Stage::Embed, "drafts", rows))];
        Ok(Places { taps, shared, head })
    }

    /// The target's launches of a round of the most drafts: verify, accept and select.
    pub fn bind_block_round<'a>(&self, generated: &'a Generated, sample: bool) -> Result<BoundDecode<'a>> {
        self.bind_block_round_of(generated, sample, self.block_rows()? - 1)
    }

    /// [`Self::bind_block_round`] of `drafts` drafts, one of the plan's counts.
    pub fn bind_block_round_of<'a>(&self, generated: &'a Generated, sample: bool, drafts: u32) -> Result<BoundDecode<'a>> {
        let (rows, counts) = (drafts + 1, &self.plan.draft_counts);
        anyhow::ensure!(if counts.is_empty() { rows == self.block_rows()? } else { counts.contains(&drafts) }, "the plan has no round of {drafts} drafts");
        let mut round = self.bind_verify_with(generated, rows, true)?;
        // Only an MTP catch-up reads `next`.
        round.extend(self.bind_accept(generated, rows, sample, Buffer::Scratch("round_next"))?);
        round.extend(self.bind_state_select(generated)?);
        round.require_complete()?;
        Ok(round)
    }

    /// Everything the target runs with a block drafter, for its memory: the decode step and the round, and the
    /// weights the drafter's head reads.
    pub fn bind_block_speculation<'a>(&self, generated: &'a Generated, places: &Places, sample: bool) -> Result<BoundDecode<'a>> {
        let mut all = self.bind_with_sampling(generated, sample)?;
        all.extend(self.bind_block_round(generated, sample)?);
        for &drafts in self.plan.draft_counts.iter().rev().skip(1) {
            all.extend(self.bind_block_round_of(generated, sample, drafts)?);
        }
        all.reads.extend(&places.head);
        all.require_complete()?;
        Ok(all)
    }
}

/// The part of `chunk` (prompt positions) that lies in the last `window` positions of a prompt of `prompt`
/// tokens: what goes to the drafter's cache. A block reads nothing before it.
pub fn window_part(chunk: &std::ops::Range<usize>, prompt: usize, window: usize) -> std::ops::Range<usize> {
    chunk.start.max(prompt.saturating_sub(window)).min(chunk.end)..chunk.end
}

/// Tokens of the prompt that `verify::block_round` takes in chunks of `per_chunk`: 5 more than the whole chunks that hold a
/// window of `window` positions, and at least two chunks. So the window always ends before the prompt begins and lies in
/// more than one chunk (for a window of more than 5 positions).
pub fn chunked_check_tokens(per_chunk: usize, window: usize) -> usize {
    window.div_ceil(per_chunk).max(2) * per_chunk + 5
}

/// Rounds (drafts, how many of them the host makes right) for `verify::changing_rounds`, in which each of `counts` follows each after a
/// round that accepted none, half and all of its drafts, and no such change comes twice: an Euler circuit (Hierholzer's
/// algorithm), then a round that accepts none.
pub fn every_change(counts: &[u32]) -> Vec<(u32, u32)> {
    let mut left: std::collections::BTreeMap<u32, Vec<(u32, u32)>> = counts.iter()
        .map(|&a| (a, counts.iter().flat_map(|&b| [0, a / 2, a].map(|accepted| (accepted, b))).collect())).collect();
    // A round here comes with what the one before it accepted.
    let (mut path, mut circuit) = (vec![(counts[0], 0)], vec![]);
    while let Some(&(at, _)) = path.last() {
        match left.get_mut(&at).and_then(Vec::pop) {
            Some((accepted, next)) => path.push((next, accepted)),
            None => circuit.extend(path.pop()),
        }
    }
    circuit.reverse();
    let accepted = circuit.iter().skip(1).map(|c| c.1).chain([0]);
    circuit.iter().map(|c| c.0).zip(accepted).collect()
}

/// Bytes `verify::block_round` keeps beside the two loaded models, for a target whose streams take `row` bytes a position
/// and whose arena takes `arena`: the reference drafter's buffers, both drafters' caches read back, the tapped streams of
/// plain decode's `steps` positions on the host and of the chunked prompt's `chunked` positions on the device, and a copy
/// of the arena. `None` on overflow.
pub fn round_check_bytes(drafter: &DrafterPlan, steps: usize, chunked: usize, row: usize, arena: u64) -> Option<u64> {
    let caches = drafter.buffers.iter().filter(|b| ["k_cache", "v_cache"].contains(&b.name)).map(|b| b.bytes);
    let own = drafter.buffers.iter().map(|b| b.bytes).chain(caches.clone()).chain(caches).try_fold(arena, u64::checked_add)?;
    let streams = steps.checked_add(chunked)?.checked_mul(row)?.checked_mul(drafter.spec.taps.len())?;
    own.checked_add(u64::try_from(streams).ok()?)
}

#[cfg(feature = "cuda")]
pub use device::{capture, finish, ingest, prompt, run, set_up, Chosen, Drafter, Programs, Prompted};

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::drafter::pass::{launch, Launch, Memory, Pass, Step};
    use crate::drafter::weights::DrafterCheckpoint;
    use crate::drafter::BlockShape;
    use crate::engine::chunk::{ChunkBuffers, ChunkRunner};
    use crate::engine::graph::{DecodeGraph, Part};
    use crate::engine::memory::DecodeMemory;
    use crate::engine::ple::PleHash;
    use crate::engine::round;
    use crate::engine::speculate::{Chunked, DeviceRounds, Run, Sampled};
    use crate::speculation::{Batch, ChosenRounds, Chooser, Rounds};
    use crate::input_prefill::Span;
    use crate::load_plan::PleReader;
    use crate::runtime::Engine;
    use crate::speculation::{check_first_token, run_chosen_rounds, run_rounds};
    use crate::weights::Checkpoint;
    use anyhow::ensure;
    use cudarc::driver::{sys, CudaStream, DevicePtr};
    use std::ops::Range;

    /// A drafter loaded beside a target's decode graph and bound to its memory.
    pub struct Drafter<'a> {
        plan: &'a DrafterPlan,
        generated: &'a Generated,
        engine: &'a Engine,
        /// The target's, which run the head.
        target: (&'a Generated, &'a Engine),
        pass: Pass<'a>,
        places: Places,
        shape: BlockShape,
        /// The tapped streams of the verify pass's rows, and of a decode step's one row.
        wide: Vec<Span>,
        step: Vec<Span>,
    }

    impl<'a> Drafter<'a> {
        /// Copies `checkpoint`'s weights to the GPU, allocates the buffers of `plan` that are not the target's, and binds
        /// the kernels. The admission `graph`'s memory was allocated under must still be held
        /// ([`DecodeMemory::prepare_block_round`] counts all of it), and `graph` keeps the memory. `engine` is
        /// `generated` compiled, and `target` the target's source and engine.
        pub fn load(
            graph: &mut DecodeGraph<'a>, program: &DecodeProgram<'_>, target: (&'a Generated, &'a Engine), plan: &'a DrafterPlan,
            generated: &'a Generated, engine: &'a Engine, checkpoint: &DrafterCheckpoint, shape: BlockShape,
        ) -> Result<Self> {
            let rows = program.block_rows()?;
            ensure!(shape.drafts + 1 == rows, "the drafter makes {} drafts and the target verifies {}", shape.drafts, rows - 1);
            ensure!(plan.spec == checkpoint.spec, "the drafter was planned from another config than its checkpoint's");
            let places = program.drafter_places(plan)?;
            let s = graph.stream().clone();
            let mut held = vec![];
            let mut keep = |b: cudarc::driver::CudaSlice<u8>| {
                let span = Span { ptr: b.device_ptr(&s).0, bytes: b.len() as u64 };
                held.push(b);
                span
            };
            let mut weights = std::collections::BTreeMap::new();
            for p in &checkpoint.layout {
                weights.insert(p.name.clone(), keep(s.memcpy_stod(&checkpoint.read(p)?).with_context(|| format!("copying the drafter's {}", p.name))?));
            }
            let mut buffers = std::collections::BTreeMap::new();
            for b in &plan.buffers {
                buffers.insert(b.name, match places.shared.iter().find(|(name, _)| *name == b.name) {
                    Some((_, shared)) => graph.span(*shared)?,
                    None => keep(s.alloc_zeros::<u8>(usize::try_from(b.bytes)?)?),
                });
            }
            // An argument that no kernel reads still needs an address.
            let unread = keep(s.alloc_zeros::<u8>(16)?);
            let head = places.head.iter().map(|&b| if b == Buffer::Null { Ok(unread) } else { graph.span(b) }).collect::<Result<_>>()?;
            let embedding = graph.span(Buffer::Weight(Stage::Embed, "embed_tokens.weight"))?;
            s.synchronize()?;
            let memory = Memory { weights, buffers, embedding, head, head_scratch: vec![unread; plan.head_scratch.len()] };
            let pass = Pass::new(plan, generated, target.0, memory)?;
            let wide = places.taps.iter().map(|&t| graph.span(Buffer::Wide(t, "wide", rows))).collect::<Result<_>>()?;
            let step = places.taps.iter().map(|&t| graph.span(Buffer::Output(t, "wide"))).collect::<Result<_>>()?;
            graph.hold(held);
            Ok(Self { plan, generated, engine, target, pass, places, shape, wide, step })
        }

        pub fn plan(&self) -> &'a DrafterPlan { self.plan }

        pub fn memory(&self) -> &Memory { self.pass.memory() }

        pub fn places(&self) -> &Places { &self.places }

        pub fn pass(&self) -> &Pass<'a> { &self.pass }

        /// The round's block. It reads its position on the device, so the one given here only passes the range check.
        pub fn draft(&self) -> Result<Vec<Launch>> { self.pass.draft(self.shape, 0) }

        /// The taps of `streams`, one buffer of `rows` rows each, and their context.
        fn follow(&self, streams: &[Span], rows: u32) -> Result<Vec<Launch>> {
            let mut v = streams.iter().zip(0..).map(|(&s, tap)| self.pass.tap(s, tap, rows)).collect::<Result<Vec<_>>>()?;
            v.extend(self.pass.context(rows, 0)?);
            Ok(v)
        }

        /// The context of the verify pass's rows.
        pub fn round_context(&self) -> Result<Vec<Launch>> { self.context_of(self.shape.drafts) }

        /// The context of the rows of a verify pass over `drafts` drafts.
        pub fn context_of(&self, drafts: u32) -> Result<Vec<Launch>> { self.follow(&self.wide, drafts + 1) }

        /// The context of the position a decode step has just run. The host sets `context_position`.
        pub fn step_context(&self) -> Result<Vec<Launch>> { self.follow(&self.step, 1) }

        /// The context of the position a decode step has just run, through the kernels a round's context takes, so that the
        /// cache gets a round's bits: one row alone goes through others ([`Pass::context`]). Appends the k positions after it
        /// too, from old rows; the next block overwrites them before it reads any. The host sets `context_position`.
        pub fn step_context_as_a_round(&self) -> Result<Vec<Launch>> {
            let mut v = self.step.iter().zip(0..).map(|(&s, tap)| self.pass.tap(s, tap, 1)).collect::<Result<Vec<_>>>()?;
            v.extend(self.pass.context(self.shape.drafts + 1, 0)?);
            Ok(v)
        }

        /// `launches` for [`DecodeGraph::capture_parts`].
        pub fn part<'p>(&self, launches: &'p [Launch]) -> Part<'p, 'a> {
            Part::Drafter { generated: self.generated, engine: self.engine, target: self.target, launches }
        }

        /// Launches `launches` on `s`, outside or inside a capture.
        ///
        /// # Safety
        /// Nothing else may use the drafter's memory, or the target's that `launches` name, until they have run.
        pub unsafe fn launch(&self, s: &CudaStream, launches: &[Launch]) -> Result<()> {
            for l in launches {
                let engine = if l.step == Step::Head { self.target.1 } else { self.engine };
                let f = engine.func(&l.entry).with_context(|| format!("{} is not loaded", l.entry))?;
                unsafe { launch(s, f, l) }?;
            }
            Ok(())
        }

        /// Queues the taps of `stage` over the prompt positions `part`, if it is tapped. `state` holds the streams of
        /// the positions from `start` on.
        ///
        /// # Safety
        /// As [`Self::launch`], and `state` must be the streams `stage` stored.
        pub unsafe fn tap_chunk(&self, s: &CudaStream, stage: Stage, state: Span, start: usize, part: &Range<usize>) -> Result<()> {
            let row = u64::from(self.plan.streams) * u64::from(self.plan.spec.hidden) * 2;
            let skip = (part.start - start) as u64 * row;
            let state = Span { ptr: state.ptr + skip, bytes: state.bytes.checked_sub(skip).context("a tap past the chunk's streams")? };
            for (tap, _) in self.places.taps.iter().enumerate().filter(|(_, t)| **t == stage) {
                let tap = self.pass.tap(state, tap as u32, u32::try_from(part.len())?)?;
                unsafe { self.launch(s, &[tap]) }?;
            }
            Ok(())
        }

        /// Queues the context of the prompt positions `part`, whose taps are in place.
        ///
        /// # Safety
        /// As [`Self::launch`].
        pub unsafe fn context_chunk(&self, s: &CudaStream, part: &Range<usize>) -> Result<()> {
            let (rows, start) = (u32::try_from(part.len())?, u32::try_from(part.start)?);
            let at = self.memory().buffers["context_position"].ptr;
            // SAFETY: the buffer holds the first of the verify rows' positions, a U32.
            unsafe { sys::cuMemsetD32Async(at, start, 1, s.cu_stream()) }.result().context("setting the context's position")?;
            unsafe { self.launch(s, &self.pass.context(rows, start)?) }
        }
    }

    /// `capture_parts` indices of the programs beside the decode step.
    #[derive(Debug, Clone, Copy)]
    pub struct Programs {
        pub step_context: usize,
        /// The round of `drafts` drafts, replayed in batches.
        pub round: usize,
        pub drafts: u32,
        pub sample: bool,
        /// For a plan with several draft counts.
        pub chosen: Option<Chosen>,
    }

    /// The programs of rounds whose draft count the host chooses.
    #[derive(Debug, Clone, Copy)]
    pub struct Chosen {
        /// The first round's block.
        pub first: usize,
        /// By drafts verified: a round after its block, then the next round's block.
        pub rounds: [Option<usize>; crate::plan::MAX_VERIFY_ROWS as usize],
        /// The drafts' confidences on the device, F32.
        pub confidence: Span,
    }

    /// Captures the round and the context of one decode step into `graph`, whose main program is the decode step
    /// ([`DecodeProgram::bind_with_sampling`]) over a memory of [`DecodeMemory::prepare_block_round`].
    ///
    /// # Safety
    /// As [`DecodeGraph::capture`]: `program` and `drafter`'s target match `graph`'s engine and memory.
    pub unsafe fn capture<'a>(graph: &mut DecodeGraph<'a>, program: &DecodeProgram<'_>, drafter: &Drafter<'a>, sample: bool, pdl: bool) -> Result<Programs> {
        let (generated, engine) = drafter.target;
        let target = program.bind_block_round(generated, sample)?;
        let (draft, context, step) = (drafter.draft()?, drafter.round_context()?, drafter.step_context()?);
        let parts = [drafter.part(&draft), Part::Bound(&target), drafter.part(&context)];
        let round = unsafe { graph.capture_parts(engine, &parts, pdl) }.context("capturing the round")?;
        let step_context = unsafe { graph.capture_parts(engine, &[drafter.part(&step)], pdl) }.context("capturing a step's context")?;
        let chosen = match &program.plan.draft_counts[..] {
            [] => None,
            counts => {
                let first = unsafe { graph.capture_parts(engine, &[drafter.part(&draft)], pdl) }.context("capturing the first block")?;
                let mut rounds = [None; crate::plan::MAX_VERIFY_ROWS as usize];
                for &drafts in counts {
                    let (target, context) = (program.bind_block_round_of(generated, sample, drafts)?, drafter.context_of(drafts)?);
                    let parts = [Part::Bound(&target), drafter.part(&context), drafter.part(&draft)];
                    rounds[drafts as usize] = Some(unsafe { graph.capture_parts(engine, &parts, pdl) }.with_context(|| format!("capturing the round of {drafts} drafts"))?);
                }
                Some(Chosen { first, rounds, confidence: drafter.memory().buffers["confidence"] })
            }
        };
        Ok(Programs { step_context, round, drafts: drafter.shape.drafts, sample, chosen })
    }

    /// A prompt both models have taken in ([`prompt`]).
    #[derive(Debug, Clone, Copy)]
    pub struct Prompted {
        /// The first output token.
        pub first: u32,
        pub secs: f64,
    }

    /// Zeroes the arena and writes the round's tables for `stop_tokens` and the header, for a prompt of `prompt` tokens.
    pub fn set_up(
        graph: &mut DecodeGraph<'_>, program: &DecodeProgram<'_>, memory: &DecodeMemory, checkpoint: &Checkpoint, prompt: usize,
        sampled: Option<Sampled>, stop_tokens: &[u32],
    ) -> Result<()> {
        graph.zero_arena()?;
        round::write_round_tables(graph, program, memory, checkpoint, stop_tokens)?;
        graph.write_header("position", &0u32.to_le_bytes())?;
        if let Some(s) = sampled {
            // The prompt's last step samples the first token; forced steps leave the RNG offset at 0.
            graph.write_header("temperature", &s.temperature.to_le_bytes())?;
            graph.write_header("seed", &s.seed.to_le_bytes())?;
            graph.write_header("sample_start", &u32::try_from(prompt - 1)?.to_le_bytes())?;
        }
        Ok(())
    }

    /// Takes `prompt` in as chunks, its last `window` positions also into the drafter's cache. `watch` is called behind
    /// each stage of each chunk, as in [`ChunkRunner::ingest_staged`]. `s` is the runner's stream, and the runner copies its
    /// PLE rows on the device ([`ChunkRunner::read_rows_on_device`]).
    ///
    /// # Safety
    /// As [`ChunkRunner::ingest_staged`], and nothing else may use the drafter's memory until the queued work is done.
    pub unsafe fn ingest(
        runner: &mut ChunkRunner<'_>, s: &CudaStream, drafter: &Drafter<'_>, prompt: &[u32],
        mut watch: impl FnMut(&Range<usize>, Stage, &ChunkBuffers<'_>) -> Result<()>,
    ) -> Result<()> {
        let window = drafter.plan.longest_context() as usize;
        let gather = |_, _: &mut [u8]| Err(anyhow::anyhow!("the chunks' PLE rows are copied on the device, not gathered on the host"));
        // SAFETY: the caller's. The taps read a mixer's streams right behind it and write the drafter's own memory.
        unsafe {
            runner.ingest_staged(prompt, gather, |range, stage, buffers| {
                let part = window_part(range, prompt.len(), window);
                if !part.is_empty() && drafter.places.taps.contains(&stage) {
                    let mixer = buffers.mixer(stage)?.1;
                    anyhow::ensure!(!mixer.out_tiled, "the drafter taps the streams of {stage:?} by row, and the chunk keeps them in tiles (ChunkPlan::keep_rows)");
                    let streams = mixer.state_out.with_context(|| format!("the drafter taps the streams of {stage:?}, which the chunk does not store (ChunkPlan::keep_rows)"))?;
                    drafter.tap_chunk(s, stage, streams, range.start, &part)?;
                }
                watch(range, stage, buffers)
            }, |_, range| {
                let part = window_part(&range, prompt.len(), window);
                if part.is_empty() { Ok(()) } else { drafter.context_chunk(s, &part) }
            })
        }
    }

    /// Sets up the arena ([`set_up`]) and takes `prompt` in: the target's state, and the last `window` positions in the
    /// drafter's cache. With `chunked` and a chunk plan in `memory` the prompt goes in as chunks, else one target step a
    /// position.
    ///
    /// # Safety
    /// As [`run`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prompt(
        graph: &mut DecodeGraph<'_>, programs: Programs, drafter: &Drafter<'_>, program: &DecodeProgram<'_>, memory: &DecodeMemory, checkpoint: &Checkpoint,
        prompt: &[u32], sampled: Option<Sampled>, stop_tokens: &[u32], chunked: Option<&mut Chunked<'_>>,
    ) -> Result<Prompted> {
        ensure!(!prompt.is_empty(), "need a prompt");
        ensure!(sampled.is_some() == programs.sample, "the round was captured {} sampling", if programs.sample { "with" } else { "without" });
        set_up(graph, program, memory, checkpoint, prompt.len(), sampled, stop_tokens)?;
        let table = &memory.weights().ple_table;
        let hash = PleHash::new(&program.plan.model, checkpoint, table)?;
        let window = drafter.plan.longest_context() as usize;
        let mut ids = Vec::new();
        let (first, secs) = match (chunked, memory.chunk()) {
            (Some(c), Some(chunk)) => {
                let s = c.engine.stream().clone();
                let mut runner = ChunkRunner::new(c.engine, c.generated, program, c.step, memory, graph.device(), chunk)?;
                // The table is resident, so the chunks copy their PLE rows on the device (SHA-1458).
                runner.read_rows_on_device(memory, graph.device(), &hash)?;
                s.synchronize()?;
                drop(c.admission.take());
                let started = std::time::Instant::now();
                // SAFETY: the decode graph is lent to the runner, so nothing else uses its memory, which holds no
                // ingested position.
                unsafe { ingest(&mut runner, &s, drafter, prompt, |_, _, _| Ok(())) }?;
                (runner.token()?, started.elapsed().as_secs_f64())
            }
            (chunked, _) => {
                drop(chunked.and_then(|c| c.admission.take()));
                let mut reader = PleReader::new(PleReader::MAX_DEPTH)?;
                let (_, bytes) = table.gather_size(1)?;
                let mut packed = vec![0u8; usize::try_from(bytes)?];
                let started = std::time::Instant::now();
                for (pos, &token) in prompt.iter().enumerate() {
                    graph.write_header("token", &token.to_le_bytes())?;
                    hash.rows(&prompt[..=pos], &mut ids)?;
                    reader.gather(table, checkpoint, &ids, &mut packed)?;
                    graph.write_ple_rows(&packed)?;
                    unsafe { graph.replay() }.with_context(|| format!("the target's step at {pos}"))?;
                    if pos + window >= prompt.len() {
                        graph.write(context_position(programs.drafts + 1), &u32::try_from(pos)?.to_le_bytes())?;
                        unsafe { graph.replay_also(programs.step_context) }.with_context(|| format!("the drafter's context at {pos}"))?;
                    }
                }
                let first = graph.read(Buffer::Header("token"))?;
                (u32::from_le_bytes(first[..4].try_into()?), started.elapsed().as_secs_f64())
            }
        };
        check_first_token(first, program.plan.model.vocab)?;
        Ok(Prompted { first, secs })
    }

    /// Runs `prompt` and `steps` output tokens in all from a zeroed arena, as [`crate::engine::speculate::run`] does with
    /// the MTP layer: [`prompt`], then rounds ([`finish`]) until the budget or one of `stop_tokens` ends the run.
    ///
    /// # Safety
    /// `graph`, `programs` and `drafter` come from [`capture`] over a memory prepared for `program` with room for
    /// `prompt.len() + steps - 1` committed positions; every prompt token is below the vocabulary; `chunked` names what the
    /// graph was captured from, on the engine's own stream with cudarc's event tracking off.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(
        graph: &mut DecodeGraph<'_>, programs: Programs, drafter: &Drafter<'_>, program: &DecodeProgram<'_>, memory: &DecodeMemory, checkpoint: &Checkpoint,
        prompt: &[u32], steps: usize, sampled: Option<Sampled>, stop_tokens: &[u32], chunked: Option<&mut Chunked<'_>>, chooser: Option<&mut dyn Chooser>,
    ) -> Result<Run> {
        ensure!(steps > 0, "need at least one step");
        // SAFETY: the caller's.
        unsafe {
            let prompted = self::prompt(graph, programs, drafter, program, memory, checkpoint, prompt, sampled, stop_tokens, chunked)?;
            finish(graph, programs, program, prompted, steps, stop_tokens, chooser)
        }
    }

    /// The device's rounds as [`run_chosen_rounds`] drives them.
    struct DeviceChosen<'r, 'g> {
        rounds: DeviceRounds<'r, 'g>,
        programs: Chosen,
    }

    impl DeviceChosen<'_, '_> {
        /// Those of the block's drafts. The buffer has room for as many as any block gives.
        fn confidence(&mut self) -> Result<Vec<f32>> {
            // SAFETY: the graph holds the drafter's memory, and only its stream writes there.
            let b = unsafe { self.rounds.graph.read_span(self.programs.confidence) }.context("reading the drafts' confidences")?;
            let b = b.get(..self.rounds.drafts as usize * 4).with_context(|| format!("{} bytes of confidences for {} drafts", b.len(), self.rounds.drafts))?;
            Ok(b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
        }
    }

    impl ChosenRounds for DeviceChosen<'_, '_> {
        fn first(&mut self) -> Result<Vec<f32>> {
            // SAFETY: `prompt` left the state a block starts from.
            unsafe { self.rounds.graph.replay_also(self.programs.first) }.context("replaying the first block")?;
            self.confidence()
        }

        fn round(&mut self, drafts: u32) -> Result<(Batch, Vec<f32>)> {
            self.rounds.round = self.programs.rounds.get(drafts as usize).copied().flatten().with_context(|| format!("no captured round of {drafts} drafts"))?;
            Ok((self.rounds.batch(1)?, self.confidence()?))
        }

        fn counters(&mut self) -> Result<(Vec<u64>, u64)> { self.rounds.counters() }
    }

    /// The rounds of [`run`] after [`prompt`], with the stop tokens it was given: in batches, or with `chooser` one at a time, each
    /// of the count it picks, which needs a plan with several.
    ///
    /// # Safety
    /// As [`run`], with the arena and the drafter's memory as [`prompt`] left them.
    pub unsafe fn finish(graph: &mut DecodeGraph<'_>, programs: Programs, program: &DecodeProgram<'_>, prompted: Prompted, steps: usize, stop_tokens: &[u32],
                         chooser: Option<&mut dyn Chooser>) -> Result<Run> {
        let Prompted { first, secs } = prompted;
        // A first token that is a stop token ends the run before any round.
        let budget = if stop_tokens.contains(&first) { 0 } else { steps - 1 };
        graph.write_header("remaining", &i32::try_from(budget)?.to_le_bytes())?;
        let started = std::time::Instant::now();
        let (mut rounds, vocab) = (DeviceRounds { graph, round: programs.round, drafts: programs.drafts }, program.plan.model.vocab);
        let outcome = match chooser {
            None => run_rounds(&mut rounds, programs.drafts, budget, vocab, stop_tokens)?,
            Some(chooser) => {
                let mut rounds = DeviceChosen { rounds, programs: programs.chosen.context("the plan has one draft count")? };
                run_chosen_rounds(&mut rounds, chooser, programs.drafts, budget, vocab, stop_tokens)?
            }
        };
        Ok(Run { first, ttft_secs: secs, mtp_secs: None, outcome, decode_secs: started.elapsed().as_secs_f64() })
    }
}

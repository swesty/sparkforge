//! Rounds with a separate block drafter against plain decode (OpenSpec change `draft-with-dflash2-in-generate`), on a
//! target's and a drafter's weights.
//!
//! The reference is plain decode, one step a position, and the drafter a second time on buffers of its own
//! ([`Shadow`]), which the host gives plain decode's tokens, positions and streams. After the prompt and after every round
//! the two drafters must agree bit for bit: the drafts, the tapped rows of the committed positions, and the cache at
//! every committed position in the window. The emitted tokens must be plain decode's.
//!
//! - Random weights never draft what the target would say, so a round that must accept j drafts runs in two
//!   captured parts, and the host overwrites the drafts between them: plain decode's next j tokens, then wrong
//!   ones. Every j from 0 to k is followed by a round captured whole, with the drafter's own drafts.
//! - Whole greedy runs as `generate --drafter` makes them, one to a stop token, and sampled runs that repeat.
//! - With a plan of several draft counts, rounds that change their count ([`changing_rounds`]).
//! - A prompt of two chunks and 5 tokens: the reference cache comes from copies of the chunks' own streams, and both
//!   caches start as NaN, so a position outside the window that is written shows.
use super::drafter::SCORE_ROUNDING;
use super::speculate::{plain_on, plain_on_watched, plain_watched, STEPS};
use super::{Row, TOL};
use crate::codegen::Generated;
use crate::drafter::pass::{Launch, Memory, Pass};
use crate::drafter::reference::{misprojected, misselected, scores, Weights};
use crate::drafter::score_records::{Recorded, Scored};
use crate::drafter::{plan::DrafterPlan, weights::DrafterCheckpoint, BlockShape};
use crate::engine::block_drafter::{self as block, chunked_check_tokens, context_position, every_change, round_check_bytes, window_part, Drafter, Prompted};
use crate::engine::graph::{DecodeGraph, Part};
use crate::engine::{binding::Buffer, chunk::ChunkRunner, memory::DecodeMemory, ple::PleHash, prefill::ChunkPlan, speculate::{Chunked, Sampled}};
use crate::engine::program::{DecodeProgram, Stage};
use crate::input_prefill::Span;
use crate::plan::Plan;
use crate::runtime::Engine;
use crate::speculation::{Chooser, CountRule};
use crate::weights::Checkpoint;
use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{result, sys, CudaSlice, CudaStream, DevicePtr};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Both models, planned, compiled and opened. The target's engine is on its own stream with cudarc's event tracking off.
pub struct Models<'a> {
    pub plan: &'a Plan,
    pub generated: &'a Generated,
    pub engine: &'a Engine,
    pub checkpoint: &'a Checkpoint,
    pub drafter_plan: &'a DrafterPlan,
    pub drafter_generated: &'a Generated,
    pub drafter_engine: &'a Engine,
    pub drafter: &'a DrafterCheckpoint,
    pub shape: BlockShape,
}

fn words(b: &[u8]) -> Vec<u32> { b.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect() }

fn span(s: &CudaStream, b: &CudaSlice<u8>) -> Span { Span { ptr: b.device_ptr(s).0, bytes: b.len() as u64 } }

fn read(s: &CudaStream, at: Span) -> Result<Vec<u8>> {
    let mut out = vec![0u8; usize::try_from(at.bytes)?];
    s.synchronize()?;
    // SAFETY: the span is live device memory of its length, and nothing queued writes it any more.
    unsafe { result::memcpy_dtoh_sync(&mut out, at.ptr) }.context("reading device memory")?;
    Ok(out)
}

/// The drafter on buffers of its own, driven by the host.
struct Shadow<'d, 'a> {
    drafter: &'d Drafter<'a>,
    pass: Pass<'a>,
    s: Arc<CudaStream>,
    shape: BlockShape,
    /// Bytes of one position's streams.
    row: usize,
    _held: Vec<CudaSlice<u8>>,
}

impl<'d, 'a> Shadow<'d, 'a> {
    fn new(m: &Models<'a>, drafter: &'d Drafter<'a>, s: &Arc<CudaStream>, row: usize) -> Result<Self> {
        let held = m.drafter_plan.buffers.iter().map(|b| Ok(s.alloc_zeros::<u8>(usize::try_from(b.bytes)?)?)).collect::<Result<Vec<_>>>()?;
        let buffers: BTreeMap<_, _> = m.drafter_plan.buffers.iter().zip(&held).map(|(b, d)| (b.name, span(s, d))).collect();
        let pass = Pass::new(m.drafter_plan, m.drafter_generated, m.generated, Memory { buffers, ..drafter.memory().clone() })?;
        Ok(Self { drafter, pass, s: s.clone(), shape: m.shape, row, _held: held })
    }

    fn set(&self, name: &str, value: u32) -> Result<()> {
        // SAFETY: the buffer holds a U32 and belongs to this drafter.
        unsafe { sys::cuMemsetD32Async(self.pass.memory().buffers[name].ptr, value, 1, self.s.cu_stream()) }.result().with_context(|| format!("setting {name}"))
    }

    fn launch(&self, launches: &[Launch]) -> Result<()> {
        // SAFETY: only this drafter's memory is written, and only this stream uses it.
        unsafe { self.drafter.launch(&self.s, launches) }
    }

    /// The drafts of a block anchored at `anchor`, the token at `position`.
    fn draft(&self, anchor: u32, position: u32) -> Result<Vec<u32>> {
        self.set("anchor", anchor)?;
        self.set("position", position)?;
        self.launch(&self.pass.draft(self.shape, position)?)?;
        Ok(words(&read(&self.s, self.pass.memory().buffers["drafts"])?)[..self.shape.drafts as usize].to_vec())
    }

    /// Appends the context of `rows` positions from `start` on, whose streams start at `at`, one address a tap.
    fn follow(&self, at: &[u64], start: usize, rows: usize) -> Result<()> {
        let (start, count) = (u32::try_from(start)?, u32::try_from(rows)?);
        let mut launches = at.iter().zip(0..).map(|(&ptr, tap)| self.pass.tap(Span { ptr, bytes: (rows * self.row) as u64 }, tap, count)).collect::<Result<Vec<_>>>()?;
        launches.extend(self.pass.context(count, start)?);
        self.set("context_position", start)?;
        self.launch(&launches)
    }

    /// [`Self::follow`] with the streams plain decode had at those positions.
    fn follow_plain(&self, streams: &[Vec<Vec<u8>>], start: usize, rows: usize) -> Result<()> {
        let taps = streams[0].len();
        let copies = (0..taps).map(|t| Ok(self.s.memcpy_stod(&streams[start..start + rows].iter().flat_map(|p| p[t].iter().copied()).collect::<Vec<u8>>())?)).collect::<Result<Vec<_>>>()?;
        self.follow(&copies.iter().map(|c| span(&self.s, c).ptr).collect::<Vec<_>>(), start, rows)?;
        Ok(self.s.synchronize()?)
    }

    /// The first position of the window before `at` where the checked drafter's cache is not this one's.
    fn cache_differs(&self, p: &DrafterPlan, at: usize) -> Result<Option<usize>> {
        Ok(CacheCopy::read(&self.s, self.drafter.memory())?.differs(&CacheCopy::read(&self.s, self.pass.memory())?, p, at - p.longest_context() as usize..at))
    }

    /// What a round that started at `at` and should have emitted `next` left wrong in `graph` and the checked drafter, once this one
    /// has followed the same rows, and whether another round can go on from there.
    fn round_differs(&self, graph: &mut DecodeGraph<'_>, p: &DrafterPlan, at: usize, next: &[u32]) -> Result<(Vec<String>, bool)> {
        let (mut wrong, end) = (vec![], at + next.len());
        let ring = words(&graph.read(Buffer::Scratch("result_ring"))?);
        if ring[0] as usize != next.len() || ring[1..][..next.len()] != *next { wrong.push(format!("the round emitted {:?}, plain decode {next:?}", &ring[..self.shape.drafts as usize + 2])); }
        let header = [words(&graph.read(Buffer::Header("position"))?)[0], words(&graph.read(Buffer::Header("token"))?)[0]];
        if header != [u32::try_from(end)?, next[next.len() - 1]] { wrong.push(format!("the round left position and token {header:?}")); }
        let committed = next.len() * p.spec.tap_width() as usize * 2;
        let taps = |m: &Memory| -> Result<Vec<u8>> { Ok(read(&self.s, m.buffers["taps"])?[..committed].to_vec()) };
        if taps(self.drafter.memory())? != taps(self.pass.memory())? { wrong.push("the tapped rows differ".into()); }
        if let Some(pos) = self.cache_differs(p, end)? { wrong.push(format!("the cache differs at {pos}")); }
        Ok((wrong, ring[0] as usize == next.len() && header[0] as usize == end))
    }
}

/// What a drafter's cache holds.
struct CacheCopy {
    k: Vec<u8>,
    v: Vec<u8>,
}

impl CacheCopy {
    fn read(s: &CudaStream, m: &Memory) -> Result<Self> { Ok(Self { k: read(s, m.buffers["k_cache"])?, v: read(s, m.buffers["v_cache"])? }) }

    /// Puts the copy back, after all earlier work on the stream.
    fn write(&self, s: &CudaStream, m: &Memory) -> Result<()> {
        for (name, bytes) in [("k_cache", &self.k), ("v_cache", &self.v)] {
            let at = m.buffers[name];
            ensure!(bytes.len() as u64 == at.bytes, "a copy of {} bytes for {name}'s {}", bytes.len(), at.bytes);
            s.synchronize()?;
            // SAFETY: the span is live device memory of the copy's length, and nothing queued uses it any more.
            unsafe { result::memcpy_htod_sync(at.ptr, bytes) }.with_context(|| format!("writing {name}"))?;
        }
        Ok(())
    }

    /// The keys and values of position `pos`, a layer at a time.
    fn at<'c>(&'c self, p: &DrafterPlan, pos: usize) -> impl Iterator<Item = &'c [u8]> {
        let (row, ring) = (p.spec.kv_dim() as usize * 2, p.ring as usize);
        (0..p.spec.layers as usize).flat_map(move |l| [&self.k, &self.v].map(|c| &c[(l * ring + pos % ring) * row..][..row]))
    }

    /// The first position of `range` where the two differ.
    fn differs(&self, other: &Self, p: &DrafterPlan, mut range: std::ops::Range<usize>) -> Option<usize> {
        range.find(|&pos| !self.at(p, pos).eq(other.at(p, pos)))
    }
}

fn row(case: String, wrong: &[String]) -> Row {
    let case = if wrong.is_empty() { case } else { format!("{case}: {}", wrong.join("; ")) };
    Row { kernel: "dflash_round".into(), case, err: if wrong.is_empty() { 0.0 } else { f64::INFINITY }, us: None, gbs: None, covers: vec![], skipped: false }
}

/// Runs the checks of the module comment over `prompt`. Loads both models twice, greedy and sampled.
pub fn block_round(m: &Models<'_>, prompt: &[u32]) -> Result<Vec<Row>> {
    let (p, g, e, ck, dp, k) = (m.plan, m.generated, m.engine, m.checkpoint, m.drafter_plan, m.shape.drafts as usize);
    let (model, window, n) = (&p.model, dp.longest_context() as usize, prompt.len());
    ensure!(n > window && prompt.iter().all(|&t| t < model.vocab), "the check needs a prompt of more than {window} tokens of the vocabulary");
    let per_chunk = p.moe_layer_prefill.as_ref().context("the plan has no MoE-layer prefill")?.tokens as usize;
    let long: Vec<u32> = prompt.iter().copied().cycle().take(chunked_check_tokens(per_chunk, window)).collect();
    // Each forced round emits j + 1 tokens and each whole one at most k + 1, and the last still verifies k + 1 rows.
    let steps = STEPS.max((k + 1) * (k + 2) / 2 + (k + 1) * (k + 1) + k + 2);
    let capacity = u32::try_from((n + steps).max(long.len() + STEPS))?;
    let row_bytes = dp.streams as usize * model.hidden as usize * 2;
    // Layer L's whole output is added by the mixer that starts layer L + 1.
    let tapped: Vec<Stage> = dp.spec.taps.iter().map(|&l| Stage::MixAttention { layer: l + 1 }).collect();
    let program = DecodeProgram::from_resolved_plan(p)?;
    let places = program.drafter_places(dp)?;
    let shape = format!("k {k} from a block of {}", m.shape.rows);
    let mut out = vec![];
    for sample in [false, true] {
        let step = program.bind_with_sampling(g, sample)?;
        let chunk = ChunkPlan::new(&program, &step, u32::try_from(long.len())?)?;
        chunk.require_complete()?;
        let memory = DecodeMemory::prepare_block_round(&program, &program.bind_block_speculation(g, &places, sample)?, ck, capacity, Some(chunk), (m.drafter, dp), m.shape.rows)?;
        // Beside what a run needs, what the greedy checks keep for the comparisons.
        let kept = if sample { 0 } else { round_check_bytes(dp, n + steps - 1, long.len(), row_bytes, memory.arena().bytes()).context("the check's own memory overflows")? };
        let memory = memory.with_overhead(kept)?;
        let admission = memory.admit()?;
        let s = e.stream().clone();
        let device = memory.allocate(&s, ck, &admission).context("loading the target")?;
        let mut graph = unsafe { DecodeGraph::capture(e, s.clone(), &step, &memory, device, true) }.context("capturing the decode step")?;
        let drafter = Drafter::load(&mut graph, &program, (g, e), dp, m.drafter_generated, m.drafter_engine, m.drafter, m.shape)?;
        let programs = unsafe { block::capture(&mut graph, &program, &drafter, sample, true) }?;
        // With a plan of several counts, a run's rounds take them in turn.
        let run = |graph: &mut DecodeGraph<'_>, sampled, stops: &[u32]| -> Result<Vec<u32>> {
            let mut turns = InTurn { counts: &p.draft_counts, round: 0 };
            let chooser = programs.chosen.map(|_| &mut turns as &mut dyn Chooser);
            // SAFETY: the memory has room for the prompt and every output token, all below the vocabulary.
            let r = unsafe { block::run(graph, programs, &drafter, &program, &memory, ck, prompt, STEPS, sampled, stops, None, chooser) }?;
            Ok(std::iter::once(r.first).chain(r.outcome.tokens).collect())
        };
        if sample {
            drop(admission);
            let [a, b, other] = [7, 7, 8].map(|seed| run(&mut graph, Some(Sampled { temperature: 0.7, seed }), &[]));
            let (a, b, other) = (a?, b?, other?);
            let mut wrong = vec![];
            if a != b { wrong.push(format!("seed 7 gave {a:?}, then {b:?}")); }
            if a.len() != STEPS { wrong.push(format!("{} tokens, not {STEPS}", a.len())); }
            out.push(row(format!("{shape}, T 0.7: seed 7 twice (seed 8 {}, not judged)", if a == other { "gives the same" } else { "differs" }), &wrong));
            continue;
        }

        // Plain decode's tokens, and its tapped streams at every position.
        let mut streams: Vec<Vec<Vec<u8>>> = vec![];
        let want = plain_watched(&mut graph, &memory, ck, model, prompt, steps, |graph, _| {
            streams.push(tapped.iter().map(|&t| Ok(graph.read(Buffer::Output(t, "wide"))?[..row_bytes].to_vec())).collect::<Result<_>>()?);
            Ok(())
        })?;

        // The round in two parts, for the host to choose the drafts between them.
        let (target, draft, context) = (program.bind_block_round(g, false)?, drafter.draft()?, drafter.round_context()?);
        let first_part = unsafe { graph.capture_parts(e, &[drafter.part(&draft)], true) }.context("capturing the block")?;
        let rest = unsafe { graph.capture_parts(e, &[Part::Bound(&target), drafter.part(&context)], true) }.context("capturing the round after its block")?;

        // The prompt token by token.
        let shadow = Shadow::new(m, &drafter, &s, row_bytes)?;
        let prompted = unsafe { block::prompt(&mut graph, programs, &drafter, &program, &memory, ck, prompt, None, &[], None) }?;
        for pos in n - window..n {
            shadow.follow_plain(&streams, pos, 1)?;
        }
        let mut wrong = vec![];
        if prompted.first != want[0] { wrong.push(format!("the first token is {}, plain decode's {}", prompted.first, want[0])); }
        if let Some(pos) = shadow.cache_differs(dp, n)? { wrong.push(format!("the cache differs at {pos}")); }
        out.push(row(format!("{shape}: the cache after a {n}-token prompt, one step at a time"), &wrong));

        // Every accepted count, each before a round captured whole.
        graph.write_header("remaining", &1_000_000i32.to_le_bytes())?;
        let (mut at, mut counts) = (n, vec![]);
        for forced in (0..=k).flat_map(|j| [Some(j), None]) {
            // `next[0]` is the pending token's successor.
            let (pending, next) = (want[at - n], &want[at - n + 1..][..k + 1]);
            let own = shadow.draft(pending, u32::try_from(at)?)?;
            let drafts = Buffer::Wide(Stage::Embed, "drafts", k as u32 + 1);
            graph.write(Buffer::Scratch("ring_slot"), &0i32.to_le_bytes())?;
            unsafe { graph.replay_also(if forced.is_some() { first_part } else { programs.round }) }?;
            let made = words(&graph.read(drafts)?)[..k].to_vec();
            let j = forced.unwrap_or_else(|| made.iter().zip(next).take_while(|(a, b)| a == b).count());
            if forced.is_some() {
                let chosen: Vec<u8> = (0..k).map(|i| if i < j { next[i] } else { (next[i] + 1) % model.vocab }).flat_map(u32::to_le_bytes).collect();
                graph.write(drafts, &chosen)?;
                unsafe { graph.replay_also(rest) }?;
            }
            shadow.follow_plain(&streams, at, k + 1)?;
            let mut wrong = vec![];
            if made != own { wrong.push(format!("the block drafted {made:?}, the reference {own:?}")); }
            let (differs, went_on) = shadow.round_differs(&mut graph, dp, at, &next[..=j])?;
            wrong.extend(differs);
            counts.push(j);
            out.push(row(format!("{shape}: a round at {at} {} {j} drafts", if forced.is_some() { "made to accept" } else { "captured whole accepts" }), &wrong));
            // The rounds after a wrong token would only repeat it.
            if !went_on { return Ok(out); }
            at += j + 1;
        }

        // Runs as `generate` makes them.
        let got = run(&mut graph, None, &[])?;
        let wrong = |got: &[u32], want: &[u32]| if got == want { vec![] } else { vec![format!("got {got:?}, plain decode {want:?}")] };
        out.push(row(format!("{shape}, greedy: {STEPS} tokens"), &wrong(&got, &want[..STEPS])));
        let stop = want[5];
        let end = want.iter().position(|&t| t == stop).context("the stop token is in the output")?;
        let got = run(&mut graph, None, &[stop])?;
        out.push(row(format!("{shape}, greedy, to stop token {stop}"), &wrong(&got, &want[..=end])));

        // The prompt in chunks.
        block::set_up(&mut graph, &program, &memory, ck, long.len(), None, &[])?;
        for memory in [drafter.memory(), shadow.pass.memory()] {
            for c in ["k_cache", "v_cache"].map(|name| memory.buffers[name]) {
                // SAFETY: the cache is `bytes` long, and only this stream uses it.
                unsafe { sys::cuMemsetD16Async(c.ptr, 0x7fc0, usize::try_from(c.bytes / 2)?, s.cu_stream()) }.result()?;
            }
        }
        let copies = tapped.iter().map(|_| Ok(s.alloc_zeros::<u8>(long.len() * row_bytes)?)).collect::<Result<Vec<_>>>()?;
        let copies: Vec<(Stage, u64)> = tapped.iter().copied().zip(copies.iter().map(|c| span(&s, c).ptr)).collect();
        let hash = PleHash::new(model, ck, &memory.weights().ple_table)?;
        let mut ranges: Vec<std::ops::Range<usize>> = vec![];
        let started = std::time::Instant::now();
        let first = {
            let mut runner = ChunkRunner::new(e, g, &program, &step, &memory, graph.device(), memory.chunk().context("prepared with a chunk plan")?)?;
            runner.read_rows_on_device(&memory, graph.device(), &hash)?;
            drop(admission);
            // SAFETY: the decode graph is lent to the runner, its memory holds no ingested position, and the copies hold every
            // position's streams.
            unsafe {
                block::ingest(&mut runner, &s, &drafter, &long, |range, stage, buffers| {
                    if ranges.last() != Some(range) { ranges.push(range.clone()); }
                    for (_, copy) in copies.iter().filter(|(t, _)| *t == stage) {
                        let from = buffers.mixer(stage)?.1.state_out.context("a tapped mixer stores its streams")?.ptr;
                        sys::cuMemcpyDtoDAsync_v2(copy + (range.start * row_bytes) as u64, from, range.len() * row_bytes, s.cu_stream()).result()?;
                    }
                    Ok(())
                })
            }?;
            runner.token()?
        };
        let parts: Vec<_> = ranges.iter().map(|r| window_part(r, long.len(), window)).filter(|r| !r.is_empty()).collect();
        for part in &parts {
            shadow.follow(&copies.iter().map(|(_, c)| c + (part.start * row_bytes) as u64).collect::<Vec<_>>(), part.start, part.len())?;
        }
        let (got, reference) = (CacheCopy::read(&s, drafter.memory())?, CacheCopy::read(&s, shadow.pass.memory())?);
        let mut wrong = vec![];
        if parts.len() < 2 { wrong.push(format!("the window lies in one chunk: {parts:?}")); }
        if let Some(pos) = got.differs(&reference, dp, long.len() - window..long.len()) { wrong.push(format!("the cache differs at {pos}")); }
        let is_nan = |v: &[u8]| v.as_chunks::<2>().0.iter().all(|&b| u16::from_le_bytes(b) == 0x7fc0);
        // The rest of the ring, as the positions after the prompt that it is for.
        if let Some(pos) = (long.len()..long.len() + dp.ring as usize - window).find(|&pos| !got.at(dp, pos).all(is_nan)) { wrong.push(format!("the slot of position {pos} was written")); }
        if let Some(pos) = (long.len() - window..long.len()).find(|&pos| got.at(dp, pos).any(is_nan)) { wrong.push(format!("position {pos} was not written")); }
        out.push(row(format!("{shape}: the cache after a {}-token prompt in chunks of {per_chunk}, appended as {parts:?}", long.len()), &wrong));

        let snapshot = graph.read_arena()?;
        let want = plain_on(&mut graph, &memory, ck, model, long.iter().copied().chain([first]).collect(), STEPS)?;
        graph.write_arena(&snapshot)?;
        let r = unsafe { block::finish(&mut graph, programs, &program, Prompted { first, secs: started.elapsed().as_secs_f64() }, STEPS, &[], None) }?;
        let got: Vec<u32> = std::iter::once(r.first).chain(r.outcome.tokens).collect();
        let wrong = if got == want { vec![] } else { vec![format!("got {got:?}, plain decode from the same state {want:?}")] };
        out.push(row(format!("{shape}, greedy after that prompt: {STEPS} tokens"), &wrong));
    }
    Ok(out)
}

/// Takes the counts in turn, whatever the confidences.
struct InTurn<'c> {
    counts: &'c [u32],
    round: usize,
}

impl Chooser for InTurn<'_> {
    fn pick(&mut self, _: &[f32], _: usize) -> u32 { self.counts[self.round % self.counts.len()] }

    fn saw(&mut self, _: u32, _: usize) { self.round += 1; }
}

/// Rounds whose draft count changes, against plain decode, for a plan with several counts (OpenSpec change
/// `choose-draft-count-per-round`, D7): [`every_change`], as [`block_round`] checks a round. The drafts and confidences each
/// graph leaves must be the reference drafter's. The host then overwrites the drafts, and before each pass fills every
/// buffer the passes share with 0xFF bytes, NaN or token -1, so a pass that reads a row it has not written shows. Last, a pass of
/// the narrowest count with the next count's accept kernel, which reads such a row, must fail the same comparison.
pub fn changing_rounds(m: &Models<'_>, prompt: &[u32]) -> Result<Vec<Row>> {
    let (p, dp, counts, n) = (m.plan, m.drafter_plan, &m.plan.draft_counts[..], prompt.len());
    let (window, most) = (dp.longest_context() as usize, m.shape.drafts as usize);
    ensure!(counts.len() > 1 && n > window, "the check needs a plan of several draft counts and a prompt of more than {window} tokens");
    let changes = every_change(counts);
    // The last rounds still verify a whole block of rows past what they commit.
    let steps = changes.iter().map(|&(_, j)| j as usize + 1).sum::<usize>() + 2 * (most + 2);
    let row_bytes = dp.streams as usize * p.model.hidden as usize * 2;
    let tapped: Vec<Stage> = dp.spec.taps.iter().map(|&l| Stage::MixAttention { layer: l + 1 }).collect();
    let mut out = vec![];
    let kept = |memory: &DecodeMemory| round_check_bytes(dp, n + steps, 0, row_bytes, memory.arena().bytes()).unwrap_or(u64::MAX);
    each_prompt(m, &[prompt.to_vec()], steps, n, kept, |_, graph, l, _| {
        let s = graph.stream().clone();
        let programs = l.programs.chosen.context("the plan has one draft count")?;
        let mut streams: Vec<Vec<Vec<u8>>> = vec![];
        let want = plain_watched(graph, l.memory, m.checkpoint, &p.model, prompt, steps, |graph, _| {
            streams.push(tapped.iter().map(|&t| Ok(graph.read(Buffer::Output(t, "wide"))?[..row_bytes].to_vec())).collect::<Result<_>>()?);
            Ok(())
        })?;
        // The planted fault: the accept kernel of the second count behind a pass of the first.
        let mut mixed = l.program.bind_verify_with(m.generated, counts[0] + 1, true)?;
        mixed.extend(l.program.bind_accept(m.generated, counts[1] + 1, false, Buffer::Scratch("round_next"))?);
        mixed.extend(l.program.bind_state_select(m.generated)?);
        // No block after it: the token it leaves is not one.
        let context = l.drafter.context_of(counts[0])?;
        let stale = unsafe { graph.capture_parts(l.models.engine, &[Part::Bound(&mixed), l.drafter.part(&context)], true) }.context("capturing the planted fault")?;

        let shadow = Shadow::new(l.models, l.drafter, &s, row_bytes)?;
        unsafe { block::prompt(graph, l.programs, l.drafter, l.program, l.memory, m.checkpoint, prompt, None, &[], None) }?;
        for pos in n - window..n {
            shadow.follow_plain(&streams, pos, 1)?;
        }
        graph.write_header("remaining", &1_000_000i32.to_le_bytes())?;
        let shared: Vec<Buffer> = l.memory.arena().buffers().filter(|b| matches!(b, Buffer::Wide(..) | Buffer::Scratch("router_logits"))).collect();
        let drafts = Buffer::Wide(Stage::Embed, "drafts", most as u32 + 1);
        ensure!(shared.len() > 1 && shared.contains(&drafts), "the arena names no shared buffers");
        unsafe { graph.replay_also(programs.first) }?;

        // One round of `k` drafts through `program`, the first `j` of them made right. What is wrong, and whether rounds go on.
        let round = |graph: &mut DecodeGraph<'_>, program: usize, k: usize, j: usize, at: usize| -> Result<(Vec<String>, bool)> {
            let (pending, next) = (want[at - n], &want[at - n + 1..][..j + 1]);
            let own = shadow.draft(pending, u32::try_from(at)?)?;
            let made = words(&graph.read(drafts)?)[..most].to_vec();
            let mut wrong = vec![];
            if made != own { wrong.push(format!("the block before drafted {made:?}, the reference {own:?}")); }
            let sure = [l.drafter.memory(), shadow.pass.memory()].map(|m| read(&s, m.buffers["confidence"]));
            let [sure, reference] = sure;
            let (sure, reference) = (&sure?[..most * 4], &reference?[..most * 4]);
            if sure != reference || sure.as_chunks::<4>().0.iter().any(|&c| f32::from_le_bytes(c).is_nan()) { wrong.push("the confidences differ".into()); }
            for &b in &shared {
                let at = graph.span(b)?;
                // SAFETY: the buffer is `bytes` long, and only this stream uses it.
                unsafe { sys::cuMemsetD8Async(at.ptr, 0xff, usize::try_from(at.bytes)?, s.cu_stream()) }.result().with_context(|| format!("filling {b:?}"))?;
            }
            let chosen: Vec<u8> = (0..k).map(|i| if i < j { next[i] } else { (want[at - n + 1 + i] + 1) % p.model.vocab }).flat_map(u32::to_le_bytes).collect();
            graph.write(drafts, &chosen)?;
            graph.write(Buffer::Scratch("ring_slot"), &0i32.to_le_bytes())?;
            unsafe { graph.replay_also(program) }?;
            shadow.follow_plain(&streams, at, k + 1)?;
            let (differs, went_on) = shadow.round_differs(graph, dp, at, next)?;
            wrong.extend(differs);
            Ok((wrong, went_on))
        };
        let (mut at, mut before) = (n, None);
        for &(k, j) in &changes {
            let program = programs.rounds[k as usize].with_context(|| format!("no graph of {k} drafts"))?;
            let (wrong, went_on) = round(graph, program, k as usize, j as usize, at)?;
            let after = before.map_or("first".into(), |(b, i)| format!("after one of {b} that accepted {i}"));
            out.push(row(format!("counts {counts:?}: a round of {k} at {at}, {after}"), &wrong));
            if !went_on { return Ok(()); }
            at += j as usize + 1;
            before = Some((k, j));
        }
        // Every draft right, so the accept kernel goes past the pass's rows.
        let (wrong, _) = round(graph, stale, counts[1] as usize, counts[1] as usize, at)?;
        let missed = if wrong.iter().any(|w| w.starts_with("the round emitted")) { vec![] } else { vec![format!("it went unseen: {wrong:?}")] };
        out.push(row(format!("counts {counts:?}: {} rows accepted as {} drafts must fail", counts[0] + 1, counts[1]), &missed));
        Ok(())
    })?;
    Ok(out)
}

/// How a timed run's rounds are replayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Replay {
    /// The most drafts, in batches.
    Batches,
    /// This many drafts, the host reading each round's result before it replays the next.
    Read(u32),
    /// As many as [`CountRule`] picks from that result.
    Rule,
}

/// A prompt's rounds after one state, all of one kind.
pub struct Timed {
    pub replay: Replay,
    pub equal: bool,
    pub rounds: crate::engine::speculate::Run,
}

/// The same count every round.
struct Always(u32);

impl Chooser for Always {
    fn pick(&mut self, _: &[f32], _: usize) -> u32 { self.0 }

    fn saw(&mut self, _: u32, _: usize) {}
}

/// Times `steps` greedy tokens after each of `prompts` with every one of `kinds` in order, over one load of both models with a plan of
/// several counts. Each starts from a copy of the state the prompt left, the drafter's cache included, and is compared with plain decode
/// from it. A prompt longer than `chunks_from` goes in as chunks.
pub fn time_counts(m: &Models<'_>, prompts: &[Vec<u32>], steps: usize, chunks_from: usize, kinds: &[Replay], mut each: impl FnMut(usize, Vec<Timed>) -> Result<()>) -> Result<()> {
    // Before the minutes a load takes.
    if kinds.contains(&Replay::Rule) { CountRule::for_counts(&m.plan.draft_counts)?; }
    let cache: u64 = m.drafter_plan.buffers.iter().filter(|b| ["k_cache", "v_cache"].contains(&b.name)).map(|b| b.bytes).sum();
    each_prompt(m, prompts, steps, chunks_from, |memory| memory.arena().bytes() + cache, |i, graph, l, prompted| {
        let (state, s) = (graph.read_arena()?, graph.stream().clone());
        // Rounds after a long prompt go around the cache and over its last window.
        let cache = CacheCopy::read(&s, l.drafter.memory())?;
        let plain = plain_on(graph, l.memory, m.checkpoint, &m.plan.model, prompts[i].iter().copied().chain([prompted.first]).collect(), steps)?;
        let timed = kinds.iter().map(|&replay| {
            graph.write_arena(&state)?;
            cache.write(&s, l.drafter.memory())?;
            graph.stream().synchronize()?;
            let (mut always, mut rule) = (Always(0), CountRule::new());
            let chooser: Option<&mut dyn Chooser> = match replay {
                Replay::Batches => None,
                Replay::Read(drafts) => { always.0 = drafts; Some(&mut always) }
                Replay::Rule => Some(&mut rule),
            };
            // SAFETY: the state is the prompt's, and the memory has room for every output token.
            let rounds = unsafe { block::finish(graph, l.programs, l.program, prompted, steps, &[], chooser) }
                .with_context(|| format!("{replay:?} after prompt {i}"))?;
            let equal = std::iter::once(rounds.first).chain(rounds.outcome.tokens.iter().copied()).eq(plain.iter().copied());
            Ok(Timed { replay, equal, rounds })
        }).collect::<Result<_>>()?;
        each(i, timed)
    })
}

/// A prompt's output from plain decode and from rounds.
pub struct Compared {
    pub plain: Vec<u32>,
    /// Plain decode's time for `plain` after its first token.
    pub plain_secs: f64,
    pub rounds: crate::engine::speculate::Run,
}

/// Both models over one load, as [`each_prompt`] gives them.
struct Loaded<'l, 'a> {
    models: &'l Models<'a>,
    programs: block::Programs,
    drafter: &'l Drafter<'a>,
    program: &'l DecodeProgram<'a>,
    memory: &'l DecodeMemory,
}

/// Loads both models once and calls `each` after each of `prompts` has been taken in, for `steps` greedy tokens. A prompt
/// longer than `chunks_from` goes in as chunks. The memory holds exactly the longest prompt and its output. `beside` is what
/// `each` keeps on the host while the models are loaded, in bytes.
fn each_prompt(m: &Models<'_>, prompts: &[Vec<u32>], steps: usize, chunks_from: usize, beside: impl Fn(&DecodeMemory) -> u64,
               mut each: impl for<'g> FnMut(usize, &mut DecodeGraph<'g>, &Loaded<'_, 'g>, Prompted) -> Result<()>) -> Result<()> {
    let (p, g, e, ck, dp) = (m.plan, m.generated, m.engine, m.checkpoint, m.drafter_plan);
    let longest = prompts.iter().map(Vec::len).max().context("no prompts")?;
    ensure!(steps > 0 && prompts.iter().all(|p| !p.is_empty() && p.iter().all(|&t| t < m.plan.model.vocab)), "every prompt needs tokens of the vocabulary, and a run a step");
    let program = DecodeProgram::from_resolved_plan(p)?;
    let step = program.bind_with_sampling(g, false)?;
    let chunk = if longest > chunks_from { Some(ChunkPlan::new(&program, &step, u32::try_from(longest)?).and_then(|c| c.require_complete().map(|()| c))?) } else { None };
    let bound = program.bind_block_speculation(g, &program.drafter_places(dp)?, false)?;
    let memory = DecodeMemory::prepare_block_round(&program, &bound, ck, u32::try_from(longest + steps - 1)?, chunk, (m.drafter, dp), m.shape.rows)?;
    let beside = beside(&memory);
    let memory = memory.with_overhead(beside)?;
    // Held to the end: every chunked prompt allocates the chunks' memory anew.
    let admission = memory.admit()?;
    let s = e.stream().clone();
    let device = memory.allocate(&s, ck, &admission).context("loading the target")?;
    let mut graph = unsafe { DecodeGraph::capture(e, s, &step, &memory, device, true) }.context("capturing the decode step")?;
    let drafter = Drafter::load(&mut graph, &program, (g, e), dp, m.drafter_generated, m.drafter_engine, m.drafter, m.shape)?;
    let programs = unsafe { block::capture(&mut graph, &program, &drafter, false, true) }?;
    let loaded = Loaded { models: m, programs, drafter: &drafter, program: &program, memory: &memory };
    for (i, prompt) in prompts.iter().enumerate() {
        let mut chunked = Chunked { engine: e, generated: g, step: &step, admission: None };
        let chunked = (prompt.len() > chunks_from).then_some(&mut chunked);
        // SAFETY: the memory has room for the prompt and every output token, all below the vocabulary.
        let prompted = unsafe { block::prompt(&mut graph, programs, &drafter, &program, &memory, ck, prompt, None, &[], chunked) }.with_context(|| format!("prompt {i}"))?;
        each(i, &mut graph, &loaded, prompted)?;
    }
    Ok(())
}

/// Decodes `steps` greedy tokens after each of `prompts` with plain decode and with rounds, over one load of both models
/// ([`each_prompt`]). After a prompt in chunks both decodes start from a copy of the state it left, because two ingests in chunks need
/// not agree bit for bit. A shorter one goes in a token at a time, once for each decode, so plain decode's output, first
/// token included, takes nothing from the rounds. With a plan of several counts [`CountRule`] picks each round's, or if the plan
/// lacks one of its counts, they take turns. The longest prompt's last rounds verify rows past the last committed
/// position. `each` gets the results as they come.
pub fn compare_runs(m: &Models<'_>, prompts: &[Vec<u32>], steps: usize, chunks_from: usize, mut each: impl FnMut(usize, Compared) -> Result<()>) -> Result<()> {
    let (ck, model) = (m.checkpoint, &m.plan.model);
    // Beside what a run needs, the host's copy of the arena that both decodes start from.
    each_prompt(m, prompts, steps, chunks_from, |memory| memory.arena().bytes(), |i, graph, l, prompted| {
        let prompt = &prompts[i];
        let (mut rule, mut turns) = (CountRule::for_counts(&m.plan.draft_counts).ok(), InTurn { counts: &m.plan.draft_counts, round: 0 });
        let chooser = l.programs.chosen.map(|_| rule.as_mut().map_or(&mut turns as &mut dyn Chooser, |r| r));
        let rounds = |graph: &mut DecodeGraph<'_>| unsafe { block::finish(graph, l.programs, l.program, prompted, steps, &[], chooser) }.with_context(|| format!("the rounds after prompt {i}"));
        if prompt.len() > chunks_from {
            let state = graph.read_arena()?;
            let started = std::time::Instant::now();
            let plain = plain_on(graph, l.memory, ck, model, prompt.iter().copied().chain([prompted.first]).collect(), steps)?;
            let plain_secs = started.elapsed().as_secs_f64();
            graph.write_arena(&state)?;
            return each(i, Compared { plain, plain_secs, rounds: rounds(graph)? });
        }
        let rounds = rounds(graph)?;
        let mut started = None;
        let plain = plain_watched(graph, l.memory, ck, model, prompt, steps, |graph, pos| {
            if pos + 1 == prompt.len() {
                // Waits for the step, so the clock starts with the first token out.
                graph.read(Buffer::Header("token"))?;
                started = Some(std::time::Instant::now());
            }
            Ok(())
        })?;
        let plain_secs = started.context("the prompt had no last step")?.elapsed().as_secs_f64();
        each(i, Compared { plain, plain_secs, rounds })
    })
}

/// Decodes `steps` greedy tokens after each of `prompts` with plain decode, over one load of both models ([`each_prompt`]), and
/// runs the drafter's block from every pending token (OpenSpec change `record-draft-scores`). The scores are the CPU
/// reference's from the candidates, logits and hidden states the block left on the device. Each draft must be the choice they
/// give, and each hidden row the projection of its own position's row of the block's output. Every step's context goes to the drafter's cache, as after a round.
pub fn record_scores(m: &Models<'_>, prompts: &[Vec<u32>], steps: usize, chunks_from: usize, mut each: impl FnMut(usize, Recorded) -> Result<()>) -> Result<()> {
    let spec = &m.drafter_plan.spec;
    let tables = |name: &str| ["predecessors", "successors", "selector_hidden"].contains(&name);
    let beside = m.drafter.layout.iter().filter(|p| tables(&p.name)).map(|p| p.bytes()).sum();
    let mut weights = None;
    each_prompt(m, prompts, steps, chunks_from, |_| beside, |i, graph, l, prompted| {
        if weights.is_none() { weights = Some(Weights::read_only(m.drafter, tables)?); }
        let weights = weights.as_ref().context("just read")?;
        let (before, after, projection) = (weights.get("predecessors")?, weights.get("successors")?, weights.get("selector_hidden")?);
        let (s, block, context, n) = (graph.stream().clone(), l.drafter.draft()?, l.drafter.step_context_as_a_round()?, prompts[i].len());
        let (count, k, h) = (m.shape.drafts as usize, spec.top_k as usize, spec.hidden as usize);
        let held = |name: &str, len: usize| -> Result<Vec<u8>> { Ok(read(&s, l.drafter.memory().buffers[name])?[..len].to_vec()) };
        let bf16 = |name: &str, len: usize| -> Result<Vec<u16>> { Ok(held(name, len * 2)?.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect()) };
        let mut blocks = vec![];
        let output = plain_on_watched(graph, l.memory, m.checkpoint, &m.plan.model, prompts[i].iter().copied().chain([prompted.first]).collect(), steps, |graph, pending, pos| {
            if pos > n {
                graph.write(context_position(m.shape.drafts + 1), &u32::try_from(pos - 1)?.to_le_bytes())?;
                // SAFETY: this stream alone uses the models' memory, and the step's streams are still in place.
                unsafe { l.drafter.launch(&s, &context) }.with_context(|| format!("the drafter's context at {}", pos - 1))?;
            }
            // SAFETY: as above, and the header holds the pending token and its position.
            unsafe { l.drafter.launch(&s, &block) }.with_context(|| format!("the block at {pos}"))?;
            let (ids, logits) = (words(&held("candidate_ids", count * k * 4)?), words(&held("candidate_logits", count * k * 4)?));
            let candidates: Vec<Vec<(u32, f32)>> = ids.chunks(k).zip(logits.chunks(k)).map(|(i, l)| i.iter().zip(l).map(|(&i, &l)| (i, f32::from_bits(l))).collect()).collect();
            let hidden = bf16("selector_hidden", count * spec.selector_rank as usize)?;
            let drafts = words(&held("drafts", count * 4)?);
            if let Some(d) = misselected(spec, &candidates, &hidden, before, after, pending, &drafts, SCORE_ROUNDING) {
                bail!("prompt {i}, position {pos}: draft {} is not the choice its scores give", d + 1);
            }
            // The block's first row is the pending token's; draft d comes from row d + 1.
            if let Some(d) = misprojected(spec, projection, &bf16("normed", (count + 1) * h)?[h..], &hidden, TOL) {
                bail!("prompt {i}, position {pos}: the scores of draft {} come from another row's hidden states", d + 1);
            }
            let ranked = scores(spec, &candidates, &hidden, before, after, pending, &drafts);
            blocks.push(Scored::new(drafts, ranked).with_context(|| format!("prompt {i}, position {pos}: a draft is no candidate"))?);
            Ok(())
        })?;
        each(i, Recorded::new(output, blocks))
    })
}

/// Records `prompt` ([`record_scores`]), then takes it in again, one step a position, and runs rounds one at a time: each must draft
/// what was recorded at its position and emit the drafts recorded as agreed. What differs, and the rounds compared.
pub fn recorded_drafts_are_the_rounds(m: &Models<'_>, prompt: &[u32], steps: usize) -> Result<(Vec<String>, usize)> {
    let prompts = [prompt.to_vec()];
    let mut recorded = None;
    record_scores(m, &prompts, steps, prompt.len(), |_, r| { recorded = Some(r); Ok(()) })?;
    let recorded = recorded.context("nothing was recorded")?;
    let (n, k) = (prompt.len(), m.shape.drafts as usize);
    let (mut wrong, mut rounds) = (vec![], 0);
    each_prompt(m, &prompts, steps, prompt.len(), |_| 0, |_, graph, l, prompted| {
        if prompted.first != recorded.output[0] { wrong.push(format!("the first token is {}, recorded {}", prompted.first, recorded.output[0])); }
        graph.write_header("remaining", &i32::try_from(steps - 1)?.to_le_bytes())?;
        let mut at = 0;
        while at + 1 < steps && wrong.is_empty() {
            graph.write(Buffer::Scratch("ring_slot"), &0i32.to_le_bytes())?;
            unsafe { graph.replay_also(l.programs.round) }?;
            let drafts = words(&graph.read(Buffer::Wide(Stage::Embed, "drafts", k as u32 + 1))?)[..k].to_vec();
            let ring = words(&graph.read(Buffer::Scratch("result_ring"))?);
            let emitted = ring[1..].get(..ring[0] as usize).with_context(|| format!("the round at {} emitted {} tokens", n + at, ring[0]))?;
            if let Some(d) = recorded.differs(at, &drafts, emitted) { wrong.push(format!("the round at {} {d}", n + at)); }
            at += emitted.len().max(1);
            rounds += 1;
        }
        Ok(())
    })?;
    Ok((wrong, rounds))
}

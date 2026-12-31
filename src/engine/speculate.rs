//! A whole speculative run over one arena (OpenSpec change `add-mtp-speculative-decoding`, tasks
//! 5.3 and 5.5; designs D1, D7 and D8): the prompt, the MTP prefill over it
//! ([`super::mtp_blocks`] after chunks, [`super::mtp_prefill`] otherwise), the first round's inputs, then rounds in batches with the result ring
//! read once per batch ([`crate::speculation::run_rounds`]). The prompt goes in as chunks with every
//! position's final streams kept for the MTP prefill ([`ChunkRunner::ingest_streams`]) when the
//! memory has a chunk plan, else one target step per position with the MTP prefill beside it.
//!
//! One graph holds every program: the decode step (the main capture), the MTP load, the MTP
//! prefill at 8 rows and at one, and the round.
use super::binding::{BoundDecode, Buffer};
use super::chunk::{ChunkRunner, StreamsOut};
use super::graph::DecodeGraph;
use super::memory::{DecodeMemory, DeviceMemory};
use super::mtp_blocks::MtpBlocks;
use super::mtp_prefill::MtpPrefill;
use super::ple::PleHash;
use super::program::DecodeProgram;
use super::round;
use crate::codegen::Generated;
use crate::load_plan::PleReader;
use crate::runtime::Engine;
use crate::speculation::{run_rounds, Batch, Outcome, Rounds};
use crate::input_prefill::Span;
use crate::weights::{Admission, Checkpoint};
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use std::sync::Arc;

/// `capture_also` indices of the programs beside the decode step.
#[derive(Debug, Clone, Copy)]
pub struct Programs {
    load: usize,
    group: usize,
    single: usize,
    round: usize,
    drafts: u32,
    sample: bool,
}

/// Captures the decode step and every speculative program over `memory` (prepared with
/// `program.bind_speculation(generated, sample, index_share)`).
///
/// # Safety
/// As [`DecodeGraph::capture`]: `program` and `generated` match `engine`'s source and `memory`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn capture<'a>(
    engine: &'a Engine, stream: Arc<CudaStream>, program: &DecodeProgram<'_>, generated: &Generated, memory: &'a DecodeMemory,
    device: DeviceMemory, sample: bool, index_share: bool, pdl: bool,
) -> Result<(DecodeGraph<'a>, Programs)> {
    let drafts = program.plan.mtp.as_ref().context("speculation needs the MTP layer planned (--mtp)")?.drafts;
    let step = program.bind_with_sampling(generated, sample)?;
    let [group, single] = program.bind_mtp_prefill(generated)?;
    let mut graph = unsafe { DecodeGraph::capture(engine, stream, &step, memory, device, pdl) }.context("capturing the decode step")?;
    let mut also = |bound, what: &str| unsafe { graph.capture_also(engine, &bound, pdl) }.with_context(|| format!("capturing {what}"));
    let load = also(program.bind_mtp_load(generated)?, "the MTP load")?;
    let group = also(group, "the MTP prefill at 8 rows")?;
    let single = also(single, "the MTP prefill at one row")?;
    let round = also(program.bind_round(generated, sample, index_share)?, "the round")?;
    Ok((graph, Programs { load, group, single, round, drafts, sample }))
}

/// The device's rounds as [`run_rounds`] drives them.
pub(super) struct DeviceRounds<'r, 'g> {
    pub(super) graph: &'r mut DecodeGraph<'g>,
    pub(super) round: usize,
    pub(super) drafts: u32,
}

impl Rounds for DeviceRounds<'_, '_> {
    fn batch(&mut self, rounds: u32) -> Result<Batch> {
        ensure!(rounds <= round::ROUND_BATCH, "a batch of {rounds} rounds is past the ring's {} slots", round::ROUND_BATCH);
        self.graph.write(Buffer::Scratch("ring_slot"), &0i32.to_le_bytes())?;
        for _ in 0..rounds {
            // `run` set up the first round's state; each round leaves the next one's, and the
            // accept kernel keeps every position inside the arena's provisional room.
            unsafe { self.graph.replay_also(self.round) }.context("replaying a round")?;
        }
        let ints = |b: Vec<u8>| -> Vec<i32> { b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect() };
        let ring = ints(self.graph.read(Buffer::Scratch("result_ring"))?);
        let slots = ints(self.graph.read(Buffer::Scratch("ring_slot"))?)[0];
        let finished = ints(self.graph.read(Buffer::Scratch("finished"))?)[0] != 0;
        Ok(Batch { ring, slots: usize::try_from(slots).with_context(|| format!("ring slot {slots}"))?, finished })
    }

    fn counters(&mut self) -> Result<(Vec<u64>, u64)> {
        let words = |b: Vec<u8>| -> Vec<u64> { b.as_chunks::<8>().0.iter().map(|&c| u64::from_le_bytes(c)).collect() };
        let accepted = words(self.graph.read(Buffer::Scratch("accept_counters"))?);
        let rounds = words(self.graph.read(Buffer::Scratch("rounds"))?)[0];
        Ok((accepted[..self.drafts as usize].to_vec(), rounds))
    }
}

/// A run's results: the prefill's first token and its time, and the rounds after it.
#[derive(Debug, Clone)]
pub struct Run {
    pub first: u32,
    /// From the prompt's first token to the first round's inputs: the target's prompt and the MTP
    /// prefill, which with chunks runs after it (`mtp_secs`) and token by token beside it.
    pub ttft_secs: f64,
    /// With chunks, the part of `ttft_secs` the MTP prefill took after the target's prompt.
    pub mtp_secs: Option<f64>,
    pub outcome: Outcome,
    pub decode_secs: f64,
}

/// Sampling for a run: temperature T > 0 and the Philox seed.
#[derive(Debug, Clone, Copy)]
pub struct Sampled {
    pub temperature: f64,
    pub seed: u64,
}

/// What prompt chunks need beside the decode graph (task 5.5): the engine and source the graph was
/// captured from, the decode step's bindings ([`DecodeProgram::bind_with_sampling`], the graph's
/// main capture), and the admission the memory was allocated under, which is let go once the
/// chunk's own memory is allocated.
pub struct Chunked<'c> {
    pub engine: &'c Engine,
    pub generated: &'c Generated,
    pub step: &'c BoundDecode<'c>,
    pub admission: Option<Admission>,
}

/// The buffers [`ChunkRunner::ingest_streams`] writes a prompt's final streams into.
struct Streams {
    _buffers: [CudaSlice<u8>; 3],
    out: StreamsOut,
}

impl Streams {
    fn new(stream: &Arc<CudaStream>, program: &DecodeProgram<'_>, memory: &DecodeMemory, prompt: usize) -> Result<Self> {
        let chunk = memory.chunk().context("the prompt's final streams need a chunk plan")?;
        let sizes = StreamsOut::sizes(program, chunk, u32::try_from(prompt)?)?;
        let buffers = sizes.map(|b| stream.alloc_zeros::<u8>(b as usize));
        let [a, b, c] = buffers;
        let buffers = [a?, b?, c?];
        let span = |b: &CudaSlice<u8>| Span { ptr: b.device_ptr(stream).0, bytes: b.len() as u64 };
        let out = StreamsOut { streams: span(&buffers[0]), injections: span(&buffers[1]), normalized: span(&buffers[2]) };
        Ok(Self { _buffers: buffers, out })
    }
}

/// A prompt the target has taken in ([`prompt`]): its first output token, and what the rest of the
/// run needs.
pub struct Prompted<'a> {
    pub first: u32,
    /// The target's prompt: with chunks the target alone, token by token with the MTP prefill beside it.
    pub target_secs: f64,
    prefill: MtpPrefill,
    /// With chunks, every position's final streams, which the MTP prefill reads in [`mtp_prefill`].
    streams: Option<Streams>,
    /// The stop tokens [`prompt`] wrote to the round's tables, which [`finish`] also checks the
    /// rounds against: one list for the device and the host.
    stop_tokens: Vec<u32>,
    /// With chunks and a block plan, the MTP prefill's blocks, and the prompt they run over.
    blocks: Option<(MtpBlocks<'a>, Vec<u32>)>,
}

impl Prompted<'_> {
    /// Whether the MTP prefill runs in blocks.
    pub fn has_blocks(&self) -> bool {
        self.blocks.is_some()
    }
}

/// The first part of [`run`]: sets up the arena (zeroed, the MTP norms widened, the round's tables
/// for `stop_tokens`, the header) and takes `prompt` in. With `chunked` and a chunk plan in `memory`
/// ([`DecodeMemory::prepare_round_chunked`]) the prompt goes in as chunks and the MTP layer has not
/// run yet; otherwise one target step per position with the MTP prefill beside it.
///
/// # Safety
/// As [`run`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn prompt<'c>(
    graph: &mut DecodeGraph<'_>, programs: Programs, program: &DecodeProgram<'c>, memory: &DecodeMemory, checkpoint: &Checkpoint,
    prompt: &[u32], sampled: Option<Sampled>, stop_tokens: &[u32], chunked: Option<&mut Chunked<'c>>,
) -> Result<Prompted<'c>> {
    ensure!(!prompt.is_empty(), "need a prompt");
    ensure!(sampled.is_some() == programs.sample, "the round was captured {} sampling", if programs.sample { "with" } else { "without" });
    let m = &program.plan.model;
    graph.zero_arena()?;
    unsafe { graph.replay_also(programs.load) }.context("widening the MTP norms")?;
    round::write_round_tables(graph, program, memory, checkpoint, stop_tokens)?;
    graph.write_header("position", &0u32.to_le_bytes())?;
    if let Some(s) = sampled {
        // The prompt's last step samples the first token; forced steps leave the RNG offset at 0.
        graph.write_header("temperature", &s.temperature.to_le_bytes())?;
        graph.write_header("seed", &s.seed.to_le_bytes())?;
        graph.write_header("sample_start", &u32::try_from(prompt.len() - 1)?.to_le_bytes())?;
    }
    let table = &memory.weights().ple_table;
    let hash = PleHash::new(m, checkpoint, table)?;
    let prefill = MtpPrefill::new(program, programs.group, programs.single, prompt, true)?;
    let mut ids = Vec::new();
    match (chunked, memory.chunk()) {
        (Some(c), Some(chunk)) => {
            let streams = Streams::new(c.engine.stream(), program, memory, prompt.len())?;
            let blocks = MtpBlocks::new(c.engine, c.generated, program, memory, graph.device())?.map(|b| (b, prompt.to_vec()));
            let mut runner = ChunkRunner::new(c.engine, c.generated, program, c.step, memory, graph.device(), chunk)?;
            // The table is resident, so the chunks copy their PLE rows on the device (SHA-1458).
            runner.read_rows_on_device(memory, graph.device(), &hash)?;
            c.engine.stream().synchronize()?;
            drop(c.admission.take());
            let started = std::time::Instant::now();
            // SAFETY: the decode graph is lent to the runner, so nothing else uses its memory, which
            // holds no ingested position; `streams` holds the whole prompt's rows.
            unsafe {
                runner.ingest_streams(prompt, |_, _| Err(anyhow::anyhow!("the chunks' PLE rows are copied on the device, not gathered on the host")), &streams.out)
            }?;
            let first = runner.token()?;
            Ok(Prompted { first, target_secs: started.elapsed().as_secs_f64(), prefill, streams: Some(streams), stop_tokens: stop_tokens.to_vec(), blocks })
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
                unsafe {
                    graph.replay().with_context(|| format!("the target's step at {pos}"))?;
                    prefill.after_step(graph, pos)?;
                }
            }
            let first = graph.read(Buffer::Header("token"))?;
            let first = u32::from_le_bytes(first[..4].try_into()?);
            Ok(Prompted { first, target_secs: started.elapsed().as_secs_f64(), prefill, streams: None, stop_tokens: stop_tokens.to_vec(), blocks: None })
        }
    }
}

/// How [`mtp_prefill`] runs over the prompt's positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpPrefillBy {
    /// In blocks ([`super::mtp_blocks`]) when the plan has them, else in groups.
    Blocks,
    /// In groups of 8 and single rows ([`MtpPrefill::from_streams`]).
    Groups,
    /// One row at a time, the reference of `verify`.
    Rows,
}

/// The MTP prefill after a chunked prompt, from its final streams, once it is done on the device. A
/// token-by-token prompt already has it.
///
/// # Safety
/// As [`finish`].
pub unsafe fn mtp_prefill(graph: &mut DecodeGraph<'_>, prompted: &Prompted<'_>, by: MtpPrefillBy) -> Result<()> {
    let Some(streams) = &prompted.streams else { return Ok(()) };
    let at = streams.out.streams.ptr;
    // SAFETY: the queued chunks wrote every row of `streams`, which `prompted` keeps past the read below.
    match prompted.blocks.as_ref().filter(|_| by == MtpPrefillBy::Blocks) {
        Some((b, prompt)) => unsafe { b.run(prompt, at) }?,
        None => unsafe { prompted.prefill.from_streams(graph, at, by == MtpPrefillBy::Rows) }?,
    }
    graph.read(Buffer::Header("token")).map(drop)
}

/// The rest of [`run`] after [`prompt`]: with chunks the MTP prefill from the prompt's final
/// streams, then [`rounds`]. The arena must hold what [`prompt`] left (or a copy of it,
/// [`DecodeGraph::write_arena`]).
///
/// # Safety
/// As [`run`], with `prompted` from [`prompt`] on the same graph, programs and memory.
pub unsafe fn finish(
    graph: &mut DecodeGraph<'_>, programs: Programs, program: &DecodeProgram<'_>, prompted: Prompted<'_>, steps: usize,
) -> Result<Run> {
    ensure!(steps > 0, "need at least one step");
    // Timed from its own start: a caller may do other work between `prompt` and `finish` (the
    // verify check decodes a reference from a copy of the arena there).
    let started = std::time::Instant::now();
    // SAFETY: the caller's.
    unsafe { mtp_prefill(graph, &prompted, MtpPrefillBy::Blocks) }?;
    let mtp_secs = prompted.streams.is_some().then(|| started.elapsed().as_secs_f64());
    // The target's prompt and the MTP prefill after it, without what ran between them.
    let ttft_secs = prompted.target_secs + mtp_secs.unwrap_or(0.0);
    // SAFETY: the caller's.
    let (outcome, decode_secs) = unsafe { rounds(graph, programs, program, &prompted, steps) }?;
    Ok(Run { first: prompted.first, ttft_secs, mtp_secs, outcome, decode_secs })
}

/// The first round's inputs, then rounds until `steps` output tokens in all or one of the
/// prompt's stop tokens, and the rounds' seconds. The arena must hold the prompt and the MTP prefill over it.
///
/// # Safety
/// As [`finish`].
pub unsafe fn rounds(
    graph: &mut DecodeGraph<'_>, programs: Programs, program: &DecodeProgram<'_>, prompted: &Prompted<'_>, steps: usize,
) -> Result<(Outcome, f64)> {
    ensure!(steps > 0, "need at least one step");
    crate::speculation::check_first_token(prompted.first, program.plan.model.vocab)?;
    let stop_tokens = &prompted.stop_tokens[..];
    let streams_at = prompted.streams.as_ref().map(|s| s.out.streams.ptr);
    // A first token that is a stop token ends the run before any round.
    let budget = if stop_tokens.contains(&prompted.first) { 0 } else { steps - 1 };
    // SAFETY: `streams` holds the prompt's rows and lives to the end of the run.
    unsafe { prompted.prefill.first_round_from(graph, streams_at) }?;
    graph.write_header("remaining", &i32::try_from(budget)?.to_le_bytes())?;
    let t1 = std::time::Instant::now();
    let outcome = run_rounds(&mut DeviceRounds { graph, round: programs.round, drafts: programs.drafts }, programs.drafts, budget, program.plan.model.vocab, stop_tokens)?;
    Ok((outcome, t1.elapsed().as_secs_f64()))
}

/// Runs `prompt` and `steps` output tokens in all (the first from the prefill, the rest from
/// rounds) from a zeroed arena, stopping early at any of `stop_tokens`: [`prompt`], then [`finish`].
/// With `chunked` and a chunk plan in `memory` ([`DecodeMemory::prepare_round_chunked`]), the
/// prompt goes in as chunks.
///
/// # Safety
/// `graph` and `programs` come from [`capture`] over a memory prepared for `program` with room
/// for `prompt.len() + steps - 1` committed positions; every prompt token is below the vocabulary;
/// `chunked` names what the graph was captured from, on the engine's own stream with cudarc's
/// event tracking off (prompt chunks are captured graphs).
#[allow(clippy::too_many_arguments)]
pub unsafe fn run<'c>(
    graph: &mut DecodeGraph<'_>, programs: Programs, program: &DecodeProgram<'c>, memory: &DecodeMemory, checkpoint: &Checkpoint,
    prompt: &[u32], steps: usize, sampled: Option<Sampled>, stop_tokens: &[u32], chunked: Option<&mut Chunked<'c>>,
) -> Result<Run> {
    ensure!(steps > 0, "need at least one step");
    // SAFETY: the caller's.
    unsafe {
        let prompted = self::prompt(graph, programs, program, memory, checkpoint, prompt, sampled, stop_tokens, chunked)?;
        finish(graph, programs, program, prompted, steps)
    }
}

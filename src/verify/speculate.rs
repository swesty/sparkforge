//! A whole speculative run against plain decode (OpenSpec change `add-mtp-speculative-decoding`,
//! task 5.3; spec speculative-decoding), on a checkpoint's weights, through
//! [`crate::engine::speculate::run`] as `generate --mtp` runs it.
//!
//! The reference is plain decode in the same arena: one step per prompt position with the token
//! forced, then one step per output token on its own argmax, each with its PLE rows gathered on
//! the host. Then:
//! - greedy, with index sharing on and off: the speculative run's output must equal plain
//!   decode's token for token, every round emitting 1..=k + 1 tokens and none replayed past the
//!   budget;
//! - a stop token (plain decode's sixth output token): the run must emit through its first
//!   occurrence and stop;
//! - sampled at T 0.7: two runs with seed 7 give the same output. Seed 8's output is reported
//!   but not judged: two seeds may draw the same tokens from a peaked distribution, and the
//!   sampler's use of the seed is checked against its reference by `verify`'s `accept_sampled` and
//!   temperature sampler rows.
//!
//! On random weights the MTP layer's drafts are rejected, so every round emits one token; the
//! accepted-draft paths are the real checkpoint's (tasks 6.1, 6.2).
//!
//! With the prompt in chunks (task 5.5), over the prompt repeated to two whole chunks and 5 tokens:
//! - every position's final streams from `hc_down_pre_m8` (the short last chunk by row) must equal
//!   decode's final mixer run on that row, bit for bit;
//! - the MTP prefill in blocks (SHA-1433, [`crate::engine::mtp_blocks`]) must leave the MTP layer's
//!   caches as one row at a time does from the same streams, within [`MAX_CACHE`] (FP8 keys and
//!   values within a code step beside it), and the groups of 8 bit for bit; the reference's caches moved by one position must not pass;
//! - from one copy of the arena, up to [`PAIRED_STEPS`] greedy tokens after each of the three prefills must be the same
//!   tokens, so the accepted drafts by position compare without another text's noise (reported; groups must be equal);
//! - greedy, index sharing on: the speculative run after the chunked prompt must equal plain decode
//!   from a copy of the same arena (prompt chunks add with f32 atomics, so two ingests need not
//!   agree bit for bit).
use super::Row;
use crate::codegen::Generated;
use crate::engine::{binding::Buffer, chunk::{ChunkRunner, StreamsOut}, graph::DecodeGraph, memory::DecodeMemory, ple::PleHash,
    prefill::ChunkPlan, program::DecodeProgram, speculate::{self, MtpPrefillBy}};
use crate::input_prefill::Span;
use crate::load_plan::PleReader;
use crate::plan::Plan;
use crate::runtime::Engine;
use crate::speculation::Outcome;
use crate::weights::Checkpoint;
use anyhow::{ensure, Context, Result};

/// Output tokens of each run, the first (from the prefill) included.
const STEPS: usize = 23;

/// The most output tokens that the acceptance after each MTP prefill is counted over, from one arena.
const PAIRED_STEPS: usize = 1024;

/// The MTP layer's caches, by `Buffer::Layer` name, and whether they hold FP8 (else BF16).
const CACHES: [(&str, bool); 4] = [("qsa_k", true), ("qsa_v", true), ("qsa_raw_ring", false), ("qsa_compressed_keys", false)];

/// The most that any 128 values in a row of a BF16 cache after the blocks may differ from one row at a time's, as a part of
/// their rms or the cache's, whichever is larger. It is the limit of a prompt chunk's first layer
/// (`tests/prefill_chunk.rs`, `MAX_FIRST`), whose inputs are the same to the bit too: only the order
/// of the products' sums differs.
pub const MAX_CACHE: f64 = 0.01;

/// The largest difference of `got` from `want` over 128 values in a row, as [`MAX_CACHE`] takes it.
fn apart(got: &[f32], want: &[f32]) -> f64 {
    let rms = |v: &mut dyn Iterator<Item = f64>, n: usize| (v.map(|x| x * x).sum::<f64>() / n.max(1) as f64).sqrt();
    let used = want.iter().rposition(|&v| v != 0.0).map_or(0, |i| i + 1);
    let whole = rms(&mut want[..used].iter().map(|&v| f64::from(v)), used);
    got.chunks(128).zip(want.chunks(128)).map(|(a, b)| {
        let differ = rms(&mut a.iter().zip(b).map(|(&x, &y)| f64::from(x) - f64::from(y)), a.len());
        let size = whole.max(rms(&mut b.iter().map(|&v| f64::from(v)), b.len()));
        if differ == 0.0 { 0.0 } else { differ / size }
    }).fold(0.0, |m, d| if d.is_nan() { f64::INFINITY } else { m.max(d) })
}

/// How far each value of an FP8 (E4M3) cache is from `want`'s past one code step, as a part of the
/// cache's rms: at most [`MAX_CACHE`] passes. A BF16 value that differs in its last bit can round to
/// the next code, a step of up to an eighth of the value, which alone puts 128 values past
/// [`MAX_CACHE`].
fn past_a_code(got: &[f32], want: &[f32]) -> Vec<f64> {
    let used = want.iter().rposition(|&v| v != 0.0).map_or(0, |i| i + 1);
    let rms = rms(&want[..used]).max(f64::MIN_POSITIVE);
    // 3 mantissa bits; below 2^-6 the codes are 2^-9 apart.
    let step = |v: f32| f64::from(v.abs()).max(2f64.powi(-6)).log2().floor().exp2() / 8.0;
    got.iter().zip(want).map(|(&a, &b)| {
        let past = ((f64::from(a) - f64::from(b)).abs() - step(a).max(step(b))) / rms;
        // A NaN is far from everything.
        if past.is_nan() { f64::INFINITY } else { past }
    }).collect()
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// The indices of `past` ([`past_a_code`]) over the limit.
fn far_codes(past: &[f64]) -> Vec<usize> {
    past.iter().enumerate().filter(|&(_, &x)| x > MAX_CACHE).map(|(i, _)| i).collect()
}

/// The values nearest to the limit or past it, each with the rms of its 128 values as a part of the
/// cache's: chunked prompts differ from run to run, so a pass alone does not show the room left.
fn nearest(got: &[f32], want: &[f32], past: &[f64]) -> String {
    let used = want.iter().rposition(|&v| v != 0.0).map_or(0, |i| i + 1);
    let whole = rms(&want[..used]).max(f64::MIN_POSITIVE);
    let mut order: Vec<usize> = (0..past.len()).filter(|&i| got[i] != want[i]).collect();
    order.sort_by(|&a, &b| past[b].total_cmp(&past[a]));
    order.iter().take(4).map(|&i| {
        let at = i / 128 * 128;
        format!(" [{i}: {} for {}, {:.4} past a code, its 128 at {:.2}]", got[i], want[i], past[i], rms(&want[at..(at + 128).min(want.len())]) / whole)
    }).collect()
}

/// Plain decode in `graph`'s arena: `prompt` forced, then `steps` tokens in all.
fn plain(graph: &mut DecodeGraph<'_>, memory: &DecodeMemory, ck: &Checkpoint, m: &crate::config::ModelSpec, prompt: &[u32], steps: usize) -> Result<Vec<u32>> {
    let table = &memory.weights().ple_table;
    let hash = PleHash::new(m, ck, table)?;
    let mut reader = PleReader::new(PleReader::MAX_DEPTH)?;
    let (count, bytes) = table.gather_size(1)?;
    let (mut ids, mut packed) = (Vec::with_capacity(count), vec![0u8; usize::try_from(bytes)?]);
    graph.zero_arena()?;
    graph.write_header("position", &0u32.to_le_bytes())?;
    let mut history = prompt.to_vec();
    let mut out = vec![];
    for pos in 0..prompt.len() + steps - 1 {
        if pos < prompt.len() {
            graph.write_header("token", &prompt[pos].to_le_bytes())?;
        }
        hash.rows(&history[..=pos], &mut ids)?;
        reader.gather(table, ck, &ids, &mut packed)?;
        graph.write_ple_rows(&packed)?;
        // Every token is the prompt's or the vocabulary-bounded argmax; every position is below the capacity.
        unsafe { graph.replay() }.with_context(|| format!("plain step at {pos}"))?;
        if pos + 1 >= prompt.len() {
            let t = graph.read(Buffer::Header("token"))?;
            let t = u32::from_le_bytes(t[..4].try_into()?);
            out.push(t);
            history.push(t);
        }
    }
    Ok(out)
}

/// Plain decode on from the state the arena holds after a prompt, whose last token's step left
/// `history`'s last token (the first output token) in the header: `steps` output tokens in all.
fn plain_on(graph: &mut DecodeGraph<'_>, memory: &DecodeMemory, ck: &Checkpoint, m: &crate::config::ModelSpec, mut history: Vec<u32>, steps: usize) -> Result<Vec<u32>> {
    let table = &memory.weights().ple_table;
    let hash = PleHash::new(m, ck, table)?;
    let mut reader = PleReader::new(PleReader::MAX_DEPTH)?;
    let (count, bytes) = table.gather_size(1)?;
    let (mut ids, mut packed) = (Vec::with_capacity(count), vec![0u8; usize::try_from(bytes)?]);
    let mut out = vec![*history.last().context("a prompt and its first token")?];
    while out.len() < steps {
        hash.rows(&history, &mut ids)?;
        reader.gather(table, ck, &ids, &mut packed)?;
        graph.write_ple_rows(&packed)?;
        // The header's token is the argmax, and every position is below the capacity.
        unsafe { graph.replay() }.with_context(|| format!("plain step at {}", history.len() - 1))?;
        let t = graph.read(Buffer::Header("token"))?;
        let t = u32::from_le_bytes(t[..4].try_into()?);
        out.push(t);
        history.push(t);
    }
    Ok(out)
}

/// The prompt-chunk rows of the module comment (task 5.5) over the prompt `long`. `e` must launch on its own stream with cudarc's event tracking off, as
/// `generate` sets it up, because prompt chunks are captured graphs.
fn chunked(p: &Plan, g: &Generated, e: &Engine, ck: &Checkpoint, long: &[u32], rows: &mut Vec<Row>) -> Result<()> {
    let m = &p.model;
    let k = p.mtp.as_ref().context("the speculative run check needs the MTP layer planned (--mtp)")?.drafts;
    let program = DecodeProgram::from_resolved_plan(p)?;
    let step = program.bind_with_sampling(g, false)?;
    let per_chunk = p.moe_layer_prefill.as_ref().map_or(0, |l| l.tokens) as usize;
    let skipped = |rows: &mut Vec<Row>, why: String| rows.push(Row {
        kernel: "mtp_generate".into(), case: format!("k {k}, prompt chunks: {why}"), err: 0.0, us: None, gbs: None, covers: vec![], skipped: true,
    });
    let chunk = match ChunkPlan::new(&program, &step, u32::try_from(long.len())?).and_then(|c| c.require_complete().map(|()| c)) {
        Ok(c) if per_chunk > 0 => c,
        Ok(_) => return Ok(skipped(rows, "the plan has no MoE-layer prefill".into())),
        Err(err) => return Ok(skipped(rows, format!("this model's prompt cannot run in chunks: {err:#}"))),
    };
    ensure!(!e.stream().cu_stream().is_null(), "prompt chunks need an engine on its own stream (Engine::on_new_stream)");
    // As many output tokens as the context holds.
    let steps = (p.budget.ctx as usize).saturating_sub(long.len() + k as usize).min(PAIRED_STEPS);
    ensure!(steps >= STEPS, "a {}-token prompt and {STEPS} output tokens need more than the planned context of {}", long.len(), p.budget.ctx);
    let capacity = u32::try_from(long.len() + steps - 1)?;
    let all = program.bind_speculation(g, false, true)?;
    let memory = DecodeMemory::prepare_round_chunked(&program, &all, ck, capacity, chunk, u32::try_from(long.len())?)?;
    let admission = memory.admit()?;
    let stream = e.stream().clone();
    let device = memory.allocate(&stream, ck, &admission).context("loading the weights and the arena")?;
    let (mut graph, programs) = unsafe { speculate::capture(e, stream.clone(), &program, g, &memory, device, false, true, true) }?;
    let chunk = memory.chunk().context("prepared with a chunk plan")?;
    let covers: Vec<String> = {
        let mut v: Vec<String> = all.launches.iter().map(|l| l.kernel.entry.clone()).collect();
        v.extend(["hc_down_pre_m8".to_string()]);
        if p.mtp.as_ref().is_some_and(|m| m.prefill.is_some()) {
            v.extend(["gemm_mtp_fc", "gemm_mtp_qsa_in_proj"].map(String::from));
        }
        v.sort();
        v.dedup();
        v
    };
    let mut row = |case: String, ok: bool| rows.push(Row {
        kernel: "mtp_generate".into(), case, err: if ok { 0.0 } else { f64::INFINITY }, us: None, gbs: None, covers: covers.clone(), skipped: false,
    });

    // The final streams: hc_down_pre_m8 against decode's final mixer, after each chunk.
    let sizes = StreamsOut::sizes(&program, chunk, u32::try_from(long.len())?)?;
    let alloc = |b: u64| stream.alloc_zeros::<u8>(b as usize);
    let (fast, slow) = ([alloc(sizes[0])?, alloc(sizes[1])?, alloc(sizes[2])?], [alloc(sizes[0])?, alloc(sizes[1])?, alloc(sizes[2])?]);
    let out = |b: &[cudarc::driver::CudaSlice<u8>; 3]| {
        use cudarc::driver::DevicePtr;
        let span = |x: &cudarc::driver::CudaSlice<u8>| Span { ptr: x.device_ptr(&stream).0, bytes: x.len() as u64 };
        StreamsOut { streams: span(&b[0]), injections: span(&b[1]), normalized: span(&b[2]) }
    };
    let (fast_out, slow_out) = (out(&fast), out(&slow));
    graph.zero_arena()?;
    graph.write_header("position", &0u32.to_le_bytes())?;
    let table = &memory.weights().ple_table;
    let hash = PleHash::new(m, ck, table)?;
    let mut reader = PleReader::with_threads(PleReader::MAX_DEPTH, PleReader::CHUNK_THREADS)?;
    let mut ids = vec![];
    // How often the chunk callback saw each position: every one exactly once, or rows neither
    // path wrote would compare equal (both buffers start zeroed).
    let mut visits = vec![0u32; long.len()];
    {
        let mut runner = ChunkRunner::new(e, g, &program, &step, &memory, graph.device(), chunk)?;
        drop(admission);
        // SAFETY: the runner has the decode memory to itself, from zero ingested positions; both
        // outputs hold the long prompt's rows.
        unsafe {
            runner.ingest_with(long, |range, packed| {
                hash.chunk_rows(long, range, &mut ids)?;
                reader.gather(table, ck, &ids, packed)
            }, |runner, c| {
                for v in &mut visits[c.clone()] {
                    *v += 1;
                }
                let (start, count) = (u32::try_from(c.start)?, u32::try_from(c.len())?);
                runner.final_streams(start, count, &fast_out)?;
                runner.final_streams_by_row(start, count, &slow_out)
            })
        }?;
        stream.synchronize()?;
    }
    let (a, b) = (stream.memcpy_dtov(&fast[0])?, stream.memcpy_dtov(&slow[0])?);
    // Both sets of prompt buffers are read back: free them before the generation below takes a
    // third set, so the check needs no more memory than the comparison or the run alone.
    drop((fast, slow));
    let stride = a.len() / long.len();
    let at = |x: &[u8], i: usize| x[i * stride..(i + 1) * stride].to_vec();
    let equal = (0..long.len()).filter(|&i| at(&a, i) == at(&b, i)).count();
    // Streams are never all zero, so a zero row is one its path did not write.
    let written = (0..long.len()).filter(|&i| at(&a, i).iter().any(|&x| x != 0) && at(&b, i).iter().any(|&x| x != 0)).count();
    let once = visits.iter().filter(|&&v| v == 1).count();
    let last = (long.len() - 1) % per_chunk + 1;
    row(format!("k {k}, final streams of a {}-token prompt in chunks of {per_chunk}: hc_down_pre_m8 (the last chunk has {last}; under 8 it runs by row) equal to decode's final mixer at {equal} of {n} positions; \
        both written at {written}, each chunked over exactly once at {once}", long.len(), n = long.len()),
        equal == long.len() && written == long.len() && once == long.len());

    // Greedy after the chunked prompt, against plain decode from a copy of the same arena.
    let mut c = speculate::Chunked { engine: e, generated: g, step: &step, admission: None };
    let prompted = unsafe { speculate::prompt(&mut graph, programs, &program, &memory, ck, long, None, &[], Some(&mut c)) }?;
    ensure!(prompted.target_secs >= 0.0, "the prompt took negative time");
    let snapshot = graph.read_arena()?;
    let history: Vec<u32> = long.iter().copied().chain([prompted.first]).collect();
    let want = plain_on(&mut graph, &memory, ck, m, history, STEPS)?;

    // The MTP prefill in blocks, in groups of 8 and by row, from the same streams and arena, each with the
    // drafts of the first round after it.
    let layer = program.mtp_layer();
    let mut prefilled = |by: MtpPrefillBy| -> Result<(Vec<Vec<f32>>, Vec<i32>, f64, Outcome)> {
        graph.write_arena(&snapshot)?;
        graph.read(Buffer::Header("token"))?;
        let t0 = std::time::Instant::now();
        // SAFETY: `prompted` is this graph's, and the arena holds what it left.
        unsafe { speculate::mtp_prefill(&mut graph, &prompted, by) }?;
        let secs = t0.elapsed().as_secs_f64();
        let caches = CACHES.iter().map(|&(name, fp8)| {
            let bytes = graph.read(Buffer::Layer(layer, name))?;
            Ok(if fp8 {
                bytes.iter().map(|&b| crate::mx8::e4m3(b) as f32).collect()
            } else {
                bytes.as_chunks::<2>().0.iter().map(|&b| crate::reference::bf2f(u16::from_le_bytes(b))).collect()
            })
        }).collect::<Result<_>>()?;
        // SAFETY: as above; one output token past the first is one round.
        unsafe { speculate::rounds(&mut graph, programs, &program, &prompted, 2) }?;
        let drafts = graph.read(Buffer::Wide(crate::engine::program::Stage::Embed, "drafts", k + 1))?;
        // The same prefill again, from the same arena, then the run the acceptance is counted over.
        graph.write_arena(&snapshot)?;
        // SAFETY: as above; the memory holds `steps` output tokens.
        let (outcome, _) = unsafe {
            speculate::mtp_prefill(&mut graph, &prompted, by)?;
            speculate::rounds(&mut graph, programs, &program, &prompted, steps)
        }?;
        Ok((caches, drafts.as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b)).take(k as usize).collect(), secs, outcome))
    };
    let accepted = |o: &Outcome| {
        let parts: Vec<String> = o.accepted.iter().map(|&a| format!("{:.3}", a as f64 / o.rounds.max(1) as f64)).collect();
        format!("{} over {} rounds", parts.join(" / "), o.rounds)
    };
    let (by_row, want_drafts, _, want_run) = prefilled(MtpPrefillBy::Rows)?;
    let runs = [(MtpPrefillBy::Groups, true), (MtpPrefillBy::Blocks, prompted.has_blocks())];
    for (by, _) in runs.into_iter().filter(|r| r.1) {
        let (caches, drafts, secs, run) = prefilled(by)?;
        let groups = by == MtpPrefillBy::Groups;
        let mut ok = !groups || drafts == want_drafts;
        let mut text = vec![];
        for ((&(name, fp8), got), want) in CACHES.iter().zip(&caches).zip(&by_row) {
            // One position of K/V, one raw key or one compressed key further: rows of a whole number of 128s.
            let row = if fp8 { m.kv_dim() as usize } else { 128 };
            let mut moved = want.clone();
            moved.rotate_right(row);
            let (near, far) = (apart(got, want), apart(&moved, want));
            let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
            let past = if fp8 { past_a_code(got, want) } else { vec![] };
            let codes = far_codes(&past);
            ok &= if groups { differ == 0 } else if fp8 { codes.is_empty() && far_codes(&past_a_code(&moved, want)).len() > want.len() / 10 } else { near < MAX_CACHE };
            ok &= far > 10.0 * MAX_CACHE;
            let further = if fp8 { format!(", {} by more than a code{}", codes.len(), nearest(got, want, &past)) } else { String::new() };
            text.push(format!("{name} {near:.5} ({differ} of {} values differ{further}; moved one row {far:.3})", want.len()));
        }
        let how = if groups { "groups of 8".to_string() } else { format!("blocks of {}", p.mtp.as_ref().and_then(|x| x.prefill.as_ref()).map_or(0, |x| x.tokens)) };
        row(format!("k {k}, MTP prefill of a {}-token prompt in {how} against one row at a time from the same streams, worst 128 values: {}; first round's drafts {drafts:?} / {want_drafts:?}; {:.1} ms",
            long.len(), text.join(", "), secs * 1e3), ok);
        let same = run.tokens == want_run.tokens;
        row(format!("k {k}, {} greedy tokens from one arena after the MTP prefill of a {}-token prompt in {how} against one row at a time: tokens {}, acceptance by draft position {} / {}",
            run.tokens.len(), long.len(), if same { "equal" } else { "differ" }, accepted(&run), accepted(&want_run)),
            same && (!groups || (run.accepted == want_run.accepted && run.rounds == want_run.rounds)));
    }

    graph.write_arena(&snapshot)?;
    let run = unsafe { speculate::finish(&mut graph, programs, &program, prompted, STEPS) }?;
    let got: Vec<u32> = std::iter::once(run.first).chain(run.outcome.tokens.iter().copied()).collect();
    let o = &run.outcome;
    let ok = got == want && o.replays == o.rounds && run.mtp_secs.is_some();
    row(format!("k {k}, greedy after a {}-token chunked prompt, index sharing on: {} output tokens vs plain decode from the same arena: {}; {} rounds, {} replayed",
        long.len(), got.len(), if got == want { "equal".to_string() } else { format!("differ (got {got:?}, plain {want:?})") }, o.rounds, o.replays), ok);
    Ok(())
}

/// Runs the check in the module comment over `prompt` on `ck`'s weights. Loads the whole model
/// once per (sampling, index sharing), and once more for the prompt chunks.
pub fn speculate(p: &Plan, g: &Generated, e: &Engine, ck: &Checkpoint, prompt: &[u32]) -> Result<Vec<Row>> {
    ensure!(!prompt.is_empty(), "the speculative run check needs a prompt of at least one token");
    let m = &p.model;
    let k = p.mtp.as_ref().context("the speculative run check needs the MTP layer planned (--mtp)")?.drafts;
    ensure!(prompt.iter().all(|&t| t < m.vocab), "a prompt token is past the vocabulary of {}", m.vocab);
    let capacity = u32::try_from(prompt.len() + STEPS - 1)?;
    ensure!(capacity + k < p.budget.ctx, "a {}-token prompt and {STEPS} output tokens need more than the planned context of {}", prompt.len(), p.budget.ctx);
    let program = DecodeProgram::from_resolved_plan(p)?;
    let mut rows = vec![];
    let mut reference: Option<Vec<u32>> = None;
    for (sample, share) in [(false, true), (false, false), (true, true)] {
        let all = program.bind_speculation(g, sample, share)?;
        let memory = DecodeMemory::prepare_round(&program, &all, ck, capacity)?;
        let admission = memory.admit()?;
        let stream = e.ctx().new_stream()?;
        let device = memory.allocate(&stream, ck, &admission).context("loading the weights and the arena")?;
        drop(admission);
        let (mut graph, programs) = unsafe { speculate::capture(e, stream, &program, g, &memory, device, sample, share, true) }?;
        let covers: Vec<String> = {
            let mut v: Vec<String> = all.launches.iter().map(|l| l.kernel.entry.clone()).collect();
            v.sort();
            v.dedup();
            v
        };
        let mut row = |case: String, ok: bool| rows.push(Row {
            kernel: "mtp_generate".into(), case, err: if ok { 0.0 } else { f64::INFINITY }, us: None, gbs: None, covers: covers.clone(), skipped: false,
        });
        let share_s = if share { "on" } else { "off" };
        if !sample {
            let want = match &reference {
                Some(r) => r.clone(),
                None => {
                    let r = plain(&mut graph, &memory, ck, m, prompt, STEPS)?;
                    reference = Some(r.clone());
                    r
                }
            };
            // The prompt and every output token are below the vocabulary and the capacity.
            let run = unsafe { speculate::run(&mut graph, programs, &program, &memory, ck, prompt, STEPS, None, &[], None) }?;
            let got: Vec<u32> = std::iter::once(run.first).chain(run.outcome.tokens.iter().copied()).collect();
            let o = &run.outcome;
            let ok = got == want && o.replays == o.rounds && (o.rounds as usize) < STEPS;
            row(format!("k {k}, greedy, index sharing {share_s}: {} output tokens vs plain decode: {}; {} rounds, {} replayed, acceptance {:?}",
                got.len(), if got == want { "equal".to_string() } else { format!("differ (got {got:?}, plain {want:?})") }, o.rounds, o.replays, o.accepted), ok);
            if share {
                let stop = want[5];
                let end = want.iter().position(|&t| t == stop).expect("the stop token is in the output");
                let run = unsafe { speculate::run(&mut graph, programs, &program, &memory, ck, prompt, STEPS, None, &[stop], None) }?;
                let got: Vec<u32> = std::iter::once(run.first).chain(run.outcome.tokens.iter().copied()).collect();
                row(format!("k {k}, greedy, stop token {stop}: {} tokens, plain decode's first {} through its first {stop}: {}",
                    got.len(), end + 1, if got == want[..=end] { "equal" } else { "differ" }), got == want[..=end]);
            }
        } else {
            let mut outputs = vec![];
            for seed in [7, 7, 8] {
                let sampled = Some(speculate::Sampled { temperature: 0.7, seed });
                let run = unsafe { speculate::run(&mut graph, programs, &program, &memory, ck, prompt, STEPS, sampled, &[], None) }?;
                ensure!(run.outcome.tokens.len() == STEPS - 1, "a sampled run emitted {} tokens, not {}", run.outcome.tokens.len(), STEPS - 1);
                outputs.push(std::iter::once(run.first).chain(run.outcome.tokens).collect::<Vec<u32>>());
            }
            let ok = outputs[0] == outputs[1];
            row(format!("k {k}, T 0.7, index sharing {share_s}: seed 7 twice {} (seed 8 {}, not judged)",
                if outputs[0] == outputs[1] { "identical" } else { "differs" }, if outputs[0] != outputs[2] { "differs" } else { "identical" }), ok);
        }
        drop(graph);
        drop(memory);
    }
    let per_chunk = p.moe_layer_prefill.as_ref().map_or(0, |l| l.tokens) as usize;
    let long: Vec<u32> = prompt.iter().copied().cycle().take(2 * per_chunk + 5).collect();
    chunked(p, g, e, ck, &long, &mut rows)?;
    Ok(rows)
}

/// The prompt-chunk rows of the module comment alone, over `prompt` as it is: what a check of the
/// real checkpoint runs (SHA-1433).
pub fn speculate_chunked(p: &Plan, g: &Generated, e: &Engine, ck: &Checkpoint, prompt: &[u32]) -> Result<Vec<Row>> {
    ensure!(prompt.len() > 1 && prompt.iter().all(|&t| t < p.model.vocab), "the prompt needs two tokens, all below the vocabulary of {}", p.model.vocab);
    let mut rows = vec![];
    chunked(p, g, e, ck, prompt, &mut rows)?;
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_fp8_cache_may_move_by_one_code() {
        let want = [1.0f32, -1.125, 0.5, 2.0, 0.001953125, 0.0];
        assert_eq!(far_codes(&past_a_code(&want, &want)), [0usize; 0]);
        // One code up, down across a power of two, and a small value by less than 1% of the rms.
        assert_eq!(far_codes(&past_a_code(&[1.125, -1.0, 0.46875, 1.875, 0.00390625, 0.0], &want)), [0usize; 0]);
        assert_eq!(far_codes(&past_a_code(&[1.25, -1.125, 0.5, 2.0, 0.001953125, 0.0], &want)), [0]);
        assert_eq!(far_codes(&past_a_code(&[1.0, 1.125, 0.5, f32::NAN, 0.001953125, 0.0], &want)), [1, 3]);
    }
}

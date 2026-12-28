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
//! - sampled at T 0.7: two runs with seed 7 give the same output, and seed 8 a different one.
//!
//! On random weights the MTP layer's drafts are rejected, so every round emits one token; the
//! accepted-draft paths are the real checkpoint's (tasks 6.1, 6.2).
use super::Row;
use crate::codegen::Generated;
use crate::engine::{binding::Buffer, graph::DecodeGraph, memory::DecodeMemory, ple::PleHash, program::DecodeProgram, speculate};
use crate::load_plan::PleReader;
use crate::plan::Plan;
use crate::runtime::Engine;
use crate::weights::Checkpoint;
use anyhow::{ensure, Context, Result};

/// Output tokens of each run, the first (from the prefill) included.
const STEPS: usize = 23;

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

/// Runs the check in the module comment over `prompt` on `ck`'s weights. Loads the whole model
/// once per (sampling, index sharing).
pub fn speculate(p: &Plan, g: &Generated, e: &Engine, ck: &Checkpoint, prompt: &[u32]) -> Result<Vec<Row>> {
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
            let run = unsafe { speculate::run(&mut graph, programs, &program, &memory, ck, prompt, STEPS, None, &[]) }?;
            let got: Vec<u32> = std::iter::once(run.first).chain(run.outcome.tokens.iter().copied()).collect();
            let o = &run.outcome;
            let ok = got == want && o.replays == o.rounds && (o.rounds as usize) < STEPS;
            row(format!("k {k}, greedy, index sharing {share_s}: {} output tokens vs plain decode: {}; {} rounds, {} replayed, acceptance {:?}",
                got.len(), if got == want { "equal".to_string() } else { format!("differ (got {got:?}, plain {want:?})") }, o.rounds, o.replays, o.accepted), ok);
            if share {
                let stop = want[5];
                let end = want.iter().position(|&t| t == stop).expect("the stop token is in the output");
                let run = unsafe { speculate::run(&mut graph, programs, &program, &memory, ck, prompt, STEPS, None, &[stop]) }?;
                let got: Vec<u32> = std::iter::once(run.first).chain(run.outcome.tokens.iter().copied()).collect();
                row(format!("k {k}, greedy, stop token {stop}: {} tokens, plain decode's first {} through its first {stop}: {}",
                    got.len(), end + 1, if got == want[..=end] { "equal" } else { "differ" }), got == want[..=end]);
            }
        } else {
            let mut outputs = vec![];
            for seed in [7, 7, 8] {
                let sampled = Some(speculate::Sampled { temperature: 0.7, seed });
                let run = unsafe { speculate::run(&mut graph, programs, &program, &memory, ck, prompt, STEPS, sampled, &[]) }?;
                ensure!(run.outcome.tokens.len() == STEPS - 1, "a sampled run emitted {} tokens, not {}", run.outcome.tokens.len(), STEPS - 1);
                outputs.push(std::iter::once(run.first).chain(run.outcome.tokens).collect::<Vec<u32>>());
            }
            let ok = outputs[0] == outputs[1] && outputs[0] != outputs[2];
            row(format!("k {k}, T 0.7, index sharing {share_s}: seed 7 twice {}, seed 8 {}",
                if outputs[0] == outputs[1] { "identical" } else { "differs" }, if outputs[0] != outputs[2] { "differs" } else { "identical" }), ok);
        }
        drop(graph);
        drop(memory);
    }
    Ok(rows)
}

//! The MTP prefill and the first round (OpenSpec change `add-mtp-speculative-decoding`, task 5.2;
//! designs D1 and D7), on a checkpoint's weights: the prefill in groups of 8
//! ([`crate::engine::mtp_prefill`]) against per-token MTP passes, in one arena.
//!
//! Each run zeroes the arena, widens the MTP norms, writes the round's tables, then takes the
//! prompt one target step per position, each followed by the MTP prefill's work for that position;
//! then it sets up the first round (B = P - 1, j = 0) and runs one greedy round.
//! - **grouped**: whole groups of 8 at 8 rows, the remainder at one row, each through the MTP layer's
//!   cache writes only (SHA-1433);
//! - **per token**: the whole MTP layer at one row for every position, the reference.
//!
//! After the prompt the MTP layer's caches (its K/V, the indexer's raw ring and compressed keys)
//! must hold the same bytes in both runs, with every position 0..P - 2 written and nothing past
//! it; after the round the result ring, drafts, j and the header must be equal too. The control
//! skips one group: its caches must differ, or the check could not see a missing group.
use super::Row;
use crate::codegen::Generated;
use crate::engine::{binding::Buffer, graph::DecodeGraph, memory::DecodeMemory, mtp_prefill::{grouped_positions, MtpPrefill},
    ple::PleHash, program::{DecodeProgram, Stage}, round};
use crate::load_plan::PleReader;
use crate::plan::{Plan, MTP_PREFILL_ROWS};
use crate::runtime::Engine;
use crate::weights::Checkpoint;
use anyhow::{ensure, Context, Result};

/// The MTP layer's caches the prefill writes, by `Buffer::Layer` name.
const CACHES: [&str; 4] = ["qsa_k", "qsa_v", "qsa_raw_ring", "qsa_compressed_keys"];

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect()
}

struct Run {
    caches: Vec<Vec<u8>>,
    /// Result ring, drafts, j, header position and token after the first round.
    round: Vec<Vec<i32>>,
}

/// Runs the check in the module comment over `prompt` on `ck`'s weights. Loads the whole model.
pub fn mtp_prefill(p: &Plan, g: &Generated, e: &Engine, ck: &Checkpoint, prompt: &[u32]) -> Result<Vec<Row>> {
    let m = &p.model;
    let k = p.mtp.as_ref().context("the MTP prefill check needs the MTP layer planned (--mtp)")?.drafts;
    let n = prompt.len();
    let rows = MTP_PREFILL_ROWS as usize;
    ensure!(n > 2 * rows + 1, "the MTP prefill check needs a prompt of more than {} tokens (two groups and a tail)", 2 * rows + 1);
    ensure!(prompt.iter().all(|&t| t < m.vocab), "a prompt token is past the vocabulary of {}", m.vocab);
    let capacity = u32::try_from(n + k as usize + 2)?;
    ensure!(capacity + k < p.budget.ctx, "a {n}-token prompt and a round need more than the planned context of {}", p.budget.ctx);

    let program = DecodeProgram::from_resolved_plan(p)?;
    let step = program.bind_with_sampling(g, false)?;
    let load = program.bind_mtp_load(g)?;
    let [group, single] = program.bind_mtp_prefill(g)?;
    let round_launches = program.bind_round(g, false, true)?;
    // The reference runs the whole layer, which the prefill's own lists leave after the K/V append.
    let full = program.bind_mtp(g, 1)?;
    let mut all = program.bind_speculation(g, false, true)?;
    all.extend(program.bind_mtp(g, 1)?);
    let covers: Vec<String> = {
        let mut v: Vec<String> = group.launches.iter().map(|l| l.kernel.entry.clone()).collect();
        v.sort();
        v.dedup();
        v
    };
    let memory = DecodeMemory::prepare_round(&program, &all, ck, capacity)?;
    let admission = memory.admit()?;
    let stream = e.ctx().new_stream()?;
    let device = memory.allocate(&stream, ck, &admission).context("loading the weights and the arena")?;
    drop(admission);
    let mut graph = unsafe { DecodeGraph::capture(e, stream, &step, &memory, device, true) }.context("capturing the decode step")?;
    let li = unsafe { graph.capture_also(e, &load, true) }.context("capturing the MTP load")?;
    let gi = unsafe { graph.capture_also(e, &group, true) }.context("capturing the MTP prefill at 8 rows")?;
    let si = unsafe { graph.capture_also(e, &single, true) }.context("capturing the MTP prefill at one row")?;
    let fi = unsafe { graph.capture_also(e, &full, true) }.context("capturing the whole MTP layer at one row")?;
    let ri = unsafe { graph.capture_also(e, &round_launches, true) }.context("capturing the round")?;
    let table = &memory.weights().ple_table;
    let hash = PleHash::new(m, ck, table)?;
    let mut reader = PleReader::new(PleReader::MAX_DEPTH)?;
    let (count, bytes) = table.gather_size(1)?;
    let layer = program.mtp_layer();

    // `skip`: prompt positions whose MTP prefill work is left out (the control).
    let mut run = |grouped: bool, skip: std::ops::Range<usize>| -> Result<Run> {
        let prefill = MtpPrefill::new(&program, gi, if grouped { si } else { fi }, prompt, grouped)?;
        graph.zero_arena()?;
        unsafe { graph.replay_also(li) }.context("widening the MTP norms")?;
        round::write_round_tables(&mut graph, &program, &memory, ck, &[])?;
        graph.write_header("position", &0u32.to_le_bytes())?;
        graph.write_header("remaining", &1_000_000i32.to_le_bytes())?;
        let (mut ids, mut packed) = (Vec::with_capacity(count), vec![0u8; usize::try_from(bytes)?]);
        for pos in 0..n {
            graph.write_header("token", &prompt[pos].to_le_bytes())?;
            hash.rows(&prompt[..=pos], &mut ids)?;
            reader.gather(table, ck, &ids, &mut packed)?;
            graph.write_ple_rows(&packed)?;
            // Every prompt token is below the vocabulary and every position below the capacity.
            unsafe { graph.replay() }.with_context(|| format!("the target's step at {pos}"))?;
            if !skip.contains(&pos) {
                unsafe { prefill.after_step(&mut graph, pos) }?;
            }
        }
        let caches = CACHES.iter().map(|&c| graph.read(Buffer::Layer(layer, c))).collect::<Result<Vec<_>>>()?;
        prefill.first_round(&mut graph)?;
        unsafe { graph.replay_also(ri) }.context("the first round")?;
        let read = |graph: &mut DecodeGraph<'_>, b| -> Result<Vec<i32>> { Ok(i32s(&graph.read(b)?)) };
        let round = vec![
            read(&mut graph, Buffer::Scratch("result_ring"))?,
            read(&mut graph, Buffer::Wide(Stage::Embed, "drafts", k + 1))?,
            read(&mut graph, Buffer::Scratch("accepted"))?,
            read(&mut graph, Buffer::Header("position"))?,
            read(&mut graph, Buffer::Header("token"))?,
        ];
        Ok(Run { caches, round })
    };
    let grouped = run(true, 0..0)?;
    let per_token = run(false, 0..0)?;
    let control = run(true, rows..2 * rows)?;
    drop(graph);
    drop(memory);

    // K/V hold one entry per position of the arena's room (capacity + k + 1): positions 0..n - 2
    // must be written, the rest left zero.
    let room = (capacity + k + 1) as usize;
    let mut notes = vec![];
    for (name, (a, b)) in CACHES.iter().zip(grouped.caches.iter().zip(&per_token.caches)) {
        let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
        if differ != 0 {
            notes.push(format!("{name}: {differ} of {} bytes differ from the per-token passes", a.len()));
        }
    }
    for (i, name) in ["qsa_k", "qsa_v"].iter().enumerate() {
        let c = &grouped.caches[i];
        ensure!(c.len() % room == 0, "{name} of {} bytes is not {room} positions", c.len());
        let per = c.len() / room;
        let written: Vec<bool> = c.chunks(per).map(|e| e.iter().any(|&b| b != 0)).collect();
        if !written[..n - 1].iter().all(|&w| w) || written[n - 1..].iter().any(|&w| w) {
            let first_gap = written.iter().position(|&w| !w).unwrap_or(room);
            notes.push(format!("{name}: positions written {} (want exactly 0..{}), first unwritten {first_gap}",
                written.iter().filter(|&&w| w).count(), n - 1));
        }
    }
    let rounds_equal = grouped.round == per_token.round;
    if !rounds_equal {
        notes.push(format!("the first round differs: ring {:?} / {:?}, drafts {:?} / {:?}",
            &grouped.round[0][..k as usize + 2], &per_token.round[0][..k as usize + 2], grouped.round[1], per_token.round[1]));
    }
    let emitted = grouped.round[0][0];
    if !(1..=k as i32 + 1).contains(&emitted) || grouped.round[3][0] != n as i32 + emitted {
        notes.push(format!("the first round emitted {emitted} tokens and moved the header from {n} to {}", grouped.round[3][0]));
    }
    let control_differ: usize = grouped.caches.iter().zip(&control.caches).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count()).sum();
    if control_differ == 0 {
        notes.push("skipping a group changed no cache byte, so the check cannot see a missing group".into());
    }
    let tail = n - 1 - grouped_positions(n);
    Ok(vec![Row {
        kernel: "mtp_prefill".into(),
        case: format!("{n}-token prompt: MTP positions 0..{} as {} groups of {rows} and {tail} single rows through the cache writes, against {} per-token passes of the whole layer: \
            {} caches {}; first round (B {}, j 0) {}, {emitted} tokens, drafts {:?}; control without group 1: {control_differ} cache bytes differ{}",
            n - 2, grouped_positions(n) / rows, n - 1, CACHES.join(", "),
            if notes.iter().any(|x| x.contains("differ from the per-token")) { "differ" } else { "equal bit for bit" },
            n - 1, if rounds_equal { "equal" } else { "differs" }, &grouped.round[1][..k as usize],
            if notes.is_empty() { String::new() } else { format!("; {}", notes.join("; ")) }),
        err: if notes.is_empty() { 0.0 } else { f64::INFINITY },
        us: None,
        gbs: None,
        covers,
        skipped: false,
    }])
}

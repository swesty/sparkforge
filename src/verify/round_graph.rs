//! The captured speculative round (OpenSpec change `add-mtp-speculative-decoding`, task 5.1;
//! `engine::round`), on a checkpoint's weights: the round captured as one graph and the same
//! launch list as plain kernel launches, from the same arena, must leave the same arena bit for bit
//! (the result ring, the header, j, the committed GDN and PLE state, every cache and buffer).
//!
//! The start is the state the first round sees after a prefill (design D1): the prompt in the token
//! history, its last token y pending at P, j = 0, and the catch-up's inputs at B = P - 1 (y as its
//! row 0 token, bounded random target streams, positions B + i). One captured round runs from there
//! so the compared rounds start from a state every part of the round has written; then two rounds
//! back to back, captured, against two as plain launches from a snapshot of that state. Random
//! weights accept no drafts, so one more round each way starts from the warm-up's end rewritten
//! as if it had accepted fj = k drafts (k - 1 if it did accept k): the history, the catch-up's
//! tokens, the header and the committed state (`state_select` at fj) as the accept kernel and the
//! select leave them, so the row j select reads a row past the warm-up's and draft 2 must run
//! right after row fj's anchor. Every j in 0..=k is valid, so k = 1 is checked the same way.
use crate::codegen::{Generated, ROW_POSITION_BYTES};
use crate::engine::{binding::Buffer, graph::DecodeGraph, memory::DecodeMemory, program::{DecodeProgram, MtpPart, Stage}, round};
use crate::estimate::Row;
use crate::plan::Plan;
use crate::runtime::Engine;
use crate::weights::Checkpoint;
use anyhow::{ensure, Context, Result};

/// Rounds compared, back to back after the warm-up round.
const ROUNDS: usize = 2;

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect()
}

/// Runs the check in the module comment over `prompt` on `ck`'s weights, greedy or sampled at
/// temperature 0.7, with or without index sharing. Loads the whole model.
pub fn round_graph(p: &Plan, g: &Generated, e: &Engine, ck: &Checkpoint, prompt: &[u32], sample: bool, share: bool) -> Result<Vec<Row>> {
    let m = &p.model;
    let h = m.hybrid.as_ref().context("the round needs a hybrid plan")?;
    let k = p.mtp.as_ref().context("the round check needs the MTP layer planned (--mtp)")?.drafts;
    let rows = k + 1;
    let n = prompt.len();
    ensure!(n >= 2, "the round check needs a prompt of at least 2 tokens");
    ensure!(prompt.iter().all(|&t| t < m.vocab), "a prompt token is past the vocabulary of {}", m.vocab);
    let rounds = 1 + ROUNDS;
    let pos = n - 1;
    // Every round emits at most k + 1 tokens, each round's verify rows reach k past its P, and the
    // arena keeps k + 1 provisional positions past the capacity.
    let capacity = u32::try_from(pos + rounds * rows as usize + 1)?;
    ensure!(capacity + rows <= p.budget.ctx, "{rounds} rounds from position {pos} need more than the planned context of {}", p.budget.ctx);

    let program = DecodeProgram::from_resolved_plan(p)?;
    let load = program.bind_mtp_load(g)?;
    let round_launches = program.bind_round(g, sample, share)?;
    let select = program.bind_state_select(g)?;
    let all = program.bind_speculation(g, sample, share)?;
    let memory = DecodeMemory::prepare_round(&program, &all, ck, capacity)?;
    let admission = memory.admit()?;
    let stream = e.ctx().new_stream()?;
    let device = memory.allocate(&stream, ck, &admission).context("loading the weights and the arena")?;
    drop(admission);
    // The main graph is the MTP load (the widened norms), replayed after the arena is zeroed.
    let mut graph = unsafe { DecodeGraph::capture(e, stream, &load, &memory, device, true) }.context("capturing the MTP load")?;
    let ri = unsafe { graph.capture_also(e, &round_launches, true) }.context("capturing the round")?;

    // The first round's state (module comment).
    graph.zero_arena()?;
    unsafe { graph.replay() }.context("widening the MTP norms")?;
    round::write_round_tables(&mut graph, &program, &memory, ck, &[])?;
    let history: Vec<u8> = prompt.iter().flat_map(|&t| (t as i32).to_le_bytes()).collect();
    graph.write(Buffer::Scratch("token_history"), &history)?;
    graph.write_header("position", &u32::try_from(pos)?.to_le_bytes())?;
    graph.write_header("token", &prompt[pos].to_le_bytes())?;
    graph.write_header("remaining", &1_000_000i32.to_le_bytes())?;
    if sample {
        graph.write_header("temperature", &0.7f64.to_le_bytes())?;
        graph.write_header("seed", &7u64.to_le_bytes())?;
    }
    let mut slots = vec![0u8; rows as usize * ROW_POSITION_BYTES as usize];
    for i in 0..rows as usize {
        let at = i * ROW_POSITION_BYTES as usize;
        slots[at..at + 4].copy_from_slice(&i32::try_from(pos - 1 + i)?.to_le_bytes());
    }
    graph.write(Buffer::Wide(Stage::Embed, "positions", rows), &slots)?;
    graph.write(Buffer::Output(Stage::Mtp { part: MtpPart::Input, rows }, "tokens"), &prompt[pos].to_le_bytes())?;
    let mut seed = 0x5eed_0775_0000_0005u64;
    let streams: Vec<u8> = (0..rows as usize * h.hc.streams as usize * m.hidden as usize).flat_map(|_| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let f = (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        ((f.to_bits() >> 16) as u16).to_le_bytes()
    }).collect();
    graph.write(Buffer::Wide(Stage::MixFinal, "wide", rows), &streams)?;
    unsafe { graph.replay_also(ri) }.context("the warm-up round")?;
    let start = graph.read_arena()?;
    // The j the warm-up left; the forced case below needs a different one, and every j in
    // 0..=k has a history slot, so k = 1 (where k - 1 = 0) still gets one.
    let j0 = i32s(&graph.read(Buffer::Scratch("accepted"))?)[0];

    // Captured, then the same rounds as plain launches from the same state.
    let mut after_one = vec![];
    for r in 0..ROUNDS {
        unsafe { graph.replay_also(ri) }.with_context(|| format!("captured round {r}"))?;
        if r == 0 {
            after_one = graph.read_arena()?;
        }
    }
    let captured = graph.read_arena()?;
    let read = |graph: &mut DecodeGraph<'_>, b| -> Result<Vec<i32>> { Ok(i32s(&graph.read(b)?)) };
    let ring = read(&mut graph, Buffer::Scratch("result_ring"))?;
    let (slot, j) = (read(&mut graph, Buffer::Scratch("ring_slot"))?[0], read(&mut graph, Buffer::Scratch("accepted"))?[0]);
    let end = read(&mut graph, Buffer::Header("position"))?[0];
    let drafts = read(&mut graph, Buffer::Wide(Stage::Embed, "drafts", rows))?;
    graph.write_arena(&start)?;
    for r in 0..ROUNDS {
        unsafe { graph.launch(e, &round_launches) }.with_context(|| format!("plain round {r}"))?;
    }
    let plain = graph.read_arena()?;
    // Random weights accept no drafts, so j stays 0 above. Once more from the warm-up as if it had
    // accepted fj drafts instead (k, or k - 1 when it did accept k), so the row j select copies
    // from a row past the warm-up's. The state is the one the accept kernel and state_select leave
    // after accepting fj (only the result ring and acceptance counters keep the warm-up's record):
    // the drafts and a bonus token (row fj's argmax; sampled, the warm-up's token) after the
    // warm-up's position P0 in the history and the catch-up's tokens, the header at P0 + fj + 1
    // with that token pending, and verify row fj's state committed.
    let fj = if j0 == k as i32 { k as i32 - 1 } else { k as i32 };
    let stride = ROW_POSITION_BYTES as usize / 4;
    graph.write_arena(&start)?;
    let row_positions = read(&mut graph, Buffer::Wide(Stage::Embed, "positions", rows))?;
    let p0 = row_positions[0];
    ensure!((0..rows as usize).all(|i| row_positions[i * stride] == p0 + i as i32), "the warm-up's verify rows are not at consecutive positions: {row_positions:?}");
    let anchor = row_positions[fj as usize * stride];
    let warm_drafts = read(&mut graph, Buffer::Wide(Stage::Embed, "drafts", rows))?;
    let bonus = if sample { read(&mut graph, Buffer::Header("token"))?[0] } else { read(&mut graph, Buffer::Wide(Stage::Head, "argmax", rows))?[fj as usize] };
    ensure!((0..m.vocab as i32).contains(&bonus), "the bonus token {bonus} is past the vocabulary");
    let emitted: Vec<i32> = warm_drafts[..fj as usize].iter().copied().chain([bonus]).collect();
    let le = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut history = read(&mut graph, Buffer::Scratch("token_history"))?;
    let from = usize::try_from(p0 + 1)?;
    ensure!(from + emitted.len() <= history.len(), "the token history ends before position {}", from + emitted.len());
    history[from..from + emitted.len()].copy_from_slice(&emitted);
    graph.write(Buffer::Scratch("token_history"), &le(&history))?;
    graph.write(Buffer::Output(Stage::Mtp { part: MtpPart::Input, rows }, "tokens"), &le(&emitted))?;
    graph.write_header("position", &(p0 + fj + 1).to_le_bytes())?;
    graph.write_header("token", &bonus.to_le_bytes())?;
    graph.write_header("remaining", &(1_000_000 - fj - 1).to_le_bytes())?;
    graph.write(Buffer::Scratch("accepted"), &fj.to_le_bytes())?;
    unsafe { graph.launch(e, &select) }.with_context(|| format!("committing verify row {fj}'s state"))?;
    let forced = graph.read_arena()?;
    unsafe { graph.replay_also(ri) }.with_context(|| format!("captured round from j = {fj}"))?;
    let forced_captured = graph.read_arena()?;
    // Draft 2 runs right after row fj's anchor, as after a real round that accepted fj.
    let draft2 = if k > 1 { Some(read(&mut graph, Buffer::Wide(Stage::Embed, "draft_positions", rows))?[0]) } else { None };
    graph.write_arena(&forced)?;
    unsafe { graph.launch(e, &round_launches) }.with_context(|| format!("plain round from j = {fj}"))?;
    let forced_plain = graph.read_arena()?;
    let forced_differ = forced_captured.iter().zip(&forced_plain).filter(|(a, b)| a != b).count();
    let forced_moved = forced_captured.iter().zip(&after_one).filter(|(a, b)| a != b).count();
    drop(graph);
    drop(memory);

    let differ = captured.iter().zip(&plain).filter(|(a, b)| a != b).count();
    let first = captured.iter().zip(&plain).position(|(a, b)| a != b);
    let counts: Vec<i32> = (0..rounds).map(|r| ring[r * (k as usize + 2)]).collect();
    let emitted: i32 = counts.iter().sum();
    let mut sane = vec![];
    if slot != rounds as i32 {
        sane.push(format!("ring slot {slot} after {rounds} rounds"));
    }
    if !counts.iter().all(|&c| (1..=rows as i32).contains(&c)) {
        sane.push(format!("round token counts {counts:?} outside 1..={rows}"));
    }
    if end != pos as i32 + emitted {
        sane.push(format!("the header moved from {pos} to {end}, not by the {emitted} tokens emitted"));
    }
    if forced_differ != 0 {
        sane.push(format!("from j = {fj}: captured vs plain, {forced_differ} arena bytes differ"));
    }
    if draft2.is_some_and(|d| d != anchor + 1) {
        sane.push(format!("from j = {fj}: draft 2 ran at {draft2:?}, not after row {fj}'s anchor {anchor}"));
    }
    if forced_moved == 0 {
        sane.push(format!("forcing j = {fj} changed nothing, so the check cannot see row j"));
    }
    if !(0..=k as i32).contains(&j) || !drafts[..k as usize].iter().all(|&d| (0..m.vocab as i32).contains(&d)) || drafts[k as usize] != -1 {
        sane.push(format!("j {j}, drafts {drafts:?}"));
    }
    let covers: Vec<String> = {
        let mut v: Vec<String> = round_launches.launches.iter().map(|l| l.kernel.entry.clone()).collect();
        v.sort();
        v.dedup();
        v
    };
    let what = format!("k {k}, {}, index sharing {}: {} launches, {ROUNDS} rounds after a warm-up from position {pos}, tokens per round {counts:?}, last j {j}",
        if sample { "T 0.7" } else { "greedy" }, if share { "on" } else { "off" }, round_launches.launches.len());
    Ok(vec![Row {
        kernel: "mtp_round_graph".into(),
        case: format!("{what}: captured vs plain launches, {} of {} arena bytes differ{}; from j = {fj}: {forced_differ} differ ({forced_moved} bytes away from the j = {j0} round){}", differ, captured.len(),
            first.map_or(String::new(), |b| format!(" (first at byte {b})")),
            if sane.is_empty() { String::new() } else { format!("; {}", sane.join("; ")) }),
        err: if differ == 0 && sane.is_empty() { 0.0 } else { f64::INFINITY },
        us: None,
        gbs: None,
        covers,
        skipped: false,
    }])
}

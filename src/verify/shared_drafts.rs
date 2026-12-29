//! Index sharing across drafts in place (OpenSpec change `add-mtp-speculative-decoding`, task 4.3;
//! design D6), on a checkpoint's weights: the catch-up and a shared draft in one arena.
//!
//! The MTP layer's caches are filled by the catch-up itself, run over the prompt in blocks of
//! k + 1 rows (each row's token from the prompt, its streams bounded random, its position the
//! row's). After the last block, at anchors A..A + k, for every accepted count j in 0..=k drafts
//! 2..k run with index sharing at positions A + j + 1 .. A + j + k - 1, each after the one before,
//! each count from the arena the catch-up left (so every position up to row j's anchor holds the
//! catch-up's keys and values, as in a round that accepted j).
//! Each draft's list must equal the host model of b12x's reuse (`draft_selection`) over the
//! selections the catch-up recorded; the indexer's raw ring, its compressed keys and the
//! catch-up's selections must keep their bytes (no indexer kernel ran); and its attention output
//! must match `qsa::sparse_attention` in f64 over that list, the layer's own K/V and the draft's
//! query and gate.
//!
//! The control replays the last shared sequence (j = k, drafts 2..k) with the plain draft, which
//! runs its own indexer: from a snapshot of the arena taken just before that sequence, with the
//! same tokens, positions and hidden streams, each draft after the one before, so the indexer's
//! ring and compressed keys hold every position up to the last one, as in decoding without
//! sharing. When the indexer is sparse at the last position (more complete groups than its group
//! budget) the plain draft's selection is compared with the shared list as a set (each cut to its
//! logical length: the plain list's width, the shared list's width + k). Different sets show the
//! check can tell sharing from not sharing; equal ones (two queries may rank the same groups
//! highest) make the control inconclusive, which the row says without failing, since the lists,
//! the kept indexer state and the attention are checked on their own. When every group is
//! selected both lists hold every position and the row says so. The row also says whether the sequence crossed a compression group boundary.
use super::draft_selection::draft_selection;
use crate::codegen::{Generated, ROW_POSITION_BYTES};
use crate::engine::{binding::Buffer, graph::DecodeGraph, memory::DecodeMemory, program::{DecodeProgram, MtpPart, Stage}};
use crate::estimate::Row;
use crate::load_plan::PleMode;
use crate::plan::Plan;
use crate::runtime::Engine;
use crate::weights::Checkpoint;
use anyhow::{ensure, Context, Result};

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect()
}

fn u16s(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
}

/// Bounded random BF16 values in [-1, 1), truncated from f32.
fn streams(n: usize, seed: &mut u64) -> Vec<u8> {
    (0..n).flat_map(|_| {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        let f = (*seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        ((f.to_bits() >> 16) as u16).to_le_bytes()
    }).collect()
}

fn positions(first: usize, rows: usize) -> Result<Vec<u8>> {
    let mut b = vec![0u8; rows * ROW_POSITION_BYTES as usize];
    for i in 0..rows {
        let at = i * ROW_POSITION_BYTES as usize;
        b[at..at + 4].copy_from_slice(&i32::try_from(first + i)?.to_le_bytes());
    }
    Ok(b)
}

/// Runs the check in the module comment over `prompt` on `ck`'s weights. Loads the whole model.
pub fn shared_drafts(p: &Plan, g: &Generated, e: &Engine, ck: &Checkpoint, prompt: &[u32]) -> Result<Vec<Row>> {
    let m = &p.model;
    let hy = m.hybrid.as_ref().context("the shared draft check needs a hybrid model")?;
    let mt = p.mtp.as_ref().context("the shared draft check needs the MTP layer planned (--mtp)")?;
    let qi = p.qsa_indexer.as_ref().context("the MTP layer's indexer is not planned")?;
    let (k, width) = (mt.drafts as usize, qi.width as usize);
    let (rows, row_ints) = (k + 1, width.next_multiple_of(4));
    ensure!(k >= 2, "index sharing needs at least two drafts, not {k}");
    let n = prompt.len();
    let blocks = n / rows;
    ensure!(blocks >= 2, "the shared draft check needs a prompt of at least {} tokens", 2 * rows);
    ensure!(prompt.iter().all(|&t| t < m.vocab), "a prompt token is past the vocabulary of {}", m.vocab);
    let anchor = (blocks - 1) * rows;
    // The last draft (shared and plain) runs at A + 2k - 1.
    let last = anchor + 2 * k - 1;
    let capacity = p.budget.ctx;
    ensure!(last < capacity as usize, "drafts up to position {last} need more than the planned context of {capacity}");

    let program = DecodeProgram::from_resolved_plan(p)?;
    let layer = program.mtp_layer();
    let load = program.bind_mtp_load(g)?;
    let catch_up = program.bind_mtp(g, mt.drafts + 1)?;
    let shared = program.bind_mtp_shared_from(g, None)?;
    let plain = program.bind_mtp(g, 1)?;
    let covers: Vec<String> = ["qsa_draft_selection", "qsa_sparse_attention_shared"].map(String::from).to_vec();
    ensure!(shared.launches.iter().all(|l| !l.kernel.entry.starts_with("qsa_index")), "the shared draft launches an indexer kernel");
    let mut all = program.bind_mtp_load(g)?;
    all.extend(program.bind_mtp(g, mt.drafts + 1)?);
    all.extend(program.bind_mtp_shared_from(g, None)?);
    all.extend(program.bind_mtp(g, 1)?);
    all.extend(program.bind(g)?);
    all.require_complete()?;
    let memory = DecodeMemory::prepare(&program, &all, ck, PleMode::Disk, capacity, 1, None)?;
    let admission = memory.admit()?;
    let stream = e.ctx().new_stream()?;
    let device = memory.allocate(&stream, ck, &admission).context("loading the weights and the arena")?;
    drop(admission);
    // The binders and the arena use the same manifest, checkpoint and address layout. The main
    // graph is the MTP load (the widened norms), replayed after the arena is zeroed.
    let mut graph = unsafe { DecodeGraph::capture(e, stream, &load, &memory, device, true) }.context("capturing the MTP load")?;
    let ci = unsafe { graph.capture_also(e, &catch_up, true) }.context("capturing the catch-up")?;
    let si = unsafe { graph.capture_also(e, &shared, true) }.context("capturing the shared draft")?;
    let pi = unsafe { graph.capture_also(e, &plain, true) }.context("capturing the plain draft")?;

    let st = |part, rows: usize| Stage::Mtp { part, rows: rows as u32 };
    let (h, kv, d) = (m.heads as usize, m.kv_heads as usize, m.head_dim as usize);
    let stream_values = hy.hc.streams as usize * m.hidden as usize;
    let mut seed = 0x5eed_d1af_u64;
    graph.zero_arena()?;
    unsafe { graph.replay() }?;
    // The catch-up over the prompt, block by block.
    for b in 0..blocks {
        let first = b * rows;
        let tokens: Vec<u8> = prompt[first..first + rows].iter().flat_map(|t| t.to_le_bytes()).collect();
        graph.write(Buffer::Output(st(MtpPart::Input, rows), "tokens"), &tokens)?;
        graph.write(Buffer::Output(st(MtpPart::Input, rows), "hidden"), &streams(rows * stream_values, &mut seed))?;
        graph.write(Buffer::Output(st(MtpPart::Input, rows), "positions"), &positions(first, rows)?)?;
        unsafe { graph.replay_also(ci) }.with_context(|| format!("catch-up at {first}"))?;
    }
    let selected = graph.read(Buffer::Output(st(MtpPart::Qsa, rows), "selected"))?;
    let anchors = i32s(&graph.read(Buffer::Output(st(MtpPart::Input, rows), "positions"))?);
    let source = i32s(&selected);
    ensure!(source.len() >= rows * row_ints && anchors.len() >= rows * 4, "the catch-up's buffers are smaller than {rows} rows");
    let (ring, comp) = (Buffer::Layer(layer, "qsa_raw_ring"), Buffer::Layer(layer, "qsa_compressed_keys"));
    let (ring0, comp0) = (graph.read(ring)?, graph.read(comp)?);

    let draft = |graph: &mut DecodeGraph<'_>, index: usize, pos: usize, seed: &mut u64| -> Result<()> {
        graph.write(Buffer::Output(st(MtpPart::Input, 1), "tokens"), &prompt[pos % n].to_le_bytes())?;
        graph.write(Buffer::Output(st(MtpPart::Input, 1), "hidden"), &streams(stream_values, seed))?;
        graph.write(Buffer::Output(st(MtpPart::Input, 1), "positions"), &positions(pos, 1)?)?;
        unsafe { graph.replay_also(index) }
    };
    let mut list_fails = vec![];
    let mut kept_fails = vec![];
    let mut attention_err = 0f64;
    let mut checked = 0;
    let mut last_list = vec![];
    let caught_up = graph.read_arena()?;
    let mut last_seed = seed;
    for j in 0..rows {
        graph.write_arena(&caught_up)?;
        if j == k {
            last_seed = seed;
        }
        graph.write(Buffer::Scratch("accepted"), &i32::try_from(j)?.to_le_bytes())?;
        for draft_no in 2..=k {
            let pos = anchor + j + draft_no - 1;
            draft(&mut graph, si, pos, &mut seed).with_context(|| format!("shared draft {draft_no} for j {j}"))?;
            checked += 1;
            let got = i32s(&graph.read(Buffer::Output(st(MtpPart::Qsa, 1), "shared_selected"))?);
            let want = draft_selection(&source, &anchors[..rows * 4], i32::try_from(j)?, i32::try_from(pos)?, width, row_ints, k);
            if got[..want.len()] != want[..] {
                let at = got.iter().zip(&want).position(|(x, y)| x != y).unwrap_or(0);
                list_fails.push(format!("j {j} draft {draft_no} at {pos}: entry {at} is {} not {}", got[at], want[at]));
            }
            if graph.read(ring)? != ring0 || graph.read(comp)? != comp0 {
                kept_fails.push(format!("j {j} draft {draft_no}: the indexer's ring or compressed keys changed"));
            }
            if graph.read(Buffer::Output(st(MtpPart::Qsa, rows), "selected"))? != selected {
                kept_fails.push(format!("j {j} draft {draft_no}: the catch-up's selections changed"));
            }
            let q = u16s(&graph.read(Buffer::Output(st(MtpPart::Qsa, 1), "queries"))?);
            let projection = u16s(&graph.read(Buffer::Output(st(MtpPart::Qsa, 1), "projection"))?);
            let (keys, values) = (graph.read(Buffer::Layer(layer, "qsa_k"))?, graph.read(Buffer::Layer(layer, "qsa_v"))?);
            let out = u16s(&graph.read(Buffer::Output(st(MtpPart::Qsa, 1), "attention"))?);
            let reference = crate::qsa::sparse_attention(&q[..h * d], &projection, &got, pos, &keys, &values, h, kv, d);
            attention_err = attention_err.max(super::max_err_scaled(&super::to_f32(&out[..h * d]), &reference));
            last_list = got[..want.len()].to_vec();
        }
    }
    // The control: the j = k sequence again from the same arena and streams, with plain drafts.
    let mut control_seed = last_seed;
    graph.write_arena(&caught_up)?;
    drop(caught_up);
    graph.write(Buffer::Scratch("accepted"), &i32::try_from(k)?.to_le_bytes())?;
    let pos = anchor + 2 * k - 1;
    for draft_no in 2..=k {
        draft(&mut graph, pi, anchor + k + draft_no - 1, &mut control_seed).with_context(|| format!("plain draft {draft_no} (control)"))?;
    }
    let own = i32s(&graph.read(Buffer::Output(st(MtpPart::Qsa, 1), "selected"))?);
    ensure!(own.len() >= width && last_list.len() == width + k, "a selection is shorter than its logical length");
    let set = |l: &[i32]| { let mut v: Vec<i32> = l.iter().copied().take_while(|&x| x >= 0).collect(); v.sort_unstable(); v };
    let differ = set(&own[..width]) != set(&last_list);
    let ratio = qi.compress_ratio as usize;
    let sparse = (pos + 1) / ratio > qi.group_budget as usize;
    let crossed = (anchor + k + 1) / ratio != (pos + 1) / ratio;
    drop(graph);
    drop(memory);

    let what = format!("{n}-token prompt, catch-up anchors {anchor}..{}, {checked} shared drafts (j 0..{k}, drafts 2..{k})", anchor + k);
    let row = |kernel: &str, case: String, err: f64| Row {
        kernel: kernel.into(), case, err, us: None, gbs: None, covers: covers.clone(), skipped: false,
    };
    Ok(vec![
        row("mtp_shared_drafts", format!("{what}: lists {}; indexer ring, compressed keys and the catch-up's selections {}",
            if list_fails.is_empty() { "equal row j's recorded selection with its causal tail".into() } else { list_fails.join("; ") },
            if kept_fails.is_empty() { "unchanged".into() } else { kept_fails.join("; ") }),
            if list_fails.is_empty() && kept_fails.is_empty() { 0.0 } else { f64::INFINITY }),
        row("mtp_shared_drafts", format!("{what}: attention over each list vs the f64 reference, worst {attention_err:.1e}"),
            if attention_err < super::TOL { attention_err } else { f64::INFINITY }),
        row("mtp_shared_drafts", format!("control, plain drafts at {}..={pos} from the same state ({}): the plain draft's own selection {}",
            anchor + k + 1, if crossed { "a compression group completes on the way" } else { "no compression group completes on the way" },
            match (sparse, differ) {
                (true, true) => "differs from the shared list (the indexer is sparse there)",
                (true, false) => "equals the shared list although the indexer is sparse: the control is inconclusive here (the two queries rank the same groups highest)",
                (false, _) => "selects every group, as the shared list holds every position (cannot differ here)",
            }),
            0.0),
    ])
}

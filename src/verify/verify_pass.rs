//! The target's verify pass and the round's state select against plain decode (OpenSpec change
//! `add-mtp-speculative-decoding`, task 4.2; designs D2 and D3), on a checkpoint's weights.
//!
//! One arena holds three captured programs: the decode step, the verify pass over k + 1 rows
//! (`DecodeProgram::bind_verify`) and `state_select`. The reference is plain decode: from a zeroed
//! arena, one step per prompt position with the prompt's token forced, its logits kept from the
//! verify position P on. Then for each accepted count j in 0..=k, from a zeroed arena:
//! - plain steps over positions 0..P, the prefilled state;
//! - one verify pass at P whose drafts match the prompt up to row j and are wrong after it, so rows
//!   past j compute on tokens the round rejects. Rows 0..=j must give the plain steps' logits bit
//!   for bit, and `argmax_rows` their argmax; the pass must leave the header's position and token;
//! - `state_select` with j, then plain steps from P + j + 1 on the prompt's tokens through a whole
//!   indexer group: their logits must equal the reference's bit for bit, so every piece of state
//!   (GDN state and conv windows, the PLE ring, KV, the indexer's raw ring and compressed keys) is
//!   what plain decode left after P + j.
//!
//! A control repeats j = 0 without `state_select`: the steps after it must differ from the
//! reference, or the check could not see a missing rollback. P is a multiple of the indexer's
//! compress ratio, so the round's last rejected row is at the start of the next group: with a ring
//! of only R slots its raw key would overwrite position P's.
use super::Row;
use crate::codegen::Generated;
use crate::engine::{binding::Buffer, graph::DecodeGraph, memory::DecodeMemory, ple::PleHash, program::{DecodeProgram, Stage}};
use crate::hc::bf2f;
use crate::load_plan::{PleMode, PleReader};
use crate::plan::Plan;
use crate::runtime::Engine;
use crate::weights::Checkpoint;
use anyhow::{ensure, Context, Result};

/// The lowest index of the largest logit (NaN never wins, so -inf can; all NaN gives 0), as
/// `argmax_advance` and `argmax_rows` choose.
fn argmax(logits: &[u16]) -> u32 {
    let mut best: Option<(usize, f64)> = None;
    for (i, &v) in logits.iter().enumerate() {
        let v = bf2f(v);
        if !v.is_nan() && best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best.map_or(0, |(i, _)| i as u32)
}

fn u16s(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().expect("four bytes"))
}

/// Values of two logit rows that differ in their bits.
fn differing(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

/// What one verify pass left: each row's logits and argmax, and the header's position and token.
struct Pass {
    logits: Vec<Vec<u16>>,
    picks: Vec<u32>,
    header: [u32; 2],
}

/// The arena programs and the PLE gather that feeds them.
struct Runner<'m> {
    graph: DecodeGraph<'m>,
    verify: usize,
    select: usize,
    copies: Vec<u8>,
    copy_count: i32,
    hash: PleHash<'m>,
    reader: PleReader,
    ck: &'m Checkpoint,
    memory: &'m DecodeMemory,
    rows: u32,
    vocab: usize,
}

impl Runner<'_> {
    fn ple_rows(&mut self, history: &[u32]) -> Result<Vec<u8>> {
        let table = &self.memory.weights().ple_table;
        let (count, bytes) = table.gather_size(1)?;
        let (mut ids, mut packed) = (Vec::with_capacity(count), vec![0u8; usize::try_from(bytes)?]);
        self.hash.rows(history, &mut ids)?;
        self.reader.gather(table, self.ck, &ids, &mut packed)?;
        Ok(packed)
    }

    /// Zero the arena and put back the select table.
    fn reset(&mut self) -> Result<()> {
        self.graph.zero_arena()?;
        self.graph.write(Buffer::Scratch("select_copies"), &self.copies)?;
        self.graph.write(Buffer::Scratch("select_copy_count"), &self.copy_count.to_le_bytes())
    }

    /// One plain step at `pos` on `tokens[pos]`, with `tokens[..=pos]` as its history: its logits.
    fn step(&mut self, tokens: &[u32], pos: usize) -> Result<Vec<u16>> {
        self.graph.write_header("position", &u32::try_from(pos)?.to_le_bytes())?;
        self.graph.write_header("token", &tokens[pos].to_le_bytes())?;
        let rows = self.ple_rows(&tokens[..=pos])?;
        self.graph.write_ple_rows(&rows)?;
        // Every token is below the vocabulary and every position below the arena's capacity.
        unsafe { self.graph.replay() }?;
        Ok(u16s(&self.graph.read(Buffer::Output(Stage::Head, "logits"))?))
    }

    /// The verify pass at `pos` over `row_tokens` (row 0 the committed token, then the drafts).
    fn verify(&mut self, history: &[u32], pos: usize, row_tokens: &[u32]) -> Result<Pass> {
        let rows = self.rows as usize;
        ensure!(row_tokens.len() == rows, "a verify pass of {rows} rows takes {rows} tokens");
        self.graph.write_header("position", &u32::try_from(pos)?.to_le_bytes())?;
        self.graph.write_header("token", &row_tokens[0].to_le_bytes())?;
        let drafts: Vec<u8> = row_tokens[1..].iter().flat_map(|t| t.to_le_bytes()).collect();
        self.graph.write(Buffer::Wide(Stage::Embed, "drafts", self.rows), &drafts)?;
        let mut ple = vec![];
        let mut h = history.to_vec();
        for &t in row_tokens {
            h.push(t);
            ple.extend(self.ple_rows(&h)?);
        }
        self.graph.write(Buffer::Wide(Stage::Embed, "ple_rows", self.rows), &ple)?;
        unsafe { self.graph.replay_also(self.verify) }?;
        let logits = u16s(&self.graph.read(Buffer::Wide(Stage::Head, "logits", self.rows))?);
        let picks = self.graph.read(Buffer::Wide(Stage::Head, "argmax", self.rows))?;
        let position = u32_at(&self.graph.read(Buffer::Header("position"))?, 0);
        let token = u32_at(&self.graph.read(Buffer::Header("token"))?, 0);
        Ok(Pass {
            logits: logits.chunks(self.vocab).map(<[u16]>::to_vec).collect(),
            picks: (0..rows).map(|i| u32_at(&picks, i)).collect(),
            header: [position, token],
        })
    }

    fn select(&mut self, j: u32) -> Result<()> {
        self.graph.write(Buffer::Scratch("accepted"), &i32::try_from(j)?.to_le_bytes())?;
        unsafe { self.graph.replay_also(self.select) }
    }
}

/// Runs the check in the module comment over `prompt` on `ck`'s weights. Loads the whole model.
pub fn verify_pass(p: &Plan, g: &Generated, e: &Engine, ck: &Checkpoint, prompt: &[u32]) -> Result<Vec<Row>> {
    let m = &p.model;
    let mt = p.mtp.as_ref().context("the verify pass check needs the round planned (--mtp)")?;
    let qi = p.qsa_indexer.as_ref().context("the verify pass check needs the QSA indexer planned")?;
    let (rows, ratio) = (mt.drafts + 1, qi.compress_ratio as usize);
    let n = prompt.len();
    ensure!(prompt.iter().all(|&t| t < m.vocab), "a prompt token is past the vocabulary of {}", m.vocab);
    // Steps after the round through one whole indexer group past the pass's last row.
    let end = |at: usize| at + rows as usize - 1 + ratio;
    let at = n.checked_sub(rows as usize + ratio).map(|v| v / ratio * ratio).filter(|&at| at >= ratio && end(at) < n)
        .with_context(|| format!("the verify pass check needs a prompt of at least {} tokens", 2 * ratio + rows as usize))?;
    let capacity = p.budget.ctx;
    ensure!(n <= capacity as usize, "a prompt of {n} tokens is past the planned context of {capacity}");

    let program = DecodeProgram::from_resolved_plan(p)?;
    let step = program.bind(g)?;
    let verify = program.bind_verify(g, rows)?;
    let select = program.bind_state_select(g)?;
    let covers: Vec<String> = {
        let mut v: Vec<String> = verify.launches.iter().map(|l| l.kernel.entry.clone()).collect();
        v.sort();
        v.dedup();
        v
    };
    let mut all = program.bind(g)?;
    all.extend(program.bind_verify(g, rows)?);
    all.extend(program.bind_state_select(g)?);
    all.require_complete()?;
    let memory = DecodeMemory::prepare(&program, &all, ck, PleMode::Disk, capacity, rows + 1, None)?;
    let admission = memory.admit()?;
    let stream = e.ctx().new_stream()?;
    let device = memory.allocate(&stream, ck, &admission).context("loading the weights and the arena")?;
    drop(admission);
    // The binders and the arena use the same manifest, checkpoint and address layout.
    let mut graph = unsafe { DecodeGraph::capture(e, stream, &step, &memory, device, true) }.context("capturing the decode step")?;
    let verify_index = unsafe { graph.capture_also(e, &verify, true) }.context("capturing the verify pass")?;
    let select_index = unsafe { graph.capture_also(e, &select, true) }.context("capturing state_select")?;
    let table = program.select_copies(memory.arena(), graph.arena_address())?;
    let (_, ple_row) = memory.weights().ple_table.gather_size(1)?;
    ensure!(ple_row == program.verify_row_bytes(Stage::Embed, "ple_rows")?,
        "a gathered PLE row of {ple_row} bytes does not fill the verify pass's row");
    let mut r = Runner {
        copies: table.iter().flat_map(|c| c.to_le_bytes()).collect(),
        copy_count: i32::try_from(table.len())?,
        graph,
        verify: verify_index,
        select: select_index,
        hash: PleHash::new(m, ck, &memory.weights().ple_table)?,
        reader: PleReader::new(PleReader::MAX_DEPTH)?,
        ck,
        memory: &memory,
        rows,
        vocab: m.vocab as usize,
    };

    // The reference: plain decode over the prompt.
    r.reset()?;
    let mut reference = vec![];
    for pos in 0..=end(at) {
        let logits = r.step(prompt, pos).with_context(|| format!("reference step at {pos}"))?;
        if pos >= at {
            reference.push(logits);
        }
    }
    let want = |pos: usize| &reference[pos - at];

    let wrong = |pos: usize| (prompt[pos] + 1) % m.vocab;
    let mut row_fails = vec![];
    let mut after_fails = vec![];
    let mut rejected_same = 0usize;
    for j in 0..rows as usize {
        r.reset()?;
        for pos in 0..at {
            r.step(prompt, pos)?;
        }
        let tokens: Vec<u32> = (0..rows as usize).map(|i| if i <= j { prompt[at + i] } else { wrong(at + i) }).collect();
        let Pass { logits, picks, header } = r.verify(&prompt[..at], at, &tokens).with_context(|| format!("verify pass for j {j}"))?;
        if header != [at as u32, prompt[at]] {
            row_fails.push(format!("j {j}: the pass moved the header to position {} token {}", header[0], header[1]));
        }
        for (i, (got, pick)) in logits.iter().zip(&picks).enumerate() {
            if i <= j {
                let off = differing(got, want(at + i));
                if off > 0 {
                    row_fails.push(format!("j {j} row {i}: {off} logits differ"));
                }
                if *pick != argmax(want(at + i)) {
                    row_fails.push(format!("j {j} row {i}: argmax {pick}, plain {}", argmax(want(at + i))));
                }
            } else if differing(got, want(at + i)) == 0 {
                rejected_same += 1;
            }
        }
        r.select(j as u32).with_context(|| format!("state_select for j {j}"))?;
        for pos in at + j + 1..=end(at) {
            let off = differing(&r.step(prompt, pos)?, want(pos));
            if off > 0 {
                after_fails.push(format!("j {j} pos {pos}: {off} logits differ"));
            }
        }
    }
    // The control: no rollback after rejecting every draft.
    r.reset()?;
    for pos in 0..at {
        r.step(prompt, pos)?;
    }
    let tokens: Vec<u32> = (0..rows as usize).map(|i| if i == 0 { prompt[at] } else { wrong(at + i) }).collect();
    r.verify(&prompt[..at], at, &tokens)?;
    let mut control = 0usize;
    for pos in at + 1..=end(at) {
        control += differing(&r.step(prompt, pos)?, want(pos));
    }
    drop(r);
    drop(memory);

    let positions = format!("{n}-token prompt, pass at {at}, {rows} rows");
    let rows_checked = rows as usize * (rows as usize + 1) / 2;
    let row = |case: String, ok: bool, covers: Vec<String>| Row {
        kernel: "verify_pass".into(), case, err: if ok { 0.0 } else { f64::INFINITY }, us: None, gbs: None, covers, skipped: false,
    };
    Ok(vec![
        row(format!("{positions}: {rows_checked} accepted rows vs plain steps (logits bit for bit, argmax), header kept: {}; {rejected_same} rejected rows equal plain{}",
            if row_fails.is_empty() { "all equal".into() } else { row_fails.join("; ") },
            if rejected_same > 0 { " (a wrong draft changed nothing)" } else { "" }),
            row_fails.is_empty() && rejected_same == 0, covers),
        row(format!("{positions}: state_select j 0..{}, plain steps to {} after it: {}; without the select {control} logits differ",
            rows - 1, end(at), if after_fails.is_empty() { "all equal".into() } else { after_fails.join("; ") }),
            after_fails.is_empty() && control > 0, vec!["state_select".into(), "ple_history_save".into()]),
    ])
}

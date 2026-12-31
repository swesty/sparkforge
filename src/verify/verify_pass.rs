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
//! - `state_select` with j and the fold of the kept rows' logged updates
//!   (`DecodeProgram::bind_state_fold`): every GDN state and conv window and every PLE ring must hold
//!   plain decode's bytes after P + j;
//! - plain steps from P + j + 1 on the prompt's tokens through a whole indexer group: their logits
//!   must equal the reference's bit for bit, so the rest of the state (KV, the indexer's raw ring and
//!   compressed keys) is plain decode's too.
//!
//! One pass alone never makes `gdn_recurrence_m<M>` apply a log, so for each j a second run (OpenSpec
//! change `run-mtp-recurrence-once-per-pass`, D4) takes the same pass and select, then a second pass
//! at P + j + 1 on the prompt's tokens straight after it, as the next round does. Every row must give
//! the reference's logits, and after a select of k - j and the fold the state must be the reference's
//! after P + k + 1.
//!
//! Two controls must differ from the reference, or the check could not see what it looks for: j = 0
//! without `state_select` (a missing rollback), and a second pass with the count of kept rows put to 0
//! (updates that were not applied). P is a multiple of the indexer's compress ratio, so the round's
//! last rejected row is at the start of the next group: with a ring of only R slots its raw key would
//! overwrite position P's.
use super::Row;
use crate::codegen::Generated;
use crate::engine::{binding::Buffer, graph::DecodeGraph, memory::DecodeMemory, ple::PleHash, program::{DecodeProgram, Stage}};
use crate::hc::bf2f;
use crate::load_plan::{PleMode, PleReader};
use crate::plan::Plan;
use crate::runtime::Engine;
use crate::weights::Checkpoint;
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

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

/// The recurrent state a plain step reads: per layer its buffer and the SHA-256 of its bytes. Digests,
/// because one Flash Next state is 115 MB, the check keeps k + 2 of them with the model loaded, and
/// GB10's host and GPU share one memory pool.
type State = Vec<(Buffer, [u8; 32])>;

/// The buffers of `a` whose bytes differ from `b`'s.
fn state_differs(a: &State, b: &State) -> Vec<String> {
    a.iter().zip(b).filter(|((_, x), (_, y))| x != y).map(|((buffer, _), _)| format!("{buffer:?} differs")).collect()
}

/// The arena programs and the PLE gather that feeds them.
struct Runner<'m> {
    graph: DecodeGraph<'m>,
    verify: usize,
    select: usize,
    fold: usize,
    /// The buffers [`Runner::state`] reads, and the bytes of each that plain decode uses.
    state: Vec<(Buffer, usize)>,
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
        self.graph.write(Buffer::Scratch("gdn_accepted"), &DecodeProgram::accepted_counts())?;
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

    /// Apply the kept rows' logged updates to the GDN states, after [`Self::select`].
    fn fold(&mut self) -> Result<()> {
        unsafe { self.graph.replay_also(self.fold) }
    }

    /// The state's digests, read one buffer at a time.
    fn state(&mut self) -> Result<State> {
        self.state.iter().map(|&(buffer, bytes)| {
            let b = self.graph.read(buffer)?;
            ensure!(b.len() >= bytes, "{buffer:?} holds {} bytes, not {bytes}", b.len());
            Ok((buffer, Sha256::digest(&b[..bytes]).into()))
        }).collect()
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
    // Steps after the round through one whole indexer group past the pass's last row, and a second
    // pass's rows after the first kept all of its own.
    let end = |at: usize| at + rows as usize - 1 + ratio;
    let tail = rows as usize - 1 + ratio.max(rows as usize);
    let at = n.checked_sub(tail + 1).map(|v| v / ratio * ratio).filter(|&at| at >= ratio)
        .with_context(|| format!("the verify pass check needs a prompt of at least {} tokens", ratio + tail + 1))?;
    let capacity = p.budget.ctx;
    ensure!(n <= capacity as usize, "a prompt of {n} tokens is past the planned context of {capacity}");

    let program = DecodeProgram::from_resolved_plan(p)?;
    let step = program.bind(g)?;
    let verify = program.bind_verify(g, rows)?;
    let select = program.bind_state_select(g)?;
    let fold = program.bind_state_fold(g)?;
    let covers: Vec<String> = {
        let mut v: Vec<String> = verify.launches.iter().map(|l| l.kernel.entry.clone()).collect();
        v.sort();
        v.dedup();
        v
    };
    let mut all = program.bind(g)?;
    all.extend(program.bind_verify(g, rows)?);
    all.extend(program.bind_state_select(g)?);
    all.extend(program.bind_state_fold(g)?);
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
    let fold_index = unsafe { graph.capture_also(e, &fold, true) }.context("capturing gdn_state_fold")?;
    let table = program.select_copies(memory.arena(), graph.arena_address())?;
    let gdn = &m.hybrid.as_ref().context("the verify pass check needs a hybrid plan")?.gdn;
    let (state_bytes, conv_bytes) = (usize::try_from(gdn.state_bytes())?, usize::try_from(gdn.conv_state_bytes())?);
    let ring_bytes = usize::try_from(crate::codegen::ple_history_bytes(p).context("a hybrid plan")?)?;
    let state = program.stages.iter().flat_map(|s| match s.stage {
        Stage::Gdn { layer } => vec![(Buffer::Layer(layer, "gdn_state"), state_bytes), (Buffer::Layer(layer, "gdn_conv"), conv_bytes)],
        Stage::Ple { layer } => vec![(Buffer::Layer(layer, "ple_conv"), ring_bytes)],
        _ => vec![],
    }).collect();
    let (_, ple_row) = memory.weights().ple_table.gather_size(1)?;
    ensure!(ple_row == program.verify_row_bytes(Stage::Embed, "ple_rows")?,
        "a gathered PLE row of {ple_row} bytes does not fill the verify pass's row");
    let mut r = Runner {
        copies: table.iter().flat_map(|c| c.to_le_bytes()).collect(),
        copy_count: i32::try_from(table.len())?,
        graph,
        verify: verify_index,
        select: select_index,
        fold: fold_index,
        state,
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
    // The state after P + j for j in 0..=k, and after P + k + 1, where every second pass ends.
    let mut states = vec![];
    for pos in 0..=at + tail {
        let logits = r.step(prompt, pos).with_context(|| format!("reference step at {pos}"))?;
        if pos >= at {
            reference.push(logits);
        }
        if (at..=at + rows as usize).contains(&pos) {
            states.push(r.state()?);
        }
    }
    let want = |pos: usize| &reference[pos - at];

    let wrong = |pos: usize| (prompt[pos] + 1) % m.vocab;
    let mut row_fails = vec![];
    let mut after_fails = vec![];
    let mut state_fails = vec![];
    let mut second_fails = vec![];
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
        r.fold().with_context(|| format!("gdn_state_fold for j {j}"))?;
        state_fails.extend(state_differs(&r.state()?, &states[j]).into_iter().map(|s| format!("j {j}: {s}")));
        for pos in at + j + 1..=end(at) {
            let off = differing(&r.step(prompt, pos)?, want(pos));
            if off > 0 {
                after_fails.push(format!("j {j} pos {pos}: {off} logits differ"));
            }
        }
    }
    // The prefilled state, then a pass at P that keeps j drafts, and its select when asked.
    let first = |r: &mut Runner<'_>, j: usize, select: bool| -> Result<()> {
        r.reset()?;
        for pos in 0..at {
            r.step(prompt, pos)?;
        }
        let tokens: Vec<u32> = (0..rows as usize).map(|i| if i <= j { prompt[at + i] } else { wrong(at + i) }).collect();
        r.verify(&prompt[..at], at, &tokens)?;
        if select { r.select(j as u32) } else { Ok(()) }
    };
    // Logits of a second pass at `pos` on the prompt's tokens that differ from the reference, by row.
    let second = |r: &mut Runner<'_>, pos: usize| -> Result<Vec<usize>> {
        let pass = r.verify(&prompt[..pos], pos, &prompt[pos..pos + rows as usize])?;
        Ok(pass.logits.iter().enumerate().map(|(i, got)| differing(got, want(pos + i))).collect())
    };
    // The next round straight after the first: its recurrence applies the kept rows' updates.
    for j in 0..rows as usize {
        first(&mut r, j, true)?;
        let off = second(&mut r, at + j + 1).with_context(|| format!("the second pass after j {j}"))?;
        second_fails.extend(off.iter().enumerate().filter(|(_, &off)| off > 0).map(|(i, off)| format!("after j {j} row {i}: {off} logits differ")));
        let kept = mt.drafts - j as u32;
        r.select(kept)?;
        r.fold()?;
        second_fails.extend(state_differs(&r.state()?, &states[rows as usize]).into_iter().map(|s| format!("after j {j} then {kept}: {s}")));
    }
    // The controls: the kept rows' count lost before the second pass, then no rollback at all, both
    // after rejecting every draft.
    first(&mut r, 0, true)?;
    r.graph.write(Buffer::Scratch("gdn_accepted"), &0i32.to_le_bytes())?;
    let lost: usize = second(&mut r, at + 1)?.iter().sum();
    first(&mut r, 0, false)?;
    let mut control = 0usize;
    for pos in at + 1..=end(at) {
        control += differing(&r.step(prompt, pos)?, want(pos));
    }
    drop(r);
    drop(memory);

    let said = |fails: &[String]| if fails.is_empty() { "all equal".to_string() } else { fails.join("; ") };
    let second_covers = covers.iter().filter(|k| k.starts_with("gdn_recurrence")).cloned().collect();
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
        row(format!("{positions}: state_select j 0..{} and gdn_state_fold, {} GDN and PLE state buffers vs plain decode: {}; plain steps to {} after it: {}; \
            without the select {control} logits differ", rows - 1, states[0].len(), said(&state_fails), end(at), said(&after_fails)),
            state_fails.is_empty() && after_fails.is_empty() && control > 0, vec!["state_select".into(), "ple_history_save".into(), "gdn_state_fold".into()]),
        row(format!("{positions}: a second pass straight after j 0..{}, its rows' logits and the state after it vs plain decode: {}; with the kept rows' count \
            lost {lost} logits differ", rows - 1, said(&second_fails)),
            second_fails.is_empty() && lost > 0, second_covers),
    ])
}

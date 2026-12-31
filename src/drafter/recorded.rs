//! Blocks the reference implementation drafted, recorded by sparkforge-probes
//! `SHA-884-dflash2-reference/record.py` with vLLM's own functions, and the comparison against them.
//! The inputs are seeded, so the recording holds the seeds and only the outputs.
use super::reference::Choice;
use super::{DrafterSpec, MAX_BLOCK_ROWS};
use crate::estimate::max_err_scaled;
use crate::reference::{bf2f, f2bf};
use crate::weights::Checkpoint;
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

/// The largest error allowed in a row of a layer's output, over that row's largest value, when the layer
/// starts from the reference's input to it. The reference's own functions move by up to 0.044 that way when
/// only their sums change from f32 to f64 (sparkforge-probes `SHA-884-dflash2-reference`).
pub const LAYER_TOL: f64 = 1.0 / 16.0;
/// The same when the block runs through, where each layer magnifies the rounding of the ones before: 0.13
/// for the reference's own functions.
pub const BLOCK_TOL: f64 = 1.0 / 4.0;
/// A draft may differ from the recorded one where the reference's two best scores are this close.
pub const SCORE_TOL: f64 = 0.25;
/// The largest difference allowed between a candidate's logit and the recorded one, over the row's largest
/// recorded logit, from the reference's hidden states: one BF16 step of it, for a sum that rounds the other way.
/// The 16 recorded blocks differ by none (sparkforge-probes `runs/2026-12-30-SHA-1483-recorded`).
pub const LOGIT_TOL: f64 = 1.0 / 128.0;

/// The inputs of one recorded block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    pub rows: u32,
    /// The anchor's position; the context fills the `context` positions before it.
    pub start: u32,
    pub context: u32,
    pub seed: u64,
    pub anchor: u32,
}

impl Run {
    /// What the context depends on: its taps come from the seed, and its keys are rotated to their positions.
    pub fn context_key(&self) -> (u64, u32, u32) { (self.seed, self.start, self.context) }

    /// Whether the drafter `s` can draft it: its rows, positions and anchor are ones the kernels take, and its
    /// context fills every position before the block that a row reads.
    pub fn check(&self, s: &DrafterSpec) -> Result<()> {
        ensure!((2..=MAX_BLOCK_ROWS).contains(&self.rows), "a block has 2 to {MAX_BLOCK_ROWS} rows");
        ensure!((1..=s.window).contains(&self.context) && self.context <= self.start, "the context is 1 to {} positions, none before 0", s.window);
        let reads = self.start.min(s.window - 1);
        ensure!(self.context >= reads, "its first row reads the {reads} positions before {}, and the context has {}", self.start, self.context);
        ensure!(self.start.checked_add(self.rows).is_some_and(|end| end <= s.max_pos), "the last position is {}", s.max_pos - 1);
        ensure!(self.anchor < s.vocab, "the vocabulary has {} tokens", s.vocab);
        Ok(())
    }
}

/// What the reference computed for one block.
pub struct Expected {
    /// The residual after each layer, `[rows][H]`.
    pub layers: Vec<Vec<u16>>,
    pub hidden: Vec<u16>,
    /// Each draft's candidates and their logits, highest first.
    pub candidates: Vec<Vec<(u32, f32)>>,
    pub drafts: Vec<Choice>,
}

/// How a block compares with its recording.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// The worst row of each layer's output, then of the normalized output.
    pub layers: Vec<f64>,
    /// Drafts equal to the recorded ones, before any difference.
    pub equal: usize,
    /// Drafts that differ from the recorded ones, wherever they are.
    pub changed: usize,
    /// Drafts not compared: the first one that differs within `SCORE_TOL`, and those after it, which
    /// follow another token.
    pub excepted: usize,
    /// The first draft that differs by more, if one does.
    pub wrong: Option<usize>,
}

impl Comparison {
    /// The worst row of any layer.
    pub fn worst(&self) -> f64 { self.layers.iter().copied().fold(0.0, f64::max) }
}

impl std::fmt::Display for Comparison {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for e in &self.layers { write!(f, "{e:.4} ")?; }
        write!(f, "| {} drafts equal", self.equal)?;
        if self.changed > 0 { write!(f, ", {} changed", self.changed)?; }
        if self.excepted > 0 { write!(f, ", {} excepted", self.excepted)?; }
        if let Some(d) = self.wrong { write!(f, ", draft {} differs", d + 1)?; }
        Ok(())
    }
}

/// Candidates in only one of the two lists, if each ties with the lowest logit kept. Which of two tied tokens
/// stays is undefined in the reference (`torch.topk`) and the lowest id here. None if another candidate differs,
/// or a list holds a token twice.
pub fn swapped(want: &[(u32, f32)], got: &[(u32, f32)]) -> Option<usize> {
    let cutoff = want.last()?.1;
    let only = |a: &[(u32, f32)], b: &[(u32, f32)]| a.iter().filter(|x| b.iter().all(|y| y.0 != x.0)).map(|x| x.1).collect::<Vec<f32>>();
    let (dropped, added) = (only(want, got), only(got, want));
    let distinct = |a: &[(u32, f32)]| a.iter().enumerate().all(|(i, x)| a[..i].iter().all(|y| y.0 != x.0));
    (want.len() == got.len() && distinct(want) && distinct(got) && dropped.iter().chain(&added).all(|v| *v == cutoff)).then_some(added.len())
}

/// The worst difference between the logits of the candidates both lists hold, over the largest recorded one.
pub fn logit_error(want: &[(u32, f32)], got: &[(u32, f32)]) -> f64 {
    let (g, w): (Vec<f32>, Vec<f64>) = want.iter().filter_map(|w| got.iter().find(|g| g.0 == w.0).map(|g| (g.1, f64::from(w.1)))).unzip();
    max_err_scaled(&g, &w)
}

/// A block compared twice.
pub struct Compared {
    /// Each layer from the reference's output of the one before, and the drafts from its candidates.
    pub alone: Comparison,
    /// Candidates at the cutoff that differ, from the reference's hidden states; None if any other does.
    pub swapped: Option<usize>,
    /// The worst [`logit_error`] of its rows' candidates.
    pub logits: f64,
    /// The block run through. Its drafts are counted, not judged: the reference's own change with rounding.
    pub through: Comparison,
}

impl Compared {
    pub fn passes(&self) -> bool { self.swapped.is_some() && self.logits <= LOGIT_TOL && self.alone.wrong.is_none() && self.alone.worst() <= LAYER_TOL && self.through.worst() <= BLOCK_TOL }
}

/// Value `counter` of the seeded stream: splitmix64.
fn mix(seed: u64, counter: u64) -> u64 {
    let mut z = seed.wrapping_add((counter + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The first `count` tap values of a run, uniform in [-1, 1) and rounded to BF16.
pub fn taps(seed: u64, count: usize) -> Vec<u16> {
    (0..count as u64).map(|i| f2bf((mix(seed, i) >> 40) as f32 / (1u64 << 23) as f32 - 1.0)).collect()
}

/// A recording and the runs it holds.
pub struct Recording {
    pub runs: Vec<Run>,
    file: Checkpoint,
}

impl Recording {
    /// Opens the directory `record.py` wrote for the drafter `s`. A run that `s` cannot draft is an error.
    pub fn open(dir: &Path, s: &DrafterSpec) -> Result<Self> {
        let file = Checkpoint::open_dir(&crate::weights::resolve_checkpoint_dir(dir)?)?;
        let table: Vec<i64> = bytes(&file, "runs", "I64")?.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect();
        ensure!(!table.is_empty() && table.len().is_multiple_of(5), "the recording's table of runs has {} values", table.len());
        let runs = table.chunks(5).map(|r| {
            let at = |i: usize| u32::try_from(r[i]).with_context(|| format!("the recording's table of runs holds {}", r[i]));
            let run = Run { rows: at(0)?, start: at(1)?, context: at(2)?, seed: r[3] as u64, anchor: at(4)? };
            run.check(s).with_context(|| format!("the recording holds {run:?}"))?;
            Ok(run)
        }).collect::<Result<_>>()?;
        Ok(Recording { runs, file })
    }

    /// The taps of run `i`, checked against the first ones the script recorded.
    pub fn taps(&self, s: &DrafterSpec, i: usize) -> Result<Vec<u16>> {
        let first = self.bf16(i, "first_taps")?;
        let v = taps(self.runs[i].seed, (self.runs[i].context * s.tap_width()) as usize);
        ensure!(v.starts_with(&first), "run {i}'s taps are not the ones recorded: the generators differ");
        Ok(v)
    }

    pub fn expected(&self, s: &DrafterSpec, i: usize) -> Result<Expected> {
        let (rows, h, k) = (self.runs[i].rows as usize, s.hidden as usize, s.top_k as usize);
        let layers = self.bf16(i, "layers")?;
        let hidden = self.bf16(i, "hidden")?;
        let words = |name, dtype| Ok::<_, anyhow::Error>(bytes(&self.file, &format!("run.{i}.{name}"), dtype)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>());
        let (tokens, scores) = (words("drafts", "I32")?, words("scores", "F32")?);
        let (ids, logits) = (words("candidates", "I32")?, self.bf16(i, "logits")?);
        ensure!(layers.len() == s.layers as usize * rows * h && hidden.len() == rows * h && tokens.len() == rows - 1
            && [scores.len(), ids.len(), logits.len()] == [(rows - 1) * k; 3],
            "run {i} was recorded from another drafter");
        if let Some(id) = ids.iter().find(|&&id| id >= s.vocab) { bail!("run {i} holds candidate {id}, outside the vocabulary of {}", s.vocab); }
        check_drafts(&tokens, &ids, k).with_context(|| format!("run {i} of the recording"))?;
        let drafts = tokens.iter().zip(scores.chunks(k)).map(|(&token, row)| {
            let mut row: Vec<f32> = row.iter().map(|&b| f32::from_bits(b)).collect();
            row.sort_by(|a, b| b.total_cmp(a));
            Choice { token, margin: row.get(1).map_or(f64::INFINITY, |second| (row[0] - second) as f64) }
        }).collect();
        let candidates = ids.chunks(k).zip(logits.chunks(k)).map(|(i, l)| i.iter().copied().zip(l.iter().map(|&v| bf2f(v))).collect()).collect();
        Ok(Expected { layers: layers.chunks(rows * h).map(<[u16]>::to_vec).collect(), hidden, candidates, drafts })
    }

    fn bf16(&self, i: usize, name: &str) -> Result<Vec<u16>> {
        Ok(bytes(&self.file, &format!("run.{i}.{name}"), "BF16")?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
    }
}

/// Whether each recorded draft is one of its `k` recorded candidates, as the selector's choice always is.
pub fn check_drafts(drafts: &[u32], candidates: &[u32], k: usize) -> Result<()> {
    for (d, (token, from)) in drafts.iter().zip(candidates.chunks(k)).enumerate() {
        ensure!(from.contains(token), "draft {} is token {token}, which is not one of its candidates", d + 1);
    }
    Ok(())
}

fn bytes(file: &Checkpoint, name: &str, dtype: &str) -> Result<Vec<u8>> {
    let t = file.tensors.get(name).with_context(|| format!("the recording has no {name}"))?;
    ensure!(t.dtype == dtype, "the recording's {name} is {}, not {dtype}", t.dtype);
    let mut out = vec![];
    file.read_into(t, &mut out)?;
    Ok(out)
}

/// Compares a block's layer outputs, normalized output and drafts with the recorded ones.
pub fn compare(s: &DrafterSpec, want: &Expected, layers: &[Vec<u16>], hidden: &[u16], drafts: &[u32]) -> Comparison {
    let h = s.hidden as usize;
    let worst = |got: &[u16], want: &[u16]| if got.len() != want.len() { f64::INFINITY } else {
        got.chunks(h).zip(want.chunks(h)).map(|(g, w)| {
            max_err_scaled(&g.iter().map(|&x| bf2f(x)).collect::<Vec<_>>(), &w.iter().map(|&x| bf2f(x) as f64).collect::<Vec<_>>())
        }).fold(0.0, f64::max)
    };
    let mut errs: Vec<f64> = want.layers.iter().enumerate().map(|(l, w)| layers.get(l).map_or(f64::INFINITY, |g| worst(g, w))).collect();
    errs.push(worst(hidden, &want.hidden));
    let n = want.drafts.len();
    let equal = want.drafts.iter().zip(drafts).take_while(|(w, &g)| w.token == g).count();
    let changed = n - want.drafts.iter().zip(drafts).filter(|(w, &g)| w.token == g).count();
    let close = equal == n || (drafts.len() == n && want.drafts[equal].margin <= SCORE_TOL);
    Comparison { layers: errs, equal, changed, excepted: if close { n - equal } else { 0 }, wrong: (!close).then_some(equal) }
}

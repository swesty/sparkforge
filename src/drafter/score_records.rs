//! What a recording run saves of the blocks a drafter makes at every output position (OpenSpec change `record-draft-scores`;
//! `verify::record_scores` runs it), and the comparison of a round with it.
use super::reference::Ranked;
use crate::speculation::agreed;
use anyhow::{Context, Result};

/// The drafter's block at one output position.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Scored {
    pub drafts: Vec<u32>,
    /// Drafts in a row that plain decode emits too.
    pub agreed: usize,
    /// Whether the output's end cut `agreed` off.
    pub cut: bool,
    /// The selector's scores of each draft position's candidates, best first.
    pub scores: Vec<Vec<f64>>,
    /// Which of its position's scores each draft has, 0 for the best. The kernel's rounding can prefer one just below it.
    pub draft_ranks: Vec<usize>,
}

impl Scored {
    /// `drafts` with each position's scores. `None` if a draft is not among its position's candidates.
    pub fn new(drafts: Vec<u32>, ranked: Vec<Ranked>) -> Option<Self> {
        let draft_ranks = ranked.iter().map(|r| r.draft).collect::<Option<_>>()?;
        Some(Self { drafts, agreed: 0, cut: false, scores: ranked.into_iter().map(|r| r.scores).collect(), draft_ranks })
    }
}

/// A prompt's plain output, and the block drafted from each of its tokens but the last.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Recorded {
    pub output: Vec<u32>,
    pub blocks: Vec<Scored>,
}

impl Recorded {
    /// `blocks` with how many of their drafts `output` goes on to emit.
    pub fn new(output: Vec<u32>, mut blocks: Vec<Scored>) -> Self {
        for (at, b) in blocks.iter_mut().enumerate() {
            let next = &output[at + 1..];
            (b.agreed, b.cut) = agreed(&b.drafts, &next[..next.len().min(b.drafts.len())]);
        }
        Self { output, blocks }
    }

    /// How a round differs that started with output token `at` pending, made `drafts` and emitted `emitted`, if it does.
    pub fn differs(&self, at: usize, drafts: &[u32], emitted: &[u32]) -> Option<String> {
        let Some(block) = self.blocks.get(at) else { return Some(format!("has no recorded block: the record holds {}", self.blocks.len())); };
        let next = &self.output[at + 1..];
        if drafts != block.drafts {
            return Some(format!("drafted {drafts:?}, recorded {:?}", block.drafts));
        }
        // The budget can cut the last round's tokens short.
        let want = &next[..next.len().min(block.agreed + 1)];
        (emitted != want).then(|| format!("emitted {emitted:?}, recorded {want:?}"))
    }

    /// The JSON line of prompt `name`, whose blocks of `rows` rows were scored with the 4-bit copy of the head (`draft_head`) or
    /// the full one.
    pub fn line(mut self, name: &serde_json::Value, rows: u32, draft_head: bool) -> Result<serde_json::Value> {
        // The scores are f32 on the device; more digits only make the file larger.
        self.blocks.iter_mut().flat_map(|b| b.scores.iter_mut().flatten()).for_each(|v| *v = (*v * 1e4).round() / 1e4);
        let drafts = self.blocks.first().context("nothing was recorded")?.drafts.len();
        Ok(serde_json::json!({ "name": name, "drafts": drafts, "block_rows": rows, "head": if draft_head { "4-bit" } else { "full" }, "recorded": self }))
    }
}

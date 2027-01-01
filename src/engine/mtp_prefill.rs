//! The MTP prefill and the first round's inputs (OpenSpec change `add-mtp-speculative-decoding`,
//! task 5.2; designs D1 and D7).
//!
//! The target ingests the prompt one decode step per position, as plain `generate` does on Flash
//! Next. The MTP layer at position p reads the token at p + 1 and the target's final pre-mixer
//! streams at p (`Output(MixFinal, "wide")`, which the next step overwrites), so it covers
//! positions 0..P - 2 of a P-token prompt; position P - 1 is the first round's catch-up row 0.
//! After the target's step at p the host copies those streams on the device into row p mod 8 of
//! the 8-row MTP input; when the row is the group's last, the MTP layer runs over the group at
//! 8 rows, cut after its last cache write ([`DecodeProgram::bind_mtp_caches`], SHA-1433).
//! Positions past the last whole group run one at a time at one row, so no row of the prefill writes
//! a cache entry at a position it does not own. A prompt that went in as chunks takes the blocks of
//! [`super::mtp_blocks`] instead.
//!
//! After the prompt's last step the header holds P and the target's first token y. The first
//! round ([`super::round`]) then runs with B = P - 1 and j = 0 (D1): the catch-up's row 0 takes
//! y, the target's streams at P - 1 and position P - 1, and its other rows positions P..P + k
//! (computed and never read).
use super::binding::BoundDecode;
#[cfg(feature = "cuda")]
use super::binding::Buffer;
use super::program::DecodeProgram;
#[cfg(feature = "cuda")]
use super::program::{MtpPart, Stage};
use crate::codegen::Generated;
use crate::plan::MTP_PREFILL_ROWS;
use anyhow::Result;
#[cfg(feature = "cuda")]
use anyhow::Context;

/// MTP positions of a `prompt`-token prompt (0..prompt - 2) that run in whole groups of 8: the
/// first `grouped_positions(prompt)` of them; the rest run at one row each.
pub fn grouped_positions(prompt: usize) -> usize {
    let rows = MTP_PREFILL_ROWS as usize;
    prompt.saturating_sub(1) / rows * rows
}

impl DecodeProgram<'_> {
    /// The MTP prefill's launch lists: the MTP layer at 8 rows (a whole group) and at one row (a
    /// position past the last group), each through its cache writes only and on its own input buffers.
    pub fn bind_mtp_prefill<'a>(&self, generated: &'a Generated) -> Result<[BoundDecode<'a>; 2]> {
        Ok([self.bind_mtp_caches(generated, MTP_PREFILL_ROWS)?, self.bind_mtp_caches(generated, 1)?])
    }
}

/// The host side of the MTP prefill and the first round's inputs over one arena (module comment).
#[cfg(feature = "cuda")]
pub struct MtpPrefill {
    /// `capture_also` indices of the 8-row and the one-row MTP lists.
    group: usize,
    single: usize,
    /// Positions run in whole groups (all at one row when `grouped` is false).
    grouped: usize,
    prompt: Vec<u32>,
    drafts: u32,
    /// One token's final pre-mixer streams.
    stream_bytes: u64,
}

#[cfg(feature = "cuda")]
fn position_slots(first: usize, rows: usize) -> Result<Vec<u8>> {
    let slot = crate::codegen::ROW_POSITION_BYTES as usize;
    let mut b = vec![0u8; rows * slot];
    for i in 0..rows {
        b[i * slot..i * slot + 4].copy_from_slice(&i32::try_from(first + i)?.to_le_bytes());
    }
    Ok(b)
}

#[cfg(feature = "cuda")]
impl MtpPrefill {
    /// The prefill of `prompt` over the lists captured at `group` (8 rows) and `single` (one row);
    /// with `grouped` false every position runs at one row (the per-token reference).
    pub fn new(program: &DecodeProgram<'_>, group: usize, single: usize, prompt: &[u32], grouped: bool) -> Result<Self> {
        let m = &program.plan.model;
        let h = m.hybrid.as_ref().context("the MTP prefill needs a hybrid plan")?;
        let drafts = program.plan.mtp.as_ref().context("the MTP prefill needs the MTP layer planned (--mtp)")?.drafts;
        anyhow::ensure!(!prompt.is_empty(), "the MTP prefill needs a prompt");
        Ok(Self {
            group,
            single,
            grouped: if grouped { grouped_positions(prompt.len()) } else { 0 },
            prompt: prompt.to_vec(),
            drafts,
            stream_bytes: u64::from(h.hc.streams) * u64::from(m.hidden) * 2,
        })
    }

    /// The MTP prefill's work after the target's step at prompt position `p`.
    ///
    /// # Safety
    /// As [`super::graph::DecodeGraph::replay_also`]: the step at `p` has been enqueued on the
    /// graph's stream and every prompt token is below the vocabulary.
    pub unsafe fn after_step(&self, graph: &mut super::graph::DecodeGraph<'_>, p: usize) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.feed(graph, p, self.grouped, None) }
    }

    /// The whole MTP prefill from the prompt's final streams at `streams`, one position's after
    /// another (task 5.5), for a plan without blocks ([`super::mtp_blocks`]): what [`Self::after_step`]
    /// does at every position, after the prompt went in as chunks
    /// ([`super::chunk::ChunkRunner::ingest_streams`]). With `by_row` every position runs at one row,
    /// the reference of `verify`.
    ///
    /// # Safety
    /// As [`Self::after_step`] after the prompt's last step, and `streams` must hold the final streams
    /// of every prompt position, `[positions][streams][hidden]` BF16, as live device memory of the
    /// graph's context that stays allocated until the queued work has run.
    pub unsafe fn from_streams(&self, graph: &mut super::graph::DecodeGraph<'_>, streams: u64, by_row: bool) -> Result<()> {
        let grouped = if by_row { 0 } else { self.grouped };
        for p in 0..self.prompt.len() {
            // SAFETY: the caller's; position p's streams are row p.
            unsafe { self.feed(graph, p, grouped, Some(streams + p as u64 * self.stream_bytes)) }?;
        }
        Ok(())
    }

    /// Position `p`'s part of the MTP prefill, whose first `grouped` positions run in groups, its final streams read from `source` (a device
    /// address) or, without one, from the step's `Output(MixFinal, "wide")`.
    unsafe fn feed(&self, graph: &mut super::graph::DecodeGraph<'_>, p: usize, grouped: usize, source: Option<u64>) -> Result<()> {
        use Buffer::{Output, View};
        if p + 1 >= self.prompt.len() {
            return Ok(());
        }
        let copy = |graph: &mut super::graph::DecodeGraph<'_>, dst: Buffer| -> Result<()> {
            match source {
                // SAFETY: the caller's.
                Some(src) => unsafe { graph.copy_in(src, dst, self.stream_bytes) },
                None => graph.copy(Output(Stage::MixFinal, "wide"), dst, self.stream_bytes),
            }
        };
        let tokens = |from: usize, n: usize| -> Vec<u8> { self.prompt[from + 1..from + 1 + n].iter().flat_map(|&t| (t as i32).to_le_bytes()).collect() };
        if p < grouped {
            let rows = MTP_PREFILL_ROWS as usize;
            let st = Stage::Mtp { part: MtpPart::Input, rows: MTP_PREFILL_ROWS };
            let row = p % rows;
            if row == 0 {
                graph.write(Output(st, "tokens"), &tokens(p, rows))?;
                graph.write(View(st, "positions", 0), &position_slots(p, rows)?)?;
            }
            copy(graph, View(st, "hidden", row as u64 * self.stream_bytes))?;
            if row + 1 == rows {
                unsafe { graph.replay_also(self.group) }.with_context(|| format!("the MTP prefill's group at {}", p + 1 - rows))?;
            }
        } else {
            let st = Stage::Mtp { part: MtpPart::Input, rows: 1 };
            graph.write(Output(st, "tokens"), &tokens(p, 1))?;
            graph.write(View(st, "positions", 0), &position_slots(p, 1)?)?;
            copy(graph, Output(st, "hidden"))?;
            unsafe { graph.replay_also(self.single) }.with_context(|| format!("the MTP prefill at {p}"))?;
        }
        Ok(())
    }

    /// The first round's inputs after the prompt's last step (module comment): the target's
    /// streams at P - 1 and the pending token y into the catch-up's row 0, the catch-up's
    /// positions P - 1..P - 1 + k, and j = 0.
    pub fn first_round(&self, graph: &mut super::graph::DecodeGraph<'_>) -> Result<()> {
        // SAFETY: no address is read.
        unsafe { self.first_round_from(graph, None) }
    }

    /// [`Self::first_round`] with the target's streams at P - 1 read from row P - 1 of the final
    /// streams at `streams` ([`Self::from_streams`]) when given.
    ///
    /// # Safety
    /// As [`Self::from_streams`] for `streams`.
    pub unsafe fn first_round_from(&self, graph: &mut super::graph::DecodeGraph<'_>, streams: Option<u64>) -> Result<()> {
        use Buffer::{Header, Output, Scratch, Wide};
        let rows = self.drafts + 1;
        let row0 = Wide(Stage::MixFinal, "wide", rows);
        match streams {
            // SAFETY: the caller's; row P - 1 is the prompt's last position.
            Some(base) => unsafe { graph.copy_in(base + (self.prompt.len() as u64 - 1) * self.stream_bytes, row0, self.stream_bytes) }?,
            None => graph.copy(Output(Stage::MixFinal, "wide"), row0, self.stream_bytes)?,
        }
        graph.copy(Header("token"), Output(Stage::Mtp { part: MtpPart::Input, rows }, "tokens"), 4)?;
        graph.write(Wide(Stage::Embed, "positions", rows), &position_slots(self.prompt.len() - 1, rows as usize)?)?;
        graph.write(Scratch("accepted"), &0i32.to_le_bytes())
    }
}

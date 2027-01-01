//! The speculative round (OpenSpec change `add-mtp-speculative-decoding`, task 5.1; designs D1 to
//! D4 and D8): one launch list, captured once per (drafts k, index sharing, sampling), that runs a
//! whole round on the device with no host work in it.
//!
//! The target has processed positions below P = `Header("position")`; the pending token y is
//! `Header("token")`. In order:
//!
//! 1. **Catch-up.** The MTP layer at k + 1 rows over positions B..B + k, B the previous round's P.
//!    It reads what the previous round left: its verify rows' positions (`Wide(Embed, "positions")`)
//!    and final pre-mixer streams (`Wide(MixFinal, "wide")`), and the tokens after those positions,
//!    which the accept kernel wrote to the catch-up's `tokens` (its `next`). Rows past the previous
//!    round's j are computed and never read.
//! 2. **Row j.** `state_select` with the round's row table copies the catch-up's row j (j =
//!    `Scratch("accepted")`, the previous round's) of the final mixer's output and streams into the
//!    one-row MTP buffers.
//! 3. **Draft 1.** The target's `lm_head` and an argmax over that row, into draft slot 0
//!    (`Wide(Embed, "drafts")`).
//! 4. **Drafts 2..k.** `verify_row_positions` writes P + i into `Wide(Embed, "draft_positions")`;
//!    draft d runs the MTP layer at one row at position P + d - 2 on draft d - 1's token and the
//!    previous MTP row's streams, sharing the catch-up's selection (design D6) or running its own
//!    indexer, into draft slot d - 1.
//! 5. **Verify.** The target at k + 1 rows over y and the drafts (design D2), its PLE rows found on
//!    the device in the resident table (D5).
//! 6. **Accept** (D4): `accept_greedy` on the rows' argmax, or `sample_rows_partials` and
//!    `accept_sampled`. It moves the header, writes the result ring, j and the next catch-up's tokens.
//! 7. **Select** (D3): `state_select` copies the conv and PLE histories of verify row j into the
//!    committed slots, and the count of kept rows, j + 1, to where the next round's verify pass reads
//!    how many logged updates `gdn_recurrence_m<M>` applies to each GDN state first.
//!
//! The host writes the round's tables once ([`write_round_tables`]); the first round's inputs (the
//! prefill's last streams and position, y, j = 0) are [`super::mtp_prefill::MtpPrefill::first_round`]'s.
use super::arena::Arena;
use super::binding::{Binder, BoundDecode, Buffer};
use super::mtp::MtpInputs;
use super::program::{DecodeProgram, MtpPart, Stage};
use super::verify_pass::SelectCopy;
use crate::codegen::{Generated, ROW_POSITION_BYTES};
#[cfg(feature = "cuda")]
use crate::codegen::STOP_TOKEN_SLOTS;
use anyhow::{ensure, Context, Result};

/// Rounds the host replays before it reads the result ring (design D8); the ring has a slot per
/// round of a batch.
pub const ROUND_BATCH: u32 = 8;

impl DecodeProgram<'_> {
    /// The round's launch list (module comment), greedy or with temperature sampling (`sample`),
    /// with or without index sharing across drafts.
    pub fn bind_round<'a>(&self, generated: &'a Generated, sample: bool, index_share: bool) -> Result<BoundDecode<'a>> {
        use Buffer::{Header, Output, RowView, Scratch, Wide};
        use MtpPart::{Input, MixFinal};
        let k = self.plan.mtp.as_ref().context("a speculative round needs the MTP layer planned (--mtp)")?.drafts;
        let rows = k + 1;
        let arch = self.plan.target.arch;
        let mut round = BoundDecode::default();
        let next = Output(Stage::Mtp { part: Input, rows }, "tokens");
        let draft = |d: u32| RowView(Stage::Embed, "drafts", rows, u64::from(d - 1) * 4);
        let row_positions = RowView(Stage::Embed, "positions", rows, 0);

        // 1. The catch-up over the previous round's rows.
        round.extend(self.bind_mtp_from(generated, rows, Some(MtpInputs {
            tokens: next,
            hidden: Wide(Stage::MixFinal, "wide", rows),
            positions: Some(row_positions),
            anchors: None,
            token_out: None,
        }))?);
        // 2. Its row j into the one-row buffers, then 3. draft 1.
        let mut b = Binder::new(generated, arch)?;
        b.add(Stage::Mtp { part: MixFinal, rows: 1 }, "state_select", &[
            ("accepted", Scratch("accepted")),
            ("copies", Scratch("row_copies")),
            ("copy_count", Scratch("row_copy_count")),
        ])?;
        round.extend(b.bound);
        round.extend(self.bind_mtp_head(generated, draft(1))?);
        // 4. Drafts 2..k.
        if k > 1 {
            let mut b = Binder::new(generated, arch)?;
            b.add(Stage::Embed, "verify_row_positions", &[
                ("pos", Header("position")),
                ("row_positions", Wide(Stage::Embed, "draft_positions", rows)),
            ])?;
            round.extend(b.bound);
            for d in 2..=k {
                let inputs = MtpInputs {
                    tokens: draft(d - 1),
                    hidden: Output(Stage::Mtp { part: MixFinal, rows: 1 }, "wide"),
                    positions: Some(RowView(Stage::Embed, "draft_positions", rows, u64::from(d - 2) * ROW_POSITION_BYTES)),
                    anchors: Some(row_positions),
                    token_out: Some(draft(d)),
                };
                round.extend(if index_share {
                    self.bind_mtp_shared_from(generated, Some(inputs))?
                } else {
                    self.bind_mtp_from(generated, 1, Some(inputs))?
                });
            }
        }
        // 5. Verify, 6. accept, 7. select.
        round.extend(self.bind_verify_with(generated, rows, true)?);
        round.extend(self.bind_accept(generated, rows, sample, next)?);
        round.extend(self.bind_state_select(generated)?);
        ensure!(
            !index_share || k == 1 || round.launches.iter().any(|l| l.kernel.entry == "qsa_draft_selection"),
            "the shared drafts' selection kernel is not generated"
        );
        round.require_complete()?;
        Ok(round)
    }

    /// Accept over the verify pass's `rows` rows (design D4), greedy or sampled. `next` takes the committed
    /// tokens after the round's first position, `rows` of them.
    pub(crate) fn bind_accept<'a>(&self, generated: &'a Generated, rows: u32, sample: bool, next: Buffer) -> Result<BoundDecode<'a>> {
        use Buffer::{Header, Scratch, Wide};
        let held = self.plan.buffer_rows(rows);
        let drafts = Wide(Stage::Embed, "drafts", held);
        let [greedy, sampled] = crate::codegen::accept_entries(self.plan, rows - 1);
        let state = [
            ("stop_tokens", Scratch("stop_tokens")),
            ("token", Header("token")),
            ("pos", Header("position")),
            ("remaining", Header("remaining")),
            ("finished", Scratch("finished")),
            ("history", Scratch("token_history")),
            ("accepted", Scratch("accepted")),
            ("ring_slot", Scratch("ring_slot")),
            ("ring", Scratch("result_ring")),
            ("counters", Scratch("accept_counters")),
            ("rounds", Scratch("rounds")),
            ("next", next),
        ];
        let mut b = Binder::new(generated, self.plan.target.arch)?;
        if sample {
            let sampler = [("temperature", Header("temperature")), ("seed", Header("seed")), ("rng_offset", Header("rng_offset"))];
            b.add_grid(Stage::Head, "sample_rows_partials", &[
                &[("logits", Wide(Stage::Head, "logits", held))][..],
                &sampler,
                &[("drafts", drafts), ("partials", Scratch("row_partials"))],
            ].concat(), |[blocks, _, z]| [blocks, rows, z])?;
            b.add(Stage::Head, &sampled, &[
                &[("drafts", drafts), ("partials", Scratch("row_partials"))][..],
                &sampler,
                &state,
            ].concat())?;
        } else {
            b.add(Stage::Head, &greedy, &[&[("drafts", drafts), ("argmax", Wide(Stage::Head, "argmax", held))][..], &state].concat())?;
        }
        Ok(b.bound)
    }

    /// Everything speculative decode runs over one arena, for its memory
    /// ([`super::memory::DecodeMemory::prepare_round`]): the decode step (the prompt's last
    /// position and plain steps), the MTP load (the widened norms, D11), the MTP prefill at 8 rows
    /// and one (D7, [`super::mtp_prefill`]) and the round.
    pub fn bind_speculation<'a>(&self, generated: &'a Generated, sample: bool, index_share: bool) -> Result<BoundDecode<'a>> {
        let mut all = self.bind_with_sampling(generated, sample)?;
        all.extend(self.bind_mtp_load(generated)?);
        for part in self.bind_mtp_prefill(generated)? {
            all.extend(part);
        }
        all.extend(self.bind_round(generated, sample, index_share)?);
        all.require_complete()?;
        Ok(all)
    }

    /// The round's row table for an arena at device address `base`: the catch-up's row j of the
    /// final mixer's output, and of its streams when a later draft reads them, into the one-row
    /// MTP buffers (step 2 of the module comment).
    pub fn row_copies(&self, arena: &Arena, base: u64) -> Result<Vec<SelectCopy>> {
        let m = &self.plan.model;
        let h = m.hybrid.as_ref().context("the round needs a hybrid plan")?;
        let k = self.plan.mtp.as_ref().context("the round needs the MTP layer planned (--mtp)")?.drafts;
        let at = |rows, name| -> Result<u64> { Ok(base + arena.range(Buffer::Output(Stage::Mtp { part: MtpPart::MixFinal, rows }, name))?.start) };
        let hidden = u64::from(m.hidden) * 2;
        let mut copies = vec![SelectCopy { dst: at(1, "mixed")?, src: at(k + 1, "mixed")?, stride: hidden, bytes: hidden }];
        if k > 1 {
            let wide = hidden * u64::from(h.hc.streams);
            copies.push(SelectCopy { dst: at(1, "wide")?, src: at(k + 1, "wide")?, stride: wide, bytes: wide });
        }
        for c in &copies {
            ensure!(c.dst % 16 == 0 && c.src % 16 == 0 && c.bytes % 16 == 0, "a row copy is not in 16-byte units: {c:?}");
        }
        Ok(copies)
    }
}

/// The tables the round reads, written once before its first replay: both `state_select` tables, the
/// counts of kept rows (none kept yet), the stop tokens (unused slots -1), "no draft" in the verify pass's last draft slot (which
/// `sample_rows_partials` reads for row k), and the device PLE rows' multipliers, head sizes and
/// first rows and shard addresses.
#[cfg(feature = "cuda")]
pub fn write_round_tables(
    graph: &mut super::graph::DecodeGraph<'_>,
    program: &DecodeProgram<'_>,
    memory: &super::memory::DecodeMemory,
    checkpoint: &crate::weights::Checkpoint,
    stop_tokens: &[u32],
) -> Result<()> {
    use Buffer::{RowView, Scratch};
    let k = program.plan.round_drafts().context("the round needs a drafter planned (--mtp or --drafter)")?;
    ensure!(stop_tokens.len() <= STOP_TOKEN_SLOTS as usize, "{} stop tokens, more than the round's {STOP_TOKEN_SLOTS} slots", stop_tokens.len());
    let base = graph.arena_address();
    let table = |copies: Vec<SelectCopy>| -> (Vec<u8>, Vec<u8>) {
        (copies.iter().flat_map(|c| c.to_le_bytes()).collect(), (copies.len() as i32).to_le_bytes().to_vec())
    };
    let (select, select_count) = table(program.select_copies(memory.arena(), base)?);
    graph.write(Scratch("select_copies"), &select)?;
    graph.write(Scratch("select_copy_count"), &select_count)?;
    graph.write(Scratch("gdn_accepted"), &DecodeProgram::accepted_counts())?;
    // Only the MTP layer reads its own last pass.
    if program.plan.mtp.is_some() {
        let (rows, rows_count) = table(program.row_copies(memory.arena(), base)?);
        graph.write(Scratch("row_copies"), &rows)?;
        graph.write(Scratch("row_copy_count"), &rows_count)?;
    }
    let stops: Vec<u8> = (0..STOP_TOKEN_SLOTS as usize)
        .flat_map(|i| stop_tokens.get(i).map_or(-1, |&t| t as i32).to_le_bytes())
        .collect();
    graph.write(Scratch("stop_tokens"), &stops)?;
    graph.write(RowView(Stage::Embed, "drafts", k + 1, u64::from(k) * 4), &(-1i32).to_le_bytes())?;

    let table = &memory.weights().ple_table;
    let hash = super::ple::PleHash::new(&program.plan.model, checkpoint, table)?;
    let words = |v: &mut dyn Iterator<Item = i64>| -> Vec<u8> { v.flat_map(i64::to_le_bytes).collect() };
    graph.write(Scratch("ple_multipliers"), &words(&mut hash.multipliers().iter().copied()))?;
    graph.write(Scratch("ple_sizes"), &words(&mut table.heads.iter().map(|&(_, n)| n as i64)))?;
    graph.write(Scratch("ple_offsets"), &words(&mut table.heads.iter().map(|&(first, _)| first as i64)))?;
    ensure!(table.shards.iter().all(|s| s.len() == 2), "the device PLE rows need a quantized table (weights and scales per shard)");
    let shard = |i: usize| -> Result<Vec<u8>> {
        let mut out = vec![];
        for s in &table.shards {
            out.extend(graph.tensor_address(&s[i])?.to_le_bytes());
        }
        Ok(out)
    };
    let (weights, scales) = (shard(0)?, shard(1)?);
    graph.write(Scratch("ple_shard_weights"), &weights)?;
    graph.write(Scratch("ple_shard_scales"), &scales)?;
    Ok(())
}

//! Checked device layout for Flash Next's batch-one decode state and workspaces.
use super::{
    binding::{BoundDecode, Buffer, Launch},
    program::{DecodeProgram, Stage},
};
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::ops::Range;

const ALIGNMENT: u64 = 256;

#[derive(Debug)]
pub struct Arena {
    ranges: BTreeMap<Buffer, Range<u64>>,
    bytes: u64,
}

/// A value's size and the first and last steps, both included, during which it must stay intact.
#[derive(Clone, Copy, Debug)]
pub(super) struct Lifetime {
    pub bytes: u64,
    pub first: usize,
    pub last: usize,
}

impl Arena {
    /// Places each value at the lowest free offset, so that two values share bytes only when their
    /// lifetimes do not overlap. Those with the most bytes times steps go first: they have the fewest
    /// places, and small or short-lived ones placed early would split the space that they could reuse.
    pub(super) fn overlay(values: &BTreeMap<Buffer, Lifetime>) -> Result<Self> {
        let mut order: Vec<_> = values.iter().map(|(&buffer, &life)| (buffer, life)).collect();
        let steps = |life: Lifetime| life.last.saturating_sub(life.first) as u128 + 1;
        order.sort_by_key(|&(buffer, life)| (std::cmp::Reverse(u128::from(life.bytes) * steps(life)), life.first, buffer));
        let mut arena = Arena { ranges: BTreeMap::new(), bytes: 0 };
        for (buffer, life) in order {
            ensure!(life.bytes > 0 && life.first <= life.last, "invalid lifetime for {buffer:?}: {life:?}");
            let mut live: Vec<_> = arena.ranges.iter()
                .filter(|(other, _)| values[other].last >= life.first && values[other].first <= life.last)
                .map(|(_, range)| range.clone()).collect();
            live.sort_by_key(|range| range.start);
            let mut start = 0u64;
            for range in live {
                if start.checked_add(life.bytes).is_some_and(|end| end <= range.start) {
                    break;
                }
                start = start.max(range.end.checked_next_multiple_of(ALIGNMENT).context("arena alignment overflows")?);
            }
            let end = start.checked_add(life.bytes).context("arena size overflows")?;
            arena.ranges.insert(buffer, start..end);
            arena.bytes = arena.bytes.max(end);
        }
        Ok(arena)
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Every buffer the arena holds.
    pub fn buffers(&self) -> impl Iterator<Item = Buffer> + '_ { self.ranges.keys().copied() }

    /// Resolve step-local buffers, persistent layer state, and aliases into producer outputs.
    /// Weights are resolved through the load plan.
    pub fn range(&self, buffer: Buffer) -> Result<Range<u64>> {
        let view = match buffer {
            Buffer::View(stage, name, offset) => Some((Buffer::Output(stage, name), offset)),
            Buffer::RowView(stage, name, rows, offset) => Some((Buffer::Wide(stage, name, rows), offset)),
            Buffer::LayerView(layer, name, offset) => Some((Buffer::Layer(layer, name), offset)),
            _ => None,
        };
        if let Some((whole, offset)) = view {
            let base = self.range(whole)?;
            ensure!(
                offset < base.end - base.start,
                "view {buffer:?} is outside its buffer"
            );
            let start = base.start + offset;
            // A verify row's injection logits sit at the mixer's down stride (324 values), and the
            // one kernel that takes them per row (`ple_conv_norm_apply`) reads them as scalars; a
            // draft token is one i32 of the drafts the accept kernels read whole.
            let align = match buffer {
                Buffer::RowView(_, "down", ..) => 2,
                Buffer::RowView(_, "drafts", ..) => 4,
                _ => 16,
            };
            ensure!(
                start.is_multiple_of(align),
                "view {buffer:?} is not {align}-byte aligned"
            );
            return Ok(start..base.end);
        }
        self.ranges
            .get(&buffer)
            .cloned()
            .with_context(|| format!("no decode arena buffer {buffer:?}"))
    }
}

impl DecodeProgram<'_> {
    /// Model state is zero-initialized. A history slot is a separate saved GDN conv history; ordinary
    /// decode uses slot zero. The GDN state has one copy whatever the slots: a verify pass logs its
    /// rows' updates instead (`gdn_log`). The caller must budget weights separately.
    pub fn arena(&self, bound: &BoundDecode<'_>, capacity: u32, history_slots: u32) -> Result<Arena> {
        use Buffer::{Header, Layer, Output, Scratch};
        ensure!(
            capacity > 0 && capacity <= self.plan.model.max_pos && capacity <= i32::MAX as u32,
            "invalid decode arena capacity {capacity}"
        );
        ensure!(
            history_slots > 0,
            "decode arena needs at least one history slot"
        );
        let model = &self.plan.model;
        let cap = u128::from(capacity);
        let mut sizes = BTreeMap::new();
        let mut reserve = |buffer, bytes: u128| -> Result<()> {
            let bytes = u64::try_from(bytes.max(16)).context("decode buffer size overflows")?;
            sizes
                .entry(buffer)
                .and_modify(|size: &mut u64| *size = (*size).max(bytes))
                .or_insert(bytes);
            Ok(())
        };
        // Header fields are separate aligned views so graph arguments can address them directly.
        for name in ["position", "token", "remaining", "rng_offset"] {
            reserve(Header(name), 8)?;
        }
        reserve(Scratch("token_history"), cap * 4)?;
        reserve(Output(Stage::Head, "logits"), u128::from(model.vocab) * 2)?;
        for item in &self.stages {
            if let Stage::Qsa { layer } = item.stage {
                let bytes = cap * u128::from(model.kv_dim());
                reserve(Layer(layer, "qsa_k"), bytes)?;
                reserve(Layer(layer, "qsa_v"), bytes)?;
            }
        }
        for launch in &bound.launches {
            for &arg in &launch.args {
                // A view's buffer is reserved even when no launch names it whole (the MTP layer's
                // per-row inputs).
                let whole = match arg {
                    Buffer::View(stage, name, _) => Output(stage, name),
                    Buffer::RowView(stage, name, rows, _) => Buffer::Wide(stage, name, rows),
                    Buffer::LayerView(layer, name, _) => Layer(layer, name),
                    arg => arg,
                };
                if let Some(bytes) = self.arena_bytes_for(launch, whole, cap, history_slots)? {
                    reserve(whole, bytes)?;
                }
            }
        }

        let mut arena = Arena {
            ranges: BTreeMap::new(),
            bytes: 0,
        };
        for (buffer, len) in sizes {
            let start = arena
                .bytes
                .checked_next_multiple_of(ALIGNMENT)
                .context("decode arena alignment overflows")?;
            let end = start
                .checked_add(len)
                .context("decode arena size overflows")?;
            arena.ranges.insert(buffer, start..end);
            arena.bytes = end;
        }
        for launch in &bound.launches {
            for &arg in &launch.args {
                if matches!(arg, Buffer::View(..) | Buffer::RowView(..) | Buffer::LayerView(..)) {
                    arena
                        .range(arg)
                        .with_context(|| format!("resolving {} argument", launch.kernel.entry))?;
                }
            }
        }
        self.check_row_inputs(&arena, bound)?;
        Ok(arena)
    }

    /// The MTP layer's inputs a caller may supply ([`super::mtp::MtpInputs`]) must hold every row
    /// the launch reads: `mtp_input_norm`'s token and streams per row of its grid, and
    /// `qsa_draft_selection`'s anchors, a 16-byte position slot per catch-up row. A buffer sized for
    /// one row in a wider program would otherwise be read past its end.
    fn check_row_inputs(&self, arena: &Arena, bound: &BoundDecode<'_>) -> Result<()> {
        let Some(h) = self.plan.model.hybrid.as_ref() else { return Ok(()) };
        let stream_bytes = u64::from(h.hc.streams) * u64::from(self.plan.model.hidden) * 2;
        let catch_up = self.plan.mtp.as_ref().map(|m| u64::from(m.drafts) + 1);
        for launch in &bound.launches {
            let needs: Vec<(&str, u64)> = match launch.kernel.entry.as_str() {
                "mtp_input_norm" => {
                    let rows = u64::from(launch.grid[1]);
                    vec![("tokens", rows * 4), ("hidden", rows * stream_bytes)]
                }
                "qsa_draft_selection" => vec![("anchors", catch_up.context("qsa_draft_selection without an MTP plan")? * crate::codegen::ROW_POSITION_BYTES)],
                _ => continue,
            };
            for (name, bytes) in needs {
                let at = launch.kernel.args.iter().position(|&a| a == name)
                    .with_context(|| format!("{} has no {name} argument", launch.kernel.entry))?;
                let arg = launch.args[at];
                let range = arena.range(arg).with_context(|| format!("resolving {} argument {name}", launch.kernel.entry))?;
                ensure!(
                    range.end - range.start >= bytes,
                    "{} reads {bytes} bytes of {name} ({arg:?}), which holds {}",
                    launch.kernel.entry,
                    range.end - range.start
                );
            }
        }
        Ok(())
    }

    pub(super) fn arena_bytes_for(
        &self,
        launch: &Launch<'_>,
        arg: Buffer,
        cap: u128,
        slots: u32,
    ) -> Result<Option<u128>> {
        use Buffer::{Header, Layer, ModelWeight, Null, Output, Packed, Scratch, View, Weight};
        if let Some(bytes) = self.mtp_arena_bytes(launch, arg)? {
            return Ok(Some(bytes));
        }
        if let Some(bytes) = self.verify_arena_bytes(launch, arg, cap, slots)? {
            return Ok(Some(bytes));
        }
        let p = self.plan;
        let m = &p.model;
        let h = m.hybrid.as_ref().expect("checked hybrid model");
        let u = u128::from;
        let hidden = u(m.hidden);
        let streams = u(h.hc.streams);
        let indexer = || p.qsa_indexer.as_ref().context("QSA indexer is not planned");
        let router = || p.moe_router.as_ref().context("MoE router is not planned");
        let moe = || p.moe_layer.as_ref().context("MoE layer is not planned");
        let mixed = || {
            moe()?
                .mixed
                .as_ref()
                .context("fused MoE workspace is not planned")
        };
        let size = match arg {
            Header("temperature" | "seed" | "sample_start") => 8,
            Weight(..) | ModelWeight(..) | Packed(..) | Null | View(..) | Header(..) | Buffer::RowView(..) | Buffer::LayerView(..) => {
                return Ok(None)
            }
            Layer(_, "ple_conv") => {
                hidden * streams * u(h.ple.conv_kernel - 1) * u(h.ple.ngram_size) * 2
            }
            Layer(_, "gdn_conv") => u128::from(h.gdn.conv_state_bytes()) * u(slots),
            Layer(_, "gdn_state") => u128::from(h.gdn.state_bytes()),
            Layer(_, "gdn_log") => u128::from(p.gdn_widths.first().context("the GDN recurrence has no width plan")?.log_bytes),
            // One saved ring per verify row past the committed slot (design D3).
            Layer(_, "ple_history_blocks") => {
                u128::from(crate::codegen::ple_history_bytes(p).context("a hybrid plan")?) * u(slots.saturating_sub(1).max(1))
            }
            Layer(_, "qsa_k" | "qsa_v") => cap * u(m.kv_dim()),
            Layer(_, "qsa_raw_ring") => u(crate::codegen::qsa_ring_slots(p, indexer()?)) * u(indexer()?.head_dim) * 2,
            Layer(_, "qsa_compressed_keys") => {
                (cap / u(indexer()?.compress_ratio)).max(1) * u(indexer()?.head_dim) * 2
            }
            Output(Stage::Ple { .. }, "embedding") => u(h.ple.embed_dim) * 2,
            Output(Stage::Ple { .. }, "key") => hidden * streams * 2,
            Output(Stage::Ple { .. }, "value") => hidden * 2,
            Output(Stage::Head, "logits") => u(m.vocab) * 2,
            Output(_, "wide" | "normalized") => hidden * streams * 2,
            Output(_, "mixed" | "block") => hidden * 2,
            Output(stage, "down") => {
                (u(h.hc.lowrank) + if stage == Stage::MixFinal { 0 } else { streams }) * 2
            }
            Output(Stage::Gdn { .. }, "projection") => {
                u(p.gdn
                    .as_ref()
                    .context("GDN projection is not planned")?
                    .in_proj_rows)
                    * 2
            }
            Output(Stage::Gdn { .. }, "attention") => u(h.gdn.value_dim()) * 2,
            Output(Stage::Qsa { .. }, "projection") => {
                (u(m.q_dim()) * (1 + u32::from(h.qsa.output_gate)) as u128
                    + 2 * u(m.kv_dim())
                    + u(h.qsa.index_qk_dim()))
                    * 2
            }
            Output(Stage::Qsa { .. }, "attention" | "queries") => u(m.q_dim()) * 2,
            Output(_, "index_queries") => u(indexer()?.heads) * u(indexer()?.head_dim) * 2,
            Output(_, "selected") => u(indexer()?.width) * 4,
            Output(_, "expert_ids" | "expert_weights") => u(router()?.topk) * 4,
            Output(_, "expert_activations") => u(moe()?.slots) * u(moe()?.inter) * 2,
            Output(_, "shared_gate") => 4,
            Scratch("sample_partials") => u(launch.kernel.grid[0]) * 12, // Candidate: two f32 and one i32.
            Scratch("ple_rows") => u(h.ple.embed_dim) * 9 / 16,
            Scratch("token_history" | "output_tokens") => cap * 4,
            Scratch("qsa_scores") => (cap / u(indexer()?.compress_ratio)) * 4,
            Scratch("qsa_counter" | "router_counter") => 4,
            // The tensor-core QSA attention's split partials and counters, sized for its largest
            // launch: the verify pass's rows over the MTP drafts' longer shared list.
            Scratch("qsa_attn_partials" | "qsa_attn_counter") => {
                let (rows, extra) = crate::codegen::qsa_tc_scratch_rows(p);
                if matches!(arg, Scratch("qsa_attn_counter")) {
                    u(rows) * u(m.kv_heads) * 4
                } else {
                    u128::from(crate::codegen::qsa_tc_partial_bytes(rows, m.kv_heads, m.heads, m.head_dim, indexer()?.width + extra))
                }
            }
            Scratch("router_logits") => u(router()?.experts) * 4,
            Scratch("moe_gate_up_partials") => u128::from(mixed()?.gu_workspace_bytes),
            Scratch("moe_gate_up_counters") => u128::from(mixed()?.gu_counter_bytes),
            Scratch("moe_down_partials") => u128::from(mixed()?.dn_workspace_bytes),
            Scratch("moe_down_counters") => u128::from(mixed()?.dn_counter_bytes),
            _ => bail!("no size for decode arena buffer {arg:?}"),
        };
        Ok(Some(size))
    }
}

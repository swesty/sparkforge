//! The target's verify pass and the round's state select (OpenSpec change
//! `add-mtp-speculative-decoding`, task 4.2; designs D2 and D3).
//!
//! One pass runs the target over `rows` rows at positions P..P + rows - 1, P being
//! `Header("position")`: row 0 is `Header("token")` (the last committed token), row i > 0 the
//! draft `Wide(Embed, "drafts")[i - 1]`. Every stage output has a width buffer, `Wide(stage, name,
//! rows)`, whose row i at a fixed stride holds what plain decode's `Output(stage, name)` holds for
//! position P + i. The width GEMV classes run once for all rows; every kernel with no width form
//! runs once per row in row order through `RowView`s, reading its position from the 16-byte slot
//! `verify_row_positions` wrote. Each QSA layer appends every row's K/V before any row attends, and
//! row i attends at its own position, so it sees exactly positions up to P + i.
//!
//! `gdn_recurrence_m<M>` first folds the rows the round before kept (the count in
//! `Scratch("gdn_accepted")`) from the layer's log into its state, then runs this pass's rows from it
//! and logs their updates, so the state holds everything before this pass. A plain step after a round
//! needs [`DecodeProgram::bind_state_fold`] first. `gemv_gdn_in_proj_m<M>` writes row i's conv window
//! into conv slot i + 1. Each PLE layer's ring advances in place, and is saved after row i into its
//! history block i. `state_select` then copies the count j + 1, conv slot j + 1 and PLE block j to where
//! the next round reads them, for the j drafts kept. The pass writes the
//! rows' logits to `Wide(Head, "logits")` and their argmax tokens to `Wide(Head, "argmax")`; it
//! never moves the header's position or token, which the accept kernels own.
use super::arena::Arena;
use super::binding::{Binder, BoundDecode, Buffer, Launch};
use super::program::{DecodeProgram, Stage};
use crate::codegen::{Generated, ROW_POSITION_BYTES, STATE_SELECT_COPY_BYTES};
use crate::plan::MoePath;
use anyhow::{bail, ensure, Context, Result};

/// A stage value the verify pass passes on: nothing, a width buffer, or a mixer's injection logits
/// (the `streams` values after the low-rank ones in each row of its `down`).
#[derive(Clone, Copy, Debug)]
enum Value {
    Null,
    Whole(Stage, &'static str),
    Injection(Stage),
}

/// One `state_select` copy: `bytes` from `src + j * stride` to `dst`, device addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectCopy {
    pub dst: u64,
    pub src: u64,
    pub stride: u64,
    pub bytes: u64,
}

impl SelectCopy {
    /// The table entry `state_select` reads (`select_ns::Copy`).
    pub fn to_le_bytes(self) -> [u8; STATE_SELECT_COPY_BYTES] {
        let mut b = [0u8; STATE_SELECT_COPY_BYTES];
        for (chunk, v) in b.as_chunks_mut::<8>().0.iter_mut().zip([self.dst, self.src, self.stride, self.bytes]) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        b
    }
}

impl DecodeProgram<'_> {
    /// Bytes of one row of the verify-pass buffer `(stage, name)`: plain decode's size of
    /// `Output(stage, name)`, except the mixers' `down` (the width kernels' row stride, the
    /// injection logits included), the row positions (16-byte slots) and the sparse-attention rows
    /// padded to 16 bytes (`mtp_row_bytes`).
    pub fn verify_row_bytes(&self, stage: Stage, name: &str) -> Result<u64> {
        let p = self.plan;
        let m = &p.model;
        let h = m.hybrid.as_ref().context("the verify pass needs a hybrid plan")?;
        let (hidden, streams) = (u64::from(m.hidden), u64::from(h.hc.streams));
        let rb = || self.mtp_row_bytes();
        Ok(match (stage, name) {
            (Stage::Embed, "positions" | "draft_positions") => ROW_POSITION_BYTES,
            (Stage::Embed, "drafts") | (Stage::Head, "argmax") => 4,
            (Stage::Embed, "ple_rows") => {
                let bytes = u64::from(h.ple.embed_dim) * 9 / 16;
                ensure!(bytes % 16 == 0, "a PLE row of {bytes} bytes is not a 16-byte multiple");
                bytes
            }
            (_, "wide" | "normalized") => streams * hidden * 2,
            (_, "mixed" | "block") => hidden * 2,
            (_, "down") => u64::from(crate::codegen::hc_down_stride(p)) * 2,
            (Stage::Ple { .. }, "embedding") => u64::from(h.ple.embed_dim) * 2,
            (Stage::Ple { .. }, "key") => streams * hidden * 2,
            (Stage::Ple { .. }, "value") => hidden * 2,
            (Stage::Gdn { .. }, "projection") => {
                u64::from(p.gdn.as_ref().context("GDN projection is not planned")?.in_proj_rows) * 2
            }
            (Stage::Gdn { .. }, "attention") => u64::from(h.gdn.value_dim()) * 2,
            (Stage::Qsa { .. }, "projection") => rb()?.projection,
            (Stage::Qsa { .. }, "index_queries") => rb()?.index_queries,
            (Stage::Qsa { .. }, "selected") => rb()?.selected,
            (Stage::Qsa { .. }, "queries" | "attention") => rb()?.queries,
            (Stage::Moe { .. }, "expert_ids" | "expert_weights") => {
                u64::from(p.moe_router.as_ref().context("MoE router is not planned")?.topk) * 4
            }
            (Stage::Moe { .. }, "expert_activations") => {
                let l = p.moe_layer.as_ref().context("MoE layer is not planned")?;
                u64::from(l.slots) * u64::from(l.inter) * 2
            }
            (Stage::Moe { .. }, "shared_gate") => 4,
            (Stage::Head, "logits") => u64::from(m.vocab) * 2,
            _ => bail!("the verify pass has no buffer {name} in {stage:?}"),
        })
    }

    /// The verify pass over `rows` rows (module comment). Needs the plan's width-`rows` kernels
    /// (`--verify-rows` or `--mtp rows - 1`) and an arena with at least `rows + 1` history slots.
    pub fn bind_verify<'a>(&self, generated: &'a Generated, rows: u32) -> Result<BoundDecode<'a>> {
        self.bind_verify_with(generated, rows, false)
    }

    /// [`Self::bind_verify`]; with `device_ple`, the rows' PLE table rows come from the resident
    /// table on the device (`ple_ngram_rows`, design D5) once every row's token is in the history,
    /// in place of rows the host writes to `Wide(Embed, "ple_rows")`. Its tables (the checkpoint's
    /// multipliers, the heads' sizes and first rows, the shards' addresses) are in `Scratch` buffers
    /// the host writes once (`round::write_round_tables`). In a plan with several draft counts every pass keeps its rows in the
    /// buffers of the widest one ([`crate::plan::Plan::buffer_rows`]), at the same strides, so a pass finds what one of another
    /// width left.
    pub fn bind_verify_with<'a>(&self, generated: &'a Generated, rows: u32, device_ple: bool) -> Result<BoundDecode<'a>> {
        use Buffer::{Header, Layer, LayerView, ModelWeight, Null, Packed, RowView, Scratch, Weight, Wide};
        ensure!((2..=8).contains(&rows), "a verify pass has 2..8 rows, not {rows}");
        let plan = self.plan;
        let h = plan.model.hybrid.as_ref().context("the verify pass needs a hybrid plan")?;
        let lowrank = u64::from(h.hc.lowrank);
        let mut b = Binder::new(generated, plan.target.arch)?;
        let width = |base: &str| format!("{base}_m{rows}");
        let held = plan.buffer_rows(rows);
        ensure!(rows <= held, "the plan's rounds share buffers of {held} rows, too few for a pass of {rows}");
        let wide = |stage, name| Wide(stage, name, held);
        let row_view = |stage: Stage, name: &'static str, i: u32| -> Result<Buffer> {
            Ok(RowView(stage, name, held, u64::from(i) * self.verify_row_bytes(stage, name)?))
        };
        let whole = |v: Value| match v {
            Value::Null => Null,
            Value::Whole(stage, name) => wide(stage, name),
            Value::Injection(stage) => RowView(stage, "down", held, lowrank * 2),
        };
        let row = |v: Value, i: u32| -> Result<Buffer> {
            Ok(match v {
                Value::Null => Null,
                Value::Whole(stage, name) => row_view(stage, name, i)?,
                Value::Injection(stage) => RowView(stage, "down", held, u64::from(i) * self.verify_row_bytes(stage, "down")? + lowrank * 2),
            })
        };
        let position = |i: u32| row_view(Stage::Embed, "positions", i);
        let token = |i: u32| if i == 0 { Ok(Header("token")) } else { row_view(Stage::Embed, "drafts", i - 1) };

        // Row positions P + i, then each row's embedding (and its token in the history).
        if let Some(k) = generated.kernels.iter().find(|k| k.entry == "verify_row_positions") {
            // It writes every slot, also those past a narrower pass of a plan with several counts.
            ensure!(k.block == held, "the round kernels are generated for {} rows, not {held}", k.block);
        }
        b.add(Stage::Embed, "verify_row_positions", &[("pos", Header("position")), ("row_positions", wide(Stage::Embed, "positions"))])?;
        for i in 0..rows {
            b.add(Stage::Embed, "embed_gather", &[
                ("table", Weight(Stage::Embed, "embed_tokens.weight")),
                ("token", token(i)?),
                ("pos", position(i)?),
                ("history", Scratch("token_history")),
                ("wide", row_view(Stage::Embed, "wide", i)?),
            ])?;
        }
        if device_ple && self.stages.iter().any(|s| matches!(s.stage, Stage::Ple { .. })) {
            b.add_grid(Stage::Embed, "ple_ngram_rows", &[
                ("history", Scratch("token_history")),
                ("position", Header("position")),
                ("multipliers", Scratch("ple_multipliers")),
                ("sizes", Scratch("ple_sizes")),
                ("offsets", Scratch("ple_offsets")),
                ("shard_weights", Scratch("ple_shard_weights")),
                ("shard_scales", Scratch("ple_shard_scales")),
                ("rows", wide(Stage::Embed, "ple_rows")),
            ], |_| [1, rows, 1])?;
        }

        let (mut state, mut block, mut injection, mut mixed) =
            (Value::Whole(Stage::Embed, "wide"), Value::Null, Value::Null, Value::Null);
        let model_level_ple_table = plan.model.resolved.as_ref().is_some_and(|r| r.table.has("ple_embedding"));
        for item in &self.stages {
            let stage = item.stage;
            let weight = |name| Weight(stage, name);
            let packed = |name| Packed(stage, name);
            match stage {
                Stage::Embed => {}
                Stage::Ple { layer } => {
                    let scale = if model_level_ple_table {
                        ModelWeight("ple_embedding.ngram_embedding.weight_scale_2")
                    } else {
                        weight("ple_embedding.ngram_embedding.weight_scale_2")
                    };
                    for i in 0..rows {
                        b.add(stage, "ple_ngram_gather", &[
                            ("rows", row_view(Stage::Embed, "ple_rows", i)?),
                            ("global_scale", scale),
                            ("embedding", row_view(stage, "embedding", i)?),
                        ])?;
                    }
                    b.add(stage, &width("gemv_ple_key_proj"), &[("W", weight("key_proj.weight")), ("x", wide(stage, "embedding")), ("y", wide(stage, "key"))])?;
                    b.add(stage, &width("gemv_ple_value_proj"), &[("W", weight("value_proj.weight")), ("x", wide(stage, "embedding")), ("y", wide(stage, "value"))])?;
                    let saved = crate::codegen::ple_history_bytes(plan).context("a hybrid plan")?;
                    for i in 0..rows {
                        b.add(stage, "ple_conv_norm_apply", &[
                            ("state", row(state, i)?),
                            ("block", row(block, i)?),
                            ("injection", row(injection, i)?),
                            ("key", row_view(stage, "key", i)?),
                            ("value", row_view(stage, "value", i)?),
                            ("query_norm", weight("norm_query.weight")),
                            ("key_norm", weight("norm_key.weight")),
                            ("conv_norm", weight("norm_conv.weight")),
                            ("filter", weight("conv1d.weight")),
                            ("position", position(i)?),
                            ("history", Layer(layer, "ple_conv")),
                            ("out", row_view(stage, "wide", i)?),
                        ])?;
                        b.add(stage, "ple_history_save", &[
                            ("history", Layer(layer, "ple_conv")),
                            ("block", LayerView(layer, "ple_history_blocks", u64::from(i) * saved)),
                        ])?;
                    }
                    state = Value::Whole(stage, "wide");
                    block = Value::Null;
                    injection = Value::Null;
                }
                Stage::MixAttention { .. } | Stage::MixMoe { .. } | Stage::MixFinal => {
                    let final_mix = stage == Stage::MixFinal;
                    let down = if final_mix { "gemv_hc_down_final" } else { "gemv_hc_down_inject" };
                    // A width down is two launches (SHA-1336): `hc_down_pre_m<M>` combines and
                    // normalizes each row once, then the down's kernel takes only the dot products.
                    b.add(stage, &crate::codegen::hc_down_pre_entry(rows), &[
                        ("state", whole(state)),
                        ("block_output", whole(block)),
                        ("injection", whole(injection)),
                        ("norm_weight", weight("hc_norm.weight")),
                        ("state_out", wide(stage, "wide")),
                        ("normalized", wide(stage, "normalized")),
                    ])?;
                    let rest = [
                        ("normalized", wide(stage, "normalized")),
                        ("y", wide(stage, "down")),
                    ];
                    let linear = down.strip_prefix("gemv_").expect("a GEMV entry");
                    let weights: Vec<(&str, Buffer)> = if plan.gemv.iter().any(|g| g.linear == linear && g.bf12) {
                        let inject = |name| if final_mix { Null } else { packed(name) };
                        vec![
                            ("P_down", packed("input_mix_weight_down.weight.bf12_by_thread")),
                            ("table_down", packed("input_mix_weight_down.weight.bf12_table")),
                            ("escapes_down", packed("input_mix_weight_down.weight.bf12_escapes")),
                            ("P_inject", inject("block_inject_weight.weight.bf12_by_thread")),
                            ("table_inject", inject("block_inject_weight.weight.bf12_table")),
                            ("escapes_inject", inject("block_inject_weight.weight.bf12_escapes")),
                        ]
                    } else {
                        vec![
                            ("W_down", weight("input_mix_weight_down.weight")),
                            ("W_inject", if final_mix { Null } else { weight("block_inject_weight.weight") }),
                        ]
                    };
                    b.add(stage, &width(down), &[weights.as_slice(), &rest].concat())?;
                    b.add(stage, &width("gemv_hc_up"), &[
                        ("W_up", weight("input_mix_weight_up.weight")),
                        ("down", wide(stage, "down")),
                        ("normalized", wide(stage, "normalized")),
                        ("out", wide(stage, "mixed")),
                    ])?;
                    mixed = Value::Whole(stage, "mixed");
                    state = Value::Whole(stage, "wide");
                    injection = Value::Injection(stage);
                }
                Stage::Gdn { layer } => {
                    ensure!(plan.gdn.is_some(), "GDN layer {layer} has no fused decode plan");
                    let conv = h.gdn.conv_state_bytes();
                    // Row i's conv window goes to conv slot i + 1, from the committed window in slot 0.
                    b.add(stage, &width("gemv_gdn_in_proj"), &[
                        ("W", packed("in_proj.weight")),
                        ("S", packed("in_proj.weight_scale")),
                        ("x", whole(mixed)),
                        ("y", wide(stage, "projection")),
                        ("conv_w", weight("conv1d.weight")),
                        ("conv_in", Layer(layer, "gdn_conv")),
                        ("conv_out", LayerView(layer, "gdn_conv", conv)),
                    ])?;
                    b.add(stage, &width("gdn_recurrence"), &[
                        ("in", wide(stage, "projection")),
                        ("A_log", weight("A_log")),
                        ("dt_bias", weight("dt_bias")),
                        ("norm_w", weight("norm.weight")),
                        ("state", Layer(layer, "gdn_state")),
                        ("log", Layer(layer, "gdn_log")),
                        ("accepted", Scratch("gdn_accepted")),
                        ("y", wide(stage, "attention")),
                    ])?;
                    b.add(stage, &width("gemv_gdn_out_proj"), &[
                        ("W", weight("out_proj.weight")),
                        ("S", weight("out_proj.weight_scale")),
                        ("x", wide(stage, "attention")),
                        ("y", wide(stage, "block")),
                    ])?;
                    block = Value::Whole(stage, "block");
                }
                Stage::Qsa { layer } => {
                    let rb = self.mtp_row_bytes()?;
                    b.add(stage, &width("gemv_qsa_in_proj"), &[
                        ("W", packed("in_proj.weight")),
                        ("S", packed("in_proj.weight_scale")),
                        ("x", whole(mixed)),
                        ("y", wide(stage, "projection")),
                    ])?;
                    let (ring, comp) = (Layer(layer, "qsa_raw_ring"), Layer(layer, "qsa_compressed_keys"));
                    for i in 0..rows {
                        b.add(stage, "qsa_index_prep", &[
                            ("idx_qk", RowView(stage, "projection", held, u64::from(i) * rb.projection + rb.index_offset)),
                            ("q_w", weight("indexer.q_layernorm.weight")),
                            ("k_w", weight("indexer.k_layernorm.weight")),
                            ("raw_ring", ring),
                            ("comp", comp),
                            ("pos_p", position(i)?),
                            ("q_out", row_view(stage, "index_queries", i)?),
                        ])?;
                        b.add(stage, "qsa_index_select", &[
                            ("q", row_view(stage, "index_queries", i)?),
                            ("comp", comp),
                            ("pos_p", position(i)?),
                            ("scores", Scratch("qsa_scores")),
                            ("counter", Scratch("qsa_counter")),
                            ("selected", row_view(stage, "selected", i)?),
                        ])?;
                    }
                    let (keys, values) = (Layer(layer, "qsa_k"), Layer(layer, "qsa_v"));
                    for i in 0..rows {
                        b.add(stage, "qsa_qk_norm_rope_kv_append", &[
                            ("projection", row_view(stage, "projection", i)?),
                            ("qw", weight("q_norm.weight")),
                            ("kw", weight("k_norm.weight")),
                            ("position", position(i)?),
                            ("q", row_view(stage, "queries", i)?),
                            ("keys", keys),
                            ("values", values),
                        ])?;
                    }
                    // The tensor-core attention takes every row in one launch (SHA-1315) when its
                    // scratch holds them; it reads the rows at the strides codegen compiled in.
                    if b.generated("qsa_sparse_attention_rows").is_some_and(|k| rows <= k.grid[2]) {
                        let strides = crate::codegen::qsa_tc_row_strides(plan).context("qsa_sparse_attention_rows without row strides")?;
                        let want = [rb.queries / 2, rb.projection / 2, rb.selected / 4, crate::codegen::ROW_POSITION_BYTES / 4];
                        ensure!(strides == want, "qsa_sparse_attention_rows was generated for row strides {strides:?}, the verify pass lays rows out at {want:?}");
                        b.add_qsa_attention_grid(stage, "qsa_sparse_attention_rows", &[
                            ("q", wide(stage, "queries")),
                            ("projection", wide(stage, "projection")),
                            ("selected", wide(stage, "selected")),
                            ("position", wide(Stage::Embed, "positions")),
                            ("keys", keys),
                            ("values", values),
                            ("out", wide(stage, "attention")),
                        ], |[x, y, _]| [x, y, rows])?;
                    } else {
                        for i in 0..rows {
                            b.add_qsa_attention(stage, "qsa_sparse_attention", &[
                                ("q", row_view(stage, "queries", i)?),
                                ("projection", row_view(stage, "projection", i)?),
                                ("selected", row_view(stage, "selected", i)?),
                                ("position", position(i)?),
                                ("keys", keys),
                                ("values", values),
                                ("out", row_view(stage, "attention", i)?),
                            ])?;
                        }
                    }
                    b.add(stage, &width("gemv_qsa_o_proj"), &[
                        ("W", weight("o_proj.weight")),
                        ("S", weight("o_proj.weight_scale")),
                        ("x", wide(stage, "attention")),
                        ("y", wide(stage, "block")),
                    ])?;
                    block = Value::Whole(stage, "block");
                }
                Stage::Moe { .. } => {
                    let moe = plan.moe_layer.as_ref().context("Flash Next decode has no MoE layer plan")?;
                    ensure!(moe.path == MoePath::MixedFused, "the verify pass needs the fused mixed MoE path");
                    b.add(stage, &width("moe_router"), &[
                        ("W", weight("gate.weight")),
                        ("x", whole(mixed)),
                        ("logits", Scratch("router_logits")),
                        ("counter", Scratch("router_counter")),
                        ("ids", wide(stage, "expert_ids")),
                        ("weights", wide(stage, "expert_weights")),
                        ("groups", wide(stage, "groups")),
                    ])?;
                    let shared_format = |args: &[(&'static str, Buffer)]| -> Vec<(&'static str, Buffer)> {
                        args.iter().copied().filter(|&(name, _)| !(moe.shared_bf16 && name == "Ss")).collect()
                    };
                    b.add(stage, &width("moe_mixed_gate_up"), &shared_format(&[
                        ("W", weight("experts.gate_up.weight")),
                        ("SF", weight("experts.gate_up.scale")),
                        ("gscale", weight("experts.weight_scale_2")),
                        ("groups", wide(stage, "groups")),
                        ("x", whole(mixed)),
                        ("Ws", packed("shared_gate_up.weight")),
                        ("Ss", packed("shared_gate_up.weight_scale")),
                        ("g", weight("shared_expert_gate.weight")),
                        ("act", wide(stage, "expert_activations")),
                        ("sg", wide(stage, "shared_gate")),
                        ("partial", Scratch("moe_gate_up_partials")),
                        ("count", Scratch("moe_gate_up_counters")),
                    ]))?;
                    b.add(stage, &width("moe_mixed_down"), &shared_format(&[
                        ("W", weight("experts.down.weight")),
                        ("SF", weight("experts.down.scale")),
                        ("gscale", weight("experts.weight_scale_2")),
                        ("groups", wide(stage, "groups")),
                        ("weights", wide(stage, "expert_weights")),
                        ("act", wide(stage, "expert_activations")),
                        ("Ws", weight("shared_expert.down_proj.weight")),
                        ("Ss", weight("shared_expert.down_proj.weight_scale")),
                        ("sg", wide(stage, "shared_gate")),
                        ("out", wide(stage, "block")),
                        ("partial", Scratch("moe_down_partials")),
                        ("count", Scratch("moe_down_counters")),
                    ]))?;
                    block = Value::Whole(stage, "block");
                }
                Stage::Head => {
                    let x = whole(mixed);
                    let y = wide(stage, "logits");
                    if plan.gemv.iter().any(|g| g.linear == "lm_head" && g.bf12) {
                        b.add(stage, &width("gemv_lm_head"), &[
                            ("P", packed("lm_head.weight.bf12")),
                            ("table", packed("lm_head.weight.bf12_table")),
                            ("escapes", packed("lm_head.weight.bf12_escapes")),
                            ("x", x),
                            ("y", y),
                        ])?;
                    } else {
                        let head = if plan.model.tie_embeddings { "embed_tokens.weight" } else { "lm_head.weight" };
                        b.add(stage, &width("gemv_lm_head"), &[("W", weight(head)), ("x", x), ("y", y)])?;
                    }
                    b.add_grid(stage, "argmax_rows", &[("logits", y), ("out", wide(stage, "argmax"))], |_| [rows, 1, 1])?;
                }
                Stage::Mtp { .. } => bail!("the verify pass has no MTP stage"),
            }
        }
        Ok(b.bound)
    }

    /// The round's rollback (design D3): `state_select` with j from `Scratch("accepted")` and its
    /// copy table in `Scratch("select_copies")` (written by the host from [`Self::select_copies`]).
    pub fn bind_state_select<'a>(&self, generated: &'a Generated) -> Result<BoundDecode<'a>> {
        use Buffer::Scratch;
        let mut b = Binder::new(generated, self.plan.target.arch)?;
        b.add(Stage::Head, "state_select", &[
            ("accepted", Scratch("accepted")),
            ("copies", Scratch("select_copies")),
            ("copy_count", Scratch("select_copy_count")),
        ])?;
        Ok(b.bound)
    }

    /// Every GDN layer's logged updates of the kept rows folded into its state, after `state_select`:
    /// what a plain step needs before it reads the state. A round after it needs the count in
    /// `Scratch("gdn_accepted")` put back to 0.
    pub fn bind_state_fold<'a>(&self, generated: &'a Generated) -> Result<BoundDecode<'a>> {
        let mut b = Binder::new(generated, self.plan.target.arch)?;
        for item in &self.stages {
            if let Stage::Gdn { layer } = item.stage {
                b.add(item.stage, "gdn_state_fold", &[
                    ("state", Buffer::Layer(layer, "gdn_state")),
                    ("log", Buffer::Layer(layer, "gdn_log")),
                    ("accepted", Buffer::Scratch("gdn_accepted")),
                ])?;
            }
        }
        Ok(b.bound)
    }

    /// `Scratch("gdn_accepted")`, 16 bytes an entry: the rows the last round kept (none yet), then the
    /// counts j + 1 that `state_select` copies over it.
    pub fn accepted_counts() -> Vec<u8> {
        (0..=i32::try_from(crate::plan::MAX_VERIFY_ROWS).expect("a small count")).flat_map(|n| [n, 0, 0, 0]).flat_map(i32::to_le_bytes).collect()
    }

    /// The `state_select` table for an arena at device address `base`: the kept rows' count, per GDN
    /// layer its conv window (slot j + 1), per PLE layer its history ring (block j).
    pub fn select_copies(&self, arena: &Arena, base: u64) -> Result<Vec<SelectCopy>> {
        let h = self.plan.model.hybrid.as_ref().context("state select needs a hybrid plan")?;
        let at = |buffer| -> Result<u64> { Ok(base + arena.range(buffer)?.start) };
        let count = at(Buffer::Scratch("gdn_accepted"))?;
        let mut copies = vec![SelectCopy { dst: count, src: count + 16, stride: 16, bytes: 16 }];
        for item in &self.stages {
            match item.stage {
                Stage::Gdn { layer } => {
                    let (dst, bytes) = (at(Buffer::Layer(layer, "gdn_conv"))?, h.gdn.conv_state_bytes());
                    copies.push(SelectCopy { dst, src: dst + bytes, stride: bytes, bytes });
                }
                Stage::Ple { layer } => {
                    let bytes = crate::codegen::ple_history_bytes(self.plan).context("a hybrid plan")?;
                    copies.push(SelectCopy {
                        dst: at(Buffer::Layer(layer, "ple_conv"))?,
                        src: at(Buffer::Layer(layer, "ple_history_blocks"))?,
                        stride: bytes,
                        bytes,
                    });
                }
                _ => {}
            }
        }
        for c in &copies {
            ensure!(c.dst % 16 == 0 && c.src % 16 == 0 && c.stride % 16 == 0 && c.bytes % 16 == 0,
                "a state_select copy is not in 16-byte units: {c:?}");
        }
        Ok(copies)
    }

    /// Bytes of a verify-pass buffer, of a scratch buffer a width launch uses, or of the state
    /// select's inputs; `None` for anything else (the caller sizes it as the decode step does).
    pub(super) fn verify_arena_bytes(&self, launch: &Launch<'_>, arg: Buffer, _cap: u128, _slots: u32) -> Result<Option<u128>> {
        use Buffer::{Scratch, Wide};
        let p = self.plan;
        let u = u128::from;
        // The width of a target width launch (`<entry>_m<rows>`), 1 for any other.
        let rows = match launch.stage {
            Stage::Mtp { .. } => 1,
            _ => launch.kernel.entry.rsplit_once("_m").and_then(|(_, n)| n.parse::<u32>().ok()).unwrap_or(1),
        };
        let mixed = |rows: u32| p.moe_mixed_widths.iter().find(|w| w.rows == rows)
            .with_context(|| format!("the MoE layer has no width-{rows} plan"));
        let drafts = || p.round_drafts().context("the round needs a drafter planned (--mtp or --drafter)");
        let ple = || p.model.hybrid.as_ref().map(|h| &h.ple).context("the PLE tables need a hybrid plan");
        Ok(Some(match arg {
            Wide(Stage::Moe { .. }, "groups", rows) => {
                let w = p.moe_router_widths.iter().find(|w| w.rows == rows)
                    .with_context(|| format!("the MoE router has no width-{rows} plan"))?;
                // Passes of several widths share it, and a wider plan need not have the longer list.
                let shared = p.moe_router_widths.iter().filter(|w| !p.draft_counts.is_empty() && w.rows < rows).map(|w| w.groups_len).max();
                u(shared.unwrap_or(0).max(w.groups_len)) * 4
            }
            // A block drafter writes its drafts here (`super::block_drafter`), and its buffer holds the longest block's.
            Wide(Stage::Embed, "drafts", _) if p.block_drafts.is_some() => u(crate::plan::MAX_VERIFY_ROWS) * 4,
            Wide(stage, name, rows) => u(rows) * u128::from(self.verify_row_bytes(stage, name)?),
            Scratch("router_logits") if rows > 1 => {
                u(rows) * u(p.moe_router.as_ref().context("MoE router is not planned")?.experts) * 4
            }
            Scratch("moe_gate_up_partials") if rows > 1 => u128::from(mixed(rows)?.gu_workspace_bytes),
            Scratch("moe_gate_up_counters") if rows > 1 => u128::from(mixed(rows)?.gu_counter_bytes),
            Scratch("moe_down_partials") if rows > 1 => u128::from(mixed(rows)?.dn_workspace_bytes),
            Scratch("moe_down_counters") if rows > 1 => u128::from(mixed(rows)?.dn_counter_bytes),
            Scratch("select_copies") => {
                let copies = self.stages.iter().map(|s| match s.stage {
                    Stage::Gdn { .. } | Stage::Ple { .. } => 1,
                    _ => 0,
                }).sum::<u128>() + 1;
                copies * STATE_SELECT_COPY_BYTES as u128
            }
            Scratch("gdn_accepted") => 16 * (u(crate::plan::MAX_VERIFY_ROWS) + 1),
            Scratch("accepted" | "select_copy_count" | "row_copy_count" | "finished" | "ring_slot") => 4,
            // The round's tables and results (`round`).
            Scratch("row_copies") => 2 * STATE_SELECT_COPY_BYTES as u128,
            Scratch("stop_tokens") => u(crate::codegen::STOP_TOKEN_SLOTS) * 4,
            Scratch("result_ring") => u(super::round::ROUND_BATCH) * (u(drafts()?) + 2) * 4,
            Scratch("accept_counters") => u(drafts()?) * 8,
            Scratch("rounds") => 8,
            Scratch("round_next") => (u(drafts()?) + 1) * 4,
            Scratch("row_partials") => u(launch.grid[0]) * u(launch.grid[1]) * crate::codegen::ROW_PARTIAL_BYTES as u128,
            Scratch("ple_multipliers") => u(ple()?.ngram_size) * 8,
            Scratch("ple_sizes" | "ple_offsets") => u(ple()?.heads()) * 8,
            Scratch("ple_shard_weights" | "ple_shard_scales") => u(ple()?.split_parts.context("the PLE table's shard count is not in the config")?) * 8,
            _ => return Ok(None),
        }))
    }
}

//! The MTP layer's launch lists (OpenSpec change `add-mtp-speculative-decoding`, task 4.1; designs
//! D1, D2, D9, D10 and D11).
//!
//! One list runs the MTP layer over `rows` rows: one for a draft, drafts + 1 for the catch-up, 8
//! for the MTP prefill (design D7, the catch-up's program at another width). Its
//! inputs are three buffers of its input stage, row-major: `tokens` (the token whose embedding row
//! i takes), `hidden` (the streams row i continues: the target's final pre-mixer streams in the
//! catch-up, the MTP layer's own in a draft) and `positions` (row i's position, one 16-byte slot
//! each, as `verify_row_positions` writes them). The width GEMV classes run once for all rows; the
//! sparse-attention kernels, which have no width form, run once per row in row order through
//! per-row views, the indexer's prep and select row by row as plain decode runs them, and every
//! row's K/V append before any row attends (D2). A draft (one row) ends in the target's `lm_head`
//! and an argmax into `Output(Head, "token")`; the catch-up ends at the final mixer, whose row the
//! round selects on the device (D1).
use super::binding::{Binder, BoundDecode, Buffer, Launch};
use super::program::{DecodeProgram, MtpPart, Stage};
use crate::codegen::{Generated, ROW_POSITION_BYTES};
use crate::plan::MTP_PREFILL_ROWS;
use anyhow::{bail, ensure, Context, Result};

/// The three MTP mixer norms widened to F32 at load (design D11): the `Buffer::Layer` name of each,
/// with the part whose checkpoint `hc_norm.weight` it widens.
pub const MTP_NORMS: [(MtpPart, &str); 3] = [
    (MtpPart::MixAttention, "attn_hc_norm"),
    (MtpPart::MixMoe, "mlp_hc_norm"),
    (MtpPart::MixFinal, "final_hc_norm"),
];

/// Which part of the MTP layer a launch list runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtpRun {
    /// The whole layer, with its own index selection.
    Full,
    /// The whole layer over the selection the catch-up recorded (design D6).
    Shared,
    /// Through the last cache write, the K/V append (SHA-1433). Nothing reads the layer's output at
    /// a prompt position: the first round starts from the target's streams at P - 1.
    Caches,
}

/// Bytes of one row of each per-row sparse-attention value of the MTP layer, and the index query
/// projection's offset in a projection row. Rows of a value read by a width GEMV (`projection`,
/// `attention`) are exactly the GEMV's row; the others are padded to 16 bytes, so each row's view
/// is aligned.
#[derive(Clone, Copy, Debug)]
pub struct MtpRowBytes {
    pub projection: u64,
    pub index_offset: u64,
    pub index_queries: u64,
    pub selected: u64,
    pub queries: u64,
}

/// Where the MTP layer reads its token and target streams from, in place of its input stage's own
/// `tokens` and `hidden` buffers: a draft fed straight from the decode step reads the step's
/// `Header("token")` and the final mixer's input streams (`Output(MixFinal, "wide")`). In the
/// speculative round (`DecodeProgram::bind_round`) the positions, the shared draft's anchors and the
/// draft's token come from the round's buffers too.
#[derive(Clone, Copy, Debug)]
pub struct MtpInputs {
    pub tokens: Buffer,
    pub hidden: Buffer,
    /// A view of row 0's 16-byte position slot, row i's at 16 i bytes past it; the input stage's own
    /// `positions` when `None`.
    pub positions: Option<Buffer>,
    /// A shared draft's anchors: the catch-up's position slots; the catch-up's own `positions`
    /// when `None`.
    pub anchors: Option<Buffer>,
    /// Where a draft writes its token; `Output(Mtp { Head, 1 }, "token")` when `None`.
    pub token_out: Option<Buffer>,
}

impl MtpInputs {
    /// The token and streams from `tokens` and `hidden`, everything else the layer's own.
    pub fn new(tokens: Buffer, hidden: Buffer) -> Self {
        MtpInputs { tokens, hidden, positions: None, anchors: None, token_out: None }
    }
}

/// `view` moved `bytes` further into its buffer.
pub(super) fn offset(view: Buffer, bytes: u64) -> Result<Buffer> {
    Ok(match view {
        Buffer::View(stage, name, at) => Buffer::View(stage, name, at + bytes),
        Buffer::RowView(stage, name, rows, at) => Buffer::RowView(stage, name, rows, at + bytes),
        Buffer::LayerView(layer, name, at) => Buffer::LayerView(layer, name, at + bytes),
        _ => bail!("{view:?} is not a view"),
    })
}

impl DecodeProgram<'_> {
    /// The MTP layer's index in `Buffer::Layer` (its KV and indexer caches and widened norms): one
    /// past the target's layers.
    pub fn mtp_layer(&self) -> u32 {
        let hybrid = self.plan.model.hybrid.as_ref().expect("a decode program has a hybrid plan");
        u32::try_from(hybrid.schedule.len()).expect("layer count fits u32")
    }

    pub fn mtp_row_bytes(&self) -> Result<MtpRowBytes> {
        let m = &self.plan.model;
        let h = m.hybrid.as_ref().context("the MTP layer needs a hybrid plan")?;
        let indexer = self.plan.qsa_indexer.as_ref().context("the MTP layer's indexer is not planned")?;
        let q = u64::from(m.q_dim()) * (1 + u64::from(h.qsa.output_gate));
        let index_offset = (q + 2 * u64::from(m.kv_dim())) * 2;
        let rows = MtpRowBytes {
            projection: index_offset + u64::from(h.qsa.index_qk_dim()) * 2,
            index_offset,
            index_queries: (u64::from(indexer.heads) * u64::from(indexer.head_dim) * 2).next_multiple_of(16),
            selected: (u64::from(indexer.width) * 4).next_multiple_of(16),
            queries: u64::from(m.q_dim()) * 2,
        };
        ensure!(
            rows.projection % 16 == 0 && rows.index_offset % 16 == 0 && rows.queries % 16 == 0,
            "the MTP layer's sparse-attention rows are not 16-byte multiples: {rows:?}"
        );
        Ok(rows)
    }

    /// The launches that widen the MTP mixers' BF16 norms into F32 arena buffers (design D11), run
    /// once after the weights are copied and before any MTP launch.
    pub fn bind_mtp_load<'a>(&self, generated: &'a Generated) -> Result<BoundDecode<'a>> {
        self.plan.mtp.as_ref().context("the plan has no MTP layer (--mtp)")?;
        let mut b = Binder::new(generated, self.plan.target.arch)?;
        for (part, name) in MTP_NORMS {
            let stage = Stage::Mtp { part, rows: 1 };
            b.add(stage, "mtp_norm_widen", &[("in", Buffer::Weight(stage, "hc_norm.weight")), ("out", Buffer::Layer(self.mtp_layer(), name))])?;
        }
        Ok(b.bound)
    }

    /// The MTP layer over `rows` rows: 1 (a draft), drafts + 1 (the catch-up) or 8 (the MTP
    /// prefill). See the module
    /// comment for its inputs and outputs.
    pub fn bind_mtp<'a>(&self, generated: &'a Generated, rows: u32) -> Result<BoundDecode<'a>> {
        self.bind_mtp_from(generated, rows, None)
    }

    /// [`Self::bind_mtp`], its token and streams read from `inputs` when given.
    pub fn bind_mtp_from<'a>(&self, generated: &'a Generated, rows: u32, inputs: Option<MtpInputs>) -> Result<BoundDecode<'a>> {
        self.bind_mtp_rows(generated, rows, inputs, MtpRun::Full)
    }

    /// [`Self::bind_mtp`] cut after its last cache write, for the MTP prefill (SHA-1433): the input
    /// fusion, the attention mixer, the attention input projection, `qsa_index_prep` and the K/V
    /// append. It leaves the K/V, raw ring and compressed keys [`Self::bind_mtp`] leaves, and no output.
    pub fn bind_mtp_caches<'a>(&self, generated: &'a Generated, rows: u32) -> Result<BoundDecode<'a>> {
        self.bind_mtp_rows(generated, rows, None, MtpRun::Caches)
    }

    /// A draft after the first with index sharing (design D6): [`Self::bind_mtp_from`] at one row,
    /// but in place of the indexer (`qsa_index_prep`, `qsa_index_select`) `qsa_draft_selection`
    /// takes the selection the catch-up recorded for row j = `Scratch("accepted")`
    /// (`Output(Mtp { Qsa, drafts + 1 }, "selected")`, anchored at that row's position) and appends
    /// the draft's causal tail, and `qsa_sparse_attention_shared` attends over it. The catch-up must
    /// run before it in the same arena. No raw index key or compressed key is written for the draft,
    /// as in b12x's reuse.
    pub fn bind_mtp_shared_from<'a>(&self, generated: &'a Generated, inputs: Option<MtpInputs>) -> Result<BoundDecode<'a>> {
        self.bind_mtp_rows(generated, 1, inputs, MtpRun::Shared)
    }

    fn bind_mtp_rows<'a>(&self, generated: &'a Generated, rows: u32, inputs: Option<MtpInputs>, run: MtpRun) -> Result<BoundDecode<'a>> {
        use Buffer::{Layer, ModelWeight, Null, Output, Packed, Scratch, View, Weight};
        use MtpPart::{Head, Input, MixAttention, MixFinal, MixMoe, Moe, Qsa};
        let share = run == MtpRun::Shared;
        let plan = self.plan;
        let mt = plan.mtp.as_ref().context("the plan has no MTP layer (--mtp)")?;
        ensure!(
            rows == 1 || rows == mt.drafts + 1 || rows == MTP_PREFILL_ROWS,
            "the MTP layer runs at 1 row (a draft), {} (the catch-up) or {MTP_PREFILL_ROWS} (the MTP prefill), not {rows}",
            mt.drafts + 1
        );
        ensure!(!share || rows == 1, "index sharing applies to a draft (1 row), not {rows} rows");
        let h = plan.model.hybrid.as_ref().context("the MTP layer needs a hybrid plan")?;
        let (hidden, lowrank) = (u64::from(plan.model.hidden), u64::from(h.hc.lowrank));
        let rb = self.mtp_row_bytes()?;
        let layer = self.mtp_layer();
        let st = |part| Stage::Mtp { part, rows };
        let out = |part, name| Output(st(part), name);
        let w = |part, name| Weight(st(part), name);
        let width = |base: &str| if rows == 1 { base.to_string() } else { format!("{base}_m{rows}") };
        let row_view = |part, name, bytes: u64, i: u32| View(st(part), name, u64::from(i) * bytes);
        let mut b = Binder::new(generated, plan.target.arch)?;
        let inputs = inputs.unwrap_or(MtpInputs::new(out(Input, "tokens"), out(Input, "hidden")));
        let positions = inputs.positions.unwrap_or(View(st(Input), "positions", 0));
        let position = |i: u32| offset(positions, u64::from(i) * ROW_POSITION_BYTES).expect("positions is a view");

        // The input fusion: both norms, fc_embedding on the embedding, fc_hidden on every stream, and
        // the embedding projection added to every stream.
        b.add_grid(st(Input), "mtp_input_norm", &[
            ("table", ModelWeight("embed_tokens.weight")),
            ("tokens", inputs.tokens),
            ("hidden", inputs.hidden),
            ("w_embedding", w(Input, "pre_fc_norm_embedding.weight")),
            ("w_hidden", w(Input, "pre_fc_norm_hidden.weight")),
            ("embedding_out", out(Input, "embedding")),
            ("hidden_out", out(Input, "normalized")),
        ], |g| [g[0], rows, 1])?;
        b.add(st(Input), &width("gemv_mtp_fc_embedding"), &[
            ("W", w(Input, "fc_embedding.weight")),
            ("x", out(Input, "embedding")),
            ("y", out(Input, "e")),
        ])?;
        // fc_hidden applies one matrix to each of the rows x streams vectors: its widest variants
        // first, then narrower ones, then the M = 1 kernel, each row with the M = 1 bits.
        let mut fc_widths: Vec<u32> = mt.gemv_widths.iter().filter(|g| g.linear == "mtp_fc_hidden").map(|g| g.rows).chain([1]).collect();
        fc_widths.sort_unstable_by(|a, b| b.cmp(a));
        let vectors = rows * h.hc.streams;
        let mut v = 0;
        while v < vectors {
            let n = *fc_widths.iter().find(|&&n| n <= vectors - v).expect("width 1 always fits");
            let entry = if n == 1 { "gemv_mtp_fc_hidden".to_string() } else { format!("gemv_mtp_fc_hidden_m{n}") };
            b.add(st(Input), &entry, &[
                ("W", w(Input, "fc_hidden.weight")),
                ("x", row_view(Input, "normalized", hidden * 2, v)),
                ("y", row_view(Input, "y", hidden * 2, v)),
            ])?;
            v += n;
        }
        b.add_grid(st(Input), "mtp_input_add", &[
            ("y", out(Input, "y")),
            ("e", out(Input, "e")),
            ("out", out(Input, "wide")),
        ], |g| [g[0], rows, 1])?;

        // A mixer: the down (combine, grouped norm and down rows) and the up. At a width the down
        // is two launches (SHA-1336): `hc_down_pre_m<M>` combines and normalizes each row once,
        // then the down's kernel takes only the dot products.
        let mixer = |b: &mut Binder<'a>, part, down: &str, inject: Buffer, state: Buffer, block: Buffer, injection: Buffer, norm: &'static str| -> Result<()> {
            let pre = [
                ("state", state),
                ("block_output", block),
                ("injection", injection),
                ("norm_weight", Layer(layer, norm)),
                ("state_out", out(part, "wide")),
                ("normalized", out(part, "normalized")),
            ];
            let weights = [("W_down", w(part, "input_mix_weight_down.weight")), ("W_inject", inject)];
            let rows_args = [("normalized", out(part, "normalized")), ("y", out(part, "down"))];
            if rows == 1 {
                b.add(st(part), down, &[weights.as_slice(), &pre, &rows_args[1..]].concat())?;
            } else {
                b.add(st(part), &crate::codegen::hc_down_pre_entry(rows), &pre)?;
                b.add(st(part), &width(down), &[weights.as_slice(), &rows_args].concat())?;
            }
            b.add(st(part), &width("gemv_mtp_hc_up"), &[
                ("W_up", w(part, "input_mix_weight_up.weight")),
                ("down", out(part, "down")),
                ("normalized", out(part, "normalized")),
                ("out", out(part, "mixed")),
            ])
        };
        mixer(&mut b, MixAttention, "gemv_mtp_hc_down_inject", w(MixAttention, "block_inject_weight.weight"),
            out(Input, "wide"), Null, Null, "attn_hc_norm")?;

        // Sparse attention: the stacked BF16 projection at the width, then per row in row order.
        b.add(st(Qsa), &width("gemv_mtp_qsa_in_proj"), &[
            ("W", Packed(st(Qsa), "in_proj.weight")),
            ("x", out(MixAttention, "mixed")),
            ("y", out(Qsa, "projection")),
        ])?;
        let projection = |i| row_view(Qsa, "projection", rb.projection, i);
        let (ring, comp) = (Layer(layer, "qsa_raw_ring"), Layer(layer, "qsa_compressed_keys"));
        let catch_up = |part| Stage::Mtp { part, rows: mt.drafts + 1 };
        if share {
            b.add(st(Qsa), "qsa_draft_selection", &[
                ("rows", Output(catch_up(Qsa), "selected")),
                ("anchors", inputs.anchors.unwrap_or(Output(catch_up(Input), "positions"))),
                ("accepted", Scratch("accepted")),
                ("pos_p", position(0)),
                ("selected", out(Qsa, "shared_selected")),
            ])?;
        }
        for i in (0..rows).filter(|_| !share) {
            b.add(st(Qsa), "qsa_index_prep", &[
                ("idx_qk", View(st(Qsa), "projection", u64::from(i) * rb.projection + rb.index_offset)),
                ("q_w", w(Qsa, "indexer.q_layernorm.weight")),
                ("k_w", w(Qsa, "indexer.k_layernorm.weight")),
                ("raw_ring", ring),
                ("comp", comp),
                ("pos_p", position(i)),
                ("q_out", row_view(Qsa, "index_queries", rb.index_queries, i)),
            ])?;
            if run == MtpRun::Caches {
                continue;
            }
            b.add(st(Qsa), "qsa_index_select", &[
                ("q", row_view(Qsa, "index_queries", rb.index_queries, i)),
                ("comp", comp),
                ("pos_p", position(i)),
                ("scores", Scratch("qsa_scores")),
                ("counter", Scratch("qsa_counter")),
                ("selected", row_view(Qsa, "selected", rb.selected, i)),
            ])?;
        }
        let (keys, values) = (Layer(layer, "qsa_k"), Layer(layer, "qsa_v"));
        for i in 0..rows {
            b.add(st(Qsa), "qsa_qk_norm_rope_kv_append", &[
                ("projection", projection(i)),
                ("qw", w(Qsa, "q_norm.weight")),
                ("kw", w(Qsa, "k_norm.weight")),
                ("position", position(i)),
                ("q", row_view(Qsa, "queries", rb.queries, i)),
                ("keys", keys),
                ("values", values),
            ])?;
        }
        if run == MtpRun::Caches {
            return Ok(b.bound);
        }
        let attention = if share { "qsa_sparse_attention_shared" } else { "qsa_sparse_attention" };
        let selected = |i| if share { out(Qsa, "shared_selected") } else { row_view(Qsa, "selected", rb.selected, i) };
        for i in 0..rows {
            b.add_qsa_attention(st(Qsa), attention, &[
                ("q", row_view(Qsa, "queries", rb.queries, i)),
                ("projection", projection(i)),
                ("selected", selected(i)),
                ("position", position(i)),
                ("keys", keys),
                ("values", values),
                ("out", row_view(Qsa, "attention", rb.queries, i)),
            ])?;
        }
        b.add(st(Qsa), &width("gemv_mtp_qsa_o_proj"), &[
            ("W", w(Qsa, "o_proj.weight")),
            ("x", out(Qsa, "attention")),
            ("y", out(Qsa, "block")),
        ])?;

        mixer(&mut b, MixMoe, "gemv_mtp_hc_down_inject", w(MixMoe, "block_inject_weight.weight"),
            out(MixAttention, "wide"), out(Qsa, "block"), View(st(MixAttention), "down", lowrank * 2), "mlp_hc_norm")?;

        // The MoE layer: the target's router kernels (the same BF16 shape), then the MTP layer's F9.
        let router = mt.moe_router.as_ref().context("the MTP router is not planned")?;
        let same = |a: &crate::plan::MoeRouterPlan| (a.experts, a.hidden, a.topk, a.renormalize, a.warps, a.ctas)
            == (router.experts, router.hidden, router.topk, router.renormalize, router.warps, router.ctas);
        ensure!(plan.moe_router.as_ref().is_some_and(same), "the MTP router differs from the target's, whose kernel it runs");
        let ids = if rows == 1 { ("ids", out(Moe, "expert_ids")) } else { ("groups", out(Moe, "groups")) };
        let mut route = vec![
            ("W", w(Moe, "gate.weight")),
            ("x", out(MixMoe, "mixed")),
            ("logits", Scratch("router_logits")),
            ("counter", Scratch("router_counter")),
            ("ids", out(Moe, "expert_ids")),
            ("weights", out(Moe, "expert_weights")),
        ];
        if rows > 1 {
            let mine = mt.moe_router_widths.iter().find(|r| r.rows == rows);
            let target = plan.router_widths().into_iter().find(|r| r.rows == rows);
            ensure!(mine.is_some() && format!("{mine:?}") == format!("{:?}", target.as_ref()),
                "the MTP router at {rows} rows differs from the target's moe_router_m{rows}, whose kernel it runs");
            route.push(("groups", out(Moe, "groups")));
        }
        b.add(st(Moe), &width("moe_router"), &route)?;
        let layer_plan = mt.moe_layer.as_ref().context("the MTP MoE layer is not planned")?;
        let shared_bf16 = layer_plan.shared_bf16;
        let shared_format = |args: &[(&'static str, Buffer)]| -> Vec<(&'static str, Buffer)> {
            args.iter().copied().filter(|&(name, _)| !(shared_bf16 && name == "Ss")).collect()
        };
        b.add(st(Moe), &width("mtp_moe_mixed_gate_up"), &shared_format(&[
            ("W", w(Moe, "experts.gate_up.weight")),
            ("SF", w(Moe, "experts.gate_up.scale")),
            ("gscale", w(Moe, "experts.weight_scale_2")),
            ids,
            ("x", out(MixMoe, "mixed")),
            ("Ws", Packed(st(Moe), "shared_gate_up.weight")),
            ("Ss", Packed(st(Moe), "shared_gate_up.weight_scale")),
            ("g", w(Moe, "shared_expert_gate.weight")),
            ("act", out(Moe, "expert_activations")),
            ("sg", out(Moe, "shared_gate")),
            ("partial", Scratch("moe_gate_up_partials")),
            ("count", Scratch("moe_gate_up_counters")),
        ]))?;
        b.add(st(Moe), &width("mtp_moe_mixed_down"), &shared_format(&[
            ("W", w(Moe, "experts.down.weight")),
            ("SF", w(Moe, "experts.down.scale")),
            ("gscale", w(Moe, "experts.weight_scale_2")),
            ids,
            ("weights", out(Moe, "expert_weights")),
            ("act", out(Moe, "expert_activations")),
            ("Ws", w(Moe, "shared_expert.down_proj.weight")),
            ("Ss", w(Moe, "shared_expert.down_proj.weight_scale")),
            ("sg", out(Moe, "shared_gate")),
            ("out", out(Moe, "block")),
            ("partial", Scratch("moe_down_partials")),
            ("count", Scratch("moe_down_counters")),
        ]))?;

        mixer(&mut b, MixFinal, "gemv_mtp_hc_down_final", Null,
            out(MixMoe, "wide"), out(Moe, "block"), View(st(MixMoe), "down", lowrank * 2), "final_hc_norm")?;

        // A draft: the target's head and the greedy draft token.
        if rows == 1 {
            self.add_mtp_head(&mut b, inputs.token_out.unwrap_or(out(Head, "token")))?;
        }
        Ok(b.bound)
    }

    /// The draft's head alone: the head drafts are scored with ([`Self::add_mtp_head`]) over the
    /// one-row MTP output (`Output(Mtp { MixFinal, 1 }, "mixed")`) and its argmax into `token_out`.
    /// The round runs it for draft 1 on the catch-up's row j, which `state_select` copies there
    /// (design D1).
    pub fn bind_mtp_head<'a>(&self, generated: &'a Generated, token_out: Buffer) -> Result<BoundDecode<'a>> {
        self.plan.mtp.as_ref().context("the plan has no MTP layer (--mtp)")?;
        let mut b = Binder::new(generated, self.plan.target.arch)?;
        self.add_mtp_head(&mut b, token_out)?;
        Ok(b.bound)
    }

    /// The head a draft is scored with, and its argmax: the 4-bit copy of `lm_head` when the plan has
    /// one (`Plan::with_draft_head`), else the kernel plain steps use. The verify pass scores every
    /// draft with the full head either way, so the copy can change which drafts are accepted, never
    /// an emitted token.
    fn add_mtp_head(&self, b: &mut Binder<'_>, token_out: Buffer) -> Result<()> {
        use Buffer::{Null, Output, Packed, Scratch, Weight};
        let plan = self.plan;
        let st = |part| Stage::Mtp { part, rows: 1 };
        let x = Output(st(MtpPart::MixFinal), "mixed");
        let logits = Output(st(MtpPart::Head), "logits");
        if let Some(g) = plan.draft_head() {
            // A dense matrix reads no expert ids, and one split no sums or counters; the last of several
            // splits resets the counter it finds full, which the arena starts at zero.
            let split = g.fp4.as_ref().context("the 4-bit draft head is not an NVFP4 GEMV")?.splits > 1;
            let scratch = |name| if split { Scratch(name) } else { Null };
            b.add(st(MtpPart::Head), "gemv_lm_head_draft", &[
                ("W", Packed(st(MtpPart::Head), "lm_head.weight.nvfp4")),
                ("SF", Packed(st(MtpPart::Head), "lm_head.weight.nvfp4_scale")),
                ("gscale", Packed(st(MtpPart::Head), "lm_head.weight.nvfp4_gscale")),
                ("experts", Null),
                ("x", x),
                ("y", logits),
                ("partial", scratch("lm_head_draft_partials")),
                ("count", scratch("lm_head_draft_counters")),
            ])?;
        } else if plan.gemv.iter().any(|g| g.linear == "lm_head" && g.bf12) {
            b.add(st(MtpPart::Head), "gemv_lm_head", &[
                ("P", Packed(st(MtpPart::Head), "lm_head.weight.bf12")),
                ("table", Packed(st(MtpPart::Head), "lm_head.weight.bf12_table")),
                ("escapes", Packed(st(MtpPart::Head), "lm_head.weight.bf12_escapes")),
                ("x", x),
                ("y", logits),
            ])?;
        } else {
            let head = if plan.model.tie_embeddings { "embed_tokens.weight" } else { "lm_head.weight" };
            b.add(st(MtpPart::Head), "gemv_lm_head", &[("W", Weight(st(MtpPart::Head), head)), ("x", x), ("y", logits)])?;
        }
        b.add_grid(st(MtpPart::Head), "argmax_rows", &[("logits", logits), ("out", token_out)], |_| [1, 1, 1])
    }

    /// Bytes of an MTP stage's own buffer, or of a scratch buffer an MTP launch uses; `None` when
    /// the argument is neither (the caller sizes it as the decode step does).
    pub(super) fn mtp_arena_bytes(&self, launch: &Launch<'_>, arg: Buffer) -> Result<Option<u128>> {
        use Buffer::{Layer, Output, Scratch};
        let Stage::Mtp { rows, .. } = launch.stage else {
            return Ok(match arg {
                Layer(_, name) if MTP_NORMS.iter().any(|&(_, n)| n == name) => Some(self.mtp_norm_bytes()),
                // The accept kernels write the next round's catch-up tokens (design D1).
                Output(Stage::Mtp { part: MtpPart::Input, rows }, "tokens") => Some(u128::from(rows) * 4),
                _ => None,
            });
        };
        let p = self.plan;
        let m = &p.model;
        let h = m.hybrid.as_ref().context("the MTP layer needs a hybrid plan")?;
        let mt = p.mtp.as_ref().context("the plan has no MTP layer")?;
        let u = u128::from;
        let r = u(rows);
        let (hd, streams) = (u(m.hidden), u(h.hc.streams));
        let rb = self.mtp_row_bytes()?;
        let layer_plan = mt.moe_layer.as_ref().context("the MTP MoE layer is not planned")?;
        let router = mt.moe_router.as_ref().context("the MTP router is not planned")?;
        let width = mt.moe_mixed_widths.iter().find(|w| w.rows == rows);
        let router_width = mt.moe_router_widths.iter().find(|w| w.rows == rows);
        let mixed = layer_plan.mixed.as_ref().context("the MTP F9 workspace is not planned")?;
        let ys = u(crate::codegen::hc_down_stride(p));
        let size = match arg {
            Layer(_, name) if MTP_NORMS.iter().any(|&(_, n)| n == name) => self.mtp_norm_bytes(),
            Output(Stage::Mtp { part, rows: of }, name) => {
                // A shared draft reads the catch-up's selections and positions (design D6).
                let catch_up = launch.kernel.entry == "qsa_draft_selection" && of == mt.drafts + 1
                    && matches!((part, name), (MtpPart::Qsa, "selected") | (MtpPart::Input, "positions"));
                ensure!(of == rows || catch_up, "an MTP launch at {rows} rows reads {arg:?}");
                let r = u(of);
                match (part, name) {
                    (MtpPart::Input, "tokens") => r * 4,
                    (MtpPart::Input, "positions") => r * u128::from(ROW_POSITION_BYTES),
                    (MtpPart::Input, "hidden" | "normalized" | "y" | "wide") => r * streams * hd * 2,
                    (MtpPart::Input, "embedding" | "e") => r * hd * 2,
                    (MtpPart::MixAttention | MtpPart::MixMoe | MtpPart::MixFinal, "wide" | "normalized") => r * streams * hd * 2,
                    (MtpPart::MixAttention | MtpPart::MixMoe | MtpPart::MixFinal, "mixed") => r * hd * 2,
                    (MtpPart::MixAttention | MtpPart::MixMoe, "down") if rows == 1 => (u(h.hc.lowrank) + streams) * 2,
                    (MtpPart::MixFinal, "down") if rows == 1 => u(h.hc.lowrank) * 2,
                    (MtpPart::MixAttention | MtpPart::MixMoe | MtpPart::MixFinal, "down") => r * ys * 2,
                    (MtpPart::Qsa, "projection") => r * u128::from(rb.projection),
                    (MtpPart::Qsa, "index_queries") => r * u128::from(rb.index_queries),
                    (MtpPart::Qsa, "selected") => r * u128::from(rb.selected),
                    (MtpPart::Qsa, "shared_selected") => (u(h.qsa.selected_positions() + mt.drafts) * 4).next_multiple_of(16),
                    (MtpPart::Qsa, "queries" | "attention") => r * u128::from(rb.queries),
                    (MtpPart::Qsa | MtpPart::Moe, "block") => r * hd * 2,
                    (MtpPart::Moe, "expert_ids" | "expert_weights") => r * u(router.topk) * 4,
                    (MtpPart::Moe, "groups") => u(router_width.context("the MTP router has no width variant here")?.groups_len) * 4,
                    (MtpPart::Moe, "expert_activations") => r * u(layer_plan.slots) * u(layer_plan.inter) * 2,
                    (MtpPart::Moe, "shared_gate") => r * 4,
                    (MtpPart::Head, "logits") => u(m.vocab) * 2,
                    (MtpPart::Head, "token") => 4,
                    _ => bail!("no size for MTP buffer {arg:?}"),
                }
            }
            Scratch("router_logits") => r * u(router.experts) * 4,
            Scratch(name @ ("lm_head_draft_partials" | "lm_head_draft_counters")) => {
                let f = p.draft_head().and_then(|g| g.fp4.as_ref()).context("the plan has no 4-bit draft head")?;
                u128::from(if name == "lm_head_draft_partials" { f.workspace_bytes } else { f.counter_bytes })
            }
            Scratch(name @ ("moe_gate_up_partials" | "moe_gate_up_counters" | "moe_down_partials" | "moe_down_counters")) => {
                let (gu, gc, dw, dc) = match (rows, width) {
                    (1, _) => (mixed.gu_workspace_bytes, mixed.gu_counter_bytes, mixed.dn_workspace_bytes, mixed.dn_counter_bytes),
                    (_, Some(w)) => (w.gu_workspace_bytes, w.gu_counter_bytes, w.dn_workspace_bytes, w.dn_counter_bytes),
                    (_, None) => bail!("the MTP F9 layer has no width-{rows} plan"),
                };
                u128::from(match name {
                    "moe_gate_up_partials" => gu,
                    "moe_gate_up_counters" => gc,
                    "moe_down_partials" => dw,
                    _ => dc,
                })
            }
            _ => return Ok(None),
        };
        Ok(Some(size))
    }

    /// Bytes of one widened MTP mixer norm: F32 over every stream.
    fn mtp_norm_bytes(&self) -> u128 {
        let m = &self.plan.model;
        let streams = m.hybrid.as_ref().map_or(1, |h| h.hc.streams);
        u128::from(streams) * u128::from(m.hidden) * 4
    }
}

//! The planner: turns a ModelSpec into concrete per-shape kernel decisions for GB10.
//! Every number here is derived from the config + target, nothing is hand-tuned per model.
use crate::config::{Hybrid, LayerKind, ModelSpec, WeightFormat, TEXT_PREFIXES};
use crate::target::Target;
use serde::Serialize;
use std::cell::RefCell;
use std::collections::BTreeSet;

#[derive(Debug, Clone, Serialize)]
pub struct Linear {
    pub name: String,
    /// Output features (rows of W).
    pub n: u32,
    /// Input features (cols of W).
    pub k: u32,
    /// How many copies exist per layer (experts) and how many a token touches.
    pub copies: u32,
    pub active: u32,
    pub format: WeightFormat,
    /// Instances read per decode token: the layers that contain this linear (or 1 for once-per-token
    /// linears such as `lm_head`). Internal; the hybrid `ops` list carries it in the plan JSON.
    #[serde(skip)]
    pub per_token: u32,
}

impl Linear {
    pub fn bytes_one(&self) -> f64 { self.n as f64 * self.k as f64 * self.format.bytes_per_elem() }
}

/// Decode (M = 1..few) GEMV: purely memory-bound on GB10, so we size the grid to saturate DRAM.
#[derive(Debug, Clone, Serialize)]
pub struct GemvPlan {
    pub linear: String,
    pub n: u32,
    pub k: u32,
    pub warps_per_block: u32,
    pub rows_per_warp: u32,
    pub grid: u32,
    pub smem_bytes: u32,
    pub est_us: f64,
    /// The NVFP4 GEMV's split-K launch; `None` (and absent from the JSON) for a BF16 GEMV.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fp4: Option<Fp4Gemv>,
    /// The MXFP8 GEMV (E4M3 weights `[N, K]`, UE8M0 scales `[N, K/32]`, both as stored); absent from
    /// the JSON when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub mxfp8: bool,
    /// A HyperConnection mixer GEMV (`hc_down_inject`, `hc_down_final`, `hc_up`) with its fused
    /// prologue or epilogue; `None` (and absent from the JSON) otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hc: Option<HcGemv>,
    /// The weights are stored in the lossless 12-bit form (`crate::bf12`) and read by the 12-bit
    /// kernel of this plan's kind (the GEMV by lane, a HyperConnection down kernel by thread), at
    /// this plan's launch shape; absent from the JSON when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub bf12: bool,
    /// Activation rows one launch computes: 1 for a decode GEMV, the verify width M for a width
    /// variant (`Plan::gemv_widths`); absent from the JSON when 1.
    #[serde(skip_serializing_if = "is_one")]
    pub rows: u32,
    /// How a BF16 or MXFP8 width variant holds its M activation rows (design D4); absent from the
    /// JSON for whole staging, which every M = 1 GEMV and most variants use.
    #[serde(skip_serializing_if = "Staging::is_whole")]
    pub staging: Staging,
}

/// How a BF16 or MXFP8 width variant holds its M activation rows (design D4). The planner picks
/// `Chunked` for an MXFP8 projection with long rows, else `Whole` or `Direct`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Staging {
    /// All M x K activations in shared memory before the dot product.
    #[default]
    Whole,
    /// `staging_tile(K, mxfp8)` columns of each row at a time, between barriers.
    Chunked,
    /// None staged: each lane reads its activation vectors from global memory, through L1 and L2.
    Direct,
}

/// The most columns of each activation row a K-chunked width variant stages at once.
pub const STAGING_TILE: u32 = 1024;

/// The columns a K-chunked width variant of K columns stages at once: all K up to
/// `STAGING_TILE`, else the first tile that divides K, else `STAGING_TILE`. BF16 tries 1,024
/// then 512. MXFP8 takes 512, one 16-column chunk a lane, which was the fastest tile at K = 6,144
/// (`MXFP8_TILED_FROM_K`); nvcc 13.0 also gave its kernel at K = 2,560 216-255 registers with
/// 1,024-column tiles, the last one partial.
pub fn staging_tile(k: u32, mxfp8: bool) -> u32 {
    if k <= STAGING_TILE {
        return k;
    }
    let tiles: &[u32] = if mxfp8 { &[512] } else { &[STAGING_TILE, 512] };
    tiles.iter().copied().find(|t| k.is_multiple_of(*t)).unwrap_or(STAGING_TILE)
}

impl Staging {
    pub fn is_whole(&self) -> bool { *self == Staging::Whole }
    pub fn label(self) -> &'static str {
        match self {
            Staging::Whole => "whole staging",
            Staging::Chunked => "K-chunked staging",
            Staging::Direct => "x through L1/L2",
        }
    }
    /// The dynamic shared memory a width variant `g` takes with this staging.
    pub fn smem_bytes(self, g: &GemvPlan) -> u32 {
        match self {
            Staging::Whole => g.rows * g.k * 2,
            Staging::Chunked => g.rows * staging_tile(g.k, g.mxfp8) * 2,
            Staging::Direct => 0,
        }
    }
}

/// An MXFP8 width variant reads x through L1 and L2 when whole staging's shared memory would fit
/// fewer than this many CTAs on an SM (design D4). Measured on spark-5 (sparkforge-probes runs
/// `2026-12-21-SHA-979-widths-staging` and `-r2`): every MXFP8 variant below 3 CTAs ran faster
/// reading x directly, except `shared_gate_up` at width 8 (3 points slower in both runs); at 3
/// or more the gain was mixed.
pub const DIRECT_X_BELOW_CTAS: u32 = 3;

fn is_one(v: &u32) -> bool { *v == 1 }
fn is_false(v: &bool) -> bool { !*v }

/// How BF16 decode matrices are stored in GPU memory: a run option, since the checkpoint's format
/// is BF16 either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Bf16Storage {
    /// As the checkpoint stores them, 2 bytes a weight.
    #[default]
    Checkpoint,
    /// Each eligible matrix in the lossless 12-bit form (`crate::bf12`). The eligible linears are
    /// a hybrid model's BF16 `lm_head` when it is not tied to the embedding, and its BF16
    /// HyperConnection down linears (`hc_down_inject`, `hc_down_final`) when the mixer has 4
    /// streams.
    Bf12,
    /// Each eligible matrix a 12-bit kernel takes in the 12-bit form, as under `Bf12`; an eligible
    /// matrix `Bf12` would fail planning on keeps its stored form, and a plan note names it and the
    /// reason. A model with no hybrid mixer plans as under `Checkpoint`, with no note.
    Auto,
}

impl Bf16Storage {
    /// The name the CLI and the plan notes use.
    pub fn name(self) -> &'static str {
        match self {
            Bf16Storage::Checkpoint => "checkpoint",
            Bf16Storage::Bf12 => "bf12",
            Bf16Storage::Auto => "auto",
        }
    }
}

/// A HyperConnection mixer kernel (kernel-planning "HyperConnection mixers run as two kernels").
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HcGemv {
    /// `down`: optional combine + grouped RMSNorm + the merged down GEMV; `up`: scaled SiLU + up
    /// GEMV + sigmoid + gated mean.
    pub kind: &'static str,
    pub streams: u32,
    pub hidden: u32,
    pub lowrank: u32,
    /// Down rows past `lowrank` are the next mixer's injection logits (0 for the final mixer).
    pub inject: u32,
    pub grid: [u32; 3],
}

/// Rows `..end` (after the previous segment's end) take global scale column `col`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Segment {
    pub end: u32,
    pub col: u32,
}

/// Launch of an NVFP4 decode GEMV (kernel-codegen `GEMV_FP4`): one 64-row N tile per warp, 8 warps
/// per block, K split across `grid[1]`, routed-expert slots across `grid[2]`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Fp4Gemv {
    /// K splits (S); each covers `kt_per_split` 16-element K tiles, the last possibly fewer.
    pub splits: u32,
    pub kt_per_split: u32,
    /// Outputs computed per launch: the experts per token for a routed-expert linear, else 1.
    pub slots: u32,
    /// Expert copies the grouped buffers hold (0 for a dense GEMV, which reads one matrix).
    pub experts: u32,
    pub grid: [u32; 3],
    /// f32 split partials (`slots x S x N`) and u32 arrival counters (`slots x N/64`); 0 when S = 1.
    pub workspace_bytes: u64,
    pub counter_bytes: u64,
    /// Global-scale segments of the rows, in order; the last ends at N.
    pub segments: Vec<Segment>,
    /// Global scales per expert in the scale table (3 for the `[E, 3]` grouped table, 0 dense).
    pub gscale_stride: u32,
    /// Activation elements between slots: 0 when every slot reads one vector, K for one per slot.
    pub x_stride: u32,
}

/// Prefill GEMM tile choice for mma.sync on SM121.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GemmTile {
    pub linear: String,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub stages: u32,
    pub warps: u32,
    /// Columns per warp: 64 on 256-wide tiles (each A fragment feeds 8 mma.sync), else 32. Every
    /// warp covers 64 rows.
    pub warp_n: u32,
    pub smem_bytes: u32,
    pub ctas_per_sm: u32,
    pub wave_efficiency: f64,
    pub score: f64,
    /// N tiles per L2 group; inside a group consecutive CTAs walk N, then the next M tile. 1 means
    /// CTAs walk M down one weight tile at a time: chosen when the whole activation matrix fits
    /// in L2, so each weight tile streams from DRAM once while A stays in L2.
    pub group_n: u32,
}

/// One MXFP8 prefill GEMM, `gemm_<linear>` (kernel-planning "MXFP8 prefill GEMMs take one measured
/// tile"): quantized activations [M][K] by weights in the checkpoint's layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Mx8GemmPlan {
    pub linear: String,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub stages: u32,
    pub warps: u32,
    pub smem_bytes: u32,
    pub ctas_per_sm: u32,
    /// N tiles per L2 group: consecutive CTAs walk these N tiles, then the next M tile.
    pub group_n: u32,
    /// Bytes of a row's block scales per copy, 16 or 4; both sides' scales must be aligned to it.
    pub scale_bytes: u32,
}

impl Mx8GemmPlan {
    /// Blocks for `m` rows: one per BM x BN tile, the last of each side partly past the matrix.
    pub fn grid(&self, m: u32) -> u32 {
        m.div_ceil(self.bm) * self.n.div_ceil(self.bn)
    }
    /// `grid` for a caller's row count: `None` for 0 rows, or when the value count or the block count
    /// passes the i32 the kernel holds it in.
    pub fn checked_grid(&self, m: usize) -> Option<u32> {
        let max = i32::MAX as usize;
        let blocks = m.div_ceil(self.bm as usize).checked_mul(self.n.div_ceil(self.bn) as usize)?;
        (m > 0 && m <= max / self.k as usize && blocks <= max).then_some(blocks as u32)
    }
}

/// Shared-memory row pad of the prefill GEMM, in bf16 elements: 16 bytes, so `ldmatrix` reads of 8
/// rows land in 8 distinct 4-bank groups at both 32- and 64-wide K tiles.
pub const GEMM_ROW_PAD: u32 = 8;

impl GemmTile {
    /// Threads per CTA as the generated kernel computes them, (BM / 64) x (BN / WN) warps: from the
    /// fields its source pins, not the stored `warps` a modified plan could change
    /// (codex-review fp:e920ba112dff).
    pub fn threads(&self) -> u32 {
        self.bm / 64 * (self.bn / self.warp_n.max(1)) * 32
    }
    /// Dynamic shared memory the generated kernel stages: STAGES x (BM + BN) rows of BK + pad BF16.
    pub fn smem(&self) -> u32 {
        self.stages * (self.bm + self.bn) * (self.bk + GEMM_ROW_PAD) * 2
    }
    /// CTAs for `rows` activation rows: the M tiles times the N tiles.
    pub fn grid(&self, rows: u32) -> u32 {
        rows.div_ceil(self.bm) * (self.n / self.bn.max(1))
    }
}

/// Plan notes for the dense attention features `model-config` flags rather than rejects. The gap
/// report (`crate::gaps`) lists them with the same words.
pub const QK_NORM_NOTE: &str = "q/k per-head RMSNorm (q_norm/k_norm) is not generated yet: decode output is wrong for this model until it is";
pub const QKV_BIAS_NOTE: &str = "q/k/v projection bias is not generated yet: decode output is wrong for this model until it is";

#[derive(Debug, Clone, Serialize)]
pub struct AttnPlan {
    pub head_dim: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub group: u32,
    pub warps: u32,
    /// Flash-decoding sequence splits, chosen so kv_heads * splits fills the SMs.
    pub splits: u32,
    pub grid: [u32; 2],
    pub smem_bytes: u32,
    pub ref_ctx: u32,
}

/// Bytes per element of the QSA indexer's compressed key cache: bf16, as b12x's QSA contract
/// requires ("QSA query and selector-cache dtype must be torch.bfloat16").
pub const INDEXER_KEY_BYTES: u32 = 2;

/// The QSA indexer's decode kernels (kernel-codegen `qsa_index_prep`, `qsa_index_select`): index
/// query RMSNorm and partial RoPE, the raw key ring and group compression, then scoring of every
/// completed group with an exact top-`group_budget` select by the last CTA.
#[derive(Debug, Clone, Serialize)]
pub struct QsaIndexerPlan {
    pub heads: u32,
    pub head_dim: u32,
    pub compress_ratio: u32,
    /// Groups selected per query: budget / compress_ratio.
    pub group_budget: u32,
    /// Selected positions per query: budget + compress_ratio - 1 (padded with -1).
    pub width: u32,
    /// Leading dimensions of each head that RoPE rotates (NeoX half-split), from the main
    /// attention's partial rotary factor.
    pub rotary_dim: u32,
    /// Compressed groups the cache holds: max_position_embeddings / compress_ratio.
    pub max_groups: u32,
    /// CTAs that score groups (`qsa_index_select`'s grid); the last to finish selects.
    pub score_ctas: u32,
    pub threads: u32,
    /// Static shared memory of `qsa_index_select` (`qsa_select_smem_bytes`).
    pub select_smem_bytes: u32,
}

/// The most static shared memory a CUDA block can declare (48 KiB); only dynamic shared memory can
/// go past it, after opt-in.
pub const STATIC_SMEM_LIMIT: u32 = 48 * 1024;

/// Static shared memory of `qsa_index_select` (kernel-codegen `QSA_INDEXER`), from its declarations:
/// the query `qs[heads * head_dim]` (f32), the candidate keys `keys[CAND = 4096]` (u64), the window
/// `win[]` (u64, the group budget rounded up to a power of two, at least 64), `hist[256]` (u32),
/// `info[4]` (u32) and `last` (i32). In u128, which holds every u32 head count, head dim and budget
/// exactly (at most about 2^66 B), so no config can wrap it below the limit it is checked against.
pub fn qsa_select_smem_bytes(heads: u32, head_dim: u32, group_budget: u32) -> u128 {
    let win = u128::from(group_budget).next_power_of_two().max(64);
    u128::from(heads) * u128::from(head_dim) * 4 + 4096 * 8 + win * 8 + 256 * 4 + 4 * 4 + 4
}

/// The Gated DeltaNet decode kernels of a hybrid model (kernel-planning "Gated DeltaNet layers run
/// as two kernels"): `gemv_gdn_in_proj`, the fused MXFP8 input projection with the causal conv1d
/// and SiLU of the q, k and v rows in its epilogue, and `gdn_recurrence`, one CTA per value head
/// for the q and k L2 norms, the gates, the gated delta rule on the FP32 state and the gated RMSNorm.
#[derive(Debug, Clone, Serialize)]
pub struct GdnPlan {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
    /// Conv channels: the q, k and v rows of `gdn_in_proj`, first in its row order.
    pub qkv_rows: u32,
    /// Rows of `gdn_in_proj`: q, k, v, then z, a and b.
    pub in_proj_rows: u32,
    /// `gdn_recurrence`: one CTA per value head, `warps` warps each.
    pub ctas: u32,
    pub warps: u32,
    /// The output gate of the gated RMSNorm (`output_gate_type`). Always `sigmoid`: the config
    /// parser rejects any other `output_gate_type`, so a hybrid model with another gate never
    /// reaches the planner.
    pub gate: &'static str,
    /// FP32 recurrent state and BF16 conv state of one layer.
    pub state_bytes: u64,
    pub conv_state_bytes: u64,
}

/// Warps per `gdn_recurrence` CTA: each owns value_head_dim / 16 rows of its head's state.
pub const GDN_WARPS: u32 = 16;

/// The Gated DeltaNet plan of a hybrid model, or None when its shapes are outside what the kernels
/// cover: a key head of 128 (one lane holds 4 of its dimensions), a value head a multiple of 16 of
/// at most 256 (whole rows per warp, at most 16 per warp), conv kernel 4, value heads a multiple of
/// key heads, and the four input projections fused into one MXFP8 `gdn_in_proj` GEMV that is
/// generated (its activation vector fits shared memory).
pub fn plan_gdn(m: &ModelSpec, h: &Hybrid, gemv: &[GemvPlan], t: &Target) -> Option<GdnPlan> {
    let g = &h.gdn;
    let in_proj_rows = g.qkv_dim() + g.value_dim() + 2 * g.value_heads;
    let fused = gemv.iter().any(|p| p.linear == "gdn_in_proj" && p.mxfp8 && p.n == in_proj_rows && p.k == m.hidden && p.smem_bytes <= t.smem_per_block_optin);
    let ok = fused && g.key_head_dim == 128 && g.value_head_dim.is_multiple_of(GDN_WARPS) && (GDN_WARPS..=256).contains(&g.value_head_dim)
        && g.conv_kernel == 4 && g.key_heads >= 1 && g.value_heads.is_multiple_of(g.key_heads);
    ok.then(|| GdnPlan {
        key_heads: g.key_heads,
        value_heads: g.value_heads,
        key_head_dim: g.key_head_dim,
        value_head_dim: g.value_head_dim,
        conv_kernel: g.conv_kernel,
        qkv_rows: g.qkv_dim(),
        in_proj_rows,
        ctas: g.value_heads,
        warps: GDN_WARPS,
        gate: "sigmoid",
        state_bytes: g.state_bytes(),
        conv_state_bytes: g.conv_state_bytes(),
    })
}

/// A width-M Gated DeltaNet recurrence (`gdn_recurrence_m<M>`): M tokens in one launch over the
/// state before them, which stays stored, and a log of each token's update that the next launch (or
/// `gdn_state_fold`) applies for the tokens accepted.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GdnWidth {
    pub rows: u32,
    /// One CTA per value head, `warps` warps each, as at M = 1.
    pub ctas: u32,
    pub warps: u32,
    /// Static: an f32 and an i32 per warp.
    pub smem_bytes: u32,
    /// One token's log entry in a layer: per value head an FP32 decay, a key and a gain per state row.
    pub log_token_bytes: u64,
    /// A layer's log: `MAX_VERIFY_ROWS` tokens at every width.
    pub log_bytes: u64,
}

/// The width-`rows` recurrence of `d`.
pub fn plan_gdn_width(d: &GdnPlan, rows: u32) -> GdnWidth {
    let log_token_bytes = u64::from(d.value_heads) * u64::from(1 + d.key_head_dim + d.value_head_dim) * 4;
    GdnWidth { rows, ctas: d.ctas, warps: d.warps, smem_bytes: 8 * d.warps, log_token_bytes, log_bytes: u64::from(MAX_VERIFY_ROWS) * log_token_bytes }
}

/// Flash Next's Gated DeltaNet layer over a prompt chunk (OpenSpec change `add-gdn-prefill`):
/// `gdn_prefill`, one CTA per value head, which takes the raw rows of `gemm_gdn_in_proj` 16 tokens
/// at a time and keeps the head's state in registers for the whole chunk.
#[derive(Debug, Clone, Serialize)]
pub struct GdnPrefillPlan {
    /// Most tokens one call takes.
    pub tokens: u32,
    pub key_heads: u32,
    pub value_heads: u32,
    /// Key and value heads are this wide.
    pub head_dim: u32,
    pub qkv_rows: u32,
    /// BF16 values of one token's input row, and of its output row.
    pub in_rows: u32,
    pub out_rows: u32,
    pub block_tokens: u32,
    pub ctas: u32,
    /// Warps that hold the state, and warps that prepare the next block.
    pub state_warps: u32,
    pub prep_warps: u32,
    pub smem_bytes: u32,
    pub state_bytes: u64,
    /// The BF16 conv state, and the tail that the kernel writes its successor to.
    pub conv_state_bytes: u64,
}

impl GdnPrefillPlan {
    /// Bytes of each buffer that only one GDN stage uses, for `tokens` tokens: the input projection's output,
    /// the kernel's own in MXFP8, and the convolution tail.
    pub fn stage_bytes(&self, tokens: u32) -> [(&'static str, u64); 3] {
        let t = u64::from(tokens);
        [
            ("projection", t * u64::from(self.in_rows) * 2),
            ("attention", crate::mx8::rows_bytes(t, u64::from(self.out_rows))),
            ("conv_tail", self.conv_state_bytes),
        ]
    }
}

/// Value-head rows that one `gdn_prefill` state warp holds.
const GDN_PREFILL_WARP_ROWS: u32 = 16;
/// Shared memory of `gdn_prefill` for heads of `d` (kernel `Smem`): two prepared blocks, each on a
/// 128-byte boundary; the rings of raw q, k and v (3 blocks), z (4) and gates (3); then an output
/// block, the conv filters and the preparation's scratch.
fn gdn_prefill_smem(c: u32, d: u32, state_warps: u32) -> u32 {
    let rows = c * d * 2;
    let block = (3 * rows + 2 * c * c * 4 + 4 * c * 4 + 16).next_multiple_of(128);
    let scratch = 2 * c * c * 4 + c * c * 4 + (1 + 2 * state_warps + 5) * c * 4;
    (2 * block + 3 * 3 * rows + 4 * rows + 3 * 2 * c * 4 + rows + 3 * 4 * d * 2 + scratch).next_multiple_of(128)
}

/// The Gated DeltaNet prefill plan, or None with a note that names what is missing.
fn plan_gdn_prefill(m: &ModelSpec, gdn: Option<&GdnPlan>, mx8_gemm: &[Mx8GemmPlan], tokens: u32, t: &Target, notes: &mut Vec<String>) -> Option<GdnPrefillPlan> {
    let g = &m.hybrid.as_ref()?.gdn;
    let (d, block_tokens, prep_warps) = (g.value_head_dim, 16, 8);
    let (in_rows, state_warps) = (g.qkv_dim() + g.value_dim() + 2 * g.value_heads, d / GDN_PREFILL_WARP_ROWS);
    let mut missing: Vec<String> = vec![];
    if gdn.is_none() {
        missing.push("the plan has no Gated DeltaNet decode kernels".into());
    }
    if tokens == 0 {
        missing.push("no prefill token is planned".into());
    }
    // The decode plan already requires key heads of 128.
    if d != 128 {
        missing.push(format!("the kernel needs value heads of 128, this model's are {d}"));
    }
    if !mx8_gemm.iter().any(|g| g.linear == "gdn_in_proj") {
        missing.push("gemm_gdn_in_proj, which computes its input, is not planned".into());
    }
    if !in_rows.is_multiple_of(8) {
        missing.push(format!("an input row of {in_rows} BF16 values is not a whole number of 16-byte words"));
    }
    let (smem_bytes, threads) = (gdn_prefill_smem(block_tokens, 128, 8), (state_warps + prep_warps) * 32);
    if smem_bytes > t.smem_per_block_optin || threads > t.max_threads_per_block {
        missing.push(format!("it needs {smem_bytes} B of shared memory and {threads} threads, a block has {} B and {}", t.smem_per_block_optin, t.max_threads_per_block));
    }
    if !missing.is_empty() {
        notes.push(format!("no Gated DeltaNet prefill plan (GDN over a prompt chunk): {}", missing.join("; ")));
        return None;
    }
    Some(GdnPrefillPlan {
        tokens, key_heads: g.key_heads, value_heads: g.value_heads, head_dim: d, qkv_rows: g.qkv_dim(), in_rows, out_rows: g.value_dim(),
        block_tokens, ctas: g.value_heads, state_warps, prep_warps, smem_bytes, state_bytes: g.state_bytes(), conv_state_bytes: g.conv_state_bytes(),
    })
}

/// The MoE router of one decode row (kernel-codegen `moe_router`): the BF16 router GEMV, one warp
/// per expert, then the last CTA's top-k with softmax weights.
#[derive(Debug, Clone, Serialize)]
pub struct MoeRouterPlan {
    pub experts: u32,
    pub hidden: u32,
    pub topk: u32,
    /// The top-k weights are divided by their sum (`norm_topk_prob`).
    pub renormalize: bool,
    pub warps: u32,
    /// One warp per expert row: ceil(experts / warps) CTAs.
    pub ctas: u32,
}

/// How an MoE decode layer runs after `moe_router` (kernel-codegen "MoE decode layer").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MoePath {
    /// BF16 routed experts, no shared expert: `moe_gate_up` (grouped gate/up with SiLU) and
    /// `moe_down` (grouped down with the weighted combine), three launches with the router.
    Bf16Fused,
    /// The grouped NVFP4 routed GEMVs and the MXFP8 shared-expert GEMVs, `silu_mul` over every slot,
    /// then `moe_combine` (weighted sum plus the sigmoid-gated shared expert): seven launches. The
    /// fallback for a mixed layer whose width is not whole 64-row tiles.
    Composed,
    /// Fusion F9 of the same layer: `moe_mixed_gate_up` (routed NVFP4 and shared MXFP8 gate/up with
    /// SiLU in the epilogue, plus the shared gate's sigmoid) and `moe_mixed_down` (routed and shared
    /// down with the weighted combine in the last arrival's reduce): three launches with the router.
    MixedFused,
}

/// Launch geometry of an F9 layer (kernel-codegen `moe_mixed_gate_up`, `moe_mixed_down`). Each grid
/// holds the routed CTAs first, then the shared expert's; every CTA has 8 warps.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MoeMixedPlan {
    /// Gate/up: K splits of the routed (gate, up) tile pairs, and K tiles per split (the last
    /// possibly fewer). Routed warps: splits x topk x inter/64, one tile pair each.
    pub gu_splits: u32,
    pub gu_kt_per_split: u32,
    pub gu_routed_ctas: u32,
    /// One warp per shared (gate, up) row pair, plus one for the shared gate's sigmoid.
    pub gu_shared_ctas: u32,
    /// Down: K splits of the routed 64-row tiles, K tiles per split, and the routed CTAs (splits x
    /// topk x hidden/64 warps).
    pub dn_splits: u32,
    pub dn_kt_per_split: u32,
    pub dn_routed_ctas: u32,
    /// One warp per shared down row: hidden/8 CTAs, 8 per 64-row tile.
    pub dn_shared_ctas: u32,
    /// f32 gate/up split partials (`topk x splits x 2 inter`, 0 with one split) and u32 counters
    /// (`topk x inter/64`, 0 with one split).
    pub gu_workspace_bytes: u64,
    pub gu_counter_bytes: u64,
    /// Down partials: f32 routed (`topk x splits x hidden`), then the shared rows as f64 (`hidden`,
    /// so a row sum past the f32 range survives the gate), and u32 counters (`hidden/64`).
    pub dn_workspace_bytes: u64,
    pub dn_counter_bytes: u64,
}

/// K splits and K tiles per split for `units` warps over `k_tiles` 16-element K tiles: enough
/// splits that about `FP4_WARPS_PER_SM` warps per SM stream weights, with at least 4 K tiles each
/// (the NVFP4 GEMV's knee, without its one-wave cap: the shared expert's CTAs follow the routed ones
/// in the same grid and fill the tail).
fn knee_splits(units: u32, k_tiles: u32, t: &Target) -> (u32, u32) {
    let knee = (FP4_WARPS_PER_SM * t.sm_count).div_ceil(units.max(1));
    let per = k_tiles.div_ceil(knee.min(k_tiles / 4).max(1));
    (k_tiles.div_ceil(per), per)
}

/// The F9 geometry of a mixed layer of `topk` routed experts and a shared expert, both `inter`
/// wide, at `hidden`. Requires inter and hidden to be multiples of 64.
pub fn plan_moe_mixed(topk: u32, hidden: u32, inter: u32, t: &Target) -> MoeMixedPlan {
    let warps = FP4_WARPS;
    let (pairs, h_tiles) = (inter / FP4_TILE_N, hidden / FP4_TILE_N);
    let (gu_splits, gu_kt_per_split) = knee_splits(topk * pairs, hidden / FP4_TILE_K, t);
    let (dn_splits, dn_kt_per_split) = knee_splits(topk * h_tiles, inter / FP4_TILE_K, t);
    let (gu_workspace_bytes, gu_counter_bytes) = if gu_splits > 1 {
        (topk as u64 * gu_splits as u64 * 2 * inter as u64 * 4, topk as u64 * pairs as u64 * 4)
    } else {
        (0, 0)
    };
    MoeMixedPlan {
        gu_splits, gu_kt_per_split,
        gu_routed_ctas: (gu_splits * topk * pairs).div_ceil(warps),
        gu_shared_ctas: (inter + 1).div_ceil(warps),
        dn_splits, dn_kt_per_split,
        dn_routed_ctas: (dn_splits * topk * h_tiles).div_ceil(warps),
        dn_shared_ctas: hidden / warps,
        gu_workspace_bytes, gu_counter_bytes,
        dn_workspace_bytes: topk as u64 * dn_splits as u64 * hidden as u64 * 4 + hidden as u64 * 8,
        dn_counter_bytes: h_tiles as u64 * 4,
    }
}

/// The MoE decode layer after the router: its path, slots (top-k, plus one for a shared expert)
/// and shapes.
#[derive(Debug, Clone, Serialize)]
pub struct MoeLayerPlan {
    pub path: MoePath,
    pub topk: u32,
    /// Rows of the gate/up output and the activation: top-k, plus one for the shared expert.
    pub slots: u32,
    pub hidden: u32,
    pub inter: u32,
    pub shared: bool,
    /// The shared expert is BF16 rather than MXFP8 (the MTP layer, design D10); absent when false,
    /// so a plan with an MXFP8 shared expert serializes as before.
    #[serde(skip_serializing_if = "is_false", default)]
    pub shared_bf16: bool,
    pub warps: u32,
    /// The F9 geometry, for a `MixedFused` layer only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mixed: Option<MoeMixedPlan>,
}

/// The layer plan of an MoE model with a router plan: BF16 routed experts without a shared expert
/// fuse into two launches; NVFP4 routed experts with an MXFP8 shared expert of the same width (and
/// its BF16 one-row gate) fuse into two launches (F9) when that width and hidden are whole 64-row
/// tiles and the staged activation fits a block's shared memory, and otherwise compose from their
/// GEMVs. Any other mix has none, and neither does a layer whose kernels don't all fit `t`'s
/// shared memory per block (a note in `notes` says which kernel and how much).
pub fn plan_moe_layer(m: &ModelSpec, ls: &[Linear], gemv: &[GemvPlan], router: Option<&MoeRouterPlan>, t: &Target, notes: &mut Vec<String>) -> Option<MoeLayerPlan> {
    let e = m.moe.as_ref()?;
    router?;
    let lin = |n: &str| ls.iter().find(|l| l.name == n);
    let g = |n: &str| gemv.iter().find(|g| g.linear == n);
    let (gu, dn) = (lin("expert_gate_up")?, lin("expert_down")?);
    let base = |path, shared| MoeLayerPlan { path, topk: e.experts_per_tok, slots: e.experts_per_tok + u32::from(shared), hidden: m.hidden,
        inter: e.expert_intermediate, shared, shared_bf16: false, warps: 8, mixed: None };
    let limit = u64::from(t.smem_per_block_optin);
    // The largest shared memory any one kernel of the layer needs per block, and that kernel. In u64:
    // 2 x top-k x width passes u32 for a wide enough expert (top-k 32, width 2^26 is exactly 2^32).
    let fits = |path: &str, need: (u64, &str), notes: &mut Vec<String>| {
        let ok = need.0 <= limit;
        if !ok {
            notes.push(format!("the {path} MoE layer needs {} B of shared memory per block for {}, above the {limit} B per-block limit; it is planned, not generated", need.0, need.1));
        }
        ok
    };
    let (h, i, k) = (u64::from(m.hidden), u64::from(e.expert_intermediate), u64::from(e.experts_per_tok));
    if gu.format == WeightFormat::Bf16 && dn.format == WeightFormat::Bf16 && e.shared_intermediate == 0 && h.is_multiple_of(8) && i.is_multiple_of(8) {
        // `moe_gate_up` stages x and `moe_down` every slot's activation.
        let need = if 2 * h >= 2 * k * i { (2 * h, "moe_gate_up") } else { (2 * k * i, "moe_down") };
        return fits("BF16 fused", need, notes).then(|| base(MoePath::Bf16Fused, false));
    }
    let grouped = |n: &str| g(n).and_then(|g| g.fp4.as_ref()).is_some_and(|f| f.experts > 0 && f.slots == e.experts_per_tok);
    let mx8 = |n: &str| g(n).is_some_and(|g| g.mxfp8);
    // A BF16 shared expert as the checkpoint stores it, not packed in the 12-bit form (design D10).
    let bf16 = |n: &str| lin(n).is_some_and(|l| l.format == WeightFormat::Bf16) && g(n).is_some_and(|g| !g.mxfp8 && !g.bf12 && g.fp4.is_none());
    let gate = lin("shared_expert_gate").is_some_and(|l| l.format == WeightFormat::Bf16 && l.n == 1);
    let shared_bf16 = bf16("shared_gate_up") && bf16("shared_down");
    if !(grouped("expert_gate_up") && grouped("expert_down") && ((mx8("shared_gate_up") && mx8("shared_down")) || shared_bf16) && gate
        && e.shared_intermediate == e.expert_intermediate && h.is_multiple_of(8) && i.is_multiple_of(8)) {
        return None;
    }
    // F9's gate/up launch stages x (2 x hidden bytes) and its down launch the shared activation
    // (2 x inter bytes) in dynamic shared memory; neither has static shared memory.
    if h.is_multiple_of(u64::from(FP4_TILE_N)) && i.is_multiple_of(u64::from(FP4_TILE_N)) && 2 * h.max(i) <= limit {
        return Some(MoeLayerPlan { mixed: Some(plan_moe_mixed(e.experts_per_tok, m.hidden, e.expert_intermediate, t)), shared_bf16, ..base(MoePath::MixedFused, true) });
    }
    // The composed path's shared GEMVs and `moe_combine` are MXFP8-only.
    if shared_bf16 {
        notes.push("the MoE layer with a BF16 shared expert needs F9 (whole 64-row tiles, staged rows within a block's shared memory); it is planned, not generated".into());
        return None;
    }
    // Composed: the four GEMVs stage their activation as planned; `silu_mul` has no shared memory
    // and `moe_combine` only its static reduction.
    let need = ["expert_gate_up", "expert_down", "shared_gate_up", "shared_down"].iter()
        .filter_map(|n| g(n).map(|g| (u64::from(g.smem_bytes), n)))
        .fold((u64::from(MOE_COMBINE_SMEM), "moe_combine".to_string()), |a, (b, n)| if b > a.0 { (b, format!("gemv_{n}")) } else { a });
    fits("composed", (need.0, &need.1), notes).then(|| base(MoePath::Composed, true))
}

/// Grouped NVFP4 W4A4 prefill of the routed experts (kernel-planning "W4A4 routed experts get a
/// grouped prefill plan"): `quant_fp4_rows` quantizes each token once, `gemm_moe_gate_up_fp4` runs
/// every expert's M-tiles in one launch with SiLU and the per-expert requantization fused, and
/// `gemm_moe_down_fp4` adds each routed row into its token's BF16 accumulator, one N group at a time.
/// Both GEMMs read the decode GEMV's packed experts (`src/repack.rs`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MoePrefillPlan {
    pub experts: u32,
    pub topk: u32,
    pub hidden: u32,
    /// Expert width I: `gate_up` is 2I x hidden, `down` hidden x I.
    pub inter: u32,
    /// Most prompt tokens one launch takes (the chunk T the plan was sized for).
    pub tokens: u32,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub warps: u32,
    pub gate_up_stages: u32,
    pub gate_up_smem: u32,
    /// 64-column gate/up pairs one `gate_up` block computes ([`MOE_PREFILL_GU_PAIRS`]): 8 warps a pair, the pairs sharing
    /// each stage's gathered rows.
    pub gate_up_pairs: u32,
    pub down_stages: u32,
    pub down_smem: u32,
    /// The grid's M-tile bound: floor(T k / BM) + min(E, T k). Blocks past the route table's tile
    /// count exit.
    pub max_tiles: u32,
    /// The down kernel's N group: 128-column N-tiles every M-tile finishes before the next group.
    pub down_group: u32,
    /// Whether a `down` block keeps [`MOE_PREFILL_DOWN_ROWS`] rows' whole activations in shared memory and
    /// walks the N group over them, streaming only weights (SHA-1455). False where they do not fit with two
    /// blocks on an SM: a block then takes one N-tile and gathers its rows for each k-block.
    pub down_stationary: bool,
}

impl MoePrefillPlan {
    /// The grid of one `gemm_moe_down_fp4*` launch over `tiles` M-tiles: a block per
    /// [`MOE_PREFILL_DOWN_ROWS`] rows of each with stationary activations, else one per N-tile of the group.
    pub fn down_grid(&self, tiles: u32) -> [u32; 3] {
        [if self.down_stationary { self.bm / MOE_PREFILL_DOWN_ROWS } else { self.down_group }, tiles, 1]
    }

    /// The grid of one `gemm_moe_gate_up_fp4` launch over `tiles` M-tiles: a block per [`MoePrefillPlan::gate_up_pairs`]
    /// 64-column gate/up pairs of each.
    pub fn gate_up_grid(&self, tiles: u32) -> [u32; 3] {
        [self.inter / 64 / self.gate_up_pairs, tiles, 1]
    }

    /// Threads of one `gemm_moe_gate_up_fp4` block: 8 warps a gate/up pair.
    pub fn gate_up_threads(&self) -> u32 {
        256 * self.gate_up_pairs
    }

    /// `gate_up` blocks resident on an SM: a block with two pairs takes the room of two.
    pub fn gate_up_blocks_per_sm(&self) -> u32 {
        MOE_PREFILL_BLOCKS_PER_SM / self.gate_up_pairs
    }

    /// The `down` stage's launches: one per N group of [`MoePrefillPlan::down_group`] 128-column N-tiles.
    pub fn down_groups(&self) -> u32 {
        self.hidden / MOE_PREFILL_BN / self.down_group
    }

    /// Rows of one `gemm_moe_down_fp4*` block.
    pub fn down_rows(&self) -> u32 {
        if self.down_stationary { MOE_PREFILL_DOWN_ROWS } else { self.bm }
    }
}

/// CUDA's largest grid y dimension: the grouped prefill GEMMs' M-tile bound must fit it.
pub const CUDA_MAX_GRID_Y: u32 = 65_535;

/// The grouped prefill GEMMs' N and K tile (`MoePrefillPlan`): 128 columns are two packed 64-wide
/// N-tiles (for `gate_up`, 64 gate and the same 64 up columns), 128 K is 8 packed 16-deep K-tiles.
pub const MOE_PREFILL_BN: u32 = 128;
pub const MOE_PREFILL_BK: u32 = 128;
/// Average routed rows per expert at and above which the grouped GEMMs use 128-row M-tiles.
pub const MOE_PREFILL_BM128_ROWS: u64 = 256;
/// Shared-memory row stride of the gathered A rows: BK/2 code bytes plus 16 of pad, so `ldmatrix`
/// reads of 8 rows hit distinct bank groups.
pub const MOE_PREFILL_A_ROW: u32 = MOE_PREFILL_BK / 2 + 16;
/// Shared-memory stride of one packed 512-byte weight tile: K-tile neighbours land 64 bytes apart
/// in banks.
pub const MOE_PREFILL_TILE_SMEM: u32 = 544;

/// Rows of one `gemm_moe_down_fp4*` block with stationary activations. 128 would leave no room for a second
/// block on GB10's SM.
pub const MOE_PREFILL_DOWN_ROWS: u32 = 64;

/// The BF16 accumulator slice of one N group takes at most one part in this many of L2 with stationary
/// activations.
pub const MOE_PREFILL_DOWN_L2_SHARE: u64 = 3;

/// The most N-tiles one stationary `gemm_moe_down_fp4*` block walks. A small chunk's accumulator slice fits the L2
/// share at any group, yet at 2,048 tokens 5 tiles took 2.04 ms against 2.21 for 10 and 2.52 for 20 (SHA-1455,
/// spark-5, medians of 2).
pub const MOE_PREFILL_DOWN_WALK: u32 = 5;

/// Bytes of one stage's weights in a grouped prefill GEMM: BK/16 x BN/64 packed tiles and their scales
/// (BK/16 x BN).
pub fn moe_prefill_weight_bytes() -> u32 {
    let (bn, bk) = (MOE_PREFILL_BN, MOE_PREFILL_BK);
    (bk / 16) * (bn / 64) * MOE_PREFILL_TILE_SMEM + (bk / 16) * bn
}

/// Shared memory of `gemm_moe_down_fp4*` with stationary activations and `stages` weight stages: its rows'
/// I/2 code bytes (plus 16 of pad, so `ldmatrix` reads of 8 rows hit distinct banks) and I/16 scale bytes, the
/// stages, and an f32 routing weight a row.
pub fn moe_prefill_down_smem(inter: u32, stages: u32) -> u32 {
    MOE_PREFILL_DOWN_ROWS * (inter / 2 + 16 + inter / 16 + 4) + stages * moe_prefill_weight_bytes()
}

/// Bytes of one pipeline stage of a grouped prefill GEMM that streams its rows, at `bm` rows: the A rows, their
/// scales (BK/16 per row) and the stage's weights.
pub fn moe_prefill_stage_bytes(bm: u32) -> u32 {
    let bk = MOE_PREFILL_BK;
    bm * MOE_PREFILL_A_ROW + bm * (bk / 16) + moe_prefill_weight_bytes()
}

/// Blocks of a grouped prefill GEMM that share an SM: the plan's shared memory and the compiled
/// kernels' registers (`__launch_bounds__`) are both held to it, so one block's staging and
/// epilogue overlap the other's tensor-core work.
pub const MOE_PREFILL_BLOCKS_PER_SM: u32 = 2;

/// f32 columns of one row of the `gate_up` epilogue's staging buffer: the tile's 64 columns, which
/// the gate warps write and the up warps overwrite with SiLU(gate) x up, plus 4 of pad, so rows
/// start in different banks.
pub const MOE_PREFILL_EPI_ROW: u32 = MOE_PREFILL_BN / 2 + 4;

/// 64-column gate/up pairs one `gemm_moe_gate_up_fp4` block computes at BM = 128. Two pairs make a 16-warp block, one
/// on an SM, whose pairs share each stage's gathered rows (half the row loads of two 8-warp blocks) and whose shared
/// memory holds a deeper pipeline: 0.24-0.28 ms of 7.8 at 16,384 tokens on GB10 (SHA-1588). At BM = 64 two pairs
/// gained nothing at 4,096 tokens, so a block there takes one.
pub const MOE_PREFILL_GU_PAIRS: u32 = 2;

/// Shared memory of `gemm_moe_gate_up_fp4` with `stages` stages at `bm` rows and `pairs` gate/up pairs a block: each
/// stage holds the gathered rows once and each pair's weights, the epilogue (reusing the stages) a staging buffer a
/// pair, then the tile's row tokens.
pub fn moe_prefill_gate_up_smem(bm: u32, stages: u32, pairs: u32) -> u32 {
    let stage = bm * MOE_PREFILL_A_ROW + bm * (MOE_PREFILL_BK / 16) + pairs * moe_prefill_weight_bytes();
    (stages * stage).max(pairs * bm * MOE_PREFILL_EPI_ROW * 4) + bm * 8
}

/// Shared memory of a grouped prefill GEMM with `stages` stages at `bm` rows: the stages (for
/// `gate_up`, at least the epilogue's staging buffer, which reuses them once the K loop is done),
/// then the tile's row tokens and routing weights (8 bytes per row). The `gate_up` epilogue stages
/// its values in shared memory because a 16-column quantization block of the intermediate spans
/// two warps' fragments (columns 0-7 and 8-15), and gate and up columns sit in different warps.
pub fn moe_prefill_smem(bm: u32, stages: u32, gate_up: bool) -> u32 {
    let pipe = stages * moe_prefill_stage_bytes(bm);
    let epi = if gate_up { bm * MOE_PREFILL_EPI_ROW * 4 } else { 0 };
    pipe.max(epi) + bm * 8
}

/// The grouped W4A4 prefill plan for `tokens`-token chunks, or None with a note in `notes` saying
/// why: routed experts that are weight-only NVFP4 (no activation scale), a hidden or expert width
/// that is not whole 128-wide tiles, a target without the `a` architecture (block-scaled `mma`), or
/// a target whose blocks cannot hold two stages with two blocks on an SM. Models whose routed experts are not NVFP4 get
/// neither a plan nor a note.
pub fn plan_moe_prefill(m: &ModelSpec, ls: &[Linear], tokens: u32, t: &Target, notes: &mut Vec<String>) -> Option<MoePrefillPlan> {
    let e = m.moe.as_ref()?;
    let routed: Vec<&Linear> = ls.iter().filter(|l| is_routed_expert(l)).collect();
    let fp4 = |l: &&Linear| matches!(l.format, WeightFormat::Nvfp4 | WeightFormat::Nvfp4WeightOnly);
    if routed.is_empty() || !routed.iter().all(fp4) {
        return None;
    }
    if routed.iter().any(|l| l.format == WeightFormat::Nvfp4WeightOnly) {
        notes.push("routed experts are weight-only NVFP4 (W4A16) in some layers: they have no activation scale for W4A4 prefill, so no grouped prefill GEMM is planned".into());
        return None;
    }
    let tile = MOE_PREFILL_BN;
    for (what, width) in [("hidden width", m.hidden), ("expert width", e.expert_intermediate)] {
        if !width.is_multiple_of(tile) {
            notes.push(format!("the grouped W4A4 prefill GEMMs need the {what} to be a multiple of {tile}; {width} is not, so they are not planned"));
            return None;
        }
    }
    if !t.arch.ends_with('a') {
        notes.push(format!("the grouped W4A4 prefill GEMMs need block-scaled mma.sync, which only the `a` architecture has; {} is not one, so they are not planned", t.arch));
        return None;
    }
    // T k / E >= 256 rows per expert on average, compared without dividing.
    let (ex, tk) = (u64::from(e.num_experts), u64::from(tokens) * u64::from(e.experts_per_tok));
    let bm = if tk >= MOE_PREFILL_BM128_ROWS * ex { 128 } else { 64 };
    let limit = smem_for_blocks_per_sm(MOE_PREFILL_BLOCKS_PER_SM, t);
    // The most stages of 2, 3 and 4 that fit, and no more than the K loop has blocks.
    let stages = |kdim: u32, gate_up: bool| (2..=4u32).rev().filter(|&s| s <= (kdim / MOE_PREFILL_BK).max(2)).find(|&s| moe_prefill_smem(bm, s, gate_up) <= limit);
    // `gate_up` takes MOE_PREFILL_GU_PAIRS pairs a block at BM = 128 where the expert width divides into them and one
    // block's share of the SM holds 2 stages of them, else one pair; as many stages as fit.
    let gu_stages = |pairs: u32| {
        let limit = smem_for_blocks_per_sm(MOE_PREFILL_BLOCKS_PER_SM / pairs, t);
        (2..=4u32).rev().filter(|&s| s <= (m.hidden / MOE_PREFILL_BK).max(2)).find(|&s| moe_prefill_gate_up_smem(bm, s, pairs) <= limit).map(|s| (pairs, s))
    };
    let wide = bm == 128 && (e.expert_intermediate / 64).is_multiple_of(MOE_PREFILL_GU_PAIRS) && MOE_PREFILL_BLOCKS_PER_SM.is_multiple_of(MOE_PREFILL_GU_PAIRS);
    let gate_up = wide.then(|| gu_stages(MOE_PREFILL_GU_PAIRS)).flatten().or_else(|| gu_stages(1));
    let (Some((pairs, gu)), Some(dn)) = (gate_up, stages(e.expert_intermediate, false)) else {
        notes.push(format!("the grouped W4A4 prefill GEMMs need {} B of shared memory per block for 2 stages at BM = {bm} (gemm_moe_gate_up_fp4 with its epilogue), above the {limit} B a block may take with {MOE_PREFILL_BLOCKS_PER_SM} on an SM; they are not planned",
            moe_prefill_smem(bm, 2, true)));
        return None;
    };
    let max_tiles = crate::moe_prefill::max_tiles(tokens, e.experts_per_tok, e.num_experts, bm);
    // The M-tiles are the GEMMs' grid height (codex-review fp:4672e12ccace on #155).
    if max_tiles > u64::from(CUDA_MAX_GRID_Y) {
        notes.push(format!("a {tokens}-token chunk needs {max_tiles} M-tiles, over CUDA's grid height of {CUDA_MAX_GRID_Y}; the grouped W4A4 prefill GEMMs are not planned at this chunk size"));
        return None;
    }
    // Stationary activations where two blocks on an SM have room for them and two weight stages.
    let stationary = moe_prefill_down_smem(e.expert_intermediate, 2);
    let down_stationary = stationary <= limit;
    // The largest divisor G of the N-tiles whose BF16 accumulator slice (T x G x 128 x 2 B) fits its share of L2,
    // within the longest walk of a stationary block.
    let n_tiles = m.hidden / tile;
    let slice = |g: u32| u64::from(tokens) * u64::from(g) * u64::from(tile) * 2;
    let (share, walk) = if down_stationary { (t.l2_bytes / MOE_PREFILL_DOWN_L2_SHARE, MOE_PREFILL_DOWN_WALK) } else { (t.l2_bytes / 2, n_tiles) };
    let down_group = (1..=n_tiles.min(walk)).filter(|g| n_tiles.is_multiple_of(*g) && slice(*g) <= share).max().unwrap_or(1);
    Some(MoePrefillPlan {
        experts: e.num_experts, topk: e.experts_per_tok, hidden: m.hidden, inter: e.expert_intermediate, tokens,
        bm, bn: MOE_PREFILL_BN, bk: MOE_PREFILL_BK, warps: 8,
        gate_up_stages: gu, gate_up_smem: moe_prefill_gate_up_smem(bm, gu, pairs), gate_up_pairs: pairs,
        down_stages: if down_stationary { 2 } else { dn }, down_smem: if down_stationary { stationary } else { moe_prefill_smem(bm, dn, false) },
        max_tiles: u32::try_from(max_tiles).ok()?, down_group, down_stationary,
    })
}

/// Tokens per routing block (kernel-planning "The MoE-layer prefill plan routes in blocks of 32
/// tokens"): `moe_route_count` and `moe_route_scatter` run one CTA per block, and the scan keeps
/// one count per block and expert.
pub const MOE_ROUTE_BLOCK: u32 = 32;

/// The whole MoE layer at prefill around the grouped routed experts (OpenSpec change
/// `add-moe-prefill-layer`): the router GEMM (f32 logits), the top-k, the route table built on the
/// device, and the shared expert on its MXFP8 weights. The router's tile comes from the BF16 prefill
/// GEMM's tile search at M = T and lives only here, never in `Plan::gemm` (design.md D7); the shared
/// expert runs the plan's own MXFP8 GEMMs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MoeLayerPrefillPlan {
    /// Most tokens one layer call takes: the grouped plan's T.
    pub tokens: u32,
    pub experts: u32,
    pub topk: u32,
    pub hidden: u32,
    /// The shared expert's width: gate·up is 2 x this by hidden, down hidden by this.
    pub shared_inter: u32,
    /// The top-k weights are renormalized over the selection (else over all experts).
    pub norm_topk_prob: bool,
    /// `gemm_moe_router`: N = experts, K = hidden, f32 output.
    pub router: GemmTile,
    /// The entry of `Plan::mx8_gemm` for `gemm_shared_gate_up`: N = 2 x shared width, K = hidden.
    pub shared_gate_up: Mx8GemmPlan,
    /// The one for `gemm_shared_down`: N = hidden, K = shared width.
    pub shared_down: Mx8GemmPlan,
    /// Tokens per routing block ([`MOE_ROUTE_BLOCK`]) and the blocks of T: ceil(T / block).
    pub route_block: u32,
    pub route_blocks: u32,
    /// The grouped plan's M-tile bound, which the route table's tile list is sized for.
    pub max_tiles: u32,
    pub scratch: MoeLayerScratch,
}

/// Bytes of each scratch buffer of a MoE-layer prefill call for the plan's T (kernel-planning
/// "The MoE-layer prefill plan sizes the layer's scratch"). The grouped stage's own scratch (the
/// quantized rows, the intermediate and the ordered rows) is `moe_prefill::needs`'.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MoeLayerScratch {
    /// F32 `[T][E]`.
    pub logits: u64,
    /// I32 and f32 `[T][k]`: the top-k's output.
    pub ids: u64,
    pub weights: u64,
    /// U32 `[blocks][E]`: the per-block expert counts, turned into block offsets by the scan.
    pub counts: u64,
    /// The route table: u32 row tokens, f32 row weights and u32 slot rows (`[T k]` each), four u32
    /// per M-tile for the bound, and the u32 tile count.
    pub row_token: u64,
    pub row_weight: u64,
    pub slot_row: u64,
    pub tiles: u64,
    pub tile_count: u64,
    /// F32 `[T]`: each token's shared-expert gate.
    pub shared_gates: u64,
    /// The quantized x and the quantized activation: an E4M3 byte per value, a UE8M0 byte per 32.
    pub shared_x_values: u64,
    pub shared_x_scales: u64,
    pub shared_act_values: u64,
    pub shared_act_scales: u64,
}

impl MoeLayerScratch {
    /// The scratch for `tokens` tokens of `e` experts (k each) at hidden `h`, shared width `si`,
    /// with `max_tiles` M-tile entries and `blocks` routing blocks.
    pub fn for_tokens(tokens: u32, experts: u32, k: u32, h: u32, si: u32, max_tiles: u64, blocks: u32) -> Self {
        let (t, e, k, h, si) = (u64::from(tokens), u64::from(experts), u64::from(k), u64::from(h), u64::from(si));
        MoeLayerScratch {
            logits: t * e * 4, ids: t * k * 4, weights: t * k * 4, counts: u64::from(blocks) * e * 4,
            row_token: t * k * 4, row_weight: t * k * 4, slot_row: t * k * 4, tiles: max_tiles * 16, tile_count: 4,
            shared_gates: t * 4,
            shared_x_values: t * h, shared_x_scales: t * h / 32, shared_act_values: t * si, shared_act_scales: t * si / 32,
        }
    }

    pub fn total(&self) -> u64 {
        self.logits + self.ids + self.weights + self.counts + self.row_token + self.row_weight + self.slot_row + self.tiles + self.tile_count
            + self.shared_gates
            + self.shared_x_values + self.shared_x_scales + self.shared_act_values + self.shared_act_scales
    }
}

/// The MoE-layer prefill plan of a model with the grouped plan `g`, or None with a note in `notes`
/// naming what is missing: a router, shared-expert gate or shared expert in a format the layer
/// does not run (BF16 router, BF16 one-row gate, MXFP8 shared gate·up and down), a shared projection
/// with no GEMM in `mx8`, the plan's MXFP8 prefill GEMMs, or one for another shape or token count, or a
/// router no tile fits. A model without a
/// grouped plan gets neither.
pub fn plan_moe_prefill_layer(m: &ModelSpec, ls: &[Linear], g: Option<&MoePrefillPlan>, mx8: &[Mx8GemmPlan], t: &Target, notes: &mut Vec<String>) -> Option<MoeLayerPrefillPlan> {
    let (e, g) = (m.moe.as_ref()?, g?);
    // A class with layers in another format is split into `<name>_<format>` linears.
    let class = |prefix: &str| ls.iter().filter(|l| l.name == prefix || l.name.starts_with(&format!("{prefix}_"))).collect::<Vec<_>>();
    let want = |what: &str, prefix: &str, f: WeightFormat, n: Option<u32>| -> Option<String> {
        let c = class(prefix);
        match c.iter().find(|l| l.format != f) {
            _ if c.is_empty() => Some(format!("no {what}")),
            Some(l) => Some(format!("the {what} ({}) is stored as {}, not {}", l.name, format_slug(l.format).to_uppercase(), format_slug(f).to_uppercase())),
            None => n.filter(|&n| c.iter().any(|l| l.n != n)).map(|n| format!("the {what} is not {n} row(s)")),
        }
    };
    let mut missing: Vec<String> = [
        want("router", "router", WeightFormat::Bf16, Some(e.num_experts)),
        want("shared-expert gate", "shared_expert_gate", WeightFormat::Bf16, Some(1)),
    ].into_iter().flatten().collect();
    if e.shared_intermediate == 0 {
        missing.push("no shared expert".into());
    } else if class("shared_gate_up").is_empty() {
        missing.push("the shared expert's gate_proj and up_proj differ in format in some layers".into());
    } else {
        missing.extend(want("shared gate·up", "shared_gate_up", WeightFormat::Mxfp8, None));
        missing.extend(want("shared down", "shared_down", WeightFormat::Mxfp8, None));
    }
    let shared = |name: &str| mx8.iter().find(|p| p.linear == name).cloned();
    if missing.is_empty() {
        for (name, n, k) in [("shared_gate_up", 2 * e.shared_intermediate, m.hidden), ("shared_down", m.hidden, e.shared_intermediate)] {
            match shared(name) {
                None => missing.push(format!("{name} has no MXFP8 prefill GEMM")),
                Some(p) if (p.m, p.n, p.k) != (g.tokens, n, k) => missing.push(format!(
                    "{name}'s MXFP8 prefill GEMM is {} x {} at {} tokens, not {n} x {k} at {}", p.n, p.k, p.m, g.tokens)),
                Some(_) => {}
            }
        }
    }
    // The shared expert's silu_mul runs one token per grid row, and the route scan one expert per
    // thread of one block (codex-review fp:d2f0092d5750).
    if g.tokens > CUDA_MAX_GRID_Y {
        missing.push(format!("a {}-token chunk is over CUDA's grid height of {CUDA_MAX_GRID_Y}, one token per row of the shared silu_mul", g.tokens));
    }
    // A block of the folded gate·up GEMM holds as many up columns as gate columns, half a tile of each.
    let half = MX8_GEMM_TILE.1 / 2;
    if !e.shared_intermediate.is_multiple_of(half) {
        missing.push(format!("the shared expert is {} wide, not a multiple of {half} (whole gate and up tiles)", e.shared_intermediate));
    }
    if e.num_experts.div_ceil(32) * 32 > 1024 {
        missing.push(format!("{} experts are over the route scan's one block of 1,024 threads", e.num_experts));
    }
    if !missing.is_empty() {
        notes.push(format!("no MoE-layer prefill plan (router, top-k, device route table, MXFP8 shared expert): {}", missing.join("; ")));
        return None;
    }
    let (h, si) = (m.hidden, e.shared_intermediate);
    let l = Linear { name: "moe_router".into(), n: e.num_experts, k: h, copies: 1, active: 1, format: WeightFormat::Bf16, per_token: m.layers };
    let Some(router) = plan_gemm(&l, g.tokens, t) else {
        notes.push(format!("no MoE-layer prefill plan: gemm_{} ({} x {}) has no legal BF16 prefill GEMM tile on {}", l.name, l.n, l.k, t.name));
        return None;
    };
    let (shared_gate_up, shared_down) = (shared("shared_gate_up")?, shared("shared_down")?);
    let route_blocks = g.tokens.div_ceil(MOE_ROUTE_BLOCK);
    Some(MoeLayerPrefillPlan {
        tokens: g.tokens, experts: e.num_experts, topk: e.experts_per_tok, hidden: h, shared_inter: si, norm_topk_prob: e.norm_topk_prob,
        router, shared_gate_up, shared_down, route_block: MOE_ROUTE_BLOCK, route_blocks, max_tiles: g.max_tiles,
        scratch: MoeLayerScratch::for_tokens(g.tokens, e.num_experts, e.experts_per_tok, h, si, u64::from(g.max_tiles), route_blocks),
    })
}

/// Flash Next's input stages over a prompt chunk: the token embedding and the PLE n-gram injection
/// (OpenSpec change `add-input-prefill`). The two PLE projections are BF16 prefill GEMMs whose
/// tiles live only here, like the MoE layer's.
#[derive(Debug, Clone, Serialize)]
pub struct InputPrefillPlan {
    /// Most tokens one call takes.
    pub tokens: u32,
    pub hidden: u32,
    pub streams: u32,
    /// Elements of one token's decoded n-gram rows, all heads together.
    pub embed: u32,
    /// The causal convolution's taps and the tokens between two of them.
    pub taps: u32,
    pub dilation: u32,
    /// `gemm_ple_key_proj`: N = streams x hidden, K = embed.
    pub key: GemmTile,
    /// `gemm_ple_value_proj`: N = hidden, K = embed.
    pub value: GemmTile,
    /// Blocks of `embed_prefill` and `ple_prefill_gather`, one row at a time each.
    pub row_blocks: u32,
    /// Blocks of `ple_prefill_apply`: a whole number of runs for each stream and each residue of the
    /// position modulo the dilation.
    pub apply_blocks: u32,
}

impl InputPrefillPlan {
    /// Rows of the convolution's history ring.
    pub fn history(&self) -> u32 {
        (self.taps - 1) * self.dilation
    }

    /// Bytes of the ring, and of the scratch rows that replace it after a chunk.
    pub fn ring_bytes(&self) -> u64 {
        u64::from(self.history()) * u64::from(self.streams) * u64::from(self.hidden) * 2
    }

    /// Bytes `ple_prefill_commit` reads and writes after `tokens` tokens: the ring rows they filled, twice.
    pub fn commit_bytes(&self, tokens: u32) -> u64 {
        2 * u64::from(tokens.min(self.history())) * u64::from(self.streams) * u64::from(self.hidden) * 2
    }
}

/// Blocks per SM that the row kernels and the PLE apply launch in total. The apply timed the same
/// from 4 to 12 (5.15 to 5.23 ms at 16,384 tokens on spark-5, probes SHA-1364-ple-prefill), and
/// each block repeats `taps - 1` tokens, so it takes a middle value.
const INPUT_PREFILL_BLOCKS_PER_SM: u32 = 6;
const INPUT_PREFILL_ROW_BLOCKS_PER_SM: u32 = 4;

/// The input stages' prefill plan, or None with a note that names what is missing.
fn plan_input_prefill(m: &ModelSpec, ls: &[Linear], tokens: u32, t: &Target, notes: &mut Vec<String>) -> Option<InputPrefillPlan> {
    let h = m.hybrid.as_ref()?;
    let (hidden, streams, embed) = (m.hidden, h.hc.streams, h.ple.embed_dim);
    let formats = Formats::new(m);
    let mut missing: Vec<String> = vec![];
    if formats.embed() != WeightFormat::Bf16 {
        missing.push(format!("the token embedding is stored as {}, not BF16", format_slug(formats.embed()).to_uppercase()));
    }
    if !matches!(formats.ple_table(), WeightFormat::Nvfp4 | WeightFormat::Nvfp4WeightOnly) || !h.ple.head_dim().is_multiple_of(16) {
        missing.push("the n-gram table is not packed NVFP4 in rows of whole 16-element blocks".into());
    }
    for name in ["ple_key_proj", "ple_value_proj"] {
        if !ls.iter().any(|l| l.name == name && l.format == WeightFormat::Bf16) {
            missing.push(format!("{name} is not BF16"));
        }
    }
    // A thread owns 8 elements of a row, and a block one row.
    for (what, width) in [("hidden width", hidden), ("n-gram embedding width", embed)] {
        if width == 0 || !width.is_multiple_of(256) || width / 8 > t.max_threads_per_block {
            missing.push(format!("the {what} {width} is not a multiple of 256 up to {}", 8 * t.max_threads_per_block));
        }
    }
    if h.ple.conv_kernel < 2 || h.ple.ngram_size == 0 || streams == 0 || tokens == 0 {
        missing.push("the convolution has no earlier tap, or there is no stream or token".into());
    }
    let mut tile = |name: &str, n: u32| {
        let l = Linear { name: name.into(), n, k: embed, copies: 1, active: 1, format: WeightFormat::Bf16, per_token: 1 };
        // Only a tile whose BN divides N is generated.
        let tile = plan_gemm_where(&l, tokens, t, true);
        if tile.is_none() {
            missing.push(format!("gemm_{name} ({n} x {embed}) has no legal BF16 prefill GEMM tile on {}", t.name));
        }
        tile
    };
    let (key, value) = (tile("ple_key_proj", streams * hidden), tile("ple_value_proj", hidden));
    if !missing.is_empty() {
        notes.push(format!("no input prefill plan (token embedding and PLE over a prompt chunk): {}", missing.join("; ")));
        return None;
    }
    let runs = streams * h.ple.ngram_size;
    Some(InputPrefillPlan {
        tokens, hidden, streams, embed, taps: h.ple.conv_kernel, dilation: h.ple.ngram_size, key: key?, value: value?,
        row_blocks: INPUT_PREFILL_ROW_BLOCKS_PER_SM * t.sm_count,
        apply_blocks: (INPUT_PREFILL_BLOCKS_PER_SM * t.sm_count).div_ceil(runs) * runs,
    })
}

/// Flash Next's HyperConnection mixer over a prompt chunk (OpenSpec change `add-hc-prefill`): the
/// combine and norm factors, then the down and up products on `mma.sync`. Mixer weights are BF16.
#[derive(Debug, Clone, Serialize)]
pub struct HcPrefillPlan {
    /// Most tokens one call takes.
    pub tokens: u32,
    pub hidden: u32,
    pub streams: u32,
    pub lowrank: u32,
    /// Blocks of `hc_prefill_combine`, one token at a time each.
    pub combine_blocks: u32,
    /// `hc_prefill_down`: a block takes one stream of its tokens and every output row.
    pub down: HcPrefillTile,
    /// `hc_prefill_up`: a block takes [`HC_PREFILL_UP_COLUMNS`] hidden columns of every stream.
    pub up: HcPrefillTile,
    /// The plan stores down weights in 12 bits, so `hc_prefill_unpack` rebuilds a mixer's first.
    pub unpack: bool,
    /// `hc_prefill_combine_down` replaces the combine and the down kernel, wherever a block holds it.
    /// Faster, but it applies the norm factor after a BF16 rounding that decode does after the factor.
    /// The model's scores with both were held to a limit fixed first (probes SHA-1430-one-pass-accuracy);
    /// [`Plan::with_hc_exact`] plans the other one.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub one_pass: bool,
    /// Beside the one pass, the plan has the combine and the down kernel too: the MTP layer's blocks run
    /// them, because its caches are held to those of one position at a time.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub exact_too: bool,
    /// An MXFP8 GEMM reads the attention mixers' output (`gdn_in_proj` or `qsa_in_proj`), so `hc_prefill_up_mx8`,
    /// which writes it quantized, is generated too.
    pub quantize: bool,
}

/// One block of a mixer prefill product: `tokens` rows, `k` elements of K per step.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HcPrefillTile {
    pub tokens: u32,
    pub k: u32,
    pub stages: u32,
    pub threads: u32,
    pub smem_bytes: u32,
    pub blocks_per_sm: u32,
}

impl HcPrefillPlan {
    /// Shared memory of `hc_prefill_down`, which `down` holds only without the one pass.
    pub fn exact_down_smem(&self) -> u32 {
        self.down.smem_bytes - if self.one_pass { hc_one_pass_smem(self.down.tokens, self.down.k) as u32 } else { 0 }
    }

    /// Down output rows with the injection rows, rounded up to the 8 of an `mma.sync` tile: the
    /// width of a row of partial sums.
    pub fn partial_width(&self) -> u32 {
        (self.lowrank + self.streams).next_multiple_of(8)
    }

    /// Bytes of the f32 partial sums of `tokens` tokens: whole token tiles, every stream.
    pub fn partial_bytes(&self, tokens: u32) -> u64 {
        u64::from(tokens).next_multiple_of(u64::from(self.down.tokens)) * u64::from(self.streams) * u64::from(self.partial_width()) * 4
    }

    /// Whether `hc_prefill_repack` puts BF16 down weights in the order the one pass reads.
    pub fn repack(&self) -> bool {
        self.one_pass && !self.unpack
    }

    /// Tokens of a stream buffer for `tokens` tokens: whole token tiles if it is tiled.
    pub fn stream_tokens(&self, tokens: u32, tiled: bool) -> u64 {
        if tiled { u64::from(tokens).next_multiple_of(u64::from(self.down.tokens)) } else { u64::from(tokens) }
    }

    /// Bytes of one mixer's BF16 down and injection rows, in either order.
    pub fn down_weight_bytes(&self) -> u64 {
        u64::from(self.lowrank + self.streams) * u64::from(self.streams * self.hidden) * 2
    }
}

/// Hidden columns of one `hc_prefill_up` block.
pub const HC_PREFILL_UP_COLUMNS: u32 = 32;
/// Blocks per SM that `hc_prefill_combine` launches in total.
const HC_PREFILL_ROW_BLOCKS_PER_SM: u32 = 4;

/// Shared memory that `hc_prefill_combine_down` needs beyond `hc_prefill_down`'s.
fn hc_one_pass_smem(tokens: u32, k: u32) -> u64 {
    u64::from(tokens) * u64::from(1 + k / 8) * 4
}

/// The mixers' prefill plan, or None with a note that names what is missing. The tiles are the
/// fastest measured at 16,384 tokens on spark-5 (probes SHA-1360-hc-prefill).
fn plan_hc_prefill(m: &ModelSpec, tokens: u32, unpack: bool, quantize: bool, t: &Target, notes: &mut Vec<String>) -> Option<HcPrefillPlan> {
    let h = m.hybrid.as_ref()?;
    let (hidden, streams, lowrank) = (m.hidden, h.hc.streams, h.hc.lowrank);
    let mut missing: Vec<String> = vec![];
    if streams != 4 {
        missing.push(format!("the kernels hold 4 residual streams, this model has {streams}"));
    }
    // A thread of the combine owns 8 elements of every stream.
    if hidden == 0 || !hidden.is_multiple_of(256) || hidden / 8 > t.max_threads_per_block {
        missing.push(format!("the hidden width {hidden} is not a multiple of 256 up to {}", 8 * t.max_threads_per_block));
    }
    let (tile, k, stages) = (128, 32, 3);
    if lowrank == 0 || !lowrank.is_multiple_of(k) {
        missing.push(format!("the low rank {lowrank} is not a multiple of {k}"));
    }
    if tokens == 0 {
        missing.push("no prefill token is planned".into());
    }
    // Per stage: the tile's activations and the weights of every row a block multiplies them by,
    // `k` BF16 elements each. The down kernel ends with one flag, in 16 bytes.
    let staged = |rows: u32| u64::from(stages) * (u64::from(tile) + u64::from(rows)) * u64::from(k) * 2;
    let (down_smem, up_smem) = (staged(lowrank.saturating_add(streams).div_ceil(8).saturating_mul(8)) + 16, staged(streams.saturating_mul(HC_PREFILL_UP_COLUMNS)));
    let (down_threads, up_threads) = (512, 256);
    for (name, smem, threads) in [("hc_prefill_down", down_smem, down_threads), ("hc_prefill_up", up_smem, up_threads)] {
        if smem > u64::from(t.smem_per_block_optin) || threads > t.max_threads_per_block {
            missing.push(format!("{name} needs {smem} B of shared memory and {threads} threads, a block has {} B and {}", t.smem_per_block_optin, t.max_threads_per_block));
        }
    }
    if !missing.is_empty() {
        notes.push(format!("no mixer prefill plan (HyperConnection over a prompt chunk): {}", missing.join("; ")));
        return None;
    }
    // The one pass keeps a factor per token and a sum of squares per token and 8 elements of a step after the stages.
    let one_pass_smem = down_smem + hc_one_pass_smem(tile, k);
    let one_pass = one_pass_smem <= u64::from(t.smem_per_block_optin);
    if !one_pass {
        notes.push(format!("the mixer prefill plan combines and multiplies in two kernels: hc_prefill_combine_down needs {one_pass_smem} B of shared memory, a block has {} B", t.smem_per_block_optin));
    }
    let tile = |threads: u32, smem: u64, blocks_per_sm: u32| HcPrefillTile { tokens: tile, k, stages, threads, smem_bytes: smem as u32, blocks_per_sm };
    Some(HcPrefillPlan {
        tokens, hidden, streams, lowrank, combine_blocks: HC_PREFILL_ROW_BLOCKS_PER_SM * t.sm_count,
        down: tile(down_threads, if one_pass { one_pass_smem } else { down_smem }, 1), up: tile(up_threads, up_smem, 2), unpack, one_pass, exact_too: false, quantize,
    })
}

/// QSA over a prompt chunk (OpenSpec change `add-prefill-attention`): the K/V and index prep, the
/// group selection and the gated attention, between the input and output projections' MXFP8 GEMMs.
#[derive(Debug, Clone, Serialize)]
pub struct QsaPrefillPlan {
    /// Most tokens one call takes.
    pub tokens: u32,
    pub hidden: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub index_heads: u32,
    pub index_head_dim: u32,
    pub compress_ratio: u32,
    pub group_budget: u32,
    pub max_groups: u32,
    /// Elements of one token's `qsa_in_proj` output.
    pub projection_width: u32,
    /// Blocks of `qsa_prefill_prep`, one token at a time each.
    pub prep_blocks: u32,
    pub select_threads: u32,
    pub select_smem_bytes: u32,
    pub attention_threads: u32,
    pub attention_smem_bytes: u32,
    pub attention_blocks_per_sm: u32,
}

/// Neighbouring tokens that share a block of the selection and one read of K/V in the attention.
pub const QSA_PREFILL_TOKENS: u32 = 4;
/// Candidates `qsa_prefill_select` holds per token before it cuts them to the best budget.
pub const QSA_PREFILL_CANDIDATES: u32 = 2048;
/// 32-token K/V tiles in `qsa_prefill_attention`'s ring.
pub const QSA_PREFILL_RING_TILES: u32 = 3;
/// Blocks per SM that `qsa_prefill_prep` launches in total.
const QSA_PREFILL_PREP_BLOCKS_PER_SM: u32 = 6;

impl QsaPrefillPlan {
    /// Blocks of the selection, and per K/V head of the attention, for `tokens` tokens.
    pub fn blocks(&self, tokens: u32) -> u32 {
        tokens.div_ceil(QSA_PREFILL_TOKENS)
    }

    /// Entries of one block's group list: every token's budget and incomplete group, in whole tiles of 8.
    pub fn list_width(&self) -> u32 {
        (QSA_PREFILL_TOKENS * (self.group_budget + 1)).next_multiple_of(8)
    }

    /// Positions the caches hold.
    pub fn positions(&self) -> u32 {
        self.max_groups * self.compress_ratio
    }

    /// Bytes of each buffer that only the stage's own kernels use, for `tokens` tokens.
    pub fn scratch(&self, tokens: u32) -> [(&'static str, u64); 4] {
        let (t, blocks) = (u64::from(tokens), u64::from(self.blocks(tokens)));
        [
            ("index_queries", t * u64::from(self.index_heads * self.index_head_dim) * 2),
            ("rope", t * u64::from(self.rotary_dim / 2) * 4),
            ("list", blocks * u64::from(self.list_width()) * 4),
            ("counts", blocks * 4),
        ]
    }

    /// Bytes of the input projection's output and of the attention's, which is in MXFP8, for `tokens` tokens.
    pub fn projection_bytes(&self, tokens: u32) -> [(&'static str, u64); 2] {
        let t = u64::from(tokens);
        [
            ("projection", t * u64::from(self.projection_width) * 2),
            ("attention", crate::mx8::rows_bytes(t, u64::from(self.heads * self.head_dim))),
        ]
    }
}

/// The QSA prefill plan, or None with a note that names what is missing. The shapes are the fastest
/// measured on spark-5 (probes SHA-757-qsa-prefill), and the kernels hold only Flash Next's geometry.
fn plan_qsa_prefill(m: &ModelSpec, gemms: &[Mx8GemmPlan], tokens: u32, t: &Target, notes: &mut Vec<String>) -> Option<QsaPrefillPlan> {
    let h = m.hybrid.as_ref()?;
    let q = &h.qsa;
    let rotary_dim = h.mrope.rotary_dim(m.head_dim);
    let mut missing: Vec<String> = vec![];
    for name in ["qsa_in_proj", "qsa_o_proj"] {
        if !gemms.iter().any(|g| g.linear == name) {
            missing.push(format!("{name} has no MXFP8 prefill GEMM"));
        }
    }
    if plan_qsa_indexer(m, h, t).is_none() {
        missing.push("the model has no decode indexer plan".into());
    }
    if m.heads == 0 || m.heads != m.kv_heads * 12 || m.head_dim != 256 || !q.output_gate {
        missing.push(format!("the attention takes gated heads of 256, 12 a K/V head, this model has {} over {} of {}", m.heads, m.kv_heads, m.head_dim));
    }
    if (q.indexer_heads, q.indexer_head_dim, q.compress_ratio) != (4, 128, 4) {
        missing.push(format!("the index takes 4 heads of 128 and groups of 4, this model has {} of {} and {}", q.indexer_heads, q.indexer_head_dim, q.compress_ratio));
    }
    if !rotary_dim.is_multiple_of(32) || !(32..=128).contains(&rotary_dim) {
        missing.push(format!("{rotary_dim} rotary dimensions are not a multiple of 32 up to 128"));
    }
    let (group_budget, max_groups) = (q.budget / q.compress_ratio.max(1), m.max_pos / q.compress_ratio.max(1));
    // A group's id takes 16 bits of a list entry.
    if max_groups > 1 << 16 {
        missing.push(format!("{} positions make {max_groups} groups, above 65536", m.max_pos));
    }
    if group_budget == 0 || group_budget > 512 {
        missing.push(format!("a selection of {group_budget} groups is not in 1..=512"));
    }
    if tokens == 0 {
        missing.push("no prefill token is planned".into());
    }
    // The positions the caches hold, as `QsaPrefillPlan::positions` counts them.
    let positions = max_groups * q.compress_ratio;
    if tokens > positions {
        missing.push(format!("a chunk of {tokens} tokens passes the model's {positions} positions"));
    }
    let (select_threads, attention_threads) = (512, 192);
    // The candidates and the winners (key and id), 256 bins and 9 words of state a token, one count a thread.
    let select_smem_bytes = QSA_PREFILL_TOKENS * ((QSA_PREFILL_CANDIDATES + group_budget.min(512)) * 8 + 256 * 4 + 36) + select_threads * 4;
    // The K/V tiles, the list entries of 8 tiles, and two barriers a tile for each of the two walks.
    let attention_smem_bytes = QSA_PREFILL_RING_TILES * (2 * 32 * 256 + 32) + 8 * 32;
    for (name, smem, threads) in [("qsa_prefill_select", select_smem_bytes, select_threads), ("qsa_prefill_attention", attention_smem_bytes, attention_threads)] {
        if smem > t.smem_per_block_optin || threads > t.max_threads_per_block {
            missing.push(format!("{name} needs {smem} B of shared memory and {threads} threads, a block has {} B and {}", t.smem_per_block_optin, t.max_threads_per_block));
        }
    }
    if !missing.is_empty() {
        notes.push(format!("no QSA prefill plan (sparse attention over a prompt chunk): {}", missing.join("; ")));
        return None;
    }
    Some(QsaPrefillPlan {
        tokens, hidden: m.hidden, heads: m.heads, kv_heads: m.kv_heads, head_dim: m.head_dim, rotary_dim, index_heads: q.indexer_heads, index_head_dim: q.indexer_head_dim,
        compress_ratio: q.compress_ratio, group_budget, max_groups, projection_width: 2 * m.q_dim() + 2 * m.kv_dim() + q.index_qk_dim(),
        prep_blocks: QSA_PREFILL_PREP_BLOCKS_PER_SM * t.sm_count, select_threads, select_smem_bytes, attention_threads, attention_smem_bytes, attention_blocks_per_sm: 2,
    })
}

/// Static shared memory of `moe_combine`: one f32 per warp of its 256 threads.
pub const MOE_COMBINE_SMEM: u32 = 256 / 32 * 4;

/// Shared memory per block of `moe_router`: x staged dynamically (2 x hidden bytes), then the
/// static keys[E], gmax[ceil(E / 32)] and thr (8 bytes each), ncand, red[WARPS], sel[TOPK] and last
/// (4 bytes each), rounded up to 16 bytes: x is a uint4 array, so it starts on a 16-byte boundary after
/// the static storage. Returns (dynamic, static).
pub fn moe_router_smem(experts: u32, hidden: u32, topk: u32, warps: u32) -> (u32, u32) {
    (2 * hidden, (8 * experts + 8 * experts.div_ceil(32) + 8 + 4 + 4 * warps + 4 * topk + 4).next_multiple_of(16))
}

/// A width-M `moe_router` (`moe_router_m<M>`, design D5): the M rows' logits, each row's top-k as
/// at M = 1, and the distinct experts of the M rows with each row's slot in each.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MoeRouterWidth {
    pub rows: u32,
    /// The largest distinct-expert count of `rows` rows: min(rows x top-k, experts).
    pub u_max: u32,
    pub ctas: u32,
    /// Per row its staged x, then its top-k candidates (`moe_router_width_smem`; dynamic), and the
    /// static storage.
    pub smem_bytes: u32,
    pub static_smem_bytes: u32,
    /// i32 entries of the `groups` output: U, then per group its expert and each row's slot.
    pub groups_len: u32,
}

/// Shared memory of `moe_router_m<M>` (dynamic, static), from its declarations. Dynamic: a region per
/// row that holds its x (2 x hidden), then the top-k candidates (u64) of the warp that ranks it, at
/// most top-k of 32 lanes with ceil(experts / 32) each. Static: 32 lane maxima (u64), a count, the ids
/// and their exponentials per row, a flag, each expert's group index and a count per 32 experts.
pub fn moe_router_width_smem(experts: u32, hidden: u32, topk: u32, rows: u32) -> (u32, u32) {
    let per_lane = experts.div_ceil(32);
    let region = (2 * hidden).max(8 * (topk * per_lane).min(experts)).next_multiple_of(16);
    (rows * region, (rows * (32 * 8 + 4 + 8 * topk) + 4 + 4 * experts + 4 * per_lane).next_multiple_of(16))
}

/// The width-`rows` router of `r`, or `None` with a note when its shared memory does not fit.
pub fn plan_moe_router_width(r: &MoeRouterPlan, rows: u32, t: &Target, notes: &mut Vec<String>) -> Option<MoeRouterWidth> {
    let (dynamic, stat) = moe_router_width_smem(r.experts, r.hidden, r.topk, rows);
    if stat > STATIC_SMEM_LIMIT.min(t.smem_per_block_optin) || dynamic + stat > t.smem_per_block_optin {
        notes.push(format!("moe_router_m{rows} needs {} B of shared memory per block ({dynamic} B for x, {stat} B static), above the {} B per-block limit; it is not planned",
            dynamic + stat, t.smem_per_block_optin));
        return None;
    }
    let u_max = (rows * r.topk).min(r.experts);
    Some(MoeRouterWidth { rows, u_max, ctas: r.ctas, smem_bytes: dynamic, static_smem_bytes: stat, groups_len: 1 + u_max * (1 + rows) })
}

/// A width-M F9 layer (`moe_mixed_gate_up_m<M>`, `moe_mixed_down_m<M>`, design D5) on the
/// router's distinct-expert groups: a fixed grid for U_max groups whose warps past the launch's U
/// exit, each live group's expert read once for every row that selected it, with the M = 1 layer's
/// K splits so each (row, slot) product keeps its M = 1 bits.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MoeMixedWidth {
    pub rows: u32,
    /// The largest distinct-expert count of `rows` rows: min(rows x top-k, experts).
    pub u_max: u32,
    /// Gate/up: splits x u_max x inter/64 routed warps, then the M = 1 layer's shared CTAs.
    pub gu_routed_ctas: u32,
    pub gu_shared_ctas: u32,
    /// Down: splits x u_max x hidden/64 routed warps, then hidden/8 shared CTAs.
    pub dn_routed_ctas: u32,
    pub dn_shared_ctas: u32,
    /// Gate/up: more than half an SM's shared memory, so one block runs per SM, and at least the
    /// rows it stages. Down: every row's shared activation (2 x rows x inter), or the expert
    /// activations a routed block stages when those take more.
    pub gu_smem_bytes: u32,
    pub dn_smem_bytes: u32,
    /// f32 gate/up partials per (row, slot) (`rows x topk x splits x 2 inter`, 0 with one split)
    /// and a u32 counter per (group, tile pair) (`u_max x inter/64`, 0 with one split).
    pub gu_workspace_bytes: u64,
    pub gu_counter_bytes: u64,
    /// Down partials: f32 per (row, slot) (`rows x topk x splits x hidden`), then each row's shared
    /// rows as f64 (`rows x hidden`); u32 counters (`hidden/64`).
    pub dn_workspace_bytes: u64,
    pub dn_counter_bytes: u64,
    /// Weight and scale bytes one distinct routed expert adds (gate/up and down, NVFP4), and the
    /// shared expert's (MXFP8, or BF16 for `shared_bf16`, read once for every row).
    pub expert_bytes: u64,
    pub shared_bytes: u64,
}

/// The width-`rw.rows` F9 layer of `l` on router width `rw`, or `None` with a note when the staged
/// rows don't fit a block's shared memory. `l` must be a `MixedFused` layer.
pub fn plan_moe_mixed_width(l: &MoeLayerPlan, rw: &MoeRouterWidth, t: &Target, notes: &mut Vec<String>) -> Option<MoeMixedWidth> {
    let f = l.mixed.as_ref()?;
    let (rows, u_max, h, i, k) = (rw.rows, rw.u_max, l.hidden, l.inter, l.topk);
    // Gate/up stages every row's x whole (shared blocks) or over the K splits its warps read (routed blocks), and asks
    // for more than half an SM so its blocks run one per SM (design D1). Down stages each row's shared activation whole,
    // or its activations in each (group, split) its warps read: one for Flash Next, whose tiles fill whole blocks.
    let span = |unit: u32| if unit.is_multiple_of(FP4_WARPS) { 1 } else { (FP4_WARPS - 1).div_ceil(unit) + 1 };
    let gu_staged = (2 * rows * h).max(32 * rows * f.gu_kt_per_split * f.gu_splits.min(span(i / FP4_TILE_N * u_max)));
    let gu_smem_bytes = gu_staged.max(t.smem_per_sm / 2 + 16);
    let dn_smem_bytes = (2 * rows * i).max(32 * rows * f.dn_kt_per_split * span(h / FP4_TILE_N));
    if gu_smem_bytes.max(dn_smem_bytes) > t.smem_per_block_optin {
        notes.push(format!("moe_mixed_gate_up_m{rows} and moe_mixed_down_m{rows} stage {} B of rows, above the {} B per-block limit; they are not planned",
            gu_smem_bytes.max(dn_smem_bytes), t.smem_per_block_optin));
        return None;
    }
    let (pairs, h_tiles) = (i / FP4_TILE_N, h / FP4_TILE_N);
    let (r, u, k64, h64, i64) = (u64::from(rows), u64::from(u_max), u64::from(k), u64::from(h), u64::from(i));
    let (gu_workspace_bytes, gu_counter_bytes) = if f.gu_splits > 1 {
        (r * k64 * u64::from(f.gu_splits) * 2 * i64 * 4, u * u64::from(pairs) * 4)
    } else {
        (0, 0)
    };
    // NVFP4: half a byte per weight plus one scale byte per 16; MXFP8: a byte per weight plus one per 32.
    let w = 3 * h64 * i64;
    Some(MoeMixedWidth {
        rows, u_max,
        gu_routed_ctas: (f.gu_splits * u_max * pairs).div_ceil(FP4_WARPS),
        gu_shared_ctas: f.gu_shared_ctas,
        dn_routed_ctas: (f.dn_splits * u_max * h_tiles).div_ceil(FP4_WARPS),
        dn_shared_ctas: f.dn_shared_ctas,
        gu_smem_bytes, dn_smem_bytes,
        gu_workspace_bytes, gu_counter_bytes,
        dn_workspace_bytes: r * k64 * u64::from(f.dn_splits) * h64 * 4 + r * h64 * 8,
        dn_counter_bytes: u64::from(h_tiles) * 4,
        expert_bytes: w / 2 + w / 16,
        shared_bytes: if l.shared_bf16 { 2 * w } else { w + w / 32 },
    })
}

/// The router plan of an MoE model whose router is a BF16 linear the kernel covers: hidden a
/// multiple of 8 (16-byte loads), at most 1,024 experts and top-k at most 32, and its shared
/// memory (`moe_router_smem`) within `t`'s per-block limits; a router that doesn't fit gets a note
/// in `notes` and no plan, so the MoE layer has none either.
pub fn plan_moe_router(m: &ModelSpec, ls: &[Linear], t: &Target, notes: &mut Vec<String>) -> Option<MoeRouterPlan> {
    let e = m.moe.as_ref()?;
    let router = ls.iter().find(|l| l.name == "router")?;
    let ok = router.format == WeightFormat::Bf16 && router.n == e.num_experts && m.hidden.is_multiple_of(8)
        && (2..=1024).contains(&e.num_experts) && (1..=32.min(e.num_experts)).contains(&e.experts_per_tok);
    let warps = 8;
    if !ok { return None; }
    let (dynamic, stat) = moe_router_smem(e.num_experts, m.hidden, e.experts_per_tok, warps);
    if stat > STATIC_SMEM_LIMIT.min(t.smem_per_block_optin) || dynamic + stat > t.smem_per_block_optin {
        notes.push(format!("moe_router needs {} B of shared memory per block ({dynamic} B for x, {stat} B static), above the {} B per-block limit; the MoE router and layer are planned, not generated",
            dynamic + stat, t.smem_per_block_optin));
        return None;
    }
    Some(MoeRouterPlan { experts: e.num_experts, hidden: m.hidden, topk: e.experts_per_tok, renormalize: e.norm_topk_prob, warps, ctas: e.num_experts.div_ceil(warps) })
}

/// Causal prefill attention tiles (kernel-codegen `attn_prefill`): BLOCK_M query rows per CTA, 16
/// per warp, against BLOCK_N-key K/V tiles streamed through `stages` cp.async buffers.
#[derive(Debug, Clone, Serialize)]
pub struct PrefillAttnPlan {
    pub head_dim: u32,
    pub block_m: u32,
    pub block_n: u32,
    pub stages: u32,
    pub warps: u32,
    /// max(Q tile, K and V stages), rows padded by 16 bytes: the K/V stages reuse the Q tile's
    /// shared memory once its fragments are in registers.
    pub smem_bytes: u32,
    pub ctas_per_sm: u32,
    /// Grid for the planned prompt length: (heads, ceil(M / block_m)).
    pub grid: [u32; 2],
    pub prompt_tokens: u32,
}

/// Registers per thread the prefill attention needs, estimated: the O accumulator (HD/2), the S
/// tile (BN/2), the Q fragments (HD/4), and 40 for addresses, softmax state and K/V fragments.
pub fn prefill_attn_regs(head_dim: u32, block_n: u32) -> u32 {
    head_dim / 2 + block_n / 2 + head_dim / 4 + 40
}

#[derive(Debug, Clone, Serialize)]
pub struct NormPlan { pub hidden: u32, pub threads: u32, pub iters: u32 }

/// One distinct kernel's worth of work in a decode step: identical shape and format in every
/// instance, so one generated kernel serves all of them.
#[derive(Debug, Clone, Serialize)]
pub struct OpClass {
    pub name: String,
    /// `gemv`, `elementwise`, `recurrence`, `attention`, `gather` or `select`.
    pub kind: &'static str,
    /// Budget group the bytes count toward (for example `gdn_projections`, `hyperconnection`).
    pub group: &'static str,
    pub shape: String,
    pub format: Option<WeightFormat>,
    pub per_token: u32,
    /// Bytes read (and, for recurrent state, written) per decode token by all instances, excluding
    /// context-dependent reads.
    pub bytes_per_token: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Budget {
    pub weight_gib: f64,
    pub kv_gib_at_ctx: f64,
    pub ctx: u32,
    pub fits: bool,
    pub max_ctx_that_fits: u64,
    pub decode_bytes_per_token_gb: f64,
    /// Decode bytes per token that do not depend on context length (weights and recurrent state).
    /// Reported for hybrid plans.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_bytes_per_token_ctx_free_gb: Option<f64>,
    pub decode_tok_s_ceiling: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub target: Target,
    pub model: ModelSpec,
    pub linears: Vec<Linear>,
    pub gemv: Vec<GemvPlan>,
    pub gemm: Vec<GemmTile>,
    /// The MXFP8 prefill GEMMs; absent when no linear takes one.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mx8_gemm: Vec<Mx8GemmPlan>,
    pub attn: AttnPlan,
    /// Dense causal prefill attention; absent for a hybrid plan (its attention is sparse).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_attn: Option<PrefillAttnPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qsa_indexer: Option<QsaIndexerPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gdn: Option<GdnPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_router: Option<MoeRouterPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_layer: Option<MoeLayerPlan>,
    /// Grouped W4A4 prefill of the routed experts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_prefill: Option<MoePrefillPlan>,
    /// The whole MoE layer at prefill around the grouped routed experts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_layer_prefill: Option<MoeLayerPrefillPlan>,
    /// The token embedding and PLE over a prompt chunk (hybrid models whose formats and widths fit).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_prefill: Option<InputPrefillPlan>,
    /// The HyperConnection mixers over a prompt chunk (hybrid models whose shapes fit).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hc_prefill: Option<HcPrefillPlan>,
    /// QSA over a prompt chunk (hybrid models whose shapes fit).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qsa_prefill: Option<QsaPrefillPlan>,
    /// A Gated DeltaNet layer over a prompt chunk (hybrid models whose shapes fit).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gdn_prefill: Option<GdnPrefillPlan>,
    pub norm: NormPlan,
    pub budget: Budget,
    /// Every distinct decode op of a hybrid plan, with shapes and bytes per token.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ops: Vec<OpClass>,
    /// The verify widths this plan was built for (`PlanOpts::verify_rows`); absent when none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub verify_rows: Vec<u32>,
    /// The width variants of the decode GEMVs, each with `rows` = its width M, in width order and,
    /// within a width, in `gemv` order; absent when there are no verify widths.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub gemv_widths: Vec<GemvPlan>,
    /// The width variants of `moe_router`, in width order; absent when there are none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub moe_router_widths: Vec<MoeRouterWidth>,
    /// The width variants of `gdn_recurrence`, in width order; absent when there are none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub gdn_widths: Vec<GdnWidth>,
    /// The width variants of an F9 MoE layer, one per router width, in width order; absent when
    /// there are none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub moe_mixed_widths: Vec<MoeMixedWidth>,
    /// The MTP layer for speculative decoding (`PlanOpts::mtp`); absent without it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp: Option<MtpPlan>,
    /// Drafts a round verifies when a separate drafter model makes them ([`Plan::with_block_drafter`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_drafts: Option<u32>,
    /// The draft counts a round is chosen from, in order, `block_drafts` the largest ([`Plan::with_draft_counts`]); empty when
    /// every round verifies `block_drafts`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub draft_counts: Vec<u32>,
    pub notes: Vec<String>,
}

pub struct PlanOpts {
    pub prefill_tokens: u32,
    pub ctx: u32,
    /// Verify widths: the activation-row counts M (2..=8) that speculative verification launches
    /// at, normalized by [`verify_widths`]. Empty plans exactly what a plan without the option did.
    pub verify_rows: Vec<u32>,
    /// MTP speculative decoding with this many drafts per round (1..=[`MAX_MTP_DRAFTS`], design
    /// D9): plans the MTP layer ([`Plan::mtp`]) and adds the verify width drafts + 1. `None` plans
    /// exactly what a plan without the option did.
    pub mtp: Option<u32>,
}

/// The most drafts per speculative round.
pub const MAX_MTP_DRAFTS: u32 = 4;

/// The widest verify launch: 8 activation rows (k = 7 drafts and the bonus token).
pub const MAX_VERIFY_ROWS: u32 = 8;

/// `rows` sorted and de-duplicated, or an error naming the first width outside 2..=8.
pub fn verify_widths(rows: &[u32]) -> anyhow::Result<Vec<u32>> {
    if let Some(bad) = rows.iter().find(|&&m| !(2..=MAX_VERIFY_ROWS).contains(&m)) {
        anyhow::bail!("verify width {bad} is outside 2..{MAX_VERIFY_ROWS}: a width is the number of activation rows one verify launch computes");
    }
    let set: BTreeSet<u32> = rows.iter().copied().collect();
    Ok(set.into_iter().collect())
}

/// Accumulators a lane of a BF16 width variant may hold (rows per warp x M), so a variant stays
/// near its M = 1 register count (design D3).
pub const WIDTH_ACCUMULATORS: u32 = 16;

/// K from which an MXFP8 width variant runs `MXFP8_TILED_WARPS` warps of `MXFP8_TILED_RPW` output
/// rows over activations staged in tiles, so a block reads x once for 64 rows. Screened on a
/// shared GB10 (sparkforge-probes `SHA-1432-verify-width/proj` and `chain`): the fastest shape at K = 6,144
/// for every width from 3 to 8. At 2, where x fits in shared memory whole (`DIRECT_X_BELOW_CTAS`), one row per
/// warp is faster in the pass, and more rows per warp lose at K = 2,560. No K between was run.
pub const MXFP8_TILED_FROM_K: u32 = 4096;
pub const MXFP8_TILED_WARPS: u32 = 16;
pub const MXFP8_TILED_RPW: u32 = 4;
/// The fewest blocks that shape may leave a kernel: the 40 it was measured at (N = 2,560).
pub const MXFP8_TILED_MIN_BLOCKS: u32 = 40;

/// The width from which a HyperConnection down block computes two output rows, reading each
/// token's streams once for both. Measured on spark-5 (sparkforge-probes `SHA-1432-verify-width/hc`):
/// 31.1 to 29.2 us at 8 tokens, even at 7, slower at 6.
pub const HC_DOWN_TWO_ROWS_FROM: u32 = 8;

/// Shared memory the driver reserves for each resident block on sm_8x and later (bytes).
pub const SMEM_RESERVED_PER_BLOCK: u32 = 1024;

/// Blocks of `threads` threads, each taking `regs` registers a thread and `smem` bytes of shared
/// memory, that fit on one SM of `t` at once. Registers are allocated in steps of 8 a thread, and
/// each block also holds `SMEM_RESERVED_PER_BLOCK`.
pub fn ctas_per_sm(threads: u32, regs: u32, smem: u32, t: &Target) -> u32 {
    let by_regs = t.regs_per_sm / (threads * regs.max(1).div_ceil(8) * 8);
    let by_smem = t.smem_per_sm / (smem + SMEM_RESERVED_PER_BLOCK);
    by_regs.min(by_smem).min(t.max_threads_per_sm / threads)
}

/// Most dynamic shared memory a block may ask for so that `blocks` of them fit on one SM of `t` at
/// once: `ctas_per_sm`'s shared-memory rule solved for the block, and never over the block's own limit.
pub fn smem_for_blocks_per_sm(blocks: u32, t: &Target) -> u32 {
    (t.smem_per_sm / blocks).saturating_sub(SMEM_RESERVED_PER_BLOCK).min(t.smem_per_block_optin)
}

/// Registers a thread of the 12-bit M = 1 decode GEMV takes (nvcc 13.0 ptxas, sm_121a).
pub const BF12_M1_REGS: u32 = 80;

/// Registers a thread of the 12-bit width GEMV takes at `rpw` rows per warp and `rows` activation
/// rows (design D8). Measured with nvcc 13.0 ptxas for sm_121a on `lm_head` (K = 2,560) by
/// sparkforge-probes `SHA-979-widths/bf12-rpw-regs.sh`; `verify` compiles with NVRTC and records
/// its own count on each row. A shape the D3 rule never plans (more than 16 accumulators) reads
/// as 255.
pub fn bf12_width_regs(rpw: u32, rows: u32) -> u32 {
    match (rpw, rows) {
        (4, 2) => 108,
        (4, 3) => 112,
        (4, 4) => 116,
        (2, 2 | 3) => 64,
        (2, 4) => 72,
        (2, 5) => 76,
        (2, 6..=8) => 80,
        (1, 2..=4) => 48,
        (1, 5) => 55,
        (1, 6) => 58,
        (1, 7) => 57,
        (1, 8) => 64,
        _ => 255,
    }
}

/// The width-`rows` variant of a BF16 or MXFP8 decode GEMV `g` (design D3, D4): the same warps and
/// bytes, rows per warp the first of 4, 2, 1 that satisfies the M = 1 grid rule with at most
/// `WIDTH_ACCUMULATORS` accumulators (MXFP8 takes one), and all `rows` activation
/// rows staged in shared memory, except an MXFP8 variant whose staged rows would fit fewer than
/// `DIRECT_X_BELOW_CTAS` CTAs per SM, which reads them through L1 and L2. In place of
/// that, an MXFP8 variant with K >= `MXFP8_TILED_FROM_K` takes its own block shape and stages x in tiles. A 12-bit GEMV then takes the next smaller rows per warp while its
/// registers keep it under the M = 1 kernel's CTAs per SM and a smaller choice would not (design
/// D8), with a note in `notes`. A dense NVFP4 GEMV and a HyperConnection kernel keep their M = 1
/// launch, except a down kernel from `HC_DOWN_TWO_ROWS_FROM`, which takes two rows per block. `None` for any other GEMV class (routed experts, an M > 1 plan).
pub fn plan_gemv_width(g: &GemvPlan, rows: u32, t: &Target, notes: &mut Vec<String>) -> Option<GemvPlan> {
    if g.rows != 1 {
        return None;
    }
    // A dense NVFP4 GEMV keeps its M = 1 launch and K splits (design D3): each warp's weight tile
    // serves all M rows, and the split partials are per row. Routed experts have the MoE layer's
    // own variants.
    if let Some(f) = &g.fp4 {
        if f.experts > 0 || f.slots != 1 {
            return None;
        }
        return Some(GemvPlan { rows, fp4: Some(Fp4Gemv { workspace_bytes: f.workspace_bytes * u64::from(rows), ..f.clone() }), ..g.clone() });
    }
    // The HyperConnection kernels keep their M = 1 launch: one CTA per down row or one warp per up
    // output, M tokens each, their static shared memory per token (design D2). A wide down takes two
    // rows a CTA, both of the same matrix.
    if let Some(h) = &g.hc {
        let rpb = if h.kind == "down" && rows >= HC_DOWN_TWO_ROWS_FROM && h.lowrank.is_multiple_of(2) && g.n.is_multiple_of(2) { 2 } else { 1 };
        // Its kernels sum one value a lane: a token's dot products, one per stream in the up kernel.
        let sums = rows * if h.kind == "up" { h.streams } else { rpb };
        if sums > t.warp_size {
            notes.push(format!("gemv_{}_m{rows} sums {sums} values over a warp of {}; it is not planned", g.linear, t.warp_size));
            return None;
        }
        if rpb == 1 {
            return Some(GemvPlan { rows, ..g.clone() });
        }
        let grid = ceil_div(g.n, rpb);
        return Some(GemvPlan { rows, rows_per_warp: rpb, grid, hc: Some(HcGemv { grid: [grid, 1, 1], ..h.clone() }), ..g.clone() });
    }
    // An MXFP8 variant whose staged rows would leave fewer than `DIRECT_X_BELOW_CTAS` CTAs on an
    // SM does not stage them whole (design D4).
    let whole = rows * g.k * 2;
    let crowded = g.mxfp8 && t.smem_per_sm / (whole + SMEM_RESERVED_PER_BLOCK) < DIRECT_X_BELOW_CTAS;
    // With long rows it computes 64 output rows a block over tiles of x. The fused GDN input projection
    // stays out at any K: its epilogue holds one channel's convolution state per warp.
    let tiled = ceil_div(g.n, MXFP8_TILED_WARPS * MXFP8_TILED_RPW);
    if crowded && g.linear != "gdn_in_proj" && g.k >= MXFP8_TILED_FROM_K && g.k.is_multiple_of(staging_tile(g.k, true))
        && g.n.is_multiple_of(MXFP8_TILED_RPW) && tiled >= MXFP8_TILED_MIN_BLOCKS {
        let mut w = GemvPlan { rows, rows_per_warp: MXFP8_TILED_RPW, warps_per_block: MXFP8_TILED_WARPS, grid: tiled, staging: Staging::Chunked, ..g.clone() };
        w.smem_bytes = w.staging.smem_bytes(&w);
        return Some(w);
    }
    let target_blocks = 4 * t.sm_count;
    let allowed: Vec<u32> = [4u32, 2, 1].into_iter()
        .filter(|&r| r * rows <= WIDTH_ACCUMULATORS && g.n.is_multiple_of(r) && ceil_div(g.n, g.warps_per_block * r) >= target_blocks)
        .collect();
    let d3 = if g.mxfp8 { 1 } else { allowed.first().copied().unwrap_or(1) };
    let rows_per_warp = if g.bf12 && !allowed.is_empty() {
        // The CTAs per SM to keep: the M = 1 kernel's, or the most any allowed choice reaches when
        // shared memory caps every choice below it.
        let threads = g.warps_per_block * t.warp_size;
        let ctas = |r: u32| ctas_per_sm(threads, bf12_width_regs(r, rows), rows * g.k * 2, t);
        let keep = ctas_per_sm(threads, BF12_M1_REGS, g.k * 2, t).min(allowed.iter().map(|&r| ctas(r)).max().unwrap_or(0));
        let r = allowed.iter().copied().find(|&r| ctas(r) >= keep).unwrap_or(d3);
        if r != d3 {
            notes.push(format!("gemv_{}_m{rows} takes {r} rows per warp in place of {d3} (design D8): {} registers a thread at {d3} fit {} CTAs per SM, \
{} at {r} fit {}, and the M = 1 kernel fits {} (nvcc 13.0 counts; verify records NVRTC's)",
                g.linear, bf12_width_regs(d3, rows), ctas(d3), bf12_width_regs(r, rows), ctas(r), ctas_per_sm(threads, BF12_M1_REGS, g.k * 2, t)));
        }
        r
    } else { d3 };
    // Otherwise it reads x through L1 and L2.
    let staging = if crowded { Staging::Direct } else { Staging::Whole };
    Some(GemvPlan {
        rows_per_warp,
        grid: ceil_div(g.n, g.warps_per_block * rows_per_warp),
        smem_bytes: if staging == Staging::Direct { 0 } else { whole },
        rows,
        staging,
        ..g.clone()
    })
}

pub fn linears(m: &ModelSpec) -> Vec<Linear> {
    if let Some(h) = &m.hybrid {
        return hybrid_linears(m, h, &Formats::new(m));
    }
    let f = m.weights;
    let mut v = vec![
        Linear { name: "qkv_proj".into(), n: m.qkv_dim(), k: m.hidden, copies: 1, active: 1, format: f, per_token: m.layers },
        Linear { name: "o_proj".into(), n: m.hidden, k: m.q_dim(), copies: 1, active: 1, format: f, per_token: m.layers },
    ];
    match &m.moe {
        None => {
            v.push(Linear { name: "gate_up_proj".into(), n: 2 * m.intermediate, k: m.hidden, copies: 1, active: 1, format: f, per_token: m.layers });
            v.push(Linear { name: "down_proj".into(), n: m.hidden, k: m.intermediate, copies: 1, active: 1, format: f, per_token: m.layers });
        }
        Some(e) => {
            v.push(Linear { name: "router".into(), n: e.num_experts, k: m.hidden, copies: 1, active: 1, format: WeightFormat::Bf16, per_token: m.layers });
            v.push(Linear { name: "expert_gate_up".into(), n: 2 * e.expert_intermediate, k: m.hidden, copies: e.num_experts, active: e.experts_per_tok, format: f, per_token: m.layers });
            v.push(Linear { name: "expert_down".into(), n: m.hidden, k: e.expert_intermediate, copies: e.num_experts, active: e.experts_per_tok, format: f, per_token: m.layers });
            if e.shared_intermediate > 0 {
                let si = e.shared_intermediate;
                v.push(Linear { name: "shared_gate_up".into(), n: 2 * si, k: m.hidden, copies: 1, active: 1, format: f, per_token: m.layers });
                v.push(Linear { name: "shared_down".into(), n: m.hidden, k: si, copies: 1, active: 1, format: f, per_token: m.layers });
            }
        }
    }
    v
}

fn ceil_div(a: u32, b: u32) -> u32 { a.div_ceil(b) }

/// Per-module formats for the planner. With a checkpoint (`ModelSpec::resolved`), every lookup is
/// exact: the format of the modules the checkpoint holds at that path, as the map's entries cover
/// them. Without one, the map is matched by path, and the entries used are remembered so the plan
/// can report entries it never consumed (a path layout it does not understand would otherwise fall
/// back to BF16 silently).
pub struct Formats<'a> {
    m: &'a ModelSpec,
    used: RefCell<BTreeSet<String>>,
}

impl<'a> Formats<'a> {
    pub fn new(m: &'a ModelSpec) -> Self { Formats { m, used: RefCell::new(BTreeSet::new()) } }

    /// The format of the checkpoint module at exactly `path` (a projection), marking the entries
    /// that cover it as used.
    fn at(&self, r: &crate::modules::ResolvedFormats, path: &str, default: WeightFormat) -> Option<WeightFormat> {
        self.used.borrow_mut().extend(r.entries_at(path).into_iter().map(str::to_owned));
        r.format_at(path, default)
    }

    /// The format of the group at `path` (routed experts, a sharded table), marking every entry
    /// that covers a module of the group as used.
    fn group_at(&self, r: &crate::modules::ResolvedFormats, path: &str, default: WeightFormat) -> Option<WeightFormat> {
        self.used.borrow_mut().extend(r.group_entries(path).into_iter().map(str::to_owned));
        r.group_format(path, default)
    }

    /// Every matching entry counts as used (a map can list one module under two paths). Matches
    /// that disagree resolve to the largest format.
    fn find(&self, pred: impl Fn(&str) -> bool) -> Option<WeightFormat> {
        let mut best: Option<WeightFormat> = None;
        for (k, f) in self.m.formats.modules.iter().filter(|(k, _)| pred(k)) {
            self.used.borrow_mut().insert(k.clone());
            if best.is_none_or(|b| f.bytes_per_elem() > b.bytes_per_elem()) { best = Some(*f); }
        }
        best
    }

    /// Format of `rel` (for example `linear_attn.in_proj_qkv`) in main-model layer `layer`. Only
    /// language-model paths match, so another tower's `layers.N` (vision, MTP) never does.
    pub fn layer(&self, layer: u32, rel: &str) -> WeightFormat {
        self.layer_lookup(layer, rel, false)
    }

    /// Format of the group `rel` (`mlp.experts`) in main-model layer `layer`.
    pub fn layer_group(&self, layer: u32, rel: &str) -> WeightFormat {
        self.layer_lookup(layer, rel, true)
    }

    fn layer_lookup(&self, layer: u32, rel: &str, group: bool) -> WeightFormat {
        let tail = format!("layers.{layer}.{rel}");
        if let Some(r) = &self.m.resolved {
            let f = if group { self.group_at(r, &tail, self.m.weights) } else { self.at(r, &tail, self.m.weights) };
            return f.unwrap_or(self.m.weights);
        }
        self.find(|k| TEXT_PREFIXES.iter().any(|p| k.strip_prefix(p) == Some(tail.as_str()))).unwrap_or(self.m.weights)
    }

    /// The formats of a module class across `layers`, with how many layers use each, most common
    /// first. Each format becomes its own op class, so the budget counts every instance at its own size.
    pub fn class(&self, layers: &[u32], rel: &str) -> Vec<(WeightFormat, u32)> {
        self.class_lookup(layers, rel, false)
    }

    /// `class` for a group (`mlp.experts`).
    pub fn class_group(&self, layers: &[u32], rel: &str) -> Vec<(WeightFormat, u32)> {
        self.class_lookup(layers, rel, true)
    }

    fn class_lookup(&self, layers: &[u32], rel: &str, group: bool) -> Vec<(WeightFormat, u32)> {
        let mut groups: Vec<(WeightFormat, u32)> = vec![];
        for &l in layers {
            let f = self.layer_lookup(l, rel, group);
            match groups.iter_mut().find(|(g, _)| *g == f) {
                Some(g) => g.1 += 1,
                None => groups.push((f, 1)),
            }
        }
        groups.sort_by_key(|g| std::cmp::Reverse(g.1));
        groups
    }

    /// Format of `rel` in MTP draft layer `layer`. With a checkpoint, the module at exactly
    /// `mtp.layers.<layer>.<rel>`; without one, the entry at that path with the index spelled as a
    /// canonical decimal, so neither `mtp.layers.0.aux.<rel>` nor `mtp.layers.00.<rel>` is the
    /// module, and a stale index such as `mtp.layers.999` never prices a configured layer.
    pub fn mtp(&self, layer: u32, rel: &str) -> WeightFormat {
        self.mtp_lookup(layer, rel, false)
    }

    /// Format of the group `rel` (`mlp.experts`) in MTP draft layer `layer`.
    pub fn mtp_group(&self, layer: u32, rel: &str) -> WeightFormat {
        self.mtp_lookup(layer, rel, true)
    }

    fn mtp_lookup(&self, layer: u32, rel: &str, group: bool) -> WeightFormat {
        let path = format!("mtp.layers.{layer}.{rel}");
        if let Some(r) = &self.m.resolved {
            // `resolve_modules` checked that the checkpoint's MTP indices are exactly the configured ones.
            let f = if group { self.group_at(r, &path, self.m.weights) } else { self.at(r, &path, self.m.weights) };
            return f.unwrap_or(self.m.weights);
        }
        self.find(|k| k == path).unwrap_or(self.m.weights)
    }

    /// Format of a module shared by every MTP draft layer (`fc_embedding`, `fc_hidden`): with a
    /// checkpoint, the module at exactly `mtp.<rel>`; without one, the entry at that path.
    pub fn mtp_shared(&self, rel: &str) -> WeightFormat {
        let path = format!("mtp.{rel}");
        if let Some(r) = &self.m.resolved {
            return self.at(r, &path, self.m.weights).unwrap_or(self.m.weights);
        }
        self.find(|k| k == path).unwrap_or(self.m.weights)
    }

    /// Format of a PLE projection `rel` (`key_proj`, `value_proj`). See `ple_lookup`.
    pub fn ple(&self, rel: &str) -> WeightFormat {
        self.ple_lookup(rel, false)
    }

    /// Format of the PLE n-gram table, a group of shards; it is also accepted under its bare name.
    pub fn ple_table(&self) -> WeightFormat {
        self.ple_lookup(PLE_TABLE, true)
    }

    /// Format of a PLE module `rel` at its language-model paths, under a text prefix: `ple.<rel>`,
    /// `<rel>` itself for the table (its distinctive name), or `layers.<n>.ple.<rel>` where `n` is
    /// a configured PLE layer `p` or `p - 1`. The checkpoint files the PLE applied before layer 2
    /// under `layers.1.ple`, so both are accepted; any other layer is a stale entry, left unused.
    /// `resolve_modules` refuses a checkpoint with the PLE at more than one of these paths.
    fn ple_lookup(&self, rel: &str, bare: bool) -> WeightFormat {
        let want = format!("ple.{rel}");
        let layers: Vec<String> = self.m.hybrid.as_ref().map_or(vec![], |h| {
            h.ple.layer_ids.iter().flat_map(|&p| [Some(p), p.checked_sub(1)]).flatten()
                .map(|n| format!("layers.{n}.{want}")).collect()
        });
        if let Some(r) = &self.m.resolved {
            // Only paths where the checkpoint holds the module; an alias elsewhere is unused.
            let mut paths = layers.clone();
            paths.push(want.clone());
            if bare { paths.push(rel.to_owned()); }
            return paths.iter().filter_map(|p| if bare { self.group_at(r, p, self.m.weights) } else { self.at(r, p, self.m.weights) })
                .reduce(|a, b| if b.bytes_per_elem() > a.bytes_per_elem() { b } else { a })
                .unwrap_or(self.m.weights);
        }
        self.find(|k| TEXT_PREFIXES.iter().filter_map(|p| k.strip_prefix(p)).any(|r| {
            r == want || (bare && r == rel) || layers.iter().any(|l| r == l)
        })).unwrap_or(self.m.weights)
    }

    /// Format of the output head, at its model-level paths (`lm_head`, `model.lm_head`, ...),
    /// never by suffix inside a layer. A tied head is the embedding matrix, so it always has the
    /// embedding's format; a conflicting `lm_head` entry is rejected when the spec is parsed or
    /// resolved (codex-review of swesty/sparkforge#10 and #17).
    ///
    /// Unlisted, the hybrid head takes the general weight format, while a dense head stays BF16:
    /// the dense planner's `--format` describes the layers' linears only.
    pub fn head(&self) -> WeightFormat {
        if self.m.tie_embeddings {
            return self.embed();
        }
        let default = if self.m.hybrid.is_some() { self.m.weights } else { WeightFormat::Bf16 };
        if let Some(r) = &self.m.resolved {
            return self.at(r, "lm_head", default).unwrap_or(default);
        }
        self.find(|k| TEXT_PREFIXES.iter().any(|p| k.strip_prefix(p) == Some("lm_head"))).unwrap_or(default)
    }

    /// Format of the input embedding (`embed_tokens` under a text prefix). BF16 unless an entry
    /// covers it: the general weight format (`ModelSpec::weights`, for example from `--format`)
    /// describes the linears, not the embedding table.
    pub fn embed(&self) -> WeightFormat {
        if let Some(r) = &self.m.resolved {
            return self.at(r, "embed_tokens", WeightFormat::Bf16).unwrap_or(WeightFormat::Bf16);
        }
        self.find(|k| TEXT_PREFIXES.iter().any(|p| k.strip_prefix(p) == Some("embed_tokens"))).unwrap_or(WeightFormat::Bf16)
    }

    /// Map entries no lookup used: with a checkpoint, those that cover no module plus those whose
    /// modules the plan never prices (for example a vision tower's).
    pub fn unused(&self) -> Vec<String> {
        let used = self.used.borrow();
        self.m.formats.modules.keys().filter(|k| !used.contains(*k)).cloned().collect()
    }
}

/// The PLE n-gram table's path under a PLE module.
pub const PLE_TABLE: &str = "ple_embedding.ngram_embedding";

pub fn layers_of(h: &Hybrid, k: LayerKind) -> Vec<u32> {
    h.schedule.iter().enumerate().filter(|(_, &x)| x == k).map(|(i, _)| i as u32).collect()
}

fn lin(name: &str, n: u32, k: u32, format: WeightFormat, per_token: u32) -> Linear {
    Linear { name: name.into(), n, k, copies: 1, active: 1, format, per_token }
}

fn format_slug(f: WeightFormat) -> String {
    match f {
        WeightFormat::Bf16 => "bf16".into(),
        WeightFormat::W4A16 { group } => format!("w4a16g{group}"),
        WeightFormat::Nvfp4 => "nvfp4".into(),
        WeightFormat::Nvfp4WeightOnly => "nvfp4wo".into(),
        WeightFormat::Mxfp8 => "mxfp8".into(),
    }
}

/// Whether the MXFP8 GEMM of `linear` reads the attention mixer's output: GDN's or QSA's input projection, under its
/// plain name or, where another format is more common, with its format suffix ([`class_linears`]).
fn reads_mixer(linear: &str) -> bool {
    let suffix = format!("_{}", format_slug(WeightFormat::Mxfp8));
    ["gdn_in_proj", "qsa_in_proj"].contains(&linear.strip_suffix(&suffix).unwrap_or(linear))
}

/// One linear per format group of a class: the most common format keeps the plain name, the
/// others get a format suffix (for example `gdn_in_proj_qkv_bf16`).
fn class_linears(name: &str, n: u32, k: u32, copies: u32, active: u32, groups: &[(WeightFormat, u32)], notes: &mut Vec<String>) -> Vec<Linear> {
    if groups.len() > 1 {
        notes.push(format!("{name} uses {} weight formats across layers; each is planned as its own op class", groups.len()));
    }
    groups.iter().enumerate().map(|(i, &(format, count))| Linear {
        name: if i == 0 { name.into() } else { format!("{name}_{}", format_slug(format)) },
        n, k, copies, active, format, per_token: count,
    }).collect()
}

/// Linears of the Qwen3.8 Flash Next hybrid (one entry per distinct shape and format).
pub fn hybrid_linears(m: &ModelSpec, h: &Hybrid, f: &Formats) -> Vec<Linear> {
    hybrid_linears_noted(m, h, f, &mut vec![])
}

fn hybrid_linears_noted(m: &ModelSpec, h: &Hybrid, f: &Formats, notes: &mut Vec<String>) -> Vec<Linear> {
    let gdn = layers_of(h, LayerKind::LinearAttention);
    let qsa = layers_of(h, LayerKind::FullAttention);
    let all: Vec<u32> = (0..m.layers).collect();
    let (g, q) = (&h.gdn, &h.qsa);
    let res = h.hc.streams * m.hidden;
    let mixers = h.hc_mixers();
    let bf = WeightFormat::Bf16;
    // HyperConnection: down projection merged with the 4 injection logits for the next combine
    // (all but the final mixer), and the up projection whose epilogue does the gated mean.
    let mut v = vec![
        lin("hc_down_inject", h.hc.lowrank + h.hc.streams, res, bf, mixers - 1),
        lin("hc_down_final", h.hc.lowrank, res, bf, 1),
        lin("hc_up", res, h.hc.lowrank, bf, mixers),
    ];
    let class = |name: &str, n: u32, k: u32, layers: &[u32], rel: &str, notes: &mut Vec<String>| {
        class_linears(name, n, k, 1, 1, &f.class(layers, rel), notes)
    };
    // Projections that read the same input fuse into one GEMV over their stacked rows (in this
    // order) when, in every layer, all of them share one format; otherwise each is its own class.
    // MXFP8 and BF16 rows carry no per-tensor scale, so the stack is a plain concatenation.
    let fused = |name: &str, layers: &[u32], parts: &[(&str, u32, &str)], notes: &mut Vec<String>| -> Vec<Linear> {
        let same = layers.iter().all(|&l| parts.iter().all(|p| f.layer(l, p.2) == f.layer(l, parts[0].2)));
        // Only formats without a per-tensor scale stack as plain rows: an NVFP4 member's global
        // scale would need its own row segment in the fused GEMV, and its 64-row tiling could be
        // lost (q/k/v and z tile, 16,480 stacked rows do not). BF16 and MXFP8 members keep their K,
        // so the fused GEMV has a kernel whenever they do.
        let unscaled = layers.iter().all(|&l| matches!(f.layer(l, parts[0].2), WeightFormat::Bf16 | WeightFormat::Mxfp8));
        if same && !unscaled {
            notes.push(format!("{name}: its members carry per-tensor scales (NVFP4 or W4A16); they are planned as separate GEMVs"));
            return parts.iter().flat_map(|p| class(p.0, p.1, m.hidden, layers, p.2, notes)).collect();
        }
        let n: u32 = parts.iter().map(|p| p.1).sum();
        if same {
            let out = class(name, n, m.hidden, layers, parts[0].2, notes);
            for p in &parts[1..] {
                f.class(layers, p.2);
            }
            out
        } else {
            notes.push(format!("{name}: its members differ in format in some layers; they are planned as separate GEMVs"));
            parts.iter().flat_map(|p| class(p.0, p.1, m.hidden, layers, p.2, notes)).collect()
        }
    };
    v.extend(fused("gdn_in_proj", &gdn, &[("gdn_in_proj_qkv", g.qkv_dim(), "linear_attn.in_proj_qkv"), ("gdn_in_proj_z", g.value_dim(), "linear_attn.in_proj_z"),
        ("gdn_in_proj_a", g.value_heads, "linear_attn.in_proj_a"), ("gdn_in_proj_b", g.value_heads, "linear_attn.in_proj_b")], notes));
    v.extend(class("gdn_out_proj", m.hidden, g.value_dim(), &gdn, "linear_attn.out_proj", notes));
    v.extend(fused("qsa_in_proj", &qsa, &[("qsa_q_proj", m.q_dim() * (1 + u32::from(q.output_gate)), "self_attn.q_proj"), ("qsa_k_proj", m.kv_dim(), "self_attn.k_proj"),
        ("qsa_v_proj", m.kv_dim(), "self_attn.v_proj"), ("qsa_index_qk_proj", q.index_qk_dim(), "self_attn.indexer.index_qk_proj")], notes));
    v.extend(class("qsa_o_proj", m.hidden, m.q_dim(), &qsa, "self_attn.o_proj", notes));
    if let Some(e) = &m.moe {
        v.extend(class("router", e.num_experts, m.hidden, &all, "mlp.gate", notes));
        let ef = f.class_group(&all, "mlp.experts");
        v.extend(class_linears("expert_gate_up", 2 * e.expert_intermediate, m.hidden, e.num_experts, e.experts_per_tok, &ef, notes));
        v.extend(class_linears("expert_down", m.hidden, e.expert_intermediate, e.num_experts, e.experts_per_tok, &ef, notes));
        if e.shared_intermediate > 0 {
            // gate and up fuse into one GEMV only where both are in the same format; otherwise each
            // is planned (and counted) on its own.
            let same = all.iter().all(|&l| f.layer(l, "mlp.shared_expert.gate_proj") == f.layer(l, "mlp.shared_expert.up_proj"));
            if same {
                v.extend(class("shared_gate_up", 2 * e.shared_intermediate, m.hidden, &all, "mlp.shared_expert.gate_proj", notes));
                f.class(&all, "mlp.shared_expert.up_proj");
            } else {
                notes.push("shared expert gate_proj and up_proj differ in format in some layers; they are planned as separate GEMVs".into());
                v.extend(class("shared_gate", e.shared_intermediate, m.hidden, &all, "mlp.shared_expert.gate_proj", notes));
                v.extend(class("shared_up", e.shared_intermediate, m.hidden, &all, "mlp.shared_expert.up_proj", notes));
            }
            v.extend(class("shared_down", m.hidden, e.shared_intermediate, &all, "mlp.shared_expert.down_proj", notes));
            v.extend(class("shared_expert_gate", 1, m.hidden, &all, "mlp.shared_expert_gate", notes));
        }
    }
    // PLE projections run once per token (at the PLE layer). key_proj widens to the HC residual.
    v.push(lin("ple_key_proj", res, h.ple.embed_dim, f.ple("key_proj"), 1));
    v.push(lin("ple_value_proj", m.hidden, h.ple.embed_dim, f.ple("value_proj"), 1));
    v
}

/// Non-GEMV decode ops of the hybrid, with their context-free bytes per token.
fn hybrid_other_ops(m: &ModelSpec, h: &Hybrid, f: &Formats) -> Vec<OpClass> {
    let (g, q) = (&h.gdn, &h.qsa);
    let res = (h.hc.streams * m.hidden) as f64;
    let ngdn = h.count(LayerKind::LinearAttention);
    let nqsa = h.count(LayerKind::FullAttention);
    let table = f.ple_table();
    let op = |name: &str, kind, group, shape: String, format, per_token: u32, bytes_each: f64| OpClass {
        name: name.into(), kind, group, shape, format, per_token, bytes_per_token: bytes_each * per_token as f64,
    };
    vec![
        op("embed_gather", "gather", "other", format!("1 row of {}", m.hidden), Some(f.embed()), 1, m.hidden as f64 * f.embed().bytes_per_elem()),
        op("ple_ngram_gather", "gather", "ple", format!("{} rows of {} ({} heads, orders 2..={})", h.ple.heads(), h.ple.head_dim(), h.ple.heads(), h.ple.ngram_size),
            Some(table), 1, (h.ple.heads() * h.ple.head_dim()) as f64 * table.bytes_per_elem()),
        // conv1d weights (BF16) and three F32 norms of the residual width.
        op("ple_conv_norm_apply", "elementwise", "ple", format!("{} channels, conv kernel {}", res, h.ple.conv_kernel), None, 1,
            res * h.ple.conv_kernel as f64 * 2.0 + 3.0 * res * 4.0),
        op("gdn_conv1d", "elementwise", "gdn_state", format!("{} channels, kernel {}", g.qkv_dim(), g.conv_kernel), None, ngdn,
            2.0 * g.conv_state_bytes() as f64 + g.qkv_dim() as f64 * g.conv_kernel as f64 * 2.0),
        // FP32 state read and written once per token.
        op("gdn_recurrence", "recurrence", "gdn_state", format!("{} heads x {}x{} f32", g.value_heads, g.key_head_dim, g.value_head_dim), None, ngdn,
            2.0 * g.state_bytes() as f64),
        op("gdn_gated_norm", "elementwise", "other", format!("{} heads x {}", g.value_heads, g.value_head_dim), None, ngdn, g.value_head_dim as f64 * 4.0),
        op("qsa_qk_norm_rope_kv_append", "elementwise", "other",
            format!("{} q + {} kv heads x {}, rotate {} dims", m.heads, m.kv_heads, m.head_dim, h.mrope.rotary_dim(m.head_dim)),
            None, nqsa, 2.0 * m.head_dim as f64 * 4.0),
        op("qsa_indexer_score_topk", "select", "qsa_context", format!("{} heads x {}, top {} groups of {}", q.indexer_heads, q.indexer_head_dim, q.budget / q.compress_ratio, q.compress_ratio),
            None, nqsa, 0.0),
        op("qsa_sparse_attention", "attention", "qsa_context", format!("{} heads / {} kv x {}, <= {} positions", m.heads, m.kv_heads, m.head_dim, q.selected_positions()),
            None, nqsa, 0.0),
        op("moe_route_topk", "select", "other", format!("top {} of {}", m.moe.as_ref().map_or(0, |e| e.experts_per_tok), m.moe.as_ref().map_or(0, |e| e.num_experts)),
            None, m.layers, 0.0),
    ]
}

/// Resident non-GEMV parameters of the hybrid, by component (bytes): norm weights, conv filters
/// and per-head gate parameters. Recurrent state is fixed memory, not a parameter.
pub fn hybrid_param_bytes(m: &ModelSpec, h: &Hybrid) -> Vec<(&'static str, f64)> {
    let (g, q) = (&h.gdn, &h.qsa);
    let res = (h.hc.streams * m.hidden) as f64;
    let ngdn = h.count(LayerKind::LinearAttention) as f64;
    let nqsa = h.count(LayerKind::FullAttention) as f64;
    vec![
        ("hc_norms", h.hc_mixers() as f64 * res * 4.0),
        ("ple_conv_and_norms", res * h.ple.conv_kernel as f64 * 2.0 + 3.0 * res * 4.0),
        ("gdn_conv_filters", ngdn * g.qkv_dim() as f64 * g.conv_kernel as f64 * 2.0),
        ("gdn_norm_and_gates", ngdn * (g.value_head_dim as f64 * 4.0 + 2.0 * g.value_heads as f64 * 4.0)),
        ("qsa_norms", nqsa * (2.0 * m.head_dim as f64 * 4.0 + 2.0 * q.indexer_head_dim as f64 * 4.0)),
    ]
}

/// FP8 KV and bf16 indexer-key bytes per context token, across all sparse-attention layers.
fn hybrid_kv_bytes_per_token(m: &ModelSpec, h: &Hybrid) -> f64 {
    let q = &h.qsa;
    let per_layer = 2.0 * m.kv_dim() as f64 + (q.indexer_kv_heads * q.indexer_head_dim * INDEXER_KEY_BYTES) as f64 / q.compress_ratio as f64;
    per_layer * h.count(LayerKind::FullAttention) as f64
}

/// Context-dependent decode reads of the hybrid at `ctx` tokens: the indexer's scan over every
/// completed group's compressed key (an incomplete group has none yet), and gathered KV for the
/// positions the selection returns: the best min(groups, group budget) groups of `compress_ratio`
/// tokens, then the incomplete group's trailing tokens (its -1 padding reads nothing).
pub fn hybrid_ctx_bytes(m: &ModelSpec, h: &Hybrid, ctx: u32) -> f64 {
    let q = &h.qsa;
    let r = q.compress_ratio.max(1);
    let (groups, trailing) = (ctx / r, ctx % r);
    let selected = groups.min(q.budget / r) * r + trailing;
    let gather = selected as f64 * 2.0 * m.kv_dim() as f64;
    let scan = groups as f64 * (q.indexer_kv_heads * q.indexer_head_dim * INDEXER_KEY_BYTES) as f64;
    (gather + scan) * h.count(LayerKind::FullAttention) as f64
}

/// Resident bytes of the MTP draft layers: each a sparse-attention layer with its own experts and
/// two mixers, at its own formats, plus the shared input projections and final mixer.
fn mtp_weight_bytes(m: &ModelSpec, h: &Hybrid, f: &Formats) -> f64 {
    if h.mtp_layers == 0 { return 0.0; }
    let hd = m.hidden as f64;
    let res = (h.hc.streams * m.hidden) as f64;
    let e = m.moe.as_ref();
    let layer = |i: u32| {
        let b = |rel: &str| f.mtp(i, rel).bytes_per_elem();
        let attn = (m.q_dim() * 2) as f64 * hd * b("self_attn.q_proj") + m.kv_dim() as f64 * hd * (b("self_attn.k_proj") + b("self_attn.v_proj"))
            + h.qsa.index_qk_dim() as f64 * hd * b("self_attn.indexer.index_qk_proj") + hd * m.q_dim() as f64 * b("self_attn.o_proj");
        let experts = e.map_or(0.0, |e| e.num_experts as f64 * 3.0 * e.expert_intermediate as f64 * hd * f.mtp_group(i, "mlp.experts").bytes_per_elem());
        // Shared-expert formats are looked up only when the shared expert exists, so a stale entry
        // for an absent projection stays reported as unused. The router is counted either way.
        let shared = e.map_or(0.0, |e| {
            let projections = if e.shared_intermediate > 0 {
                e.shared_intermediate as f64 * hd
                    * (b("mlp.shared_expert.gate_proj") + b("mlp.shared_expert.up_proj") + b("mlp.shared_expert.down_proj"))
            } else {
                0.0
            };
            // The shared expert's one-row gate, at its own format.
            let gate = if e.shared_intermediate > 0 { hd * b("mlp.shared_expert_gate") } else { 0.0 };
            projections + gate + e.num_experts as f64 * hd * b("mlp.gate")
        });
        attn + experts + shared
    };
    // Each input projection at its own format (codex-review fp:25aaaee34a54 on #18).
    let fc = hd * hd * (f.mtp_shared("fc_embedding").bytes_per_elem() + f.mtp_shared("fc_hidden").bytes_per_elem());
    // The norms in front of those projections, BF16 as `inventory::hybrid` checks them:
    // `mtp.pre_fc_norm_embedding` (hidden width) and `mtp.pre_fc_norm_hidden` (residual width)
    // (codex-review fp:04b498446b41 on #19).
    let pre_fc_norms = (hd + res) * 2.0;
    // The MTP mixers' norms are BF16, as `inventory::hybrid` checks them (F32 in the main model;
    // codex-review fp:cf55fb8f7ebd on #18).
    let mixer = |inject: bool| ((h.hc.lowrank + if inject { h.hc.streams } else { 0 }) as f64 * res + res * h.hc.lowrank as f64) * 2.0 + res * 2.0;
    // The input projections (`mtp.fc_embedding`, `mtp.fc_hidden`), their norms and the final mixer
    // exist once; each draft layer has its own attention, experts and two mixers.
    (0..h.mtp_layers).map(layer).sum::<f64>() + h.mtp_layers as f64 * 2.0 * mixer(true) + fc + pre_fc_norms + mixer(false)
}

fn linear_op(l: &Linear, group: &'static str) -> OpClass {
    let shape = if l.copies > 1 { format!("N={} K={} ({} of {} copies)", l.n, l.k, l.active, l.copies) } else { format!("N={} K={}", l.n, l.k) };
    OpClass { name: l.name.clone(), kind: "gemv", group, shape, format: Some(l.format), per_token: l.per_token,
        bytes_per_token: l.bytes_one() * l.active as f64 * l.per_token as f64 }
}

fn group_of(name: &str) -> &'static str {
    match name {
        n if n.starts_with("hc_") => "hyperconnection",
        n if n.starts_with("gdn_") => "gdn_projections",
        n if n.starts_with("qsa_") => "qsa_projections",
        n if n.starts_with("expert_") => "routed_experts",
        n if n.starts_with("shared_") => "shared_experts",
        n if n.starts_with("ple_") => "ple",
        n if n.starts_with("router") => "routers",
        "lm_head" => "lm_head",
        _ => "dense",
    }
}

/// Context-free decode bytes per token, summed by budget group, largest first.
pub fn bytes_by_group(p: &Plan) -> Vec<(&'static str, f64)> {
    let mut g: Vec<(&'static str, f64)> = vec![];
    for o in &p.ops {
        match g.iter_mut().find(|(k, _)| *k == o.group) {
            Some(e) => e.1 += o.bytes_per_token,
            None => g.push((o.group, o.bytes_per_token)),
        }
    }
    g.retain(|(_, b)| *b > 0.0);
    g.sort_by(|a, b| b.1.total_cmp(&a.1));
    g
}


pub(crate) fn plan_gemv(l: &Linear, t: &Target) -> GemvPlan {
    // Aim for >= 4 resident blocks per SM worth of work so DRAM requests stay in flight.
    let warps_per_block = 8;
    let target_blocks = 4 * t.sm_count;
    let mut rows_per_warp = 1;
    for r in [4u32, 2, 1] {
        if l.n % r == 0 && ceil_div(l.n, warps_per_block * r) >= target_blocks { rows_per_warp = r; break; }
    }
    let grid = ceil_div(l.n, warps_per_block * rows_per_warp);
    let bytes = l.bytes_one() * l.active as f64;
    GemvPlan {
        linear: l.name.clone(), n: l.n, k: l.k, warps_per_block, rows_per_warp, grid,
        smem_bytes: l.k * 2, // bf16 activation vector staged once per block
        est_us: bytes / (t.dram_bw_effective_gbs * 1e3),
        fp4: None,
        mxfp8: false,
        hc: None,
        bf12: false,
        rows: 1,
        staging: Staging::Whole,
    }
}

/// Warps per block of the HyperConnection up kernel: one output per warp. The down kernel runs one
/// row per CTA with `hidden / 8` threads instead.
pub const HC_WARPS: u32 = 8;

/// The static shared memory a CUDA block may declare (dynamic shared memory can opt in to more;
/// static arrays cannot).
pub const HC_STATIC_SMEM: u32 = 48 * 1024;

/// The HyperConnection mixer GEMV plan for `l` (`hc_down_inject`, `hc_down_final` or `hc_up` of a
/// hybrid model, BF16), or `None` for any other linear.
pub fn plan_gemv_hc(l: &Linear, m: &ModelSpec, t: &Target) -> Option<GemvPlan> {
    let h = m.hybrid.as_ref()?;
    let (streams, hidden, lowrank) = (h.hc.streams, m.hidden, h.hc.lowrank);
    if l.format != WeightFormat::Bf16 {
        return None;
    }
    // The kernels' shape preconditions (their static_asserts), so a plan never promises a kernel
    // that does not compile: the down kernel runs hidden / 8 threads per row (whole warps, at most
    // 1024: hidden a multiple of 256, at most 8192), each owning one 16-byte chunk of every stream,
    // and takes at most `streams` injection rows; the up kernel holds a row of the bottleneck in at
    // most two 16-byte chunks per lane (lowrank a multiple of 8, at most 512) and one output per warp
    // (hidden a multiple of 8). The down kernel's static shared memory is its reduction scratch
    // (4 x streams x hidden / 256 bytes plus 4 x hidden / 256), far under the 48 KB static limit.
    let down_threads = hidden / 8;
    let down_smem = 4 * (streams + 1) * (down_threads / 32);
    let down_ok = hidden.is_multiple_of(256) && down_threads <= 1024 && down_smem <= HC_STATIC_SMEM
        && l.n >= lowrank && l.n - lowrank <= streams;
    let up_ok = lowrank.is_multiple_of(8) && lowrank <= 512 && hidden.is_multiple_of(HC_WARPS);
    let hc = match l.name.as_str() {
        // One CTA per output row: each normalizes every stream itself and reads its whole contiguous
        // row (all streams), so no partials or counters cross CTAs.
        "hc_down_inject" | "hc_down_final" if down_ok => HcGemv { kind: "down", streams, hidden, lowrank, inject: l.n - lowrank,
            grid: [l.n, 1, 1] },
        "hc_up" if up_ok => HcGemv { kind: "up", streams, hidden, lowrank, inject: 0, grid: [ceil_div(hidden, HC_WARPS), 1, 1] },
        _ => return None,
    };
    let warps = if hc.kind == "down" { down_threads / 32 } else { HC_WARPS };
    Some(GemvPlan {
        linear: l.name.clone(), n: l.n, k: l.k, warps_per_block: warps, rows_per_warp: 1, grid: hc.grid[0],
        smem_bytes: 0,
        est_us: l.bytes_one() * l.active as f64 / (t.dram_bw_effective_gbs * 1e3),
        fp4: None, mxfp8: false, hc: Some(hc), bf12: false, rows: 1, staging: Staging::Whole,
    })
}

/// Whether `l` gets the MXFP8 GEMV: MXFP8 storage with K a whole number of 32-element scale blocks,
/// and one matrix (a routed-expert linear needs a grouped GEMV, which MXFP8 does not have).
pub fn mx8_rows(l: &Linear) -> bool {
    l.format == WeightFormat::Mxfp8 && !is_routed_expert(l) && l.copies == 1 && l.n > 0 && l.k > 0
        && l.k.is_multiple_of(crate::mx8::BLOCK as u32)
}

/// MXFP8 decode GEMV launch (kernel-planning "MXFP8 decode GEMVs take one row per warp"): 8 warps,
/// one output row each, the BF16 activation staged in shared memory. On GB10, 1 row per warp was at
/// least as fast as 2, 4 or 8 for 16,480 x 2560 and used the fewest registers. `l` must satisfy
/// `mx8_rows`.
pub fn plan_gemv_mx8(l: &Linear, t: &Target) -> GemvPlan {
    let warps_per_block = 8;
    GemvPlan {
        linear: l.name.clone(), n: l.n, k: l.k, warps_per_block, rows_per_warp: 1, grid: ceil_div(l.n, warps_per_block),
        smem_bytes: l.k * 2,
        est_us: l.bytes_one() * l.active as f64 / (t.dram_bw_effective_gbs * 1e3),
        fp4: None,
        mxfp8: true,
        hc: None,
        bf12: false,
        rows: 1,
        staging: Staging::Whole,
    }
}

/// Rows of an NVFP4 GEMV's N tile, and its warps per block (one tile per warp).
pub const FP4_TILE_N: u32 = 64;
pub const FP4_TILE_K: u32 = 16;
pub const FP4_WARPS: u32 = 8;
/// Busy warps per SM at which FlashInfer measured the streaming FP4 GEMV saturating DRAM
/// (`_bf16_fp4_gemv_knee_split`): one 16-byte load per lane in flight at ~20 warps is ~10 KB per SM,
/// above the 3-5 KB Little's law asks of GB10's LPDDR5X.
pub const FP4_WARPS_PER_SM: u32 = 20;

/// Whether `l` gets the NVFP4 GEMV: NVFP4 storage in whole 64 N x 16 K tiles.
pub fn fp4_tiles(l: &Linear) -> bool {
    matches!(l.format, WeightFormat::Nvfp4 | WeightFormat::Nvfp4WeightOnly) && l.n % FP4_TILE_N == 0 && l.k % FP4_TILE_K == 0 && l.n > 0 && l.k > 0
}

/// Whether `l` is a routed-expert linear (`expert_gate_up`, `expert_down`, or a format-split class
/// of either), as opposed to a dense or shared-expert one.
pub fn is_routed_expert(l: &Linear) -> bool {
    l.name.starts_with("expert_gate_up") || l.name.starts_with("expert_down")
}

/// The checkpoint tensors stacked into an NVFP4 linear's rows, each with its own global scale: q, k,
/// v for `qkv_proj`; gate, up for the fused gate/up projections. A grouped expert GEMV indexes the
/// `[E, 3]` (gate, up, down) table of the weight loader, so its down projection uses column 2.
fn fp4_segments(l: &Linear, m: &ModelSpec, grouped: bool) -> Vec<Segment> {
    let (n, name) = (l.n, l.name.as_str());
    if name == "qkv_proj" {
        let (q, kv) = (m.q_dim(), m.kv_dim());
        return vec![Segment { end: q, col: 0 }, Segment { end: q + kv, col: 1 }, Segment { end: n, col: 2 }];
    }
    if name == "gate_up_proj" || name.starts_with("expert_gate_up") || name.starts_with("shared_gate_up") {
        return vec![Segment { end: n / 2, col: 0 }, Segment { end: n, col: 1 }];
    }
    let col = if grouped && name.starts_with("expert_down") { 2 } else { 0 };
    vec![Segment { end: n, col }]
}

/// NVFP4 decode GEMV launch (kernel-planning "NVFP4 GEMVs split K until about 20 warps per SM are
/// busy"). `l` must tile (`fp4_tiles`).
pub fn plan_gemv_fp4(l: &Linear, m: &ModelSpec, t: &Target) -> GemvPlan {
    // A routed-expert linear reads the loader's grouped buffers and `[E, 3]` scale table whatever
    // the expert count, so its role decides the layout, not `copies > 1` (one stored expert is
    // still grouped, codex-review of #20).
    let grouped = is_routed_expert(l);
    let slots = if grouped { l.active } else { 1 };
    let (tiles, k_tiles) = (l.n / FP4_TILE_N, l.k / FP4_TILE_K);
    let blocks_x = tiles.div_ceil(FP4_WARPS);
    // One wave: the CTAs of 8 warps an SM holds at its thread limit (6 on GB10), with 5% headroom.
    let ctas_per_sm = t.max_threads_per_sm / (FP4_WARPS * t.warp_size);
    let cap = ((0.95 * (ctas_per_sm * t.sm_count) as f64 / (blocks_x * slots) as f64).floor() as u32).min(k_tiles / 4).max(1);
    let knee = (FP4_WARPS_PER_SM * t.sm_count).div_ceil(tiles * slots);
    let per = k_tiles.div_ceil(knee.min(cap).max(1));
    let splits = k_tiles.div_ceil(per); // no split left empty
    let (workspace_bytes, counter_bytes) = if splits > 1 {
        (slots as u64 * splits as u64 * l.n as u64 * 4, slots as u64 * tiles as u64 * 4)
    } else {
        (0, 0)
    };
    let x_stride = if grouped && l.name.starts_with("expert_down") { l.k } else { 0 };
    GemvPlan {
        linear: l.name.clone(), n: l.n, k: l.k, warps_per_block: FP4_WARPS, rows_per_warp: FP4_TILE_N, grid: blocks_x,
        smem_bytes: 0,
        est_us: l.bytes_one() * l.active as f64 / (t.dram_bw_effective_gbs * 1e3),
        fp4: Some(Fp4Gemv {
            splits, kt_per_split: per, slots, experts: if grouped { l.copies } else { 0 },
            grid: [blocks_x, splits, slots], workspace_bytes, counter_bytes,
            segments: fp4_segments(l, m, grouped), gscale_stride: if grouped { 3 } else { 0 }, x_stride,
        }),
        mxfp8: false,
        hc: None,
        bf12: false,
        rows: 1,
        staging: Staging::Whole,
    }
}

/// The MXFP8 prefill GEMM's tile and pipeline. 128 x 128 x 64 with 2 stages and 2 CTAs per SM was
/// the fastest or within noise of it for every Flash Next shape on GB10 (sparkforge-probes
/// `SHA-776-mxfp8-prefill-gemm`): 3 stages, a 256-wide tile or one CTA per SM were no faster.
const MX8_GEMM_TILE: (u32, u32, u32, u32) = (128, 128, 64, 2);
/// Values of K one 4-byte word of block scales covers; K must be a multiple.
pub const MX8_SCALE_WORD_K: u32 = 128;

/// Whether `l` can take the MXFP8 prefill GEMM: a linear with the MXFP8 GEMV's storage, K in whole
/// scale words and output rows of whole 16-byte stores.
pub fn mx8_gemm_shape(l: &Linear) -> bool {
    mx8_rows(l) && l.k.is_multiple_of(MX8_SCALE_WORD_K) && l.n.is_multiple_of(8)
}

/// The MXFP8 prefill GEMM of `l` at `m` rows; `None` when the shape or the target's limits rule the
/// tile out.
pub fn plan_gemm_mx8(l: &Linear, m: u32, t: &Target) -> Option<Mx8GemmPlan> {
    let (bm, bn, bk, stages) = MX8_GEMM_TILE;
    let warps = (bm / 64) * (bn / 32);
    // 16-byte scale copies where a row holds whole ones, else 4-byte words, which take four times the
    // copies and a wait every 128 values of K in place of 512.
    let scale_bytes = if l.k.is_multiple_of(4 * MX8_SCALE_WORD_K) { 16 } else { 4 };
    // Values, two buffers of scale copies, one 8-byte barrier per stage.
    let smem = stages * (bm + bn) * bk + 2 * (bm + bn) * scale_bytes + stages * 8;
    let threads = warps * t.warp_size;
    if !mx8_gemm_shape(l) || smem > t.smem_per_block_optin || threads > t.max_threads_per_block { return None; }
    let ctas = (t.smem_per_sm / smem).min(t.max_threads_per_sm / threads).min(t.regs_per_sm / (threads * 128)).min(2);
    if ctas == 0 { return None; }
    // The most N tiles whose weights, plus the A tiles of one wave spread over them, fit half of L2.
    let set = |g: u32| (g as u64 * bn as u64 + ceil_div(t.sm_count * ctas, g) as u64 * bm as u64) * l.k as u64;
    let gs = 1..=ceil_div(l.n, bn);
    let group_n = gs.clone().filter(|&g| set(g) <= t.l2_bytes / 2).max().unwrap_or_else(|| gs.min_by_key(|&g| set(g)).unwrap_or(1));
    Some(Mx8GemmPlan { linear: l.name.clone(), m, n: l.n, k: l.k, bm, bn, bk, stages, warps, smem_bytes: smem, ctas_per_sm: ctas, group_n, scale_bytes })
}

/// Prefill GEMM tile depths along K; a tile is legal only when its BK divides K.
const GEMM_BK: [u32; 2] = [32, 64];

/// The best legal tile for `l`, preferring one whose BN divides N (the only kind the BF16 GEMM is
/// generated for); a shape no BN divides still gets its best tile, which stays planned. `None` when
/// no tile is legal: no BK divides K, or (on a target smaller than GB10) no candidate fits its
/// shared-memory, thread or register limits; `build` then notes which instead of planning the GEMM.
fn plan_gemm(l: &Linear, m: u32, t: &Target) -> Option<GemmTile> {
    plan_gemm_where(l, m, t, true).or_else(|| plan_gemm_where(l, m, t, false))
}

/// `plan_gemm` for each of `ls`, with a note for each linear that gets no tile.
pub(crate) fn plan_gemms<'a>(ls: impl Iterator<Item = &'a Linear>, m: u32, t: &Target, notes: &mut Vec<String>) -> Vec<GemmTile> {
    ls.filter_map(|l| {
        let tile = plan_gemm(l, m, t);
        if tile.is_none() {
            notes.push(if GEMM_BK.iter().any(|&bk| l.k.is_multiple_of(bk)) {
                format!("prefill GEMM for {} is not planned: no tile for K={} fits {}'s shared-memory, thread and register limits", l.name, l.k, t.name)
            } else {
                format!("prefill GEMM for {} is not planned: no legal tile for K={} (a tile's BK, {} or {}, must divide K); prefill for this model needs a K-tail GEMM", l.name, l.k, GEMM_BK[0], GEMM_BK[1])
            });
        }
        tile
    }).collect()
}

fn plan_gemm_where(l: &Linear, m: u32, t: &Target, n_divides: bool) -> Option<GemmTile> {
    let mut best: Option<GemmTile> = None;
    for &bm in &[64u32, 128] {
        for &bn in &[64u32, 128, 256] {
            for &bk in &GEMM_BK {
                for &stages in &[2u32, 3, 4] {
                    // bf16 A and B tiles, multi-buffered (cp.async pipeline), rows padded by 16 bytes.
                    let smem = stages * (bm + bn) * (bk + GEMM_ROW_PAD) * 2;
                    if smem > t.smem_per_block_optin { continue; }
                    // Warp tile 64 x warp_n: 64x64 on 256-wide tiles (measured 64-70 TFLOP/s on
                    // GB10 at 128x256x32, against 54-58 for 64x32 warps at 128x128x32).
                    let warp_n = if bn >= 256 { 64 } else { 32 };
                    let warps = (bm / 64).max(1) * (bn / warp_n);
                    let threads = warps * 32;
                    if threads > t.max_threads_per_block { continue; }
                    // Accumulators: 64 x warp_n f32 per warp, 64 or 128 registers per thread; budget
                    // 168, or the full 255 for the wide warp tile.
                    let regs = if warp_n == 64 { 255 } else { 168 };
                    let ctas_by_smem = t.smem_per_sm / smem.max(1);
                    let ctas_by_thr = t.max_threads_per_sm / threads;
                    let ctas_by_reg = t.regs_per_sm / (threads * regs);
                    let ctas = ctas_by_smem.min(ctas_by_thr).min(ctas_by_reg);
                    if ctas == 0 { continue; }
                    if !l.k.is_multiple_of(bk) || (n_divides && !l.n.is_multiple_of(bn)) { continue; }
                    let tiles = ceil_div(m, bm) * ceil_div(l.n, bn);
                    let slots = t.sm_count * ctas;
                    let waves = ceil_div(tiles, slots);
                    let wave_eff = tiles as f64 / (waves * slots) as f64;
                    let pad_eff = (m as f64 * l.n as f64) / ((ceil_div(m, bm) * bm) as f64 * (ceil_div(l.n, bn) * bn) as f64);
                    // arithmetic intensity of the tile (FLOP per byte loaded from DRAM/L2)
                    // capped at a 128x256 tile's 4/3: past it, a tile only costs occupancy
                    let ai = ((bm * bn) as f64 / (bm + bn) as f64 / 64.0).min(4.0 / 3.0);
                    let pipe = if stages >= 3 { 1.0 } else { 0.85 };
                    let score = wave_eff * pad_eff * ai * pipe * (ctas.min(2) as f64 / 2.0).sqrt();
                    let cand = GemmTile {
                        linear: l.name.clone(), m, n: l.n, k: l.k, bm, bn, bk, stages, warps, warp_n,
                        smem_bytes: smem, ctas_per_sm: ctas, wave_efficiency: wave_eff, score,
                        group_n: if (m as f64) * (l.k as f64) * 2.0 <= t.l2_bytes as f64 * 0.75 { 1 } else { l2_group_n(l.n / bn, slots, bm, bn, l.k, t) },
                    };
                    if best.as_ref().map_or(true, |b| cand.score > b.score) { best = Some(cand); }
                }
            }
        }
    }
    best
}

/// For an activation matrix larger than L2: the most N tiles per L2 group such that one wave's
/// working set, the group's weight tiles plus
/// the A tiles of the `slots` CTAs spread over them, fits in three quarters of L2; when no group
/// fits (a long K), the group with the smallest working set. Computed from the target's SM count
/// and L2 size, never a fixed SM count.
fn l2_group_n(n_tiles: u32, slots: u32, bm: u32, bn: u32, k: u32, t: &Target) -> u32 {
    let budget = t.l2_bytes as f64 * 0.75;
    let set = |g: u32| (g as f64 * bn as f64 + ceil_div(slots, g) as f64 * bm as f64) * k as f64 * 2.0;
    let gs = 1..=n_tiles.max(1);
    gs.clone().filter(|&g| set(g) <= budget).max()
        .unwrap_or_else(|| gs.min_by(|&a, &b| set(a).total_cmp(&set(b))).unwrap_or(1))
}

fn plan_attn(m: &ModelSpec, t: &Target, ctx: u32) -> AttnPlan {
    let warps = 8;
    let group = m.gqa_group();
    let want_blocks = 2 * t.sm_count;
    // Each split should still own a meaningful chunk of the sequence.
    let max_splits = (ctx / 256).max(1);
    let splits = ceil_div(want_blocks, m.kv_heads).clamp(1, max_splits);
    // smem: per warp, per group-head: running max, sum, and head_dim accumulators (fp32)
    let smem = warps * group * (m.head_dim + 2) * 4;
    AttnPlan {
        head_dim: m.head_dim, heads: m.heads, kv_heads: m.kv_heads, group, warps, splits,
        grid: [m.kv_heads, splits], smem_bytes: smem, ref_ctx: ctx,
    }
}

/// The prefill attention tile with the most resident warps per SM, then the largest K/V reuse
/// (block_m x block_n / (block_m + block_n)), then the deeper pipeline; every candidate fits the
/// per-block shared memory, threads and the estimated registers.
fn plan_prefill_attn(m: &ModelSpec, t: &Target, tokens: u32) -> Option<PrefillAttnPlan> {
    let hd = m.head_dim;
    if !hd.is_multiple_of(16) || !m.heads.is_multiple_of(m.kv_heads) { return None; }
    let lds = hd + GEMM_ROW_PAD;
    let mut best: Option<(PrefillAttnPlan, (u32, u32, u32))> = None;
    for &bm in &[64u32, 128] {
        for &bn in &[32u32, 64, 128] {
            for &stages in &[2u32, 3] {
                // The Q tile and the K/V stages share one region; then one int per head dimension
                // (the first key whose V value there isn't finite, for the guard).
                let smem = (bm * lds).max(2 * stages * bn * lds) * 2 + hd * 4;
                let warps = bm / 16;
                let threads = warps * t.warp_size;
                let regs = prefill_attn_regs(hd, bn);
                if smem > t.smem_per_block_optin || threads > t.max_threads_per_block || regs > 255 { continue; }
                let ctas = (t.smem_per_sm / smem).min(t.max_threads_per_sm / threads).min(t.regs_per_sm / (threads * regs));
                if ctas == 0 { continue; }
                let key = (ctas * warps, bm * bn / (bm + bn), stages);
                if best.as_ref().is_none_or(|(_, k)| key > *k) {
                    best = Some((PrefillAttnPlan {
                        head_dim: hd, block_m: bm, block_n: bn, stages, warps, smem_bytes: smem, ctas_per_sm: ctas,
                        grid: [m.heads, tokens.div_ceil(bm)], prompt_tokens: tokens,
                    }, key));
                }
            }
        }
    }
    best.map(|b| b.0)
}

fn plan_norm(hidden: u32, t: &Target) -> NormPlan {
    let vecs = hidden / 8;
    let mut threads = 32;
    let mut th = t.max_threads_per_block;
    while th >= 32 {
        if vecs % th == 0 { threads = th; break; }
        th -= 32;
    }
    NormPlan { hidden, threads, iters: vecs / threads }
}

pub fn build(m: &ModelSpec, t: &Target, o: &PlanOpts) -> Plan {
    build_stored(m, t, o, Bf16Storage::Checkpoint).expect("checkpoint storage plans every model `build` plans")
}

/// An eligible linear no 12-bit kernel takes. Under `bf12` planning fails, naming `subject` and
/// `reason`, and when `checkpoint` storage would plan it (`fixed_by_checkpoint`) says to run with
/// that; under `auto` the linear keeps its stored form and the returned note says why.
fn refuse(storage: Bf16Storage, subject: &str, reason: &str, fixed_by_checkpoint: bool) -> anyhow::Result<String> {
    match storage {
        Bf16Storage::Auto => Ok(format!("{subject} keeps its stored form: {reason}")),
        _ if fixed_by_checkpoint => anyhow::bail!("{subject} cannot be planned with BF16 storage {}: {reason}; run with {}", storage.name(), crate::bf12::FALLBACK),
        _ => anyhow::bail!("{subject} cannot be planned with BF16 storage {}: {reason}", storage.name()),
    }
}

/// Whether `storage` packs `lm` (the output head) into the 12-bit form, and when the head keeps
/// its stored form under `bf12` or `auto`, why. Under `bf12` it fails when the head is eligible but
/// its width has no 12-bit layout or its activation does not fit a block's shared memory; under
/// `auto` that head keeps its stored form (`refuse`).
fn packs_head(m: &ModelSpec, lm: &Linear, t: &Target, storage: Bf16Storage) -> anyhow::Result<(bool, Option<String>)> {
    if storage == Bf16Storage::Checkpoint {
        return Ok((false, None));
    }
    let kept = if m.hybrid.is_none() {
        "this model has no eligible linear (only lm_head and the HyperConnection down linears of a hybrid model are)".to_string()
    } else if m.tie_embeddings {
        "lm_head is tied to the embedding, whose rows the embedding gather reads as BF16, so it keeps its stored form".to_string()
    } else if lm.format != WeightFormat::Bf16 {
        format!("lm_head is {:?}, not BF16, so it keeps its stored form", lm.format)
    } else {
        // The 12-bit GEMV stages the activation like the BF16 GEMV: a width that does not fit a
        // block has no kernel, and a packed linear never falls back to another one.
        // A width with no 12-bit layout is the 12-bit form's limit (checkpoint storage plans it);
        // the staging limit is the BF16 GEMV's as well, so checkpoint storage is no remedy for it.
        let refusal = crate::bf12::check_width(lm.k as usize).err().map(|e| (format!("{e:#}"), true)).or_else(|| {
            let staged = plan_gemv(lm, t).smem_bytes;
            (staged > t.smem_per_block_optin).then(|| (format!(
                "its GEMV stages {staged} B of activations in shared memory, above the {} B a block may use on {}", t.smem_per_block_optin, t.name), false))
        });
        match refusal {
            None => return Ok((true, None)),
            Some((reason, fixed)) => refuse(storage, &format!("lm_head (K = {})", lm.k), &reason, fixed)?,
        }
    };
    Ok((false, Some(kept)))
}

/// The HyperConnection down linears `storage` packs into the 12-bit form (by thread, for the
/// 12-bit down kernel): each BF16 `hc_down_inject` / `hc_down_final` that gets the down kernel;
/// and, under `auto`, a note for each one that keeps its stored form. One gets no 12-bit kernel
/// when the mixer's stream count is not the 4 the by-thread layout holds, its width has no
/// by-thread layout, or its shape gets no down kernel (hidden not a multiple of 256 or above
/// 8192, more injection rows than streams); under `bf12` that fails planning, naming the linear.
fn packs_down(m: &ModelSpec, ls: &[Linear], t: &Target, storage: Bf16Storage) -> anyhow::Result<(Vec<String>, Vec<String>)> {
    let Some(h) = m.hybrid.as_ref().filter(|_| storage != Bf16Storage::Checkpoint) else { return Ok((vec![], vec![])) };
    let (mut packed, mut kept) = (vec![], vec![]);
    for l in ls.iter().filter(|l| matches!(l.name.as_str(), "hc_down_inject" | "hc_down_final") && l.format == WeightFormat::Bf16) {
        let refusal = if h.hc.streams as usize != crate::bf12::THREAD_CHUNKS {
            Some((l.name.clone(), format!("the 12-bit down kernel reads a mixer of {} streams, this one has {}", crate::bf12::THREAD_CHUNKS, h.hc.streams)))
        } else if let Err(e) = crate::bf12::Layout::ByThread.check(l.k as usize) {
            Some((format!("{} (K = {})", l.name, l.k), format!("{e:#}")))
        } else if plan_gemv_hc(l, m, t).is_none() {
            // The 12-bit kernel has the BF16 down kernel's launch shape: a linear that gets no
            // down kernel would be packed for a kernel that cannot run, so it is never packed.
            Some((l.name.clone(), format!(
                "the 12-bit down kernel runs hidden / 8 threads per row, so it needs hidden a multiple of 256 and at most 8192 and at most {} injection rows; this mixer has hidden {} and {} injection rows",
                h.hc.streams, m.hidden, l.n.saturating_sub(h.hc.lowrank))))
        } else {
            None
        };
        match refusal {
            None => packed.push(l.name.clone()),
            Some((subject, reason)) => kept.push(refuse(storage, &subject, &reason, true)?),
        }
    }
    Ok((packed, kept))
}

impl Plan {
    /// This plan with the mixers' combine and down product in two kernels, which round where decode
    /// does. Slower than the default, `hc_prefill_combine_down`: a reference to compare it with.
    pub fn with_hc_exact(mut self) -> anyhow::Result<Plan> {
        let Some(x) = &mut self.hc_prefill else {
            let why = self.notes.iter().find(|n| n.starts_with("no mixer prefill plan"));
            anyhow::bail!("the exact mixer needs a mixer prefill plan: {}", why.map_or("this model has no HyperConnection mixers", |n| n));
        };
        if x.one_pass {
            x.down.smem_bytes = x.exact_down_smem();
            (x.one_pass, x.exact_too) = (false, false);
        }
        Ok(self)
    }

    /// This plan with a 4-bit copy of `lm_head` for draft kernels ([`DRAFT_HEAD`]): its GEMV at one
    /// row and at each of `widths` (2..=8). The drafts it scores are checked by the full `lm_head`,
    /// whose plan stays as it is, so the copy's quantization error never reaches an emitted token.
    /// The copy is resident memory, not bytes a plain decode step reads.
    pub fn with_draft_head(mut self, widths: &[u32]) -> anyhow::Result<Plan> {
        let (m, t) = (&self.model, &self.target);
        anyhow::ensure!(self.draft_head().is_none(), "this plan already has a 4-bit draft head");
        let Some(h) = &m.hybrid else { anyhow::bail!("the 4-bit draft head is planned for hybrid models only; {} is not one", m.arch) };
        anyhow::ensure!(!m.tie_embeddings, "the 4-bit draft head copies an untied lm_head; {} ties it to the embedding", m.arch);
        let stored = Formats::new(m).head();
        anyhow::ensure!(stored == WeightFormat::Bf16, "the 4-bit draft head is quantized from a BF16 lm_head; the checkpoint stores {stored:?}");
        let l = Linear { name: DRAFT_HEAD.into(), n: m.vocab, k: m.hidden, copies: 1, active: 1, format: WeightFormat::Nvfp4WeightOnly, per_token: 1 };
        anyhow::ensure!(fp4_tiles(&l), "the 4-bit draft head needs N a multiple of {FP4_TILE_N} and K of {FP4_TILE_K}; lm_head is {} x {}", l.n, l.k);
        let one = plan_gemv_fp4(&l, m, t);
        for rows in verify_widths(widths)? {
            self.gemv_widths.extend(plan_gemv_width(&one, rows, t, &mut self.notes));
        }
        // In width order, the copy after the other linears of its width.
        self.gemv_widths.sort_by_key(|g| g.rows);
        self.gemv.push(one);

        let (bytes, gib) = (l.bytes_one(), (1u64 << 30) as f64);
        let b = &mut self.budget;
        let usable = t.usable_mem_gib * gib;
        // The state that does not grow with the context, as `build_stored` counted it.
        let per_position = hybrid_kv_bytes_per_token(m, h);
        let fixed = b.kv_gib_at_ctx * gib - per_position * b.ctx as f64;
        b.weight_gib += bytes / gib;
        b.fits = (b.weight_gib + b.kv_gib_at_ctx) * gib <= usable;
        b.max_ctx_that_fits = ((usable - b.weight_gib * gib - fixed).max(0.0) / per_position) as u64;
        self.notes.push(format!("draft head: a 4-bit copy of lm_head for draft kernels, {:.1} MB resident; no plain decode step reads it", bytes / 1e6));
        Ok(self)
    }

    /// This plan for rounds of `drafts` drafts from a separate block drafter ([`crate::drafter`]): the round's
    /// kernels are generated without the MTP layer's. The plan must have the verify width `drafts` + 1.
    pub fn with_block_drafter(mut self, drafts: u32) -> anyhow::Result<Plan> {
        anyhow::ensure!(self.mtp.is_none(), "a plan drafts with its MTP layer or with a separate drafter, not both");
        anyhow::ensure!((1..MAX_VERIFY_ROWS).contains(&drafts), "{drafts} drafts per round is outside 1..{}", MAX_VERIFY_ROWS - 1);
        anyhow::ensure!(self.model.hybrid.is_some(), "speculative rounds are generated for hybrid models only; {} is not one", self.model.arch);
        anyhow::ensure!(self.verify_rows.contains(&(drafts + 1)), "a round of {drafts} drafts needs the verify width {}, and the plan has {:?}", drafts + 1, self.verify_rows);
        self.block_drafts = Some(drafts);
        Ok(self)
    }

    /// This plan for rounds that each verify one of `counts` drafts of a separate block drafter ([`Plan::with_block_drafter`]
    /// with the largest), over one set of buffers. The plan must have every count's verify width.
    pub fn with_draft_counts(self, counts: &[u32]) -> anyhow::Result<Plan> {
        anyhow::ensure!(counts.len() > 1 && counts.is_sorted_by(|a, b| a < b), "the draft counts to choose from are two or more in rising order, not {counts:?}");
        let mut plan = self;
        for &drafts in counts {
            plan = plan.with_block_drafter(drafts)?;
        }
        plan.draft_counts = counts.to_vec();
        Ok(plan)
    }

    /// The rows that a verify pass of `rows` rows keeps its buffers for: the widest pass's when rounds of several counts share them.
    pub fn buffer_rows(&self, rows: u32) -> u32 {
        self.draft_counts.last().map_or(rows, |most| most + 1)
    }

    /// The most drafts a speculative round verifies, from the MTP layer or a separate drafter.
    pub fn round_drafts(&self) -> Option<u32> {
        self.mtp.as_ref().map(|m| m.drafts).or(self.block_drafts)
    }

    /// The 4-bit copy of `lm_head` at one row ([`Plan::with_draft_head`]).
    pub fn draft_head(&self) -> Option<&GemvPlan> {
        self.gemv.iter().find(|g| g.linear == DRAFT_HEAD)
    }
}

/// The linear name of the 4-bit copy of `lm_head` that only draft kernels read.
pub const DRAFT_HEAD: &str = "lm_head_draft";

/// `build` with BF16 storage chosen (`Bf16Storage`). `Checkpoint` gives `build`'s plan and never
/// fails.
pub fn build_stored(m: &ModelSpec, t: &Target, o: &PlanOpts, storage: Bf16Storage) -> anyhow::Result<Plan> {
    let mut notes = vec![];
    let formats = Formats::new(m);
    let ls = match &m.hybrid {
        Some(h) => hybrid_linears_noted(m, h, &formats, &mut notes),
        None => linears(m),
    };
    // The head and the embedding at their own formats (BF16 unless a format map quantizes them; a
    // tied head is the embedding, codex-review of #17).
    let lm = Linear { name: "lm_head".into(), n: m.vocab, k: m.hidden, copies: 1, active: 1, format: formats.head(), per_token: 1 };
    let emb = m.vocab as f64 * m.hidden as f64 * formats.embed().bytes_per_elem();
    let (packed_head, head_kept) = packs_head(m, &lm, t, storage)?;
    let (packed_down, down_kept) = packs_down(m, &ls, t, storage)?;
    let name = storage.name();
    // `auto` leaves the plan of a model with no hybrid mixer as it was: nothing in one is eligible.
    if storage == Bf16Storage::Bf12 || (storage == Bf16Storage::Auto && m.hybrid.is_some()) {
        let packed: Vec<&str> = packed_head.then_some("lm_head").into_iter().chain(packed_down.iter().map(String::as_str)).collect();
        let mut kept: Vec<String> = head_kept.into_iter().chain(down_kept).collect();
        if packed.is_empty() {
            match kept.last_mut() {
                Some(k) => k.push_str("; nothing is packed"),
                None => kept.push("nothing is packed".into()),
            }
        }
        notes.extend(kept.iter().map(|k| format!("BF16 storage {name}: {k}")));
        if !packed.is_empty() {
            notes.push(format!("BF16 storage {name}: packed in the lossless 12-bit form: {}", packed.join(", ")));
        }
    }
    let is_down = |name: &str| packed_down.iter().any(|d| d == name);
    let down_linears = || ls.iter().filter(|l| is_down(&l.name));
    let (head_n, head_k) = (lm.n as usize, lm.k as usize);
    let usable = t.usable_mem_gib * (1u64 << 30) as f64;
    let mut ops: Vec<OpClass> = vec![];
    if m.hybrid.is_some() {
        ops = ls.iter().map(|l| linear_op(l, group_of(&l.name))).collect();
        let mut head = linear_op(&lm, "lm_head");
        if packed_head {
            // The 12-bit GEMV reads the packed rows and the row table (kernel-planning "A packed
            // linear is budgeted at its packed bytes").
            head.bytes_per_token = crate::bf12::decode_bytes(head_n, head_k) as f64;
            head.shape += " (12-bit rows)";
            notes.push(format!("BF16 storage {name}: lm_head is stored in the lossless 12-bit form and reads {:.1} MB per token in place of {:.1} MB ({:.1} MB resident with its escape table)",
                head.bytes_per_token / 1e6, lm.bytes_one() / 1e6, crate::bf12::resident_bytes(head_n, head_k) as f64 / 1e6));
        }
        ops.push(head);
        if !packed_down.is_empty() {
            // The 12-bit down kernel reads the packed rows and each row's base (kernel-planning "A
            // packed HyperConnection down linear is budgeted at its packed bytes").
            for (o, l) in ops.iter_mut().filter_map(|o| down_linears().find(|l| l.name == o.name).map(|l| (o, l))) {
                o.bytes_per_token = crate::bf12::decode_bytes(l.n as usize, l.k as usize) as f64 * l.per_token as f64;
                o.shape += " (12-bit rows)";
            }
            let bf16: f64 = down_linears().map(|l| l.bytes_one() * l.per_token as f64).sum();
            let packed: f64 = down_linears().map(|l| crate::bf12::decode_bytes(l.n as usize, l.k as usize) as f64 * l.per_token as f64).sum();
            notes.push(format!("BF16 storage {name}: the HyperConnection down linears are stored in the lossless 12-bit form and read {:.1} MB per token in place of {:.1} MB",
                packed / 1e6, bf16 / 1e6));
        }
        // A HyperConnection down kernel also combines and normalizes the residual state: it reads
        // and writes the 4-stream BF16 state (counted here as 4 bytes per residual element).
        if let Some(h) = &m.hybrid {
            let res = (h.hc.streams * m.hidden) as f64;
            for o in ops.iter_mut().filter(|o| o.name.starts_with("hc_down")) {
                o.bytes_per_token += res * 4.0 * o.per_token as f64;
            }
        }
    }

    let (weight_bytes, fixed_state, kv_per_token, ctx_bytes, decode_ctx_free) = match &m.hybrid {
        None => {
            let total: f64 = ls.iter().map(|l| l.bytes_one() * l.copies as f64 * l.per_token as f64).sum();
            let active: f64 = ls.iter().map(|l| l.bytes_one() * l.active as f64 * l.per_token as f64).sum();
            let head = if m.tie_embeddings { 0.0 } else { emb };
            // decode reads active weights, lm_head (the embedding when tied) and the whole KV cache
            let kvt = m.kv_bytes_per_token() as f64;
            (total + emb + head, 0.0, kvt, kvt * o.ctx as f64, active + emb)
        }
        Some(h) => {
            ops.extend(hybrid_other_ops(m, h, &formats));
            let linear_total: f64 = ls.iter().chain(std::iter::once(&lm)).map(|l| l.bytes_one() * l.copies as f64 * l.per_token as f64).sum();
            let table = formats.ple_table();
            let ple_table = h.ple.table_rows() as f64 * h.ple.head_dim() as f64 * table.bytes_per_elem();
            let small: f64 = hybrid_param_bytes(m, h).iter().map(|(_, b)| b).sum();
            // A tied lm_head is the embedding matrix itself; count it once.
            let lm_resident = if m.tie_embeddings { lm.bytes_one() } else { 0.0 };
            // A packed head is resident as its three 12-bit buffers, not its BF16 bytes. A packed down
            // linear is two matrices as loaded (the low-rank down rows and the injection rows), each
            // with its own three buffers, so its row tables close twice.
            let down_resident = |l: &Linear| {
                let lowrank = h.hc.lowrank.min(l.n);
                [lowrank, l.n - lowrank].iter().filter(|&&n| n > 0).map(|&n| crate::bf12::resident_bytes(n as usize, l.k as usize)).sum::<u64>() as f64
            };
            let packed_saving = if packed_head { lm.bytes_one() - crate::bf12::resident_bytes(head_n, head_k) as f64 } else { 0.0 }
                + down_linears().map(|l| (l.bytes_one() - down_resident(l)) * l.per_token as f64).sum::<f64>();
            let weights = linear_total - lm_resident - packed_saving + emb + ple_table + mtp_weight_bytes(m, h, &formats) + small;
            let fixed = h.count(LayerKind::LinearAttention) as f64 * (h.gdn.state_bytes() + h.gdn.conv_state_bytes()) as f64;
            let decode: f64 = ops.iter().map(|o| o.bytes_per_token).sum();
            notes.push(format!("schedule: {} Gated DeltaNet + {} sparse-attention layers, {} HyperConnection mixers per token, PLE at layer(s) {:?}, {} MTP layer(s)",
                h.count(LayerKind::LinearAttention), h.count(LayerKind::FullAttention), h.hc_mixers(), h.ple.layer_ids, h.mtp_layers));
            notes.push(format!("PLE table {:.1} GB counts as resident; kept on disk the weights are {:.1} GB", ple_table / 1e9, (weights - ple_table) / 1e9));
            notes.push("KV cache is planned as FP8 (the checkpoint sets no kv_cache_quant_algo); indexer keys are bf16, as b12x's QSA contract requires".into());
            notes.push(format!("decode budget excludes the MTP draft layers ({:.2} GB resident); speculative steps are planned with the inference-engine change", mtp_weight_bytes(m, h, &formats) / 1e9));
            if let Some(e) = &m.moe {
                notes.push(format!("router: softmax top-{} of {} experts{} (vLLM's FusedMoE defaults; norm_topk_prob is not in this config)", e.experts_per_tok, e.num_experts,
                    if e.norm_topk_prob { ", weights renormalized over the selection" } else { "" }));
            }
            let unused = formats.unused();
            if !unused.is_empty() {
                notes.push(format!("{} quantized_layers entr{} not used by the plan (no module of this model at that path): {}",
                    unused.len(), if unused.len() == 1 { "y is" } else { "ies are" }, unused.join(", ")));
            }
            (weights, fixed, hybrid_kv_bytes_per_token(m, h), hybrid_ctx_bytes(m, h, o.ctx), decode)
        }
    };
    let kv = kv_per_token * o.ctx as f64 + fixed_state;
    let max_ctx = ((usable - weight_bytes - fixed_state).max(0.0) / kv_per_token) as u64;
    let decode_bytes = decode_ctx_free + ctx_bytes;
    let tok_s = t.dram_bw_effective_gbs * 1e9 / decode_bytes;

    if m.hybrid.is_none() {
        if m.head_dim % 32 != 0 { notes.push(format!("head_dim {} not a multiple of 32; attention kernel needs a padded path", m.head_dim)); }
        if m.qk_norm { notes.push(QK_NORM_NOTE.into()); }
        if m.qkv_bias { notes.push(QKV_BIAS_NOTE.into()); }
        if matches!(m.weights, WeightFormat::Nvfp4) {
            notes.push("NVFP4 weights: decode GEMV dequantizes in registers (W4A16-style); prefill should use mma.sync kind::mxf4nvf4 with on-the-fly activation quantization to actually use FP4 tensor cores".into());
        }
    }
    if m.hidden % 8 != 0 { notes.push("hidden not a multiple of 8; vectorized 16B loads disabled".into()); }
    if weight_bytes + kv > usable { notes.push("model + KV at requested ctx exceeds one Spark; plan tensor/pipeline parallel over ConnectX-7".into()); }

    let gemv_of = |l: &Linear| if fp4_tiles(l) { plan_gemv_fp4(l, m, t) } else if mx8_rows(l) { plan_gemv_mx8(l, t) } else { plan_gemv_hc(l, m, t).unwrap_or_else(|| plan_gemv(l, t)) };
    let mut gemv: Vec<GemvPlan> = ls.iter().map(gemv_of).collect();
    gemv.push(gemv_of(&lm));
    if packed_head {
        // The BF16 plan's grid, warps per block and rows per warp, reading the packed bytes.
        let head = gemv.last_mut().expect("just pushed");
        head.bf12 = true;
        head.est_us = crate::bf12::decode_bytes(head_n, head_k) as f64 / (t.dram_bw_effective_gbs * 1e3);
    }
    for g in gemv.iter_mut().filter(|g| is_down(&g.linear)) {
        // The down kernel's grid and threads, reading the packed bytes.
        g.bf12 = true;
        g.est_us = crate::bf12::decode_bytes(g.n as usize, g.k as usize) as f64 / (t.dram_bw_effective_gbs * 1e3);
    }
    // Speculation verifies drafts + 1 rows (design D9).
    let mtp_drafts = match o.mtp {
        None => None,
        Some(k) if !(1..=MAX_MTP_DRAFTS).contains(&k) => anyhow::bail!("--mtp {k} is outside 1..{MAX_MTP_DRAFTS}: the drafts per speculative round"),
        Some(_) if m.hybrid.as_ref().is_none_or(|h| h.mtp_layers == 0) => anyhow::bail!("{} has no MTP layer, so it cannot draft with --mtp", m.arch),
        Some(k) => Some(k),
    };
    let verify_rows = verify_widths(&o.verify_rows.iter().copied().chain(mtp_drafts.map(|k| k + 1)).collect::<Vec<_>>())?;
    let mut gemv_widths = vec![];
    for &rows in &verify_rows {
        for g in &gemv {
            let Some(w) = plan_gemv_width(g, rows, t, &mut notes) else { continue };
            if w.smem_bytes > t.smem_per_block_optin {
                notes.push(format!("gemv_{}_m{rows} stages {} B of activations ({rows} rows of K = {}), above the {} B a block may use; it stays planned",
                    w.linear, w.smem_bytes, w.k, t.smem_per_block_optin));
            }
            gemv_widths.push(w);
        }
    }
    let moe_router = plan_moe_router(m, &ls, t, &mut notes);
    let moe_router_widths: Vec<MoeRouterWidth> = moe_router.as_ref()
        .map(|r| verify_rows.iter().filter_map(|&rows| plan_moe_router_width(r, rows, t, &mut notes)).collect()).unwrap_or_default();
    let moe_layer = plan_moe_layer(m, &ls, &gemv, moe_router.as_ref(), t, &mut notes);
    let moe_mixed_widths: Vec<MoeMixedWidth> = moe_layer.as_ref().filter(|l| l.path == MoePath::MixedFused)
        .map(|l| moe_router_widths.iter().filter_map(|w| plan_moe_mixed_width(l, w, t, &mut notes)).collect()).unwrap_or_default();
    let moe_prefill = plan_moe_prefill(m, &ls, o.prefill_tokens, t, &mut notes);
    let mx8_gemm: Vec<Mx8GemmPlan> = ls.iter().filter_map(|l| plan_gemm_mx8(l, o.prefill_tokens, t)).collect();
    let moe_layer_prefill = plan_moe_prefill_layer(m, &ls, moe_prefill.as_ref(), &mx8_gemm, t, &mut notes);
    let input_prefill = plan_input_prefill(m, &ls, o.prefill_tokens, t, &mut notes);
    let mut hc_prefill = plan_hc_prefill(m, o.prefill_tokens, gemv.iter().any(|g| g.bf12 && is_down(&g.linear)),
        mx8_gemm.iter().any(|g| reads_mixer(&g.linear)), t, &mut notes);
    let gdn = m.hybrid.as_ref().and_then(|h| plan_gdn(m, h, &gemv, t));
    let gdn_widths: Vec<GdnWidth> = gdn.iter().flat_map(|d| verify_rows.iter().map(|&rows| plan_gdn_width(d, rows))).collect();
    if gdn.is_some() {
        // The conv1d runs in the epilogue of the fused input projection, and the gated RMSNorm at
        // the end of the recurrence: their op classes fold into those with the same bytes.
        for (from, into) in [("gdn_conv1d", "gdn_in_proj"), ("gdn_gated_norm", "gdn_recurrence")] {
            if let Some(i) = ops.iter().position(|o| o.name == from) {
                let b = ops.remove(i).bytes_per_token;
                if let Some(o) = ops.iter_mut().find(|o| o.name == into) { o.bytes_per_token += b; }
            }
        }
    }
    if let Some(h) = &m.hybrid {
        let names = |f: &dyn Fn(&GemvPlan) -> bool| -> Vec<String> { gemv.iter().filter(|g| f(g)).map(|g| format!("gemv_{}", g.linear)).collect() };
        let (fp4, mx8, hc) = (names(&|g| g.fp4.is_some()), names(&|g| g.mxfp8 && g.smem_bytes <= t.smem_per_block_optin && !(gdn.is_some() && g.linear == "gdn_in_proj")), names(&|g| g.hc.is_some()));
        let mut generated = vec![];
        if !fp4.is_empty() { generated.push(format!("the NVFP4 GEMVs {}", fp4.join(", "))); }
        if !mx8.is_empty() { generated.push(format!("the MXFP8 GEMVs {}", mx8.join(", "))); }
        if moe_router.is_some() {
            generated.push(match moe_layer.as_ref().map(|l| l.path) {
                Some(MoePath::Composed) => "the MoE kernels moe_router, silu_mul, moe_combine".into(),
                Some(MoePath::MixedFused) => "the MoE kernels moe_router, moe_mixed_gate_up, moe_mixed_down".into(),
                _ => "the MoE router moe_router".into(),
            });
        }
        if plan_qsa_indexer(m, h, t).is_some() { generated.push("the QSA indexer kernels qsa_index_prep, qsa_index_select".into()); }
        if !hc.is_empty() { generated.push(format!("the HyperConnection kernels {}", hc.join(", "))); }
        if gdn.is_some() { generated.push("the Gated DeltaNet kernels gemv_gdn_in_proj (with the conv1d epilogue), gdn_recurrence".into()); }
        // "A", "A and B", "A, B and C".
        let generated = match generated.split_last() {
            Some((last, rest)) if !rest.is_empty() => vec![format!("{} and {last}", rest.join(", "))],
            _ => generated,
        };
        notes.insert(0, if generated.is_empty() {
            format!("{}: every decode op in this plan is planned, not generated; kernels arrive with the milestone M2 tickets, and `emit`/`verify` produce no kernels for this model yet", m.arch)
        } else {
            format!("{}: {} are generated; see `emit` for the full runtime kernel manifest and ops still planned, not generated", m.arch, generated.join(" and "))
        });
    }
    for g in gemv.iter().filter(|g| g.fp4.is_none() && g.smem_bytes > t.smem_per_block_optin) {
        notes.push(format!("gemv {} (K={}) needs {} B of shared memory for its activation vector, above the {} B per-block limit; it is not generated until a non-staged GEMV variant exists", g.linear, g.k, g.smem_bytes, t.smem_per_block_optin));
    }
    if let Some(h) = &m.hybrid {
        let q = &h.qsa;
        let (smem, limit) = (qsa_select_smem_bytes(q.indexer_heads, q.indexer_head_dim, q.budget / q.compress_ratio.max(1)), u128::from(STATIC_SMEM_LIMIT.min(t.smem_per_block_optin)));
        if smem > limit {
            notes.push(format!("qsa_index_select needs {smem} B of static shared memory, above the {limit} B per-block limit; the QSA indexer stays planned"));
        }
    }
    let qsa_prefill = plan_qsa_prefill(m, &mx8_gemm, o.prefill_tokens, t, &mut notes);
    let has_mx8 = |l: &Linear| mx8_gemm.iter().any(|g| g.linear == l.name);
    for l in ls.iter().filter(|l| mx8_rows(l) && !has_mx8(l)) {
        notes.push(format!("MXFP8 prefill GEMM for {} is not planned: it needs K a multiple of {MX8_SCALE_WORD_K} and N of 8 (K={}, N={}), and a tile within {}'s limits", l.name, l.k, l.n, t.name));
    }
    let gdn_prefill = plan_gdn_prefill(m, gdn.as_ref(), &mx8_gemm, o.prefill_tokens, t, &mut notes);
    let mut gemm = vec![];
    if m.hybrid.is_some() {
        notes.push("prefill for this model is not wired yet: its MXFP8 linears and routed experts have prefill GEMMs, its BF16 linears do not".into());
    } else {
        gemm = plan_gemms(ls.iter().filter(|l| l.copies == 1 && !has_mx8(l)), o.prefill_tokens, t, &mut notes);
        // Prefill needs logits for the last prompt position only: that is the decode GEMV, not a
        // prompt-by-vocabulary GEMM.
        notes.push(format!("prefill: lm_head runs once, for the last prompt position, with gemv_lm_head (a {}x{} GEMM is not planned)", o.prefill_tokens, lm.n));
        if let Some(e) = &m.moe {
            // Average tokens per expert during prefill drives the grouped-GEMM tile choice.
            let per_expert = (o.prefill_tokens as u64 * e.experts_per_tok as u64 / e.num_experts as u64).max(1) as u32;
            let grouped = ls.iter().filter(|l| l.copies > 1).count();
            let tiles = plan_gemms(ls.iter().filter(|l| l.copies > 1), per_expert, t, &mut notes);
            notes.push(if tiles.len() == grouped {
                format!("MoE prefill: ~{} tokens/expert at {} prompt tokens -> grouped GEMM tiles chosen for that M", per_expert, o.prefill_tokens)
            } else {
                format!("MoE prefill: ~{} tokens/expert at {} prompt tokens -> {} of {} grouped GEMMs have a tile for that M", per_expert, o.prefill_tokens, tiles.len(), grouped)
            });
            gemm.extend(tiles);
        }
    }
    let mtp = match (mtp_drafts, &m.hybrid) {
        (Some(k), Some(h)) => {
            let mut mtp = plan_mtp(m, h, &formats, k, t, &mut notes)?;
            mtp.prefill = plan_mtp_prefill(&mtp.linears, h.hc.streams, hc_prefill.as_ref(), qsa_prefill.as_ref(), t, &mut notes);
            if let Some(x) = hc_prefill.as_mut().filter(|_| mtp.prefill.is_some()) {
                x.exact_too = x.one_pass;
            }
            Some(mtp)
        }
        _ => None,
    };
    // Sparse attention reads at most the selected positions, so its splits are sized for those.
    let attn_ctx = m.hybrid.as_ref().map_or(o.ctx, |h| o.ctx.min(h.qsa.selected_positions()));

    Ok(Plan {
        target: t.clone(), model: m.clone(), linears: ls, gemv, gemm, mx8_gemm,
        attn: plan_attn(m, t, attn_ctx),
        prefill_attn: if m.hybrid.is_some() { None } else { plan_prefill_attn(m, t, o.prefill_tokens) },
        qsa_indexer: m.hybrid.as_ref().and_then(|h| plan_qsa_indexer(m, h, t)),
        gdn,
        moe_router,
        moe_layer,
        moe_prefill,
        moe_layer_prefill,
        input_prefill,
        hc_prefill,
        qsa_prefill,
        gdn_prefill,
        norm: plan_norm(m.hidden, t),
        budget: Budget {
            weight_gib: weight_bytes / (1u64 << 30) as f64,
            kv_gib_at_ctx: kv / (1u64 << 30) as f64,
            ctx: o.ctx, fits: weight_bytes + kv <= usable, max_ctx_that_fits: max_ctx,
            decode_bytes_per_token_gb: decode_bytes / 1e9,
            decode_bytes_per_token_ctx_free_gb: m.hybrid.as_ref().map(|_| decode_ctx_free / 1e9),
            decode_tok_s_ceiling: tok_s,
        },
        ops,
        verify_rows,
        gemv_widths,
        moe_router_widths,
        gdn_widths,
        moe_mixed_widths,
        mtp,
        block_drafts: None,
        draft_counts: vec![],
        notes,
    })
}

/// The decode ceiling (tokens/s) over steps at positions `from..to`, where the step at position p
/// reads p + 1 cache positions: the harmonic mean of each step's ceiling, which is what the mean
/// time of those steps measures. Panics on an empty span.
pub fn decode_ceiling_over(m: &ModelSpec, t: &Target, prefill_tokens: u32, from: usize, to: usize) -> f64 {
    assert!(from < to, "an empty span of positions {from}..{to}");
    let secs: f64 = (from..to).map(|p| 1.0 / build(m, t, &PlanOpts { prefill_tokens, ctx: (p + 1) as u32, verify_rows: vec![], mtp: None }).budget.decode_tok_s_ceiling).sum();
    (to - from) as f64 / secs
}

/// Rows of one MTP prefill launch beside a token-by-token prompt (design D7): its MTP positions run
/// in groups of 8 on the width-8 variants. After prompt chunks they run in blocks ([`MtpPrefillPlan`]).
pub const MTP_PREFILL_ROWS: u32 = 8;

/// Most prompt positions one block of the MTP prefill takes (SHA-1433): it bounds the block's
/// scratch, about 91 KB a position on Flash Next.
pub const MTP_PREFILL_BLOCK: u32 = 2048;

/// The MTP prefill over blocks of prompt positions (SHA-1433): the layer's BF16 products as GEMMs,
/// around the target's mixer and sparse-attention prefill kernels, whose shapes the MTP layer shares.
#[derive(Debug, Clone, Serialize)]
pub struct MtpPrefillPlan {
    /// Most positions one block takes.
    pub tokens: u32,
    /// `gemm_mtp_fc`: `fc_embedding` on a block's embeddings and `fc_hidden` on all of its streams,
    /// both hidden x hidden.
    pub fc: GemmTile,
    /// `gemm_mtp_qsa_in_proj`: the stacked attention input projection.
    pub qsa_in_proj: GemmTile,
}

/// The MTP layer of a speculative plan (design D9, D10): its linears and GEMVs, the widths the
/// catch-up (drafts + 1 rows) and the MTP prefill ([`MTP_PREFILL_ROWS`]) launch at, and its MoE
/// layer. Every name carries the `mtp_` prefix; the GEMV kernels themselves are those of the same
/// class, shape and format, so an MTP class that matches a main-model one reuses its kernel.
#[derive(Debug, Clone, Serialize)]
pub struct MtpPlan {
    pub drafts: u32,
    pub linears: Vec<Linear>,
    pub gemv: Vec<GemvPlan>,
    /// `mtp_fc_hidden` at the residual streams (one token's streams) and 8; every other GEMV at
    /// drafts + 1 and 8. Routed experts have the MoE layer's own widths.
    pub gemv_widths: Vec<GemvPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_router: Option<MoeRouterPlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_layer: Option<MoeLayerPlan>,
    pub moe_router_widths: Vec<MoeRouterWidth>,
    pub moe_mixed_widths: Vec<MoeMixedWidth>,
    /// The MTP layer's decode ops for one draft, with their bytes per draft.
    pub ops: Vec<OpClass>,
    /// Without it, the prefill after prompt chunks runs in groups of [`MTP_PREFILL_ROWS`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill: Option<MtpPrefillPlan>,
}

impl Plan {
    /// The BF16 prefill GEMMs launched by [`crate::prefill::Gemm`]: the main model's, then the MTP
    /// prefill's.
    pub fn bf16_gemms(&self) -> impl Iterator<Item = &GemmTile> {
        self.gemm.iter().chain(self.mtp.iter().filter_map(|m| m.prefill.as_ref()).flat_map(|x| [&x.fc, &x.qsa_in_proj]))
    }

    /// The decode GEMVs at M = 1: the main model's, then the MTP layer's when it is planned.
    pub fn decode_gemvs(&self) -> impl Iterator<Item = &GemvPlan> {
        self.gemv.iter().chain(self.mtp.iter().flat_map(|m| &m.gemv))
    }

    /// The width routers codegen emits: the target's (`moe_router_widths`), then the MTP layer's
    /// at widths the target lacks (the MTP prefill's 8 rows). The MTP layer runs the target's router
    /// kernel at each width, so one kernel serves both.
    pub fn router_widths(&self) -> Vec<MoeRouterWidth> {
        let mut all = self.moe_router_widths.clone();
        for w in self.mtp.iter().flat_map(|m| &m.moe_router_widths) {
            if !all.iter().any(|a| a.rows == w.rows) {
                all.push(w.clone());
            }
        }
        all
    }

    /// The decode GEMVs' width variants: the main model's, then the MTP layer's when it is planned.
    pub fn decode_gemv_widths(&self) -> impl Iterator<Item = &GemvPlan> {
        self.gemv_widths.iter().chain(self.mtp.iter().flat_map(|m| &m.gemv_widths))
    }
}

/// The MTP plan of `h`'s one MTP layer at `drafts` drafts per round. Refuses an MTP layer whose
/// formats the decode kernels don't cover: BF16 or MXFP8 dense projections (one format for the
/// stacked attention input), NVFP4 routed experts (W4A4 or weight-only) and a BF16 router.
fn plan_mtp(m: &ModelSpec, h: &Hybrid, f: &Formats, drafts: u32, t: &Target, notes: &mut Vec<String>) -> anyhow::Result<MtpPlan> {
    use anyhow::Context;
    anyhow::ensure!(h.mtp_layers == 1, "{} has {} MTP layers; speculation drafts with exactly one", m.arch, h.mtp_layers);
    let e = m.moe.as_ref().context("the MTP layer is an MoE layer, but the model has no MoE block")?;
    let (q, hd) = (&h.qsa, m.hidden);
    let res = h.hc.streams * hd;
    let at = |rel: &str| f.mtp(0, rel);
    let dense = |name: &str, fmt: WeightFormat| -> anyhow::Result<()> {
        anyhow::ensure!(matches!(fmt, WeightFormat::Bf16 | WeightFormat::Mxfp8), "MTP {name} is {fmt:?}; the MTP plan covers BF16 and MXFP8 dense projections");
        Ok(())
    };
    // The attention input projections stack into one GEMV, as the main QSA layers' do.
    let parts = [("q_proj", m.q_dim() * (1 + u32::from(q.output_gate)), "self_attn.q_proj"), ("k_proj", m.kv_dim(), "self_attn.k_proj"),
        ("v_proj", m.kv_dim(), "self_attn.v_proj"), ("index_qk_proj", q.index_qk_dim(), "self_attn.indexer.index_qk_proj")];
    let in_fmt = at(parts[0].2);
    anyhow::ensure!(parts.iter().all(|p| at(p.2) == in_fmt), "the MTP attention projections differ in format; the MTP plan stacks them into one GEMV");
    dense("attention input", in_fmt)?;
    let (gate_fmt, up_fmt) = (at("mlp.shared_expert.gate_proj"), at("mlp.shared_expert.up_proj"));
    anyhow::ensure!(gate_fmt == up_fmt, "the MTP shared expert's gate_proj and up_proj differ in format; F9 reads them as one stacked matrix");
    let experts = f.mtp_group(0, "mlp.experts");
    anyhow::ensure!(matches!(experts, WeightFormat::Nvfp4 | WeightFormat::Nvfp4WeightOnly), "MTP routed experts are {experts:?}; the MTP plan covers NVFP4 experts");
    let mixers = 3;  // the attention and MLP mixers (with injection rows) and the final mixer
    // Bare class names, so the shape planners (HyperConnection kernels by name, the router and the
    // MoE layer by class) apply unchanged; the prefix is added to everything returned.
    let bare = vec![
        lin("fc_embedding", hd, hd, f.mtp_shared("fc_embedding"), 1),
        lin("fc_hidden", hd, hd, f.mtp_shared("fc_hidden"), h.hc.streams),
        lin("qsa_in_proj", parts.iter().map(|p| p.1).sum(), hd, in_fmt, 1),
        lin("qsa_o_proj", hd, m.q_dim(), at("self_attn.o_proj"), 1),
        lin("hc_down_inject", h.hc.lowrank + h.hc.streams, res, WeightFormat::Bf16, mixers - 1),
        lin("hc_down_final", h.hc.lowrank, res, WeightFormat::Bf16, 1),
        lin("hc_up", res, h.hc.lowrank, WeightFormat::Bf16, mixers),
        lin("router", e.num_experts, hd, at("mlp.gate"), 1),
        Linear { name: "expert_gate_up".into(), n: 2 * e.expert_intermediate, k: hd, copies: e.num_experts, active: e.experts_per_tok, format: experts, per_token: 1 },
        Linear { name: "expert_down".into(), n: hd, k: e.expert_intermediate, copies: e.num_experts, active: e.experts_per_tok, format: experts, per_token: 1 },
        lin("shared_gate_up", 2 * e.shared_intermediate, hd, gate_fmt, 1),
        lin("shared_down", hd, e.shared_intermediate, at("mlp.shared_expert.down_proj"), 1),
        lin("shared_expert_gate", 1, hd, at("mlp.shared_expert_gate"), 1),
    ];
    for l in bare.iter().filter(|l| !l.name.starts_with("expert_") && !l.name.starts_with("hc_")) {
        dense(&l.name, l.format)?;
    }
    // The standalone GEMVs (`codegen::MTP_STANDALONE_GEMVS`) are generated for BF16 weights only; an
    // MXFP8 one would plan and then have no kernel, so it is refused here (codex-review fp:dd0dd4ad0355).
    // The router and the shared expert run inside F9, which takes MXFP8.
    for l in bare.iter().filter(|l| ["fc_embedding", "fc_hidden", "qsa_in_proj", "qsa_o_proj"].contains(&l.name.as_str())) {
        anyhow::ensure!(l.format == WeightFormat::Bf16,
            "MTP mtp_{} is {:?}; speculation generates that projection's GEMV for BF16 weights only", l.name, l.format);
    }
    let gemv_of = |l: &Linear| if fp4_tiles(l) { plan_gemv_fp4(l, m, t) } else if mx8_rows(l) { plan_gemv_mx8(l, t) } else { plan_gemv_hc(l, m, t).unwrap_or_else(|| plan_gemv(l, t)) };
    let bare_gemv: Vec<GemvPlan> = bare.iter().map(gemv_of).collect();
    let mut own = vec![];
    let moe_router = plan_moe_router(m, &bare, t, &mut own);
    anyhow::ensure!(moe_router.is_some(), "the MTP router has no plan: {}", own.join("; "));
    let moe_layer = plan_moe_layer(m, &bare, &bare_gemv, moe_router.as_ref(), t, &mut own);
    anyhow::ensure!(moe_layer.as_ref().is_some_and(|l| l.path == MoePath::MixedFused), "the MTP MoE layer has no F9 plan: {}", own.join("; "));
    let widths = |name: &str| -> Vec<u32> {
        let mut w = if name == "fc_hidden" { vec![h.hc.streams, MTP_PREFILL_ROWS] } else { vec![drafts + 1, MTP_PREFILL_ROWS] };
        w.sort_unstable();
        w.dedup();
        w
    };
    let mut bare_widths = vec![];
    for g in &bare_gemv {
        for rows in widths(&g.linear) {
            if let Some(w) = plan_gemv_width(g, rows, t, &mut own) {
                bare_widths.push(w);
            }
        }
    }
    let router = moe_router.as_ref().expect("checked above");
    let moe_router_widths: Vec<MoeRouterWidth> = widths("router").into_iter().filter_map(|rows| plan_moe_router_width(router, rows, t, &mut own)).collect();
    let layer = moe_layer.as_ref().expect("checked above");
    let moe_mixed_widths: Vec<MoeMixedWidth> = moe_router_widths.iter().filter_map(|w| plan_moe_mixed_width(layer, w, t, &mut own)).collect();
    anyhow::ensure!(moe_mixed_widths.len() == widths("router").len(), "the MTP MoE layer lacks a width variant: {}", own.join("; "));
    notes.extend(own.into_iter().map(|n| format!("MTP layer: {n}")));
    let prefixed = |name: &str| format!("mtp_{name}");
    let linears: Vec<Linear> = bare.iter().map(|l| Linear { name: prefixed(&l.name), ..l.clone() }).collect();
    let rename = |g: &GemvPlan| GemvPlan { linear: prefixed(&g.linear), ..g.clone() };
    let ops = linears.iter().map(|l| linear_op(l, "mtp")).collect();
    notes.push(format!("MTP layer: {drafts} drafts per round; catch-up and verify at {} rows, MTP prefill token by token at {MTP_PREFILL_ROWS}; F9 with a {} shared expert",
        drafts + 1, if layer.shared_bf16 { "BF16" } else { "MXFP8" }));
    Ok(MtpPlan {
        drafts, linears,
        gemv: bare_gemv.iter().map(rename).collect(),
        gemv_widths: bare_widths.iter().map(rename).collect(),
        moe_router, moe_layer, moe_router_widths, moe_mixed_widths, ops, prefill: None,
    })
}

/// The MTP layer's block prefill, or None with a note that names what is missing: its two tiles, and
/// the target's mixer and sparse-attention prefill, whose kernels it runs.
fn plan_mtp_prefill(linears: &[Linear], streams: u32, hc: Option<&HcPrefillPlan>, qsa: Option<&QsaPrefillPlan>, t: &Target, notes: &mut Vec<String>) -> Option<MtpPrefillPlan> {
    let mut missing: Vec<String> = vec![];
    if hc.is_none() || qsa.is_none() {
        missing.push("the target's mixers or sparse attention have no prefill plan".into());
    }
    let tokens = MTP_PREFILL_BLOCK.min(hc.map_or(0, |x| x.tokens)).min(qsa.map_or(0, |x| x.tokens));
    let find = |name: &str| linears.iter().find(|l| l.name == name).filter(|l| l.format == WeightFormat::Bf16);
    let mut tile = |name: &str, l: Option<&Linear>, rows: u32| {
        // Only a tile whose BN divides N is generated.
        let tile = l.and_then(|l| plan_gemm_where(&Linear { name: name.into(), ..l.clone() }, rows, t, true));
        if tile.is_none() {
            missing.push(format!("gemm_{name} has no BF16 weights or no legal tile on {}", t.name));
        }
        tile
    };
    let same = find("mtp_fc_embedding").zip(find("mtp_fc_hidden")).filter(|(e, h)| (e.n, e.k) == (h.n, h.k)).map(|(_, h)| h);
    let fc = tile("mtp_fc", same, (tokens * streams).max(1));
    let qsa_in_proj = tile("mtp_qsa_in_proj", find("mtp_qsa_in_proj"), tokens.max(1));
    if let (Some(x), Some(g)) = (qsa, &qsa_in_proj) {
        if g.n != x.projection_width {
            missing.push(format!("its attention input projection has {} rows, the target's kernels read {}", g.n, x.projection_width));
        }
    }
    if !missing.is_empty() {
        notes.push(format!("MTP layer: no block prefill, so after prompt chunks it runs in groups of {MTP_PREFILL_ROWS}: {}", missing.join("; ")));
        return None;
    }
    Some(MtpPrefillPlan { tokens, fc: fc?, qsa_in_proj: qsa_in_proj? })
}

/// The QSA indexer plan of a hybrid model, or None when its shapes are outside what the generated
/// kernels cover: one 128-wide key head, a head of 128, a budget that divides into at most 1,024
/// groups, a partial rotary dimension that is even and fits the head, and a select kernel whose
/// static shared memory fits both the CUDA static limit and the target's per-block limit.
pub fn plan_qsa_indexer(m: &ModelSpec, h: &Hybrid, t: &Target) -> Option<QsaIndexerPlan> {
    let q = &h.qsa;
    let rotary_dim = h.mrope.rotary_dim(m.head_dim);
    let group_budget = q.budget / q.compress_ratio.max(1);
    let ok = q.indexer_kv_heads == 1 && q.indexer_head_dim == 128 && q.indexer_heads >= 1 && q.compress_ratio >= 1
        && q.budget.is_multiple_of(q.compress_ratio) && (1..=1024).contains(&group_budget)
        && rotary_dim.is_multiple_of(2) && (2..=q.indexer_head_dim).contains(&rotary_dim) && m.max_pos >= q.compress_ratio;
    let select_smem_bytes = qsa_select_smem_bytes(q.indexer_heads, q.indexer_head_dim, group_budget);
    let ok = ok && select_smem_bytes <= u128::from(STATIC_SMEM_LIMIT.min(t.smem_per_block_optin));
    ok.then(|| QsaIndexerPlan {
        heads: q.indexer_heads,
        head_dim: q.indexer_head_dim,
        compress_ratio: q.compress_ratio,
        group_budget,
        width: q.selected_positions(),
        rotary_dim,
        max_groups: m.max_pos / q.compress_ratio,
        score_ctas: 2 * t.sm_count,
        threads: 256,
        // At most the 48 KiB limit (checked above), so it fits.
        select_smem_bytes: select_smem_bytes as u32,
    })
}

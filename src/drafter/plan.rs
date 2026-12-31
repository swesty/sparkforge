//! The drafter's kernel plan: its GEMVs at every block size, the prompt context's GEMMs, the block
//! attention's launch and every buffer, each checked against the target GPU's limits.
use super::{BlockShape, DrafterSpec, MAX_BLOCK_ROWS, MAX_DRAFTS};
use crate::bf12;
use crate::config::WeightFormat;
use crate::plan::{ctas_per_sm, plan_gemms, plan_gemv, plan_gemv_width, GemmTile, GemvPlan, Linear, Plan, Staging, DRAFT_HEAD};
use crate::target::Target;
use anyhow::{ensure, Context, Result};
use serde::Serialize;

/// Keys a block of the attention kernel holds in shared memory at once.
pub const ATTN_KEY_TILE: u32 = 64;
/// Threads of an attention block: two per key of a tile, and one per head dimension.
pub const ATTN_THREADS: u32 = 128;
/// Registers a thread of the attention kernel may take for the planned blocks to share an SM.
pub const ATTN_REGS: u32 = 168;
/// Fewest block rows whose attention runs on the tensor cores: they take about 10 us a layer more to start
/// and grow less with rows. A pass gains 0.14 ms at 8 rows, 0.01 to 0.07 at 7 and nothing below (spark-5,
/// sparkforge-probes `runs/2026-12-29-SHA-884-pass-pairs-2` and `-3`).
pub const ATTN_TENSOR_ROWS: u32 = 7;
/// The top-k kernels' threads, and the logits each holds in registers: a slice of 4,096 tokens.
pub const TOPK_THREADS: u32 = 256;
pub const TOPK_PER_THREAD: u32 = 16;

/// Fewest blocks per SM a GEMV with two weight rows a warp must still give for [`block_shape`] to use it.
const TWO_ROW_BLOCKS_PER_SM: u32 = 2;

/// Most rows whose activations [`block_shape`] stages whole, if they fit.
const WHOLE_ROWS: u32 = 6;

/// `g` in the block shape that gave the fastest draft pass on GB10. A plan with one row a warp and enough
/// rows gets two: `plan_gemv` asks for 4 blocks per SM, which a matrix of `hidden` = 2,560 rows (`fc`,
/// `o_proj`, `down`) only meets at one row a warp; each lane then has half the weight bytes in flight, and
/// the grid ends in a part-empty wave. Two rows a warp save 0.16 to 0.55 ms of a pass at 4 to 8 rows.
/// Activations are staged whole to [`WHOLE_ROWS`] rows and in tiles after, 0.05 to 0.07 ms faster each way.
/// Reading them through L1 and L2 is faster for most of these kernels alone and slower for the pass, by up
/// to 0.37 ms, so shapes are chosen on the pass (sparkforge-probes `SHA-884-pass-pairs`).
/// `conv_deltas` (640 rows) would leave SMs idle and keeps its grid.
fn block_shape(g: GemvPlan, t: &Target) -> GemvPlan {
    let grid = g.n.div_ceil(2 * g.warps_per_block);
    if g.rows == 1 || g.rows_per_warp != 1 || !g.n.is_multiple_of(2) || grid < TWO_ROW_BLOCKS_PER_SM * t.sm_count {
        return g;
    }
    let whole = g.rows <= WHOLE_ROWS && Staging::Whole.smem_bytes(&g) <= t.smem_per_block_optin;
    let staging = if whole { Staging::Whole } else { Staging::Chunked };
    GemvPlan { rows_per_warp: 2, grid, staging, smem_bytes: staging.smem_bytes(&g), ..g }
}

/// The block attention: one CUDA block per (KV head, split of the window) serves every query row
/// of that KV head, and a second kernel merges the splits.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DrafterAttnPlan {
    pub kv_heads: u32,
    pub group: u32,
    /// Splits of the positions a block can see.
    pub splits: u32,
    /// The most keys one split holds: `span / splits`, rounded up.
    pub keys_per_split: u32,
    pub smem_bytes: u32,
    pub ctas_per_sm: u32,
    /// Fewest block rows whose attention runs on the tensor cores.
    pub tensor_from: u32,
}

/// One device buffer that is not a weight.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Buffer {
    pub name: &'static str,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DrafterPlan {
    pub spec: DrafterSpec,
    /// The target's residual streams, which a tap averages.
    pub streams: u32,
    /// Positions both models can address.
    pub max_pos: u32,
    /// Positions the K/V cache holds, reused in a ring: the window and two blocks (design D3).
    pub ring: u32,
    /// Every GEMV at every row count it is launched with.
    pub gemvs: Vec<GemvPlan>,
    /// `fc` and the packed context K/V matrix over the last `window` prompt positions.
    pub context_gemms: Vec<GemmTile>,
    pub attn: DrafterAttnPlan,
    pub buffers: Vec<Buffer>,
    /// The target's linear that scores the drafts: its 4-bit copy of `lm_head` if it has one
    /// ([`Plan::with_draft_head`]), else `lm_head` in the form the target stores it.
    pub head: &'static str,
    /// Bytes one launch of `head` reads.
    pub head_bytes: f64,
    /// Bytes of each argument of `head`'s kernels before `x` and `y`: its matrix, in the parts its form
    /// stores. An argument the kernel does not read has 0.
    pub head_args: Vec<u64>,
    /// The same for the arguments after them.
    pub head_scratch: Vec<u64>,
}

fn linear(name: &str, n: u32, k: u32, per_token: u32) -> Linear {
    Linear { name: name.into(), n, k, copies: 1, active: 1, format: WeightFormat::Bf16, per_token }
}

/// The drafter's own matrices, each with the launches a pass makes of it. The context path's `fc`
/// and `ctx_kv` (every layer's K then V rows) run once a pass, on the round's verified positions.
pub fn linears(s: &DrafterSpec) -> Vec<Linear> {
    vec![
        linear("fc", s.hidden, s.tap_width(), 1),
        linear("ctx_kv", 2 * s.kv_dim() * s.layers, s.hidden, 1),
        linear("conv_deltas", s.conv_deltas(), s.hidden, 2 * s.layers),
        linear("qkv", s.q_dim() + 2 * s.kv_dim(), s.hidden, s.layers),
        linear("o_proj", s.hidden, s.q_dim(), s.layers),
        linear("gate_up", 2 * s.intermediate, s.hidden, s.layers),
        linear("down", s.hidden, s.intermediate, s.layers),
        linear("selector_hidden", s.selector_rank, s.hidden, 1),
    ]
}

/// The row counts `name` is launched with: one per draft for the selector's projection, else one per
/// block row (or per verified position, of which a round has as many).
fn row_counts(name: &str) -> std::ops::RangeInclusive<u32> {
    if name == "selector_hidden" { 1..=MAX_DRAFTS } else { 2..=MAX_BLOCK_ROWS }
}

fn plan_attn(s: &DrafterSpec, t: &Target) -> Result<DrafterAttnPlan> {
    let rows = s.group() * MAX_BLOCK_ROWS;
    // The query rows, one tile's scores (f32) and values, and each row's running maximum and rescale.
    let smem_bytes = rows * s.head_dim * 2 + rows * ATTN_KEY_TILE * 4 + ATTN_KEY_TILE * s.head_dim * 2 + rows * 8;
    let ctas = ctas_per_sm(ATTN_THREADS, ATTN_REGS, smem_bytes, t);
    ensure!(ctas > 0 && smem_bytes <= t.smem_per_block_optin, "the drafter's attention needs {smem_bytes} B of shared memory a block, over the {} B of {}", t.smem_per_block_optin, t.name);
    // As many splits as fill the GPU once.
    let splits = (ctas * t.sm_count / s.kv_heads).max(1);
    Ok(DrafterAttnPlan { kv_heads: s.kv_heads, group: s.group(), splits, keys_per_split: span(s).div_ceil(splits), smem_bytes, ctas_per_sm: ctas, tensor_from: ATTN_TENSOR_ROWS })
}

/// Slices of the vocabulary the first top-k kernel takes one a block.
fn topk_slices(s: &DrafterSpec) -> u32 { s.vocab.div_ceil(TOPK_THREADS * TOPK_PER_THREAD) }

/// Positions a full block can see: the first row's window and the rows after it.
fn span(s: &DrafterSpec) -> u32 { s.window + MAX_BLOCK_ROWS - 1 }

fn buffers(s: &DrafterSpec, ring: u32, attn: &DrafterAttnPlan) -> Vec<Buffer> {
    let bf16 = |name, rows: u32, width: u32| Buffer { name, bytes: rows as u64 * width as u64 * 2 };
    let word = |name, count: u32| Buffer { name, bytes: count as u64 * 4 };
    let (r, d, w) = (MAX_BLOCK_ROWS, MAX_DRAFTS, s.window);
    let parts = attn.kv_heads * attn.splits * attn.group * r;
    vec![
        bf16("k_cache", ring * s.layers, s.kv_dim()),
        bf16("v_cache", ring * s.layers, s.kv_dim()),
        // The prompt's last `window` positions; a round's few positions use the start of each.
        bf16("taps", w, s.tap_width()),
        bf16("context", w, s.hidden),
        bf16("context_normed", w, s.hidden),
        bf16("context_kv", w, 2 * s.kv_dim() * s.layers),
        // Cosines and sines of the rows being appended: a context's, or a block's.
        bf16("rotary", w, s.head_dim),
        bf16("residual", r, s.hidden),
        bf16("normed", r, s.hidden),
        bf16("deltas", r, s.conv_deltas()),
        bf16("conv", r, s.hidden),
        bf16("qkv", r, s.q_dim() + 2 * s.kv_dim()),
        word("attn_stats", 2 * parts),
        word("attn_parts", parts * s.head_dim),
        bf16("attn", r, s.q_dim()),
        bf16("gate_up", r, 2 * s.intermediate),
        bf16("mlp", r, s.intermediate),
        bf16("block_out", r, s.hidden),
        bf16("logits", d, s.vocab),
        bf16("selector_hidden", d, s.selector_rank),
        Buffer { name: "topk_parts", bytes: (d * topk_slices(s) * s.top_k) as u64 * 8 },
        word("candidate_ids", d * s.top_k),
        word("candidate_logits", d * s.top_k),
        word("drafts", d),
        // The anchor token, its position, and the first position of the context rows.
        word("anchor", 1),
        word("position", 1),
        word("context_position", 1),
    ]
}

impl DrafterPlan {
    /// The most positions one context appends.
    pub fn longest_context(&self) -> u32 { self.spec.window.min(self.max_pos) }

    /// Where a check puts a block that follows a context of `before` positions: past the first wrap of the ring, with
    /// a whole window on both sides, as far as the model has positions. `before` is at most a block, and both fit
    /// in any plan with two blocks of positions.
    pub fn check_start(&self, before: u32) -> u32 {
        (2 * self.ring).max(5000).min(self.max_pos - self.longest_context()).max(before)
    }

    /// Plans `spec` for the target model planned in `target`, on the same GPU.
    pub fn new(spec: &DrafterSpec, target: &Plan) -> Result<Self> {
        spec.check_target(&target.model)?;
        let t = &target.target;
        let mut notes = vec![];
        let mut gemvs = vec![];
        let ls = linears(spec);
        for l in &ls {
            let one = plan_gemv(l, t);
            for rows in row_counts(&l.name) {
                let g = if rows == 1 { one.clone() } else {
                    plan_gemv_width(&one, rows, t, &mut notes).with_context(|| format!("no {rows}-row GEMV for the drafter's {}", l.name))?
                };
                let g = block_shape(g, t);
                ensure!(g.smem_bytes <= t.smem_per_block_optin, "the drafter's {} at {rows} rows needs {} B of shared memory a block, over the {} B of {}", l.name, g.smem_bytes, t.smem_per_block_optin, t.name);
                gemvs.push(g);
            }
        }
        let context_gemms = plan_gemms(ls.iter().filter(|l| matches!(l.name.as_str(), "fc" | "ctx_kv")), spec.window, t, &mut notes);
        ensure!(context_gemms.len() == 2 && context_gemms.iter().all(|g| g.n.is_multiple_of(g.bn)), "the drafter's prompt context has no GEMM: {}", notes.join("; "));
        let ring = spec.window + 2 * MAX_BLOCK_ROWS;
        let attn = plan_attn(spec, t)?;
        let buffers = buffers(spec, ring, &attn);
        let elems = spec.vocab as u64 * spec.hidden as u64;
        let (head, head_bytes, head_args, head_scratch) = match target.draft_head() {
            Some(g) => {
                for rows in 2..=MAX_DRAFTS {
                    ensure!(target.gemv_widths.iter().any(|w| w.linear == DRAFT_HEAD && w.rows == rows), "the target's 4-bit draft head has no {rows}-row kernel");
                }
                let splits = g.fp4.as_ref().map_or(0, |f| f.splits);
                ensure!(splits == 1, "the drafter takes a 4-bit draft head of one split, not {splits}");
                // Codes, block scales and the global scale. One matrix in one split has no expert ids, split sums or counters.
                (DRAFT_HEAD, elems as f64 * WeightFormat::Nvfp4WeightOnly.bytes_per_elem(), vec![elems / 2, elems / 16, 4, 0], vec![0, 0])
            }
            None => {
                let bytes = target.ops.iter().find(|o| o.name == "lm_head").map(|o| o.bytes_per_token).context("the target's plan has no lm_head")?;
                let packed = target.gemv.iter().any(|g| g.linear == "lm_head" && g.bf12);
                let (n, k) = (spec.vocab as usize, spec.hidden as usize);
                // The 12-bit form's rows, row table and escape table (`crate::bf12`), or the BF16 matrix.
                let args = if packed { vec![(n * bf12::row_bytes(k)) as u64, 8 * (n as u64 + 1), 4 * bf12::escape_slots(n, k)] } else { vec![elems * 2] };
                ("lm_head", bytes, args, vec![])
            }
        };
        let streams = target.model.hybrid.as_ref().context("the target has no residual streams")?.hc.streams;
        ensure!(spec.vocab.is_multiple_of(TOPK_THREADS * TOPK_PER_THREAD) || spec.vocab % (TOPK_THREADS * TOPK_PER_THREAD) >= spec.top_k,
            "the last slice of the drafter's {}-token vocabulary holds fewer than its {} candidates", spec.vocab, spec.top_k);
        ensure!(spec.hidden.is_multiple_of(256) && spec.hidden <= 8192, "the drafter's row kernels run a thread per 8 channels in whole warps, and hidden_size is {}", spec.hidden);
        ensure!(spec.heads.is_multiple_of(8) && spec.kv_heads.is_multiple_of(8), "the drafter's append kernels take 8 heads a block, not {} query and {} KV heads", spec.heads, spec.kv_heads);
        Ok(DrafterPlan { spec: spec.clone(), streams, max_pos: spec.max_pos.min(target.model.max_pos), ring, gemvs, context_gemms, attn, buffers, head, head_bytes, head_args, head_scratch })
    }

    /// The target's kernel that scores `drafts` rows.
    pub fn head_entry(&self, drafts: u32) -> String {
        if drafts == 1 { format!("gemv_{}", self.head) } else { format!("gemv_{}_m{drafts}", self.head) }
    }

    pub fn topk_slices(&self) -> u32 { topk_slices(&self.spec) }

    /// The GEMV of `linear` at `rows` rows.
    pub fn gemv(&self, linear: &str, rows: u32) -> Option<&GemvPlan> {
        self.gemvs.iter().find(|g| g.linear == linear && g.rows == rows)
    }

    /// Weight bytes one draft pass reads, the target's head included. They do not depend on the
    /// row count: every row of a launch shares one read of its matrix.
    pub fn weight_bytes(&self) -> f64 {
        linears(&self.spec).iter().map(|l| l.bytes_one() * l.per_token as f64).sum::<f64>() + self.head_bytes
    }

    /// K/V bytes the attention of a block of `shape` reads once the window is full.
    pub fn window_bytes(&self, shape: BlockShape) -> f64 {
        let s = &self.spec;
        (s.window + shape.rows - 1) as f64 * s.layers as f64 * 2.0 * s.kv_dim() as f64 * 2.0
    }

    /// Bytes of every buffer that is not a weight.
    pub fn buffer_bytes(&self) -> u64 { self.buffers.iter().map(|b| b.bytes).sum() }

    pub fn buffer(&self, name: &str) -> Option<u64> { self.buffers.iter().find(|b| b.name == name).map(|b| b.bytes) }
}

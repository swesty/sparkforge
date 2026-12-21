//! Host side of the grouped NVFP4 W4A4 prefill of the routed experts (OpenSpec change
//! `add-nvfp4-prefill-gemm`): the route table the grouped kernels read (design.md D6), the staged
//! f64 references `verify` checks them against (D8), and the checks a launch must pass (5.4).
//!
//! The route table is the contract with SHA-777, which builds the same table on the device: the
//! kernels read routing from nothing else.
use crate::plan::MoePrefillPlan;
use anyhow::{bail, ensure, Context, Result};

/// A chunk's routing, sorted by expert (kernel-codegen "A route table is the grouped kernels' only
/// routing input"). Sorted row r is one (token, slot) pair; an expert's rows are contiguous and in
/// token order, and cut into M-tiles of at most `bm` rows.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteTable {
    /// The chunk's tokens T, experts per token k and M-tile rows BM it was built for.
    pub tokens: u32,
    pub k: u32,
    pub bm: u32,
    pub experts: u32,
    /// Per sorted row: its token and routing weight.
    pub row_token: Vec<u32>,
    pub row_weight: Vec<f32>,
    /// Per token and slot (`[T][k]`): the sorted row holding that slot.
    pub slot_row: Vec<u32>,
    /// Per M-tile: (expert, first sorted row, rows), in expert order.
    pub tiles: Vec<[u32; 3]>,
}

impl RouteTable {
    /// Builds the table from a chunk's top-k expert ids and weights (`[tokens][k]` each). Fails
    /// naming the token, the slot and the id when an id is not below `experts`.
    pub fn build(ids: &[i32], weights: &[f32], tokens: u32, k: u32, experts: u32, bm: u32) -> Result<Self> {
        let (t, kk) = (tokens as usize, k as usize);
        ensure!(k > 0 && bm > 0 && experts > 0, "a route table needs k, BM and the expert count above zero");
        ensure!(ids.len() == t * kk && weights.len() == t * kk, "{} ids and {} weights for {tokens} tokens of {k} slots", ids.len(), weights.len());
        let mut count = vec![0u32; experts as usize];
        for (i, &id) in ids.iter().enumerate() {
            if id < 0 || id as u32 >= experts {
                bail!("token {}, slot {}: expert id {id} is not in 0..{experts}", i / kk, i % kk);
            }
            count[id as usize] += 1;
        }
        // Counting sort: each expert's first row, then rows in token order (slots in order within
        // a token), which is the stable sort by expert, then token.
        let mut next = vec![0u32; experts as usize];
        let mut at = 0u32;
        for (e, &c) in count.iter().enumerate() {
            next[e] = at;
            at += c;
        }
        let first = next.clone();
        let rows = t * kk;
        let (mut row_token, mut row_weight, mut slot_row) = (vec![0u32; rows], vec![0f32; rows], vec![0u32; rows]);
        for (i, (&id, &w)) in ids.iter().zip(weights).enumerate() {
            let r = next[id as usize];
            next[id as usize] += 1;
            row_token[r as usize] = (i / kk) as u32;
            row_weight[r as usize] = w;
            slot_row[i] = r;
        }
        let mut tiles = vec![];
        for (e, (&c, &f)) in count.iter().zip(&first).enumerate() {
            let mut done = 0;
            while done < c {
                let n = bm.min(c - done);
                tiles.push([e as u32, f + done, n]);
                done += n;
            }
        }
        Ok(RouteTable { tokens, k, bm, experts, row_token, row_weight, slot_row, tiles })
    }

    /// Routed rows: tokens x k.
    pub fn rows(&self) -> usize {
        self.row_token.len()
    }

    /// The M-tile entries as the device reads them: four u32 per tile (expert, first row, rows, 0),
    /// padded with zero tiles to `capacity` entries.
    pub fn tile_words(&self, capacity: usize) -> Result<Vec<u32>> {
        ensure!(self.tiles.len() <= capacity, "{} M-tiles do not fit the planned bound of {capacity}", self.tiles.len());
        let mut w = vec![0u32; capacity * 4];
        for (i, t) in self.tiles.iter().enumerate() {
            w[i * 4..i * 4 + 3].copy_from_slice(t);
        }
        Ok(w)
    }

    /// Checks the table against the plan a launch uses: built for `tokens` tokens of the plan's k
    /// and BM, with no more M-tiles than its grid bound.
    pub fn check_for(&self, p: &MoePrefillPlan, tokens: u32) -> Result<()> {
        self.shape().check_for(p, tokens)?;
        let bound = max_tiles(tokens, p.topk, p.experts, p.bm);
        ensure!(self.tiles.len() as u64 <= bound, "{} M-tiles exceed the grid bound {bound}", self.tiles.len());
        Ok(())
    }

    /// Each sorted row's expert, from the M-tiles. Fails if a row is in no tile.
    pub fn row_expert(&self) -> Result<Vec<u32>> {
        let mut e = vec![u32::MAX; self.rows()];
        for t in &self.tiles {
            e[t[1] as usize..(t[1] + t[2]) as usize].fill(t[0]);
        }
        if let Some(r) = e.iter().position(|&x| x == u32::MAX) {
            bail!("row {r} is in no M-tile");
        }
        Ok(e)
    }

    /// What the table was built for.
    pub fn shape(&self) -> RouteShape {
        RouteShape { tokens: self.tokens, k: self.k, bm: self.bm, experts: self.experts }
    }
}

/// What a route table was built for: the chunk's tokens T, experts per token k, M-tile rows BM and
/// the expert count. A table SHA-777 builds on the device carries the same four numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteShape {
    pub tokens: u32,
    pub k: u32,
    pub bm: u32,
    pub experts: u32,
}

impl RouteShape {
    /// Fails unless the table was built for `tokens` tokens of the plan's k, BM and experts.
    pub fn check_for(&self, p: &MoePrefillPlan, tokens: u32) -> Result<()> {
        ensure!(self.tokens == tokens && self.k == p.topk && self.bm == p.bm && self.experts == p.experts,
            "the route table was built for {} tokens, k = {}, BM = {}, {} experts; this launch is {tokens} tokens, k = {}, BM = {}, {} experts",
            self.tokens, self.k, self.bm, self.experts, p.topk, p.bm, p.experts);
        Ok(())
    }
}

/// How the `down` rows reach the token accumulator (design.md D5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Combine {
    /// `gemm_moe_down_fp4` adds each row into its token's accumulator row with f32 atomics, one
    /// launch per N group: production.
    Atomic,
    /// `gemm_moe_down_fp4_ordered` stores each sorted row, then `moe_prefill_combine` adds a
    /// token's k rows in slot order: the same bits every run, for verification.
    Ordered,
}

/// One buffer a grouped launch binds, as the launch check sees it: the name it is checked under,
/// its length in bytes and its device address.
#[derive(Debug, Clone, Copy)]
pub struct Bound {
    pub arg: &'static str,
    pub bytes: usize,
    pub addr: u64,
}

/// One buffer's requirement: its name, the bytes it must hold (`exact`: no more, no less) and the
/// alignment its widest access needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Need {
    pub arg: &'static str,
    pub bytes: usize,
    pub exact: bool,
    pub align: u64,
}

/// The buffers a grouped launch of `tokens` tokens binds in `mode`, with what each must hold.
///
/// - The six weight buffers are the layer's decode buffers by their loader names
///   (`<experts>.gate_up.weight` and so on), and must be exactly one layer's size, so a buffer of
///   another projection is refused rather than read past its shape.
/// - `x`, `q`, `inter`, `tiles`, `down_rows` and `acc` are read or written 16 bytes at a time.
pub fn needs(p: &MoePrefillPlan, tokens: u32, mode: Combine) -> Vec<Need> {
    let (e, h, i) = (p.experts as usize, p.hidden as usize, p.inter as usize);
    let (t, r) = (tokens as usize, tokens as usize * p.topk as usize);
    let tiles = max_tiles(tokens, p.topk, p.experts, p.bm) as usize;
    let n = |arg, bytes, align| Need { arg, bytes, exact: false, align };
    let x = |arg, bytes, align| Need { arg, bytes, exact: true, align };
    let mut v = vec![
        x("gate_up.weight", e * 2 * i * h / 2, 16),
        x("gate_up.scale", e * 2 * i * h / 16, 16),
        x("down.weight", e * h * i / 2, 16),
        x("down.scale", e * h * i / 16, 16),
        x("weight_scale_2", e * 3 * 4, 4),
        x("input_scale", e * 3 * 4, 4),
        n("x", t * h * 2, 16),
        n("q", t * crate::fp4::quant_row_bytes(h), 16),
        n("row_token", r * 4, 4),
        n("row_weight", r * 4, 4),
        n("tiles", tiles * 16, 16),
        n("tile_count", 4, 4),
        n("inter", r * crate::fp4::quant_row_bytes(i), 16),
        n("acc", t * h * 2, 16),
    ];
    if mode == Combine::Ordered {
        v.extend([n("down_rows", r * h * 4, 16), n("slot_row", r * 4, 4)]);
    }
    v
}

/// The checks a grouped launch passes before anything runs (kernel-codegen "Grouped prefill
/// launches go through a checked host call"). It fails, naming what is wrong, when:
/// - `tokens` is zero or over the plan's tokens;
/// - `layer` has any routed-expert scale byte that is not normal E4M3 (`nonnormal`, the loader's
///   count): the kernels convert scales by subtraction, which is wrong for those (design.md D3);
/// - the route table was built for another T, k, BM or expert count;
/// - a buffer [`needs`] lists is missing, short (or not exactly a weight buffer's size), or not
///   aligned for its widest access.
pub fn check_launch(p: &MoePrefillPlan, layer: &str, nonnormal: u64, tokens: u32, routes: RouteShape, mode: Combine, bound: &[Bound]) -> Result<()> {
    ensure!(tokens > 0, "{layer}: a grouped launch needs at least one token");
    ensure!(tokens <= p.tokens, "{layer}: a {tokens}-token chunk is over the {}-token grouped plan", p.tokens);
    ensure!(nonnormal == 0,
        "{layer}: {nonnormal} routed-expert scale bytes are zero or subnormal E4M3, which the grouped kernels' scale conversion reads wrong");
    routes.check_for(p, tokens).with_context(|| layer.to_string())?;
    for need in needs(p, tokens, mode) {
        let b = bound.iter().find(|b| b.arg == need.arg).ok_or_else(|| anyhow::anyhow!("{layer}: no {} buffer is bound", need.arg))?;
        if need.exact {
            ensure!(b.bytes == need.bytes, "{layer}: {} holds {} B; one layer's is {} B", need.arg, b.bytes, need.bytes);
        } else {
            ensure!(b.bytes >= need.bytes, "{layer}: {} holds {} B, short of the {} B {tokens} tokens need", need.arg, b.bytes, need.bytes);
        }
        ensure!(b.addr % need.align == 0, "{layer}: {} at {:#x} is not {}-byte aligned", need.arg, b.addr, need.align);
    }
    Ok(())
}

/// The case of each grouped prefill row `verify` reports as skipped without route files.
pub const SKIP_NO_ROUTES: &str = "skipped: needs --moe-routes <dir>";

/// One layer's routes from a real prefill (gpu-verification "Grouped prefill checks replay routes
/// from a real prefill"): per token, its k expert ids and routing weights.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerRoutes {
    pub tokens: u32,
    pub k: u32,
    /// `[tokens][k]` each.
    pub ids: Vec<i32>,
    pub weights: Vec<f32>,
}

/// Reads a route file (sparkforge-probes `SHA-759-moe-prefill-routes/routes/l<LL>.bin`, design.md
/// D8): little-endian u32 tokens, u32 k, then i32 ids `[tokens][k]` and f32 weights `[tokens][k]`.
/// Fails naming the file and the first bad token when the file is shorter than its header says or
/// longer, or an id is not in `0..experts`.
pub fn read_routes(path: &std::path::Path, experts: u32) -> Result<LayerRoutes> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse_routes(&b, experts).with_context(|| format!("route file {}", path.display()))
}

/// [`read_routes`] on bytes already read.
pub fn parse_routes(b: &[u8], experts: u32) -> Result<LayerRoutes> {
    ensure!(b.len() >= 8, "{} bytes, short of the 8-byte header", b.len());
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let (tokens, k) = (word(0), word(4));
    ensure!(tokens > 0 && k > 0, "the header says {tokens} tokens of {k} experts");
    let n = tokens as usize * k as usize;
    let body = b.len() - 8;
    if body < 8 * n {
        // The ids come first, then the weights: the first token either section leaves incomplete.
        let first = if body < 4 * n { body / 4 / k as usize } else { (body - 4 * n) / 4 / k as usize };
        let what = if body < 4 * n { "ids" } else { "weights" };
        bail!("the header says {tokens} tokens of {k}, but the file has {} bytes after it, short of {}: token {first}'s {what} are cut off", body, 8 * n);
    }
    ensure!(body == 8 * n, "the header says {tokens} tokens of {k}, but the file has {} bytes after it, {} more than that", body, body - 8 * n);
    let ids: Vec<i32> = b[8..8 + 4 * n].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    let weights: Vec<f32> = b[8 + 4 * n..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    if let Some(i) = ids.iter().position(|&id| id < 0 || id as u32 >= experts) {
        bail!("token {}, slot {}: expert id {} is not in 0..{experts}", i / k as usize, i % k as usize, ids[i]);
    }
    Ok(LayerRoutes { tokens, k, ids, weights })
}

impl LayerRoutes {
    /// A chunk of `tokens` tokens: the layer's tokens in order, then its first tokens again until
    /// there are `tokens` (the 16K chunk of a 14,568-token prefill repeats 1,816). Returns the ids
    /// and weights, `[tokens][k]` each, and how many tokens were repeats.
    pub fn chunk(&self, tokens: u32) -> (Vec<i32>, Vec<f32>, u32) {
        let k = self.k as usize;
        let (mut ids, mut weights) = (Vec::with_capacity(tokens as usize * k), Vec::with_capacity(tokens as usize * k));
        for t in 0..tokens as usize {
            let src = t % self.tokens as usize;
            ids.extend_from_slice(&self.ids[src * k..][..k]);
            weights.extend_from_slice(&self.weights[src * k..][..k]);
        }
        (ids, weights, tokens.saturating_sub(self.tokens))
    }
}

/// The grouped grid's M-tile bound for `tokens` tokens (kernel-planning "The grouped grid is
/// bounded without reading the route table"): floor(T k / BM) + min(E, T k). Each expert with n
/// rows has ceil(n / BM) <= floor(n / BM) + 1 tiles, and at most min(E, T k) experts have rows.
pub fn max_tiles(tokens: u32, k: u32, experts: u32, bm: u32) -> u64 {
    let tk = u64::from(tokens) * u64::from(k);
    tk / u64::from(bm) + u64::from(experts).min(tk)
}

/// One layer's routed experts in checkpoint format, for the staged references: E2M1 code bytes
/// (value 2i in the low nibble of byte i) and E4M3 block scales, row-major per expert, plus the
/// `[E, 3]` (gate, up, down) `weight_scale_2` and `input_scale` tables.
pub struct ExpertBank<'a> {
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
    /// `[E][2I][H/2]` and `[E][2I][H/16]`: gate rows, then up rows.
    pub gu_codes: &'a [u8],
    pub gu_scales: &'a [u8],
    /// `[E][H][I/2]` and `[E][H][I/16]`.
    pub dn_codes: &'a [u8],
    pub dn_scales: &'a [u8],
    pub ws2: &'a [f32],
    pub input_scale: &'a [f32],
}

/// Sum over K of a stored quantized row (natural order after `fp4::unpermute_rows`) times one
/// weight row, each dequantized to code x block scale, in f64.
fn dot_q(a_codes: &[u8], a_scales: &[u8], w_codes: &[u8], w_scales: &[u8]) -> f64 {
    let mut acc = 0f64;
    for (b, (ab, wb)) in a_codes.chunks_exact(8).zip(w_codes.chunks_exact(8)).enumerate() {
        let mut blk = 0f64;
        for (&a, &w) in ab.iter().zip(wb) {
            blk += crate::fp4::e2m1(a & 15) * crate::fp4::e2m1(w & 15) + crate::fp4::e2m1(a >> 4) * crate::fp4::e2m1(w >> 4);
        }
        acc += blk * crate::fp4::e4m3(a_scales[b]) * crate::fp4::e4m3(w_scales[b]);
    }
    acc
}

impl ExpertBank<'_> {
    fn check(&self) -> Result<()> {
        let (e, h, i) = (self.experts, self.hidden, self.inter);
        ensure!(self.gu_codes.len() == e * 2 * i * h / 2 && self.gu_scales.len() == e * 2 * i * h / 16
            && self.dn_codes.len() == e * h * i / 2 && self.dn_scales.len() == e * h * i / 16
            && self.ws2.len() == e * 3 && self.input_scale.len() == e * 3,
            "an expert bank of {e} experts, hidden {h}, width {i} has the wrong buffer sizes");
        Ok(())
    }

    /// f64 SiLU(gate) x up of `expert` for one token at intermediate columns `cols`, from the
    /// token's stored quantized row `row` (`fp4::quant_row_bytes(hidden)` bytes): gate and up are
    /// each the block-scaled dot product times the expert's gate/up `input_scale` and that
    /// projection's own `weight_scale_2`.
    pub fn gate_up(&self, row: &[u8], expert: usize, cols: &[usize]) -> Result<Vec<f64>> {
        self.check()?;
        let (h, i) = (self.hidden, self.inter);
        ensure!(expert < self.experts, "expert {expert} of {}", self.experts);
        let (a_codes, a_scales) = crate::fp4::unpermute_rows(row, h);
        let w = |r: usize| (&self.gu_codes[(expert * 2 * i + r) * h / 2..][..h / 2], &self.gu_scales[(expert * 2 * i + r) * h / 16..][..h / 16]);
        let (is, ws) = (&self.input_scale[expert * 3..][..3], &self.ws2[expert * 3..][..3]);
        cols.iter().map(|&j| {
            ensure!(j < i, "column {j} of {i}");
            let (gc, gs) = w(j);
            let (uc, us) = w(i + j);
            let gate = dot_q(&a_codes, &a_scales, gc, gs) * f64::from(is[0]) * f64::from(ws[0]);
            let up = dot_q(&a_codes, &a_scales, uc, us) * f64::from(is[1]) * f64::from(ws[1]);
            Ok(gate / (1.0 + (-gate).exp()) * up)
        }).collect()
    }

    /// The f64 sum over one token's k slots of routing weight x `down` output at hidden columns
    /// `cols`, starting from the intermediate rows `inter` (sorted rows, `fp4::quant_row_bytes(inter)`
    /// bytes each, as the `gate_up` kernel wrote them): each slot's row is the block-scaled dot
    /// product times the expert's `down` `input_scale` and `weight_scale_2`.
    pub fn down(&self, table: &RouteTable, inter: &[u8], token: usize, cols: &[usize]) -> Result<Vec<f64>> {
        self.down_with(table, &table.row_expert()?, inter, token, cols)
    }

    /// [`ExpertBank::down`] with the table's [`RouteTable::row_expert`] computed once by the caller.
    pub fn down_with(&self, table: &RouteTable, row_expert: &[u32], inter: &[u8], token: usize, cols: &[usize]) -> Result<Vec<f64>> {
        self.check()?;
        let (h, i, k) = (self.hidden, self.inter, table.k as usize);
        let rb = crate::fp4::quant_row_bytes(i);
        ensure!(inter.len() == table.rows() * rb, "{} intermediate bytes for {} rows of {rb}", inter.len(), table.rows());
        ensure!(row_expert.len() == table.rows(), "{} row experts for {} rows", row_expert.len(), table.rows());
        ensure!(token < table.tokens as usize, "token {token} of {}", table.tokens);
        let mut out = vec![0f64; cols.len()];
        for s in 0..k {
            let r = table.slot_row[token * k + s] as usize;
            let expert = row_expert[r] as usize;
            let (a_codes, a_scales) = crate::fp4::unpermute_rows(&inter[r * rb..(r + 1) * rb], i);
            let scale = f64::from(table.row_weight[r]) * f64::from(self.input_scale[expert * 3 + 2]) * f64::from(self.ws2[expert * 3 + 2]);
            for (o, &n) in out.iter_mut().zip(cols) {
                ensure!(n < h, "column {n} of {h}");
                let w = (&self.dn_codes[(expert * h + n) * i / 2..][..i / 2], &self.dn_scales[(expert * h + n) * i / 16..][..i / 16]);
                *o += dot_q(&a_codes, &a_scales, w.0, w.1) * scale;
            }
        }
        Ok(out)
    }
}

// ---- The grouped bench's arithmetic (gpu-verification "The grouped prefill bench reports per-layer
// time against its floor").

/// GB10's best one-pass DRAM read, 262.6 GB/s: the reference for "% of peak" (measured:
/// probes:SHA-916-decode-byte-budget §3, recorded in `knowledge/gb10.md`).
pub const MEASURED_DRAM_GBS: f64 = 262.6;

/// GB10's block-scaled NVFP4 `mma.sync m16n8k64` peak, 498 TFLOP/s (measured: lab REPORT §13.16,
/// recorded in `knowledge/gb10.md`).
pub const FP4_MMA_PEAK_TFLOPS: f64 = 498.0;

/// One expert's weight and scale bytes: `gate_up` (2I x H) and `down` (H x I), half a byte per
/// weight and one scale byte per 16, so 9/16 byte per weight.
pub fn expert_bytes(hidden: u32, inter: u32) -> u64 {
    3 * u64::from(hidden) * u64::from(inter) * 9 / 16
}

/// The time to read `touched` experts' weights and scales once at [`MEASURED_DRAM_GBS`], in ms: a
/// layer's floor when nothing else costs.
pub fn weight_floor_ms(touched: usize, hidden: u32, inter: u32) -> f64 {
    touched as f64 * expert_bytes(hidden, inter) as f64 / (MEASURED_DRAM_GBS * 1e9) * 1e3
}

/// `gate_up`'s FLOPs over `rows` routed rows (padding not counted): 2 x rows x 2I x H.
pub fn gate_up_flops(rows: usize, hidden: u32, inter: u32) -> f64 {
    2.0 * rows as f64 * 2.0 * f64::from(inter) * f64::from(hidden)
}

/// `down`'s FLOPs over `rows` routed rows: 2 x rows x H x I.
pub fn down_flops(rows: usize, hidden: u32, inter: u32) -> f64 {
    2.0 * rows as f64 * f64::from(hidden) * f64::from(inter)
}

/// Copies of the expert table the bench rotates through so that, between two reads of one copy,
/// the launches read at least 3 x L2 bytes: one when the touched experts alone are that many bytes.
pub fn bench_copies(touched_bytes: u64, l2_bytes: u64) -> usize {
    usize::try_from((3 * l2_bytes).div_ceil(touched_bytes.max(1))).unwrap_or(usize::MAX).max(1)
}

impl RouteTable {
    /// The experts with at least one row.
    pub fn touched(&self) -> usize {
        let mut e: Vec<u32> = self.tiles.iter().map(|t| t[0]).collect();
        e.dedup();
        e.len()
    }
}

#[cfg(feature = "cuda")]
pub use device::{launch, Activations, DeviceRoutes, Grouped, LayerExperts};

#[cfg(feature = "cuda")]
mod device {
    use super::{check_launch, max_tiles, Bound, Combine, RouteShape, RouteTable};
    use crate::plan::MoePrefillPlan;
    use crate::runtime::Engine;
    use anyhow::{Context, Result};
    use cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
    use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
    use std::sync::Arc;

    /// One layer's routed experts: the decode GEMV's buffers, by their loader names
    /// (`load_plan`'s `<experts>.gate_up.weight` and so on), with no second copy.
    pub struct LayerExperts<'a> {
        pub gate_up_weight: &'a CudaSlice<u8>,
        pub gate_up_scale: &'a CudaSlice<u8>,
        pub down_weight: &'a CudaSlice<u8>,
        pub down_scale: &'a CudaSlice<u8>,
        /// F32 `[E, 3]` (gate, up, down), as bytes.
        pub weight_scale_2: &'a CudaSlice<u8>,
        pub input_scale: &'a CudaSlice<u8>,
    }

    /// A chunk's route table on the device: what SHA-777 fills on the GPU, or a host-built table
    /// copied up ([`DeviceRoutes::upload`]).
    pub struct DeviceRoutes {
        pub shape: RouteShape,
        pub row_token: CudaSlice<u32>,
        pub row_weight: CudaSlice<f32>,
        pub slot_row: CudaSlice<u32>,
        /// Four u32 per M-tile (expert, first row, rows, 0), at least the grid bound's entries.
        pub tiles: CudaSlice<u32>,
        pub tile_count: CudaSlice<u32>,
    }

    impl DeviceRoutes {
        /// Copies `t` to the device, its tiles padded to the grid bound for its tokens.
        pub fn upload(stream: &Arc<CudaStream>, t: &RouteTable) -> Result<Self> {
            let cap = usize::try_from(max_tiles(t.tokens, t.k, t.experts, t.bm))?;
            Ok(Self {
                shape: t.shape(),
                row_token: stream.memcpy_stod(&t.row_token)?,
                row_weight: stream.memcpy_stod(&t.row_weight)?,
                slot_row: stream.memcpy_stod(&t.slot_row)?,
                tiles: stream.memcpy_stod(&t.tile_words(cap)?)?,
                tile_count: stream.memcpy_stod(&[u32::try_from(t.tiles.len())?])?,
            })
        }
    }

    /// The chunk's activations and scratch.
    pub struct Activations<'a> {
        /// BF16 `[T][H]`: the routed experts' input.
        pub x: &'a CudaSlice<u16>,
        /// Stored quantized rows, `[T][fp4::quant_row_bytes(H)]`.
        pub q: &'a mut CudaSlice<u8>,
        /// Sorted intermediate rows, `[T k][fp4::quant_row_bytes(I)]`.
        pub inter: &'a mut CudaSlice<u8>,
        /// BF16 `[T][H]` accumulator the experts' output is added into; never cleared here.
        pub acc: &'a mut CudaSlice<u16>,
        /// F32 `[T k][H]` sorted `down` rows: [`Combine::Ordered`] only.
        pub down_rows: Option<&'a mut CudaSlice<f32>>,
    }

    fn bound<T>(s: &CudaStream, arg: &'static str, x: &CudaSlice<T>) -> Bound {
        Bound { arg, bytes: x.num_bytes(), addr: x.device_ptr(s).0 }
    }

    fn cfg(grid: [u32; 3], smem: u32) -> LaunchConfig {
        LaunchConfig { grid_dim: (grid[0], grid[1], grid[2]), block_dim: (256, 1, 1), shared_mem_bytes: smem }
    }

    /// One layer's grouped launch, bound to its buffers after [`check_launch`] passed on them. It
    /// holds the activations it was checked with, so each stage runs only on checked buffers; the
    /// bench times the stages one by one.
    pub struct Grouped<'r, 'b> {
        e: &'r Engine,
        p: &'r MoePrefillPlan,
        w: &'r LayerExperts<'r>,
        routes: &'r DeviceRoutes,
        a: &'r mut Activations<'b>,
        mode: Combine,
        sm: u32,
        tiles: u32,
        tokens: i32,
    }

    impl<'r, 'b> Grouped<'r, 'b> {
        /// Checks the buffers ([`check_launch`]) and binds them. Nothing is launched.
        #[allow(clippy::too_many_arguments)]
        pub fn bind(e: &'r Engine, p: &'r MoePrefillPlan, layer: &str, nonnormal: u64, tokens: u32, w: &'r LayerExperts<'r>,
                    routes: &'r DeviceRoutes, a: &'r mut Activations<'b>, mode: Combine) -> Result<Self> {
            let s = e.stream();
            let mut b = vec![
                bound(s, "gate_up.weight", w.gate_up_weight), bound(s, "gate_up.scale", w.gate_up_scale),
                bound(s, "down.weight", w.down_weight), bound(s, "down.scale", w.down_scale),
                bound(s, "weight_scale_2", w.weight_scale_2), bound(s, "input_scale", w.input_scale),
                bound(s, "x", a.x), bound(s, "q", a.q), bound(s, "inter", a.inter), bound(s, "acc", a.acc),
                bound(s, "row_token", &routes.row_token), bound(s, "row_weight", &routes.row_weight),
                bound(s, "slot_row", &routes.slot_row), bound(s, "tiles", &routes.tiles), bound(s, "tile_count", &routes.tile_count),
            ];
            if let Some(d) = a.down_rows.as_deref() {
                b.push(bound(s, "down_rows", d));
            }
            check_launch(p, layer, nonnormal, tokens, routes.shape, mode, &b)?;
            for k in crate::codegen::MOE_PREFILL_KERNELS {
                e.func(k).with_context(|| format!("{k} is not loaded: the engine was built without a grouped plan"))?;
            }
            Ok(Self {
                e, p, w, routes, a, mode,
                sm: u32::try_from(e.ctx().attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?,
                tiles: u32::try_from(max_tiles(tokens, p.topk, p.experts, p.bm))?,
                tokens: i32::try_from(tokens)?,
            })
        }

        fn f(&self, name: &str) -> &'r cudarc::driver::CudaFunction {
            self.e.func(name).expect("bind checked every grouped kernel is loaded")
        }

        /// `quant_fp4_rows`: `x` into `q`.
        pub fn quant(&mut self) -> Result<()> {
            let (s, f, a, w) = (self.e.stream(), self.f("quant_fp4_rows"), &mut *self.a, self.w);
            // SAFETY: the buffers passed `check_launch` against the plan the kernels were generated
            // from, and the argument order is the kernel's signature.
            unsafe { s.launch_builder(f).arg(a.x).arg(w.input_scale).arg(&mut *a.q).arg(&self.tokens).launch(cfg([8 * self.sm, 1, 1], 0))? };
            Ok(())
        }

        /// `gemm_moe_gate_up_fp4`: `q` into `inter`.
        pub fn gate_up(&mut self) -> Result<()> {
            let (s, f, a, w, r, p) = (self.e.stream(), self.f("gemm_moe_gate_up_fp4"), &mut *self.a, self.w, self.routes, self.p);
            // SAFETY: as in `quant`.
            unsafe {
                s.launch_builder(f).arg(&*a.q).arg(&r.row_token).arg(&r.tiles).arg(&r.tile_count)
                    .arg(w.gate_up_weight).arg(w.gate_up_scale).arg(w.weight_scale_2).arg(w.input_scale).arg(&mut *a.inter)
                    .launch(cfg([p.inter / 64, self.tiles, 1], p.gate_up_smem))?
            };
            Ok(())
        }

        /// `down` in the bound mode: one launch per N group, adding into `acc` (atomic) or storing
        /// the sorted rows (ordered).
        pub fn down(&mut self) -> Result<()> {
            let (s, w, r, p) = (self.e.stream(), self.w, self.routes, self.p);
            let down = self.f(match self.mode { Combine::Atomic => "gemm_moe_down_fp4", Combine::Ordered => "gemm_moe_down_fp4_ordered" });
            let a = &mut *self.a;
            if self.mode == Combine::Ordered {
                a.down_rows.as_deref().context("ordered combine without down_rows")?;
            }
            for g in 0..p.hidden / 128 / p.down_group {
                let g = i32::try_from(g)?;
                let mut b = s.launch_builder(down);
                b.arg(&*a.inter).arg(&r.row_token).arg(&r.row_weight).arg(&r.tiles).arg(&r.tile_count)
                    .arg(w.down_weight).arg(w.down_scale).arg(w.weight_scale_2).arg(w.input_scale);
                // The atomic kernel adds into the BF16 accumulator; the ordered one stores f32 rows.
                match (self.mode, a.down_rows.as_deref_mut()) {
                    (Combine::Ordered, Some(rows)) => b.arg(rows),
                    _ => b.arg(&mut *a.acc),
                };
                // SAFETY: as in `quant`.
                unsafe { b.arg(&g).launch(cfg([p.down_group, self.tiles, 1], p.down_smem))? };
            }
            Ok(())
        }

        /// `moe_prefill_combine`: the ordered rows into `acc` in slot order. Ordered mode only.
        pub fn combine(&mut self) -> Result<()> {
            anyhow::ensure!(self.mode == Combine::Ordered, "the slot-order combine runs only in ordered mode");
            let (s, f, a, r) = (self.e.stream(), self.f("moe_prefill_combine"), &mut *self.a, self.routes);
            let rows = a.down_rows.as_deref().context("ordered combine without down_rows")?;
            // SAFETY: as in `quant`.
            unsafe { s.launch_builder(f).arg(rows).arg(&r.slot_row).arg(&mut *a.acc).arg(&self.tokens).launch(cfg([4 * self.sm, 1, 1], 0))? };
            Ok(())
        }

        /// The whole layer: quant, gate_up, down, and in ordered mode the combine.
        pub fn run(&mut self) -> Result<()> {
            self.quant()?;
            self.gate_up()?;
            self.down()?;
            if self.mode == Combine::Ordered {
                self.combine()?;
            }
            Ok(())
        }
    }

    /// Runs one layer's routed experts for `tokens` tokens on `e`'s stream, adding their output into
    /// `a.acc`: `quant_fp4_rows`, `gemm_moe_gate_up_fp4`, then `down` in `mode` (one atomic launch
    /// per N group, or the ordered rows and `moe_prefill_combine`). Nothing is launched unless
    /// [`check_launch`] passes on the bound buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(e: &Engine, p: &MoePrefillPlan, layer: &str, nonnormal: u64, tokens: u32, w: &LayerExperts, routes: &DeviceRoutes,
                  a: &mut Activations, mode: Combine) -> Result<()> {
        Grouped::bind(e, p, layer, nonnormal, tokens, w, routes, a, mode)?.run()
    }
}

// ---- The grouped checks' random inputs (gpu-verification "Grouped prefill inputs cover the scale
// range per expert") and their comparisons.

/// The `down` `input_scale` spread across a layer's experts in the random inputs: the checkpoint's
/// 742.6x (layer 47), rounded up so the f32 values are still at least 743x apart.
pub const DOWN_SCALE_SPREAD: f64 = 743.5;

/// Where a typical block's E4M3 scale (amax / 6 / input_scale) lands for the geometric-mean
/// expert: sqrt(2^-6 x 448), the middle of E4M3's normal scales, so a 743.5x spread stays inside
/// them with about 6x to spare on each side.
const TYPICAL_BLOCK_SCALE: f64 = 2.65;

/// One layer of random NVFP4 experts in checkpoint format, with scales calibrated on sample rows so
/// that gate and up are of order 1, every `down` `input_scale` keeps its blocks' scales inside
/// E4M3, and the layer's `down` `input_scale` values span [`DOWN_SCALE_SPREAD`].
pub struct Synthetic {
    pub experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub gu_codes: Vec<u8>,
    pub gu_scales: Vec<u8>,
    pub dn_codes: Vec<u8>,
    pub dn_scales: Vec<u8>,
    pub ws2: Vec<f32>,
    pub input_scale: Vec<f32>,
}

fn random_bytes(n: usize, rng: &mut crate::fp4::Rng) -> Vec<u8> {
    let mut v = vec![0u8; n];
    for c in v.chunks_mut(8) {
        c.copy_from_slice(&rng.next().to_le_bytes()[..c.len()]);
    }
    v
}

/// Block scales for `experts` copies of `per` bytes: normal E4M3 with an exponent field of 5..=9
/// (0.25 to 7.5), and in each copy the exponent fields 1..=15 once each, spread over the copy.
fn random_scales(experts: usize, per: usize, rng: &mut crate::fp4::Rng) -> Vec<u8> {
    let mut v: Vec<u8> = (0..experts * per).map(|_| {
        let r = rng.next() >> 32;
        (((5 + r % 5) as u8) << 3) | ((r >> 8) & 7) as u8
    }).collect();
    for e in 0..experts {
        for x in 0..15usize {
            // Exponent field x + 1; mantissa x & 7, which is 6 for field 15 (0x7f is NaN).
            v[e * per + x * (per / 15)] = (((x + 1) as u8) << 3) | (x & 7) as u8;
        }
    }
    v
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// 2^u for u uniform in [-1/2, 1/2): a per-expert factor that keeps every expert's scales apart.
fn jitter(rng: &mut crate::fp4::Rng) -> f64 {
    ((rng.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5).exp2()
}

impl Synthetic {
    /// Random experts of the given shape, calibrated on `sample` (BF16 rows of `hidden` values
    /// drawn like the checks' activations).
    pub fn generate(experts: usize, hidden: usize, inter: usize, sample: &[u16], seed: u64) -> Result<Self> {
        ensure!(experts >= 2 && hidden % 64 == 0 && inter % 64 == 0 && !sample.is_empty() && sample.len() % hidden == 0,
            "random experts need 2 or more experts, widths that are multiples of 64 and whole sample rows");
        let mut rng = crate::fp4::Rng(seed | 1);
        let (h, i) = (hidden, inter);
        let mut s = Synthetic {
            experts, hidden, inter,
            gu_codes: random_bytes(experts * 2 * i * h / 2, &mut rng),
            gu_scales: random_scales(experts, 2 * i * h / 16, &mut rng),
            dn_codes: random_bytes(experts * h * i / 2, &mut rng),
            dn_scales: random_scales(experts, h * i / 16, &mut rng),
            ws2: vec![1.0; experts * 3],
            input_scale: vec![1.0; experts * 3],
        };
        let rows = sample.len() / h;
        let pick = |rng: &mut crate::fp4::Rng, n: usize| (rng.next() % n as u64) as usize;
        // Gate/up input scale, one for the layer: the median block lands on TYPICAL_BLOCK_SCALE.
        let amax: Vec<f64> = sample.chunks_exact(16).map(|b| b.iter().fold(0f64, |a, &v| a.max(f64::from(crate::reference::bf2f(v)).abs())))
            .filter(|&a| a > 0.0).collect();
        ensure!(!amax.is_empty(), "the calibration sample is all zero");
        let is_gu = (median(amax) / (6.0 * TYPICAL_BLOCK_SCALE)) as f32;
        for e in 0..experts {
            s.input_scale[e * 3] = is_gu;
            s.input_scale[e * 3 + 1] = is_gu;
        }
        let q = crate::fp4::quantize_rows(sample, h, crate::fp4::global_scale(is_gu));
        let rb = crate::fp4::quant_row_bytes(h);
        let unq: Vec<(Vec<u8>, Vec<u8>)> = q.chunks_exact(rb).map(|r| crate::fp4::unpermute_rows(r, h)).collect();
        // Gate and up weight_scale_2: the median |gate| and |up| come out at 1.5.
        let (mut mg, mut mu) = (vec![], vec![]);
        for _ in 0..256 {
            let (t, e, j) = (pick(&mut rng, rows), pick(&mut rng, experts), pick(&mut rng, i));
            let w = |r: usize| (&s.gu_codes[(e * 2 * i + r) * h / 2..][..h / 2], &s.gu_scales[(e * 2 * i + r) * h / 16..][..h / 16]);
            let ((gc, gs), (uc, us)) = (w(j), w(i + j));
            mg.push((dot_q(&unq[t].0, &unq[t].1, gc, gs) * f64::from(is_gu)).abs());
            mu.push((dot_q(&unq[t].0, &unq[t].1, uc, us) * f64::from(is_gu)).abs());
        }
        let (mg, mu) = (median(mg), median(mu));
        for e in 0..experts {
            s.ws2[e * 3] = (1.5 / mg * jitter(&mut rng)) as f32;
            s.ws2[e * 3 + 1] = (1.5 / mu * jitter(&mut rng)) as f32;
        }
        // Down input scales: the median intermediate block lands on TYPICAL_BLOCK_SCALE for the
        // geometric-mean expert, and the experts span DOWN_SCALE_SPREAD in a shuffled order.
        let cols: Vec<usize> = (0..i).collect();
        let pairs: Vec<(usize, usize)> = (0..16).map(|_| (pick(&mut rng, rows), pick(&mut rng, experts))).collect();
        let hs: Vec<Vec<f64>> = pairs.iter().map(|&(t, e)| s.bank().gate_up(&q[t * rb..(t + 1) * rb], e, &cols)).collect::<Result<_>>()?;
        let amax: Vec<f64> = hs.iter().flat_map(|r| r.chunks_exact(16).map(|b| b.iter().fold(0f64, |a, &v| a.max(v.abs())))).filter(|&a| a > 0.0).collect();
        let mid = median(amax) / (6.0 * TYPICAL_BLOCK_SCALE);
        let mut order: Vec<usize> = (0..experts).collect();
        for k in (1..experts).rev() {
            order.swap(k, pick(&mut rng, k + 1));
        }
        for (e, &o) in order.iter().enumerate() {
            let u = o as f64 / (experts - 1) as f64 - 0.5;
            s.input_scale[e * 3 + 2] = (mid * DOWN_SCALE_SPREAD.powf(u)) as f32;
        }
        // Down weight_scale_2: one routed row's median |down| output comes out at 1.
        let ib = crate::fp4::quant_row_bytes(i);
        let mut md = vec![];
        for (&(_, e), hrow) in pairs.iter().zip(&hs) {
            let isd = s.input_scale[e * 3 + 2];
            let hq = crate::fp4::quantize_rows_f32(&hrow.iter().map(|&v| v as f32).collect::<Vec<_>>(), i, crate::fp4::global_scale(isd));
            let (ac, asf) = crate::fp4::unpermute_rows(&hq[..ib], i);
            for _ in 0..16 {
                let n = pick(&mut rng, h);
                let (wc, ws) = (&s.dn_codes[(e * h + n) * i / 2..][..i / 2], &s.dn_scales[(e * h + n) * i / 16..][..i / 16]);
                md.push((dot_q(&ac, &asf, wc, ws) * f64::from(isd)).abs());
            }
        }
        let md = median(md);
        for e in 0..experts {
            s.ws2[e * 3 + 2] = (1.0 / md * jitter(&mut rng)) as f32;
        }
        Ok(s)
    }

    /// The f64 reference over these experts.
    pub fn bank(&self) -> ExpertBank<'_> {
        ExpertBank { experts: self.experts, hidden: self.hidden, inter: self.inter, gu_codes: &self.gu_codes, gu_scales: &self.gu_scales,
            dn_codes: &self.dn_codes, dn_scales: &self.dn_scales, ws2: &self.ws2, input_scale: &self.input_scale }
    }

    /// The decode GEMV's buffers (`load_plan`'s grouped layout): `gate_up.weight`, `gate_up.scale`,
    /// `down.weight`, `down.scale`, every expert tile-packed and its scales `(K/16, N)` S0E5M3; and
    /// how many of the scale bytes are not normal (the loader's count, which a launch refuses).
    pub fn packed(&self) -> Result<([Vec<u8>; 4], u64)> {
        use crate::repack::{pack_fp4, s0e5m3_is_normal, scales_s0e5m3};
        let (e, h, i) = (self.experts, self.hidden, self.inter);
        let mut out = [vec![0u8; self.gu_codes.len()], vec![0u8; self.gu_scales.len()], vec![0u8; self.dn_codes.len()], vec![0u8; self.dn_scales.len()]];
        let [guw, gus, dnw, dns] = &mut out;
        for x in 0..e {
            let (gc, gs, dc, ds) = (2 * i * h / 2, 2 * i * h / 16, h * i / 2, h * i / 16);
            pack_fp4(&self.gu_codes[x * gc..][..gc], 2 * i, h, &mut guw[x * gc..][..gc])?;
            scales_s0e5m3(&self.gu_scales[x * gs..][..gs], 2 * i, h, &mut gus[x * gs..][..gs])?;
            pack_fp4(&self.dn_codes[x * dc..][..dc], h, i, &mut dnw[x * dc..][..dc])?;
            scales_s0e5m3(&self.dn_scales[x * ds..][..ds], h, i, &mut dns[x * ds..][..ds])?;
        }
        let nonnormal = out[1].iter().chain(&out[3]).filter(|&&b| !s0e5m3_is_normal(b)).count() as u64;
        Ok((out, nonnormal))
    }
}

/// Half the wider gap of the E2M1 grid on either side of `code`'s magnitude (0, 0.5, 1, 1.5, 2, 3,
/// 4, 6): the most an exact value can differ from the code it rounds to, in block-scale units.
pub fn half_step(code: u8) -> f64 {
    match code & 7 {
        0..=3 => 0.25,
        4 | 5 => 0.5,
        _ => 1.0,
    }
}

/// The largest finite E4M3 byte (448): the block scale the quantizer saturates to.
pub const E4M3_MAX: u8 = 0x7e;

/// How far one stored intermediate row (`fp4::quant_row_bytes(inter)` bytes, as `gate_up` wrote it)
/// is from the f64 values `refs` at columns `cols`, beyond half a code step at each value's block
/// scale (D8): the largest absolute excess, infinite for a non-finite decoded value.
///
/// The quantizer saturates (D9), so in a block whose scale byte is [`E4M3_MAX`] a reference beyond
/// the block's range, +-6 x 448 x `input_scale`, is compared as that bound.
///
/// The half step is at the kernel's own block scale, so a value check alone would pass a block
/// given too large a scale (its codes all round to 0 within half a step). When `cols` is the whole
/// row, each block's scale byte must also be within one E4M3 step (1/8, or 2^-9 below the normal
/// range) of the f64 scale amax / 6 / `input_scale`, or both must saturate; a block that is not
/// counts as an infinite excess.
pub fn intermediate_excess(stored: &[u8], inter: usize, input_scale: f32, cols: &[usize], refs: &[f64]) -> f64 {
    intermediate_excess_counted(stored, inter, input_scale, cols, refs).0
}

/// [`intermediate_excess`], and how many of the values were beyond a saturated block's range.
pub fn intermediate_excess_counted(stored: &[u8], inter: usize, input_scale: f32, cols: &[usize], refs: &[f64]) -> (f64, usize) {
    let (codes, scales) = crate::fp4::unpermute_rows(stored, inter);
    if cols.len() == inter && cols.iter().enumerate().all(|(j, &c)| j == c) {
        for (b, blk) in refs.chunks_exact(16).enumerate() {
            let want = blk.iter().fold(0f64, |a, &v| a.max(v.abs())) / 6.0 / f64::from(input_scale);
            let got = crate::fp4::e4m3(scales[b]);
            let ok = (scales[b] == E4M3_MAX && want >= 448.0) || (got - want).abs() <= (want / 8.0).max(2f64.powi(-9)) * (1.0 + 1e-9);
            if !ok {
                return (f64::INFINITY, 0);
            }
        }
    }
    let mut saturated = 0;
    let worst = cols.iter().zip(refs).map(|(&c, &r)| {
        let code = (codes[c / 2] >> (4 * (c & 1))) & 15;
        let byte = scales[c / 16];
        let scale = crate::fp4::e4m3(byte) * f64::from(input_scale);
        let r = if byte == E4M3_MAX && r.abs() > 6.0 * scale {
            saturated += 1;
            r.clamp(-6.0 * scale, 6.0 * scale)
        } else {
            r
        };
        let v = crate::fp4::e2m1(code) * scale;
        let d = ((v - r).abs() - half_step(code) * scale).max(0.0);
        if v.is_finite() && d.is_finite() { d } else { f64::INFINITY }
    }).fold(0.0, f64::max);
    (worst, saturated)
}

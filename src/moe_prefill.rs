//! Host side of the grouped NVFP4 W4A4 prefill of the routed experts (OpenSpec change
//! `add-nvfp4-prefill-gemm`): the route table the grouped kernels read (design.md D6), the staged
//! f64 references `verify` checks them against (D8), and the checks a launch must pass (5.4).
//!
//! The route table is the contract with SHA-777, which builds the same table on the device: the
//! kernels read routing from nothing else.
use crate::plan::MoePrefillPlan;
use anyhow::{bail, ensure, Result};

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
        ensure!(self.tokens == tokens && self.k == p.topk && self.bm == p.bm && self.experts == p.experts,
            "the route table was built for {} tokens, k = {}, BM = {}, {} experts; this launch is {tokens} tokens, k = {}, BM = {}, {} experts",
            self.tokens, self.k, self.bm, self.experts, p.topk, p.bm, p.experts);
        let bound = max_tiles(tokens, p.topk, p.experts, p.bm);
        ensure!(self.tiles.len() as u64 <= bound, "{} M-tiles exceed the grid bound {bound}", self.tiles.len());
        Ok(())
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
        self.check()?;
        let (h, i, k) = (self.hidden, self.inter, table.k as usize);
        let rb = crate::fp4::quant_row_bytes(i);
        ensure!(inter.len() == table.rows() * rb, "{} intermediate bytes for {} rows of {rb}", inter.len(), table.rows());
        ensure!(token < table.tokens as usize, "token {token} of {}", table.tokens);
        let mut out = vec![0f64; cols.len()];
        for s in 0..k {
            let r = table.slot_row[token * k + s] as usize;
            let expert = table.tiles.iter().find(|t| (t[1] as usize..(t[1] + t[2]) as usize).contains(&r)).map(|t| t[0] as usize)
                .ok_or_else(|| anyhow::anyhow!("row {r} is in no M-tile"))?;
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

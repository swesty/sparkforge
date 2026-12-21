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
        n("acc", t * h * 4, 16),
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

#[cfg(feature = "cuda")]
pub use device::{launch, Activations, DeviceRoutes, LayerExperts};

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
        /// F32 `[T][H]` accumulator the experts' output is added into; never cleared here.
        pub acc: &'a mut CudaSlice<f32>,
        /// F32 `[T k][H]` sorted `down` rows: [`Combine::Ordered`] only.
        pub down_rows: Option<&'a mut CudaSlice<f32>>,
    }

    fn bound<T>(s: &CudaStream, arg: &'static str, x: &CudaSlice<T>) -> Bound {
        Bound { arg, bytes: x.num_bytes(), addr: x.device_ptr(s).0 }
    }

    fn cfg(grid: [u32; 3], smem: u32) -> LaunchConfig {
        LaunchConfig { grid_dim: (grid[0], grid[1], grid[2]), block_dim: (256, 1, 1), shared_mem_bytes: smem }
    }

    /// Runs one layer's routed experts for `tokens` tokens on `e`'s stream, adding their output into
    /// `a.acc`: `quant_fp4_rows`, `gemm_moe_gate_up_fp4`, then `down` in `mode` (one atomic launch
    /// per N group, or the ordered rows and `moe_prefill_combine`). Nothing is launched unless
    /// [`check_launch`] passes on the bound buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(e: &Engine, p: &MoePrefillPlan, layer: &str, nonnormal: u64, tokens: u32, w: &LayerExperts, routes: &DeviceRoutes,
                  a: &mut Activations, mode: Combine) -> Result<()> {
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
        let f = |name: &str| e.func(name).with_context(|| format!("{name} is not loaded: the engine was built without a grouped plan"));
        let sm = u32::try_from(e.ctx().attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?;
        let tiles = u32::try_from(max_tiles(tokens, p.topk, p.experts, p.bm))?;
        let t = i32::try_from(tokens)?;
        // SAFETY: every pointer argument was checked above for its size and alignment against the
        // plan the kernels were generated from, and the argument order is the kernels' signatures.
        unsafe {
            s.launch_builder(f("quant_fp4_rows")?).arg(a.x).arg(w.input_scale).arg(&mut *a.q).arg(&t).launch(cfg([8 * sm, 1, 1], 0))?;
            s.launch_builder(f("gemm_moe_gate_up_fp4")?).arg(&*a.q).arg(&routes.row_token).arg(&routes.tiles).arg(&routes.tile_count)
                .arg(w.gate_up_weight).arg(w.gate_up_scale).arg(w.weight_scale_2).arg(w.input_scale).arg(&mut *a.inter)
                .launch(cfg([p.inter / 64, tiles, 1], p.gate_up_smem))?;
            let (down, out): (_, &mut CudaSlice<f32>) = match mode {
                Combine::Atomic => (f("gemm_moe_down_fp4")?, &mut *a.acc),
                Combine::Ordered => (f("gemm_moe_down_fp4_ordered")?, a.down_rows.as_deref_mut().context("ordered combine without down_rows")?),
            };
            for g in 0..p.hidden / 128 / p.down_group {
                let g = i32::try_from(g)?;
                s.launch_builder(down).arg(&*a.inter).arg(&routes.row_token).arg(&routes.row_weight).arg(&routes.tiles).arg(&routes.tile_count)
                    .arg(w.down_weight).arg(w.down_scale).arg(w.weight_scale_2).arg(w.input_scale).arg(&mut *out).arg(&g)
                    .launch(cfg([p.down_group, tiles, 1], p.down_smem))?;
            }
            if mode == Combine::Ordered {
                let rows = a.down_rows.as_deref().context("ordered combine without down_rows")?;
                s.launch_builder(f("moe_prefill_combine")?).arg(rows).arg(&routes.slot_row).arg(&mut *a.acc).arg(&t)
                    .launch(cfg([4 * sm, 1, 1], 0))?;
            }
        }
        Ok(())
    }
}

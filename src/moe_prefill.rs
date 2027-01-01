//! Host side of the grouped NVFP4 W4A4 prefill of the routed experts (OpenSpec change
//! `add-nvfp4-prefill-gemm`): the route table the grouped kernels read (design.md D6), the staged
//! f64 references `verify` checks them against (D8), and the checks a launch must pass (5.4).
//!
//! The route table is the contract with SHA-777, which builds the same table on the device: the
//! kernels read routing from nothing else.
use crate::plan::{MoeLayerPrefillPlan, MoePrefillPlan};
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
        // Top-k picks distinct experts (codex-review fp:c2c1da6e832b on #155).
        check_distinct(ids, kk)?;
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

    /// Checks every index the kernels follow, so a table changed after [`RouteTable::build`] (its
    /// fields are public) cannot send a launch outside its buffers (codex-review fp:7cce37e3dee0):
    /// - the four lists hold T k entries (tiles at most the grid bound);
    /// - each row's token is below T and its weight is finite;
    /// - `slot_row` is a permutation of the rows, and slot (t, s)'s row is token t's;
    /// - the M-tiles cover the rows in order, each of 1..=BM rows of one expert below E;
    /// - a token's k slots are k distinct experts.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.tokens > 0 && self.k > 0 && self.bm > 0 && self.experts > 0,
            "the table is for {} tokens, k = {}, BM = {}, {} experts: all must be above zero", self.tokens, self.k, self.bm, self.experts);
        let rows = usize::try_from(u64::from(self.tokens) * u64::from(self.k))?;
        ensure!(self.row_token.len() == rows && self.row_weight.len() == rows && self.slot_row.len() == rows,
            "{} row tokens, {} row weights and {} slot rows for {rows} routed rows", self.row_token.len(), self.row_weight.len(), self.slot_row.len());
        if let Some(r) = self.row_token.iter().position(|&t| t >= self.tokens) {
            bail!("row {r}'s token {} is not below {}", self.row_token[r], self.tokens);
        }
        if let Some(r) = self.row_weight.iter().position(|w| !w.is_finite()) {
            bail!("row {r}'s routing weight {} is not finite", self.row_weight[r]);
        }
        let mut seen = vec![false; rows];
        let k = self.k as usize;
        for (i, &r) in self.slot_row.iter().enumerate() {
            let (t, sl) = (i / k, i % k);
            ensure!((r as usize) < rows, "token {t}, slot {sl}: row {r} is not below {rows}");
            ensure!(!std::mem::replace(&mut seen[r as usize], true), "token {t}, slot {sl}: row {r} is another slot's too");
            ensure!(self.row_token[r as usize] as usize == t, "token {t}, slot {sl}: row {r} is token {}'s", self.row_token[r as usize]);
        }
        let bound = max_tiles(self.tokens, self.k, self.experts, self.bm);
        ensure!(self.tiles.len() as u64 <= bound, "{} M-tiles exceed the grid bound {bound}", self.tiles.len());
        let mut next = 0u64;
        for (i, &[e, first, n]) in self.tiles.iter().enumerate() {
            ensure!(e < self.experts, "M-tile {i}: expert {e} is not below {}", self.experts);
            ensure!(n >= 1 && n <= self.bm, "M-tile {i}: {n} rows, not 1..={}", self.bm);
            ensure!(u64::from(first) == next, "M-tile {i} starts at row {first}, not {next} where the tile before it ends");
            next += u64::from(n);
        }
        ensure!(next == rows as u64, "the M-tiles cover {next} rows of {rows}");
        let expert = self.row_expert()?;
        for (t, slots) in self.slot_row.chunks_exact(k).enumerate() {
            for a in 0..k {
                for b in a + 1..k {
                    let (ea, eb) = (expert[slots[a] as usize], expert[slots[b] as usize]);
                    ensure!(ea != eb, "token {t}: expert {ea} is in slots {a} and {b}; top-k picks distinct experts");
                }
            }
        }
        Ok(())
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
    /// token's k rows in slot order: the same bits every run, for verification and `generate --repeatable`.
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

/// Device bytes a MoE layer call's scratch (`MoePrefillScratch`) and route table hold at the plan's T.
pub fn scratch_bytes(l: &crate::plan::MoeLayerPrefillPlan, g: &MoePrefillPlan, mode: Combine) -> u64 {
    let (t, r, h) = (u64::from(l.tokens), u64::from(l.tokens) * u64::from(l.topk), u64::from(l.hidden));
    let rows = t * crate::fp4::quant_row_bytes(l.hidden as usize) as u64 + r * crate::fp4::quant_row_bytes(g.inter as usize) as u64;
    l.scratch.total() + rows + if mode == Combine::Ordered { r * h * 4 } else { 0 }
}

/// The one gate/up activation scale of a layer's `[E, 3]` (gate, up, down) `input_scale` table:
/// the grouped kernels quantize each token once, at `input_scale[0]`, for every expert (design.md
/// D2), which is right only when every gate and up scale is that value. Fails naming the first
/// expert and projection that differs, or any scale that is not finite and positive
/// (codex-review fp:2a875f8c409c).
pub fn layer_input_scale(input_scale: &[f32]) -> Result<f32> {
    ensure!(!input_scale.is_empty() && input_scale.len() % 3 == 0, "{} input scales are not [E, 3]", input_scale.len());
    let proj = ["gate", "up", "down"];
    if let Some(i) = input_scale.iter().position(|v| !(v.is_finite() && *v > 0.0)) {
        bail!("expert {} {} input_scale is {}, not finite and positive", i / 3, proj[i % 3], input_scale[i]);
    }
    let g = input_scale[0];
    if let Some(i) = (0..input_scale.len()).filter(|i| i % 3 != 2).find(|&i| input_scale[i].to_bits() != g.to_bits()) {
        bail!("expert {} {} input_scale is {:e}, but expert 0 gate's is {g:e}: the grouped kernels quantize every token once at one gate/up scale per layer",
            i / 3, proj[i % 3], input_scale[i]);
    }
    Ok(g)
}

/// The six buffers of one layer's routed experts a grouped launch reads, in [`needs`] order:
/// the decode GEMV's buffers by their loader names (`<experts>.gate_up.weight` and so on).
pub const LAYER_ARGS: [&str; 6] = ["gate_up.weight", "gate_up.scale", "down.weight", "down.scale", "weight_scale_2", "input_scale"];

/// One layer's routed experts, checked for the grouped kernels. Its fields are private and
/// [`GroupedLayer::check`] is its only constructor, which derives every per-layer fact from the
/// buffers it holds, so no separately built record can vouch for another layer's buffers
/// (codex-review fp:89ad6048b83f on #155). It borrows the buffers, so they cannot change while it
/// lives. `B` is the buffer type: `CudaSlice<u8>` on the GPU, anything in the host tests.
pub struct GroupedLayer<'a, B> {
    name: String,
    /// Experts, hidden width and expert width the buffers were checked for.
    dims: (u32, u32, u32),
    bufs: [&'a B; 6],
    bound: [Bound; 6],
    input_scale: f32,
    /// Whether the scales were read from `bufs` themselves ([`GroupedLayer::read_back`]), not from
    /// a caller's `read` (codex-review fp:bf4562fcc5bc). Device launches take only such a layer.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    own_reads: bool,
}

impl<'a, B> GroupedLayer<'a, B> {
    /// Checks `bufs` ([`LAYER_ARGS`] order) as layer `name` of plan `p`, reading the scale buffers
    /// once with `read`, and keeps them. Fails, naming the layer, when:
    /// - a buffer is not exactly one layer's size, or not aligned for its widest access (`view`
    ///   gives each buffer's bytes and address);
    /// - a `gate_up.scale` or `down.scale` byte is not a normal E4M3 scale: the kernels convert scales
    ///   by subtraction, which is wrong for those (design.md D3);
    /// - the gate and up `input_scale` values are not one finite, positive value ([`layer_input_scale`]);
    /// - a `weight_scale_2` value is not finite and positive.
    pub fn check(p: &MoePrefillPlan, name: &str, bufs: [&'a B; 6], view: impl Fn(&B) -> (usize, u64),
                 mut read: impl FnMut(&B) -> Result<Vec<u8>>) -> Result<Self> {
        let bound: [Bound; 6] = std::array::from_fn(|i| {
            let (bytes, addr) = view(bufs[i]);
            Bound { arg: LAYER_ARGS[i], bytes, addr }
        });
        for need in needs(p, 1, Combine::Atomic).into_iter().filter(|n| LAYER_ARGS.contains(&n.arg)) {
            let b = bound.iter().find(|b| b.arg == need.arg).expect("every layer argument is bound");
            check_bound(name, &need, b, 1)?;
        }
        for (i, what) in [(1, "gate_up.scale"), (3, "down.scale")] {
            let bytes = read(bufs[i]).with_context(|| format!("{name}: reading {what}"))?;
            let bad = bytes.iter().filter(|&&b| !crate::repack::s0e5m3_is_normal(b)).count();
            ensure!(bad == 0, "{name}: {bad} {what} bytes are zero or subnormal E4M3, which the grouped kernels' scale conversion reads wrong");
        }
        let f32s = |bytes: Vec<u8>| -> Vec<f32> { bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        let ws2 = f32s(read(bufs[4]).with_context(|| format!("{name}: reading weight_scale_2"))?);
        if let Some(i) = ws2.iter().position(|v| !(v.is_finite() && *v > 0.0)) {
            bail!("{name}: expert {} {} weight_scale_2 is {}, not finite and positive", i / 3, ["gate", "up", "down"][i % 3], ws2[i]);
        }
        let is = f32s(read(bufs[5]).with_context(|| format!("{name}: reading input_scale"))?);
        let input_scale = layer_input_scale(&is).with_context(|| name.to_string())?;
        Ok(Self { name: name.to_string(), dims: (p.experts, p.hidden, p.inter), bufs, bound, input_scale, own_reads: false })
    }

    /// Fails unless `actual`, each buffer's bytes and address read from the buffer itself in
    /// [`LAYER_ARGS`] order, is what [`GroupedLayer::check`] was given (codex-review fp:6ed7125dd877:
    /// `check` takes the caller's measurements, so a layer checked with false ones could carry an
    /// undersized buffer past every size check). The device calls make it before their first launch.
    pub fn check_measured(&self, actual: [(usize, u64); 6]) -> Result<()> {
        for (b, (bytes, addr)) in self.bound.iter().zip(actual) {
            ensure!((b.bytes, b.addr) == (bytes, addr), "{}: the {} buffer is {bytes} B at {addr:#x}; it was checked as {} B at {:#x}",
                self.name, b.arg, b.bytes, b.addr);
        }
        Ok(())
    }

    /// The layer's name, as checks and errors give it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The one gate/up `input_scale` of the layer.
    pub fn input_scale(&self) -> f32 {
        self.input_scale
    }
}

/// Fails unless `b` holds what `need` asks of it for a `tokens`-token launch of `layer`.
fn check_bound(layer: &str, need: &Need, b: &Bound, tokens: u32) -> Result<()> {
    if need.exact {
        ensure!(b.bytes == need.bytes, "{layer}: {} holds {} B; one layer's is {} B", need.arg, b.bytes, need.bytes);
    } else {
        ensure!(b.bytes >= need.bytes, "{layer}: {} holds {} B, short of the {} B {tokens} tokens need", need.arg, b.bytes, need.bytes);
    }
    ensure!(b.addr % need.align == 0, "{layer}: {} at {:#x} is not {}-byte aligned", need.arg, b.addr, need.align);
    Ok(())
}

/// Fails unless `src`, the source an engine compiled, holds the grouped kernels generated for `p`
/// (kernel-codegen "Grouped prefill launches go through a checked host call"): two plans of one
/// model share kernel names but not their N group or tile bound, so an engine built for one chunk
/// size must not launch with another's plan (codex-review fp:2bf00f15a8ba).
pub fn check_compiled(src: &str, p: &MoePrefillPlan) -> Result<()> {
    ensure!(src.contains(&crate::codegen::moe_prefill_source(p)),
        "the engine's grouped kernels were not generated for this plan ({} tokens, BM = {}, N group {}): build the engine from the plan it launches with",
        p.tokens, p.bm, p.down_group);
    Ok(())
}

/// The checks a grouped launch passes before anything runs (kernel-codegen "Grouped prefill
/// launches go through a checked host call"), on a `layer` that passed [`GroupedLayer::check`]. It
/// fails, naming what is wrong, when:
/// - `layer` was checked for another expert count or width than the plan's;
/// - `tokens` is zero or over the plan's tokens, or its M-tiles are over CUDA's grid height;
/// - the route table was built for another T, k, BM or expert count;
/// - a buffer [`needs`] lists is missing, short (or not exactly a weight buffer's size), or not
///   aligned for its widest access. The six layer buffers are `layer`'s own; `bound` gives the rest.
pub fn check_launch<B>(p: &MoePrefillPlan, l: &GroupedLayer<B>, tokens: u32, routes: RouteShape, mode: Combine, bound: &[Bound]) -> Result<()> {
    let layer = l.name();
    ensure!(l.dims == (p.experts, p.hidden, p.inter), "{layer}: checked for {} experts of {} x {}, but the plan is {} experts of {} x {}",
        l.dims.0, l.dims.1, l.dims.2, p.experts, p.hidden, p.inter);
    ensure!(tokens > 0, "{layer}: a grouped launch needs at least one token");
    ensure!(tokens <= p.tokens, "{layer}: a {tokens}-token chunk is over the {}-token grouped plan", p.tokens);
    let tiles = max_tiles(tokens, p.topk, p.experts, p.bm);
    ensure!(tiles <= u64::from(crate::plan::CUDA_MAX_GRID_Y), "{layer}: {tiles} M-tiles are over CUDA's grid height of {}", crate::plan::CUDA_MAX_GRID_Y);
    routes.check_for(p, tokens).with_context(|| layer.to_string())?;
    for need in needs(p, tokens, mode) {
        // The layer's own buffers first, so `bound` cannot stand in for them.
        let b = l.bound.iter().chain(bound).find(|b| b.arg == need.arg).ok_or_else(|| anyhow::anyhow!("{layer}: no {} buffer is bound", need.arg))?;
        check_bound(layer, &need, b, tokens)?;
    }
    Ok(())
}

// ---- The whole MoE layer at prefill (OpenSpec change `add-moe-prefill-layer`): the checks of a
// device route-table build and of a layer call, on the host. ----

/// Fails before any launch unless a device route-table build of `tokens` tokens can run under the
/// layer plan `l` (kernel-codegen "A device-built route table comes only from checked ids"): at
/// least one token and no more than the plan's T; ids and weights buffers of at least T k entries
/// and a counts buffer of at least the blocks' counts (`ids`, `weights` and `counts` are their
/// lengths in entries). Each refusal names both lengths.
pub fn check_table_build(l: &MoeLayerPrefillPlan, tokens: u32, ids: usize, weights: usize, counts: usize) -> Result<()> {
    check_route_block(l)?;
    ensure!(tokens > 0, "a route-table build needs at least one token");
    ensure!(tokens <= l.tokens, "a {tokens}-token route-table build is over the {}-token plan", l.tokens);
    let n = tokens as usize * l.topk as usize;
    ensure!(ids >= n, "the ids buffer holds {ids} entries; {tokens} tokens of {} need {n}", l.topk);
    ensure!(weights >= n, "the weights buffer holds {weights} entries; {tokens} tokens of {} need {n}", l.topk);
    let c = tokens.div_ceil(l.route_block) as usize * l.experts as usize;
    ensure!(counts >= c, "the counts buffer holds {counts} entries; {} blocks of {} experts need {c}", tokens.div_ceil(l.route_block), l.experts);
    Ok(())
}

/// The scratch buffers a layer call of `tokens` tokens binds besides the grouped stage's
/// ([`needs`]), with what each must hold: the layer plan's sizes for `tokens`
/// (kernel-planning "The MoE-layer prefill plan sizes the layer's scratch").
pub fn layer_needs(l: &MoeLayerPrefillPlan, tokens: u32) -> Vec<Need> {
    let s = crate::plan::MoeLayerScratch::for_tokens(tokens, l.experts, l.topk, l.hidden, l.shared_inter, 0, tokens.div_ceil(l.route_block));
    let n = |arg, bytes: u64, align| Need { arg, bytes: bytes as usize, exact: false, align };
    vec![
        n("logits", s.logits, 8), n("ids", s.ids, 4), n("weights", s.weights, 4), n("counts", s.counts, 4),
        n("shared_gates", s.shared_gates, 4),
        n("shared_x_values", s.shared_x_values, 16), n("shared_x_scales", s.shared_x_scales, l.shared_gate_up.scale_bytes.into()),
        n("shared_act_values", s.shared_act_values, 16), n("shared_act_scales", s.shared_act_scales, l.shared_down.scale_bytes.into()),
    ]
}

/// The shared expert's weight buffers that a layer call binds, each exactly one layer's: MXFP8 gate·up
/// `[2 si][H]` (the gate rows, then the up rows) and down `[H][si]`, a scale byte per 32 values.
pub fn shared_needs(l: &MoeLayerPrefillPlan) -> [Need; 4] {
    let values = 2 * l.shared_inter as usize * l.hidden as usize;
    let n = |arg, bytes, align| Need { arg, bytes, exact: true, align };
    [n("shared gate_up.weight", values, 16), n("shared gate_up.weight_scale", values / crate::mx8::BLOCK, l.shared_gate_up.scale_bytes.into()),
     n("shared down.weight", values / 2, 16), n("shared down.weight_scale", values / 2 / crate::mx8::BLOCK, l.shared_down.scale_bytes.into())]
}

/// Fails unless a route table built as `shape`, with buffers of `rows` rows and `tiles` M-tiles, can
/// be rebuilt for `tokens` tokens of these plans: the same k, BM and expert count (a rebuild keeps
/// them; codex-review fp:481d3ccd71ca), and room for the chunk's rows and M-tile bound. A layer call
/// runs it on a table it reuses before its first launch (codex-review fp:a0783ac4b4bf).
pub fn check_route_reuse(shape: RouteShape, rows: usize, tiles: usize, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, tokens: u32) -> Result<()> {
    ensure!((shape.k, shape.bm, shape.experts) == (l.topk, g.bm, l.experts),
        "the route table was made for k = {}, BM = {}, {} experts; this plan is k = {}, BM = {}, {} experts",
        shape.k, shape.bm, shape.experts, l.topk, g.bm, l.experts);
    let need = tokens as usize * l.topk as usize;
    let cap = usize::try_from(max_tiles(tokens, l.topk, l.experts, g.bm))?;
    ensure!(rows >= need && tiles >= cap, "the route table's buffers hold {rows} rows and {tiles} M-tiles; {tokens} tokens need {need} and {cap}");
    Ok(())
}

/// The route-table buffers a layer call builds itself, at the plan's size, before the grouped stage.
pub const ROUTE_ARGS: [&str; 5] = ["row_token", "row_weight", "slot_row", "tiles", "tile_count"];

/// What a layer call checks before its first launch (kernel-codegen "The MoE prefill layer launches
/// through one checked call"), on the host. It fails, naming the layer, when:
/// - `tokens` is zero or over the layer plan's T, or the grouped plan is not the layer plan's;
/// - `experts` was checked for another expert count or width than the grouped plan's, a GEMM tile's
///   N or K is not the layer's, or the chunk's M-tiles are over CUDA's grid height;
/// - a buffer the grouped stage binds ([`needs`], less the route table the call builds), a scratch
///   buffer of [`layer_needs`] or a shared weight of [`shared_needs`] is missing, of the wrong size
///   for `tokens`, or misaligned. The six expert buffers are `experts`' own; `bound` gives the rest.
pub fn check_layer<B>(l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, experts: &GroupedLayer<B>, tokens: u32, mode: Combine, bound: &[Bound]) -> Result<()> {
    let layer = experts.name();
    check_route_block(l).with_context(|| layer.to_string())?;
    ensure!(tokens > 0, "{layer}: a layer call needs at least one token");
    ensure!(tokens <= l.tokens, "{layer}: a {tokens}-token chunk is over the {}-token MoE-layer plan", l.tokens);
    ensure!((g.tokens, g.experts, g.topk, g.hidden) == (l.tokens, l.experts, l.topk, l.hidden),
        "{layer}: the grouped plan ({} tokens, {} experts, k = {}, hidden {}) is not the layer plan's ({} tokens, {} experts, k = {}, hidden {})",
        g.tokens, g.experts, g.topk, g.hidden, l.tokens, l.experts, l.topk, l.hidden);
    ensure!(experts.dims == (g.experts, g.hidden, g.inter), "{layer}: the experts were checked for {} experts of {} x {}, but the plan is {} experts of {} x {}",
        experts.dims.0, experts.dims.1, experts.dims.2, g.experts, g.hidden, g.inter);
    // The three GEMMs launch from their tiles' N and K, the buffers are checked from the layer's
    // dimensions: they must agree (codex-review fp:5dded52454a4).
    let (r, gu, dn) = (&l.router, &l.shared_gate_up, &l.shared_down);
    for (tile, want, what) in [((r.n, r.k), (l.experts, l.hidden), "router"), ((gu.n, gu.k), (2 * l.shared_inter, l.hidden), "shared gate_up"),
                               ((dn.n, dn.k), (l.hidden, l.shared_inter), "shared down")] {
        ensure!(tile == want, "{layer}: the {what} GEMM tile is N = {}, K = {}; the layer's dimensions make it N = {}, K = {}", tile.0, tile.1, want.0, want.1);
    }
    // The router's threads and shared memory launch as its tile's pinned fields make them; the stored
    // values must agree, or the plan was changed after the engine was built (codex-review
    // fp:e920ba112dff). The shared GEMMs launch from the manifest ([`check_shared_plan`]).
    ensure!(r.warps * 32 == r.threads() && r.smem_bytes == r.smem(),
        "{layer}: the router GEMM tile stores {} warps and {} bytes of shared memory; its BM, BN, BK, stages and warp width make {} and {}",
        r.warps, r.smem_bytes, r.threads() / 32, r.smem());
    let tiles = max_tiles(tokens, g.topk, g.experts, g.bm);
    ensure!(tiles <= u64::from(crate::plan::CUDA_MAX_GRID_Y), "{layer}: {tiles} M-tiles are over CUDA's grid height of {}", crate::plan::CUDA_MAX_GRID_Y);
    for c in layer_launches(l, g, tokens) {
        let [x, y, z] = c.grid;
        ensure!(x >= 1 && y >= 1 && z >= 1 && x <= i32::MAX as u32 && y <= crate::plan::CUDA_MAX_GRID_Y && z <= crate::plan::CUDA_MAX_GRID_Y && (1..=1024).contains(&c.block),
            "{layer}: a {tokens}-token call launches {} on a grid of {x} x {y} x {z} with {} threads, over CUDA's limits (x 2^31 - 1, y and z {}, 1,024 threads)",
            c.kernel, c.block, crate::plan::CUDA_MAX_GRID_Y);
    }
    for need in needs(g, tokens, mode).into_iter().filter(|n| !ROUTE_ARGS.contains(&n.arg)).chain(layer_needs(l, tokens)).chain(shared_needs(l)) {
        let b = experts.bound.iter().chain(bound).find(|b| b.arg == need.arg).ok_or_else(|| anyhow::anyhow!("{layer}: no {} buffer is bound", need.arg))?;
        check_bound(layer, &need, b, tokens)?;
    }
    Ok(())
}

/// Fails unless `gate_up` and `down`, the plans that the shared expert's compiled GEMMs launch with,
/// are the layer plan's.
pub fn check_shared_plan(l: &MoeLayerPrefillPlan, gate_up: &crate::plan::Mx8GemmPlan, down: &crate::plan::Mx8GemmPlan) -> Result<()> {
    for (kernel, plan) in [(gate_up, &l.shared_gate_up), (down, &l.shared_down)] {
        ensure!(kernel == plan, "gemm_{} was built for another plan ({} x {} at {} tokens) than the layer's gemm_{} ({} x {} at {} tokens)",
            kernel.linear, kernel.n, kernel.k, kernel.m, plan.linear, plan.n, plan.k, plan.m);
    }
    Ok(())
}

/// Fails unless a shared expert of `inter` columns at `hidden` is the layer's. Buffer sizes cannot tell
/// two shapes with as many values apart: 1,280 x 1,280 and 2,560 x 640.
pub fn check_shared_shape(l: &MoeLayerPrefillPlan, hidden: u32, inter: u32) -> Result<()> {
    ensure!((hidden, inter) == (l.hidden, l.shared_inter), "the shared expert's down is {hidden} x {inter}; the layer's is {} x {}", l.hidden, l.shared_inter);
    Ok(())
}

/// The largest difference between one token's device top-k weights `got` and the host's `want`, or
/// the first slot whose weight or difference is NaN or infinite (codex-review fp:74fe8ee1835c:
/// `f64::max` drops a NaN, so such a weight passed).
pub fn weight_error(got: &[f32], want: &[f64]) -> std::result::Result<f64, usize> {
    let mut worst = 0f64;
    for (j, (&g, &w)) in got.iter().zip(want).enumerate() {
        let d = (f64::from(g) - w).abs();
        if !d.is_finite() {
            return Err(j);
        }
        worst = worst.max(d);
    }
    Ok(worst)
}

/// Fails unless the plan's route block, which the table's buffers and launches divide by, is at
/// least one token (codex-review fp:3b05719aabaf: a plan changed to 0 panicked).
pub fn check_route_block(l: &MoeLayerPrefillPlan) -> Result<()> {
    ensure!(l.route_block > 0, "the layer plan's route block is 0 tokens; the route table counts tokens in blocks of at least 1");
    Ok(())
}

/// One kernel launch of a layer call: its grid and threads per block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub kernel: &'static str,
    pub grid: [u32; 3],
    pub block: u32,
}

/// Threads per block of `moe_route_scan` and `moe_route_scatter`: one per expert, in whole warps.
pub fn route_threads(experts: u32) -> u32 {
    experts.div_ceil(32) * 32
}

/// The grid of the shared expert's `silu_mul`: 8 columns per thread across, one token per row.
pub fn silu_grid(shared_inter: u32, tokens: u32) -> [u32; 3] {
    [(shared_inter / 8).div_ceil(256), tokens, 1]
}

/// Every launch of a `tokens`-token layer call whose geometry the plan sets, as the launch sites
/// compute it (they call the same functions). [`check_layer`] holds each to CUDA's limits before
/// anything launches (codex-review fp:d2f0092d5750). The grouped launches sized by the SM count
/// (`quant_fp4_rows`, `moe_prefill_combine`) and the MXFP8 quantizer's are left out.
pub fn layer_launches(l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, tokens: u32) -> Vec<Launch> {
    let tiles = u32::try_from(max_tiles(tokens, g.topk, g.experts, g.bm)).unwrap_or(u32::MAX);
    let (blocks, et) = (tokens.div_ceil(l.route_block.max(1)), route_threads(l.experts));
    let shared = |kernel, t: &crate::plan::Mx8GemmPlan| Launch { kernel, grid: [t.grid(tokens), 1, 1], block: t.warps * 32 };
    vec![
        Launch { kernel: "gemm_moe_router", grid: [l.router.grid(tokens), 1, 1], block: l.router.threads() },
        Launch { kernel: "moe_prefill_topk", grid: [tokens.div_ceil(8), 1, 1], block: 256 },
        Launch { kernel: "moe_route_count", grid: [blocks, 1, 1], block: 256 },
        Launch { kernel: "moe_route_scan", grid: [1, 1, 1], block: et },
        Launch { kernel: "moe_route_scatter", grid: [blocks, 1, 1], block: et },
        Launch { kernel: "gemm_moe_gate_up_fp4", grid: g.gate_up_grid(tiles), block: g.gate_up_threads() },
        Launch { kernel: "gemm_moe_down_fp4", grid: g.down_grid(tiles), block: 256 },
        Launch { kernel: "quant_mx8_fp4_rows_gate", grid: [tokens.div_ceil(8), 1, 1], block: 256 },
        shared("gemm_shared_act", &l.shared_gate_up),
        shared("gemm_shared_down_gated", &l.shared_down),
    ]
}

/// What [`SharedSteps`] checks of its call before it launches the separate steps for `tokens` tokens:
/// the count is the plan's or fewer and fits `silu_mul`'s one grid row per token, and `x`, the gate
/// row (`gate` bytes) and the plan agree. The GEMMs check their own operands.
pub fn check_shared_steps(l: &MoeLayerPrefillPlan, tokens: u32, x: usize, gate: usize) -> Result<()> {
    let h = l.hidden as usize;
    ensure!(tokens > 0 && tokens <= l.tokens, "the shared expert's steps take 1 to {} tokens, not {tokens}", l.tokens);
    let [_, y, _] = silu_grid(l.shared_inter, tokens);
    ensure!(y <= crate::plan::CUDA_MAX_GRID_Y, "{tokens} tokens launch silu_mul over CUDA's grid height of {}", crate::plan::CUDA_MAX_GRID_Y);
    ensure!(x >= tokens as usize * h, "x holds {x} values; {tokens} rows of {h} need {}", tokens as usize * h);
    ensure!(gate == h * 2, "the shared gate holds {gate} B; {h} BF16 is {} B", h * 2);
    Ok(())
}

/// Fails unless `src`, the source an engine compiled, holds the MoE-layer prefill kernels generated
/// for `l` with route M-tiles of `bm` rows, and one `silu_mul` of the shared expert's width: two
/// plans share kernel names but not their shapes.
pub fn check_layer_compiled(src: &str, l: &MoeLayerPrefillPlan, bm: u32) -> Result<()> {
    let core = crate::codegen::moe_layer_prefill_source(l, bm, true);
    ensure!(src.contains(&core), "the engine's MoE-layer prefill kernels were not generated for this plan ({} tokens, BM = {bm}): build the engine from the plan it launches with", l.tokens);
    // `silu_mul` may come from another path, so it is left out of `core`: its width must still be
    // the shared expert's (codex-review fp:5dded52454a4).
    let silu = format!("namespace silu_ns {{ constexpr int INTER = {}; ", l.shared_inter);
    ensure!(src.matches("namespace silu_ns {").count() == 1 && src.contains(&silu),
        "the engine's silu_mul was not generated for the shared expert's width {}: build the engine from the plan it launches with", l.shared_inter);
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
///
/// The file is opened as [`read_route_dir`] opens one, so a path that is not a regular file fails
/// without being opened.
pub fn read_routes(path: &std::path::Path, experts: u32) -> Result<LayerRoutes> {
    let Some(file) = open_route_file(path)? else { bail!("route file {} does not exist", path.display()) };
    read_open_routes(path, file, experts)
}

/// Reads and parses the routes from a file [`open_route_file`] opened at `path`.
fn read_open_routes(path: &std::path::Path, mut file: std::fs::File, experts: u32) -> Result<LayerRoutes> {
    use std::io::Read;
    let mut b = vec![];
    file.read_to_end(&mut b).with_context(|| format!("reading {}", path.display()))?;
    parse_routes(&b, experts).with_context(|| format!("route file {}", path.display()))
}

/// Opens a route file for reading, checking its type before the open and again on the handle
/// (codex-review fp:5a59f2985120, fp:ef4e1203d884). The path is looked up first, and a path whose
/// lookup finds anything but a regular file fails without being opened. The open passes
/// `O_NONBLOCK` on Unix, so a path swapped for a named pipe after the lookup cannot block it, and
/// [`open_checked`] then checks that the handle is the regular file the lookup found. A path
/// swapped for a device in the moment between the lookup and the open is opened once before that
/// check rejects it: an accepted residual risk (design.md of `check-opened-route-files`). The lookup
/// and the open both follow symlinks, so that risk extends to every directory on the resolved path,
/// not only the route directory (codex-review fp:8e215b9a7344).
/// `Ok(None)` when the path does not exist (a dangling symlink included); any other failure to look
/// it up fails naming the path.
fn open_route_file(path: &std::path::Path) -> Result<Option<std::fs::File>> {
    let found = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(anyhow::Error::new(e).context(format!("looking up route file {}", path.display()))),
    };
    ensure!(found.is_file(), "route file {} exists but is not a regular file ({:?})", path.display(), found.file_type());
    open_checked(path, &found).map(Some)
}

/// Opens `path`, which a lookup found to be the regular file `found`, without blocking, and fails
/// unless the handle is that same file: a regular file with `found`'s device and inode on Unix. A
/// file deleted after the lookup can have its inode number reused by a new regular file there,
/// which then passes; the handle is still a regular file, never a pipe or a device.
fn open_checked(path: &std::path::Path, found: &std::fs::Metadata) -> Result<std::fs::File> {
    #[cfg(unix)]
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NONBLOCK);
    let file = opts.open(path).with_context(|| format!("opening route file {}", path.display()))?;
    let m = file.metadata().with_context(|| format!("looking up route file {}", path.display()))?;
    #[cfg(unix)]
    let same = (m.dev(), m.ino()) == (found.dev(), found.ino());
    #[cfg(not(unix))]
    let same = found.is_file();
    ensure!(m.is_file() && same, "route file {} changed between its lookup and its open ({:?})", path.display(), m.file_type());
    Ok(file)
}

/// [`read_routes`] on bytes already read.
pub fn parse_routes(b: &[u8], experts: u32) -> Result<LayerRoutes> {
    ensure!(b.len() >= 8, "{} bytes, short of the 8-byte header", b.len());
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let (tokens, k) = (word(0), word(4));
    ensure!(tokens > 0 && k > 0, "the header says {tokens} tokens of {k} experts");
    // Checked: a header's product can pass any length check once it wraps (codex-review fp:a34813541cf8).
    let n = (tokens as usize).checked_mul(k as usize).filter(|n| n.checked_mul(8).is_some())
        .ok_or_else(|| anyhow::anyhow!("the header says {tokens} tokens of {k}: {} bytes of ids and weights is past this machine's address range", u128::from(tokens) * u128::from(k) * 8))?;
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
    // Every token of the file, before any expert weights are generated: a chunk's route table
    // refuses these too, but only once that chunk is replayed (codex-review fp:5c9bf3497da3).
    check_distinct(&ids, k as usize)?;
    if let Some(i) = weights.iter().position(|w| !w.is_finite()) {
        bail!("token {}, slot {}: routing weight {} is not finite", i / k as usize, i % k as usize, weights[i]);
    }
    Ok(LayerRoutes { tokens, k, ids, weights })
}

/// Fails at the first token of `ids` (`[tokens][k]`) that names one expert in two slots: top-k
/// picks distinct experts.
fn check_distinct(ids: &[i32], k: usize) -> Result<()> {
    for (t, tok) in ids.chunks_exact(k).enumerate() {
        if let Some((a, b)) = (0..k).flat_map(|a| (a + 1..k).map(move |b| (a, b))).find(|&(a, b)| tok[a] == tok[b]) {
            bail!("token {t}: expert id {} is in slots {a} and {b}; top-k picks distinct experts", tok[a]);
        }
    }
    Ok(())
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

/// vLLM's routed-expert-only bars for Flash Next's MoE prefill (sparkforge-probes
/// `SHA-759-moe-prefill-routes`, b12x on spark-5), as the bench prints them beside its routed sum.
pub const VLLM_ROUTED_BARS: &str = "vLLM b12x routed only: 1,766 ms real text (36.8 ms x 48 layers, 14,568 tokens), 1,366 ms random tokens (16K)";

/// One replayed layer's bench at the plan's tokens, in microseconds: its device route table, then
/// the routed stages and the whole routed launch (atomic).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerTimes {
    pub layer: u32,
    pub table_us: f64,
    pub gate_up_us: f64,
    pub down_us: f64,
    pub routed_us: f64,
}

/// The stages whose shapes are the same in every layer and do not depend on routing, timed once and
/// charged to every layer (design.md D9), in microseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnceTimes {
    pub router_us: f64,
    pub topk_us: f64,
    pub shared_us: f64,
}

/// The bench's sums over the replayed layers, in milliseconds (gpu-verification "The MoE prefill
/// bench covers every replayed layer").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenchSums {
    /// Layers summed, of the model's.
    pub layers: usize,
    pub of: u32,
    /// The routed experts (`gate_up`, `down`), per layer as timed.
    pub routed_ms: f64,
    /// The router GEMM and the top-k, charged once per layer.
    pub router_ms: f64,
    /// The device route table, per layer as timed.
    pub routing_ms: f64,
    /// The shared expert, whose first kernel also quantizes x for the routed experts, charged once per layer.
    pub shared_ms: f64,
    pub total_ms: f64,
}

impl BenchSums {
    /// Fails on no layers: a sum over nothing would read 0 ms (codex-review fp:7a8c23bab7ea).
    pub fn new(layers: &[LayerTimes], once: &OnceTimes, of: u32) -> Result<Self> {
        ensure!(!layers.is_empty(), "the bench timed no layer, so it has no sums");
        let n = layers.len() as f64;
        let routed_ms = layers.iter().map(|l| l.routed_us).sum::<f64>() / 1e3;
        let routing_ms = layers.iter().map(|l| l.table_us).sum::<f64>() / 1e3;
        let (router_ms, shared_ms) = (n * (once.router_us + once.topk_us) / 1e3, n * once.shared_us / 1e3);
        Ok(Self { layers: layers.len(), of, routed_ms, router_ms, routing_ms, shared_ms, total_ms: routed_ms + router_ms + routing_ms + shared_ms })
    }

    /// The summary the bench prints: "MoE ms per 16K prefill" with each sum, how many layers they
    /// cover, and vLLM's bars beside the routed sum.
    pub fn line(&self, tokens: u32) -> String {
        let cover = if self.layers as u32 == self.of { format!("{} layers", self.layers) } else { format!("the sums cover {} of {} layers", self.layers, self.of) };
        format!("MoE ms per {}K prefill ({cover}): routed {:.1} [{VLLM_ROUTED_BARS}], router {:.1} (GEMM + top-k), routing {:.1} (route table), shared {:.1} (with x's quantizer for both experts), total {:.1}",
            tokens / 1024, self.routed_ms, self.router_ms, self.routing_ms, self.shared_ms, self.total_ms)
    }
}

impl LayerTimes {
    /// One layer's bench row: the routed launch and its stages, and the route table.
    pub fn line(&self) -> String {
        format!("layer {}: routed {:.2} ms (gate_up {:.2}, down {:.2}), route table {:.3} ms", self.layer, self.routed_us / 1e3,
            self.gate_up_us / 1e3, self.down_us / 1e3, self.table_us / 1e3)
    }
}

/// Copies of a weight buffer of `bytes` that a timed loop rotates over so that each launch reads
/// its weights from DRAM: enough to span 3 x L2.
pub fn rotation_copies(bytes: u64, l2_bytes: u64) -> usize {
    usize::try_from((3 * l2_bytes).div_ceil(bytes.max(1))).unwrap_or(usize::MAX).max(1)
}

/// Copies of the shared expert's MXFP8 weights that its timed loop rotates over.
pub fn shared_rotation(l: &MoeLayerPrefillPlan, l2_bytes: u64) -> usize {
    rotation_copies(shared_needs(l).iter().map(|n| n.bytes as u64).sum(), l2_bytes)
}

/// Reads every present route file in `dir` for a model of `layers` layers (`l<LL>.bin`, design.md
/// D8 of SHA-759), in layer order, each checked to route `k` experts per token. Each file is opened
/// by [`open_route_file`] and read before the next is opened, so the read holds one descriptor at a
/// time (codex-review fp:f803fa072aec). Only a layer whose path does not exist is absent: a path
/// that is not a regular file, or any other error looking one up, fails naming the path, so neither
/// can pass for an absent layer (codex-review fp:e5c8204401aa, fp:2fe53df1e03d). The table check and
/// the bench both take these routes, so the bench times the routes the table check read, whatever
/// happens to the files afterwards (codex-review fp:7a8c23bab7ea, fp:16557e21750a). Fails when no
/// file is present.
pub fn read_route_dir(dir: &std::path::Path, layers: u32, experts: u32, k: u32) -> Result<Vec<(u32, LayerRoutes)>> {
    let mut all = vec![];
    for layer in 0..layers {
        let path = dir.join(format!("l{layer:02}.bin"));
        let Some(file) = open_route_file(&path)? else { continue };
        let routes = read_open_routes(&path, file, experts)?;
        ensure!(routes.k == k, "{}: {} experts per token, but the model routes {k}", path.display(), routes.k);
        all.push((layer, routes));
    }
    ensure!(!all.is_empty(), "{}: no route files l00.bin..l{:02}.bin", dir.display(), layers.saturating_sub(1));
    Ok(all)
}

impl RouteTable {
    /// The first field where `self` and `other` differ, with its index: `shape`, then `row_token`,
    /// `row_weight` (bitwise), `slot_row` and `tiles` (a length mismatch is at the shorter length).
    /// `None` when they are bitwise equal (gpu-verification "The device route table is checked
    /// bitwise against the host table").
    pub fn first_difference(&self, other: &RouteTable) -> Option<String> {
        fn first<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
            a.iter().zip(b).position(|(x, y)| x != y).or((a.len() != b.len()).then(|| a.len().min(b.len())))
        }
        if self.shape() != other.shape() {
            return Some(format!("shape ({:?} against {:?})", self.shape(), other.shape()));
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        [("row_token", first(&self.row_token, &other.row_token)), ("row_weight", first(&bits(&self.row_weight), &bits(&other.row_weight))),
         ("slot_row", first(&self.slot_row, &other.slot_row)), ("tiles", first(&self.tiles, &other.tiles))]
            .into_iter().find_map(|(f, i)| i.map(|i| format!("{f}[{i}]")))
    }
}

/// `x` (a multiple of 16 values) rounded as the W4A4 prefill rounds an activation row, then to BF16:
/// each 16-value block quantized to NVFP4 at `input_scale` ([`crate::fp4::quantize_block`], as
/// `quant_fp4_rows` and the `gate_up` epilogue do) and dequantized as the GEMM uses it, code x E4M3
/// block scale x `input_scale`. The real-weight check feeds these rows to the W4A16 decode kernels,
/// so that both sides compute the same math (gpu-verification "Real-weight MoE prefill matches
/// decode").
pub fn nvfp4_round_bf16(x: &[f32], input_scale: f32) -> Vec<u16> {
    assert!(x.len().is_multiple_of(16), "{} values are not whole 16-value blocks", x.len());
    let g = crate::fp4::global_scale(input_scale);
    x.as_chunks::<16>().0.iter().flat_map(|b| {
        let (e, codes) = crate::fp4::quantize_block(b, g);
        let ev = crate::fp4::e4m3(e);
        (0..16).map(move |i| {
            let c = codes[i / 2] >> (4 * (i % 2)) & 0xf;
            crate::reference::f2bf((crate::fp4::e2m1(c) * ev * f64::from(input_scale)) as f32)
        })
    }).collect()
}

/// One routed slot's intermediate as the real-weight check stages it (gpu-verification "Real-weight
/// MoE prefill matches decode"): the prefill's stored row (`fp4::quant_row_bytes(n)` bytes, codes in
/// K order, as `gemm_moe_gate_up_fp4` wrote it) against decode's BF16 activation `act` for the same
/// token and expert, both at the expert's `down` `input_scale`.
#[derive(Debug, Clone, PartialEq)]
pub struct InterStage {
    /// The stored row dequantized as `down` reads it: code x E4M3 block scale x `input_scale`.
    pub values: Vec<f64>,
    /// The largest |stored - decode| over its block's step s = max(block scale, 2^-9) x `input_scale`
    /// (the E2M1 grid is spaced at most 2 s apart, so a stored value one code away from decode's
    /// rounding is within 2 s, plus the half step of that rounding).
    pub worst_steps: f64,
    /// Values whose code or block scale differs from decode's activation rounded the same way.
    pub flips: usize,
    /// Blocks whose stored scale is larger than any the prefill's quantizer could have picked
    /// within [`INTER_STEPS`] of decode's activation ([`scale_fits`]), or whose largest code is
    /// smaller than the quantizer gives its block's largest value under that scale
    /// ([`min_top_code`]), or whose scale byte is 0 with a nonzero magnitude code: the quantizer
    /// writes byte 0 only with zero codes (codex-review fp:c1a8b5550875). Any fails the stage.
    pub bad_scales: usize,
}

/// Whether a stored block scale byte could come from a quantizer whose values are within
/// [`INTER_STEPS`] steps of decode's activation block of absolute maximum `amax` (codex-review
/// fp:b3a8c345f9c6: zero codes under an inflated scale are within a few steps of anything). With
/// S the stored scale and A = amax / (6 `input_scale`), the quantizer picked S as the E4M3 rounding of
/// its own block's A', so S <= (17/16) A' + 2^-10; each stored value is within a step of the
/// prefill's activation and W = [`INTER_STEPS`] steps of decode's, so |A' - A| <= (W + 1) max(S, 2^-9) / 6.
/// Hence S (1 - (17/16)(W + 1)/6) <= (17/16) A + 2^-10 once S >= 2^-9; a smaller S needs no bound.
/// A NaN or negative byte never fits. A scale too small is caught by the steps themselves.
pub fn scale_fits(byte: u8, amax: f64, input_scale: f32) -> bool {
    if byte > E4M3_MAX {
        return false;
    }
    let s = crate::fp4::e4m3(byte);
    let a = amax / (6.0 * f64::from(input_scale));
    s < 2f64.powi(-9) || s * (1.0 - 17.0 / 16.0 * (INTER_STEPS + 1.0) / 6.0) <= 17.0 / 16.0 * a + 2f64.powi(-10)
}

/// The smallest magnitude code (0..=7, E2M1 0 to 6) the quantizer can give a block's largest value
/// under the stored scale byte `b` (codex-review fp:150deb030315: zero codes under a scale of 0.5 are
/// within the step bar of a block of ones, and that scale fits it). The quantizer picks b as the E4M3
/// rounding of y = amax g / 6 and codes amax at amax g / S = 6 y / S, so the smallest y that rounds to
/// b gives the smallest code: 7 (the value 6) for every normal scale, less for some subnormal ones.
/// The f32 rounding of the quantizer's products is covered by a 2^-20 margin toward the lower code.
/// Byte 0 (zero codes) and a byte over [`E4M3_MAX`] give 0.
pub fn min_top_code(b: u8) -> u8 {
    static TABLE: std::sync::OnceLock<[u8; 128]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u8; 128];
        for b in 1..=E4M3_MAX {
            // Bisect the positive f32s (ordered by their bits) for the first that rounds to b.
            let (mut lo, mut hi) = ((crate::fp4::e4m3(b - 1) as f32).to_bits(), (crate::fp4::e4m3(b) as f32).to_bits());
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if crate::fp4::e4m3_encode(f32::from_bits(mid)) >= b { hi = mid } else { lo = mid }
            }
            let r = 6.0 * f64::from(f32::from_bits(hi)) / crate::fp4::e4m3(b);
            t[usize::from(b)] = crate::fp4::e2m1_encode((r * (1.0 - 2f64.powi(-20))) as f32) & 7;
        }
        t
    });
    t.get(usize::from(b)).copied().unwrap_or(0)
}

/// Stages one slot's intermediate: see [`InterStage`]. `act.len()` is `n`, a multiple of 16.
pub fn inter_stage(stored: &[u8], act: &[u16], input_scale: f32) -> Result<InterStage> {
    let n = act.len();
    ensure!(n.is_multiple_of(16) && stored.len() == crate::fp4::quant_row_bytes(n), "a {}-byte row for {n} values", stored.len());
    let (codes, scales) = crate::fp4::unpermute_rows(stored, n);
    let is = f64::from(input_scale);
    let d: Vec<f32> = act.iter().map(|&v| crate::reference::bf2f(v)).collect();
    let want = crate::fp4::quantize_rows_f32(&d, n, crate::fp4::global_scale(input_scale));
    let (wc, ws) = crate::fp4::unpermute_rows(&want, n);
    let (mut values, mut worst_steps, mut flips) = (Vec::with_capacity(n), 0f64, 0usize);
    let bad_scales = d.as_chunks::<16>().0.iter().zip(&scales).zip(codes.as_chunks::<8>().0)
        .filter(|((blk, &b), cb)| {
            let top = cb.iter().map(|&c| (c & 7).max((c >> 4) & 7)).max().unwrap_or(0);
            !scale_fits(b, blk.iter().fold(0f64, |m, &v| m.max(f64::from(v).abs())), input_scale) || top < min_top_code(b) || (b == 0 && top != 0)
        }).count();
    for j in 0..n {
        let p = crate::fp4::dequant(&codes, &scales, n, 0, j) * is;
        let step = crate::fp4::e4m3(scales[j / 16]).max(2f64.powi(-9)) * is;
        let r = (p - f64::from(d[j])).abs() / step;
        worst_steps = if r.is_nan() || worst_steps.is_nan() { f64::NAN } else { worst_steps.max(r) };
        flips += usize::from(p != crate::fp4::dequant(&wc, &ws, n, 0, j) * is);
        values.push(p);
    }
    Ok(InterStage { values, worst_steps, flips, bad_scales })
}

/// `f(0..n)` in order, split across the machine's threads (the f64 references).
pub fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(8, |c| c.get()).min(n.max(1));
    let per = n.div_ceil(threads.max(1)).max(1);
    let f = &f;
    std::thread::scope(|sc| {
        let parts: Vec<_> = (0..n).step_by(per).map(|lo| sc.spawn(move || (lo..(lo + per).min(n)).map(f).collect::<Vec<T>>())).collect();
        parts.into_iter().flat_map(|p| p.join().expect("a reference thread panicked")).collect()
    })
}

/// A layer call's routed intermediate, checked independently of the device's own stages
/// (codex-review fp:247f27d74360): the staged layer reference starts `down` from the device's
/// intermediate, so a `gate_up` that never ran would pass it.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutedCheck {
    /// Bytes of the device's quantized x that differ from the host quantizer's.
    pub quant_bad: usize,
    /// The largest excess of a stored intermediate value over the values that round to its code,
    /// from the host's f64 SiLU(gate) x up of the host-quantized x, scaled by the largest |want|.
    pub gate_up_err: f64,
    /// Sorted rows checked, and values whose reference saturates the code range.
    pub rows: usize,
    pub saturated: usize,
}

/// [`RoutedCheck`] for one layer call: `q` is the device's quantized x (`quant_fp4_rows`, at the
/// layer's gate/up input scale `input_scale`), `inter` its intermediate rows in `table`'s sorted
/// order. Every slot of `tokens` is checked at every column, and every row at `cols`, each from the
/// host's quantization of `x`, not the device's.
#[allow(clippy::too_many_arguments)]
pub fn routed_check(bank: &ExpertBank, x: &[u16], input_scale: f32, table: &RouteTable, q: &[u8], inter: &[u8], tokens: &[usize], cols: &[usize]) -> Result<RoutedCheck> {
    let (h, i, k) = (bank.hidden, bank.inter, table.k as usize);
    let (qh, qi) = (crate::fp4::quant_row_bytes(h), crate::fp4::quant_row_bytes(i));
    let host = crate::fp4::quantize_rows(x, h, crate::fp4::global_scale(input_scale));
    ensure!(q.len() >= host.len(), "{} quantized bytes for {} tokens of {qh}", q.len(), x.len() / h);
    ensure!(inter.len() >= table.rows() * qi, "{} intermediate bytes for {} rows of {qi}", inter.len(), table.rows());
    let quant_bad = q.iter().zip(&host).filter(|(a, b)| a != b).count();
    let row_expert = table.row_expert()?;
    let every: Vec<usize> = (0..i).collect();
    let rows: Vec<(usize, &[usize])> = tokens.iter().flat_map(|&t| (0..k).map(move |sl| (t, sl)))
        .map(|(t, sl)| (table.slot_row[t * k + sl] as usize, &every[..]))
        .chain((0..table.rows()).map(|r| (r, cols))).collect();
    let per = par_map(rows.len(), |n| -> Result<(f64, f64, usize)> {
        let (row, cols) = rows[n];
        let (tok, ex) = (table.row_token[row] as usize, row_expert[row] as usize);
        let want = bank.gate_up(&host[tok * qh..][..qh], ex, cols)?;
        let amax = want.iter().fold(0f64, |a, &v| a.max(v.abs()));
        let (excess, saturated) = intermediate_excess_counted(&inter[row * qi..][..qi], i, bank.input_scale[ex * 3 + 2], cols, &want);
        Ok((excess, amax, saturated))
    }).into_iter().collect::<Result<Vec<_>>>()?;
    let (excess, amax, saturated) = per.iter().fold((0f64, 0f64, 0usize), |(a, b, c), &(x, y, z)| {
        (if x.is_nan() || a.is_nan() { f64::NAN } else { a.max(x) }, b.max(y), c + z)
    });
    let gate_up_err = if excess.is_finite() { excess / amax.max(1e-30) } else { f64::INFINITY };
    Ok(RoutedCheck { quant_bad, gate_up_err, rows: rows.len(), saturated })
}

/// The bound [`InterStage::worst_steps`] is held to: one E2M1 step (at most 2 block-scale units) plus
/// the half step of rounding (at most 1).
pub const INTER_STEPS: f64 = 3.0;

/// One token's atomic-mode output against its ordered-mode output, in units of the bound
/// (gpu-verification "Atomic adds round at the running sum"), taken column by column. The atomic
/// mode adds each of the k weighted f32 `rows` into the shared expert's gated BF16 `seed` (read
/// from the device, not inferred from the rounded output: codex-review fp:fbf452fceaf6) as
/// `atomicAdd(bf16, bf16_rn(row))`: the row rounds to BF16, then the running sum does. The ordered
/// mode sums in f32 and rounds once. With u = 2^-8 and M = |seed| + sum |row|, every running sum
/// and every pre-rounding sum is at most U = (1 + u)^(k+1) M in any order, since
/// |bf16(v)| <= (1 + u)|v| even across a power of two (codex-review fp:a9d3a2c36843). So each
/// rounding of a sum is at most H = half a BF16 step at U, and
///   |atomic - ordered| <= (nz + 1) H + sum |bf16(row) - row| + k 2^-24 U,
/// where nz counts rows that are not zero in BF16 (a zero add rounds nothing) and the last term
/// bounds the ordered mode's f32 sum. The bound is sound, not complete: it can pass a wrong value
/// that stays within it. At most 1 passes; a NaN or infinite difference is infinite.
pub fn atomic_steps(seed: &[u16], ordered: &[u16], atomic: &[u16], rows: &[&[f32]]) -> f64 {
    let bf = |v: u16| f64::from(crate::reference::bf2f(v));
    let k = rows.len() as i32;
    let u = 2f64.powi(-8);
    ordered.iter().zip(atomic).enumerate().map(|(c, (&o, &a))| {
        let d = (bf(a) - bf(o)).abs();
        if d == 0.0 {
            return 0.0;
        }
        let (mut m, mut row_err, mut nz) = (bf(seed[c]).abs(), 0f64, 0u32);
        for r in rows {
            let (v, b) = (f64::from(r[c]), bf(crate::reference::f2bf(r[c])));
            m += v.abs();
            row_err += (b - v).abs();
            nz += u32::from(b != 0.0);
        }
        let top = (1.0 + u).powi(k + 1) * m;
        let half = if top > 0.0 { 2f64.powi(top.log2().floor().max(-126.0) as i32 - 8) } else { 0.0 };
        let allow = f64::from(nz + 1) * half + row_err + f64::from(k) * 2f64.powi(-24) * top;
        if allow > 0.0 && d.is_finite() && allow.is_finite() { d / allow } else { f64::INFINITY }
    }).fold(0f64, f64::max)
}

/// A chunk's atomic-mode accumulator against its ordered-mode one, every token and column: the worst
/// [`atomic_steps`] and its token. `seed`, `ordered` and `atomic` are `[T][hidden]` BF16;
/// `down_rows` are the ordered run's `[T k][hidden]` f32 rows in sorted order.
pub fn atomic_worst(table: &RouteTable, hidden: usize, seed: &[u16], ordered: &[u16], atomic: &[u16], down_rows: &[f32]) -> Result<(f64, usize)> {
    let (tu, k) = (table.tokens as usize, table.k as usize);
    ensure!([seed.len(), ordered.len(), atomic.len()] == [tu * hidden; 3] && down_rows.len() == table.rows() * hidden,
        "seed, ordered and atomic hold {}, {} and {} values and the rows {}, for {tu} tokens, {} rows and {hidden} columns",
        seed.len(), ordered.len(), atomic.len(), down_rows.len(), table.rows());
    let per = par_map(tu, |t| {
        let rows: Vec<&[f32]> = table.slot_row[t * k..][..k].iter().map(|&r| &down_rows[r as usize * hidden..][..hidden]).collect();
        atomic_steps(&seed[t * hidden..][..hidden], &ordered[t * hidden..][..hidden], &atomic[t * hidden..][..hidden], &rows)
    });
    Ok(per.into_iter().enumerate().fold((0f64, 0usize), |w, (t, r)| if r > w.0 { (r, t) } else { w }))
}

/// Compares one token's selected `ids` (the device's, from its f32 logits) with a routing of its f64
/// logits `l64`, where `bound[e]` bounds expert e's f32 logit error (gpu-verification "The prefill
/// router and top-k are checked against f64"). Returns whether the selections differ, which is
/// allowed only when some f32 logits within each expert's own bound make `ids` the top k: a cutoff
/// tie. The most favourable such logits are each selected expert's largest f32 at or below
/// l64 + bound and each unselected one's smallest f32 at or above l64 - bound (codex-review
/// fp:56f2c6c795f6), so that holds exactly when every selected s ranks above every unselected o
/// there: hi(s) > lo(o), or hi(s) = lo(o) with s < o, since the device gives an exact tie to the
/// lower id (fp:e265bbc450aa, fp:16a90adc4436). The pair to check is the selected expert with the
/// lowest upper end (the highest id among equals) and the unselected one with the highest lower end
/// (the lowest id among equals). When the selections differ, every interval must be finite and hold
/// an f32. Both the f64 routing and the ends hold -0 equal to +0 (fp:65087a3a3e52). Fails naming
/// that pair.
pub fn ids_match_f64(ids: &[u32], l64: &[f64], bound: &[f64]) -> Result<bool> {
    let k = ids.len();
    ensure!(k > 0 && k <= l64.len() && bound.len() == l64.len(), "{k} ids for {} logits and {} bounds", l64.len(), bound.len());
    // Adding +0 turns -0 into +0, so total_cmp orders them as one value and the lower id wins.
    let mut order: Vec<usize> = (0..l64.len()).collect();
    order.sort_by(|&a, &b| (l64[b] + 0.0).total_cmp(&(l64[a] + 0.0)).then(a.cmp(&b)));
    let want: std::collections::BTreeSet<usize> = order[..k].iter().copied().collect();
    let got: std::collections::BTreeSet<usize> = ids.iter().map(|&e| e as usize).collect();
    ensure!(got.len() == k && got.iter().all(|&e| e < l64.len()), "the ids {ids:?} are not {k} distinct experts below {}", l64.len());
    if got == want {
        return Ok(false);
    }
    let (hi64, lo64) = (|e: usize| l64[e] + bound[e], |e: usize| l64[e] - bound[e]);
    if let Some(e) = (0..l64.len()).find(|&e| !(hi64(e).is_finite() && lo64(e).is_finite())) {
        bail!("the ids {ids:?} differ from the f64 routing, and expert {e}'s interval is not finite: f64 logit {:.6e}, bound {:.3e}", l64[e], bound[e]);
    }
    // The f64 sums are rounded; the ends come from the exact sums (codex-review fp:1d43ee683c60).
    let (hi, lo) = (|e: usize| f32_at_or_below(l64[e], bound[e]), |e: usize| f32_at_or_above(l64[e], -bound[e]));
    // A nonempty interval of finite ends has finite f32 ends: hi <= f32::MAX, lo >= -f32::MAX, lo <= hi.
    if let Some(e) = (0..l64.len()).find(|&e| lo(e) > hi(e)) {
        bail!("the ids {ids:?} differ from the f64 routing, and no f32 logit lies within expert {e}'s bound: f64 logit {:.9e}, bound {:.3e}", l64[e], bound[e]);
    }
    // Finite ends compare with partial_cmp, which holds -0 equal to +0.
    let by = |a: f32, b: f32| a.partial_cmp(&b).expect("finite");
    let low = *got.iter().min_by(|&&a, &&b| by(hi(a), hi(b)).then(b.cmp(&a))).expect("k > 0");
    let high = (0..l64.len()).filter(|e| !got.contains(e)).min_by(|&a, &b| by(lo(b), lo(a)).then(a.cmp(&b)));
    if let Some(o) = high {
        ensure!(hi(low) > lo(o) || (hi(low) == lo(o) && low < o),
            "expert {low} is selected over expert {o}, which its bound cannot reach{}: f64 logits {:.9e} + {:.3e} and {:.9e} - {:.3e}, f32 ends {:.9e} and {:.9e}",
            if hi(low) == lo(o) { " (an exact tie goes to the lower id)" } else { "" }, l64[low], bound[low], l64[o], bound[o], hi(low), lo(o));
    }
    Ok(true)
}

/// `a + b` rounded to f64, and the rounding error: `s + e` is exactly `a + b` (Knuth's TwoSum, for
/// a finite `s`).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// The largest f32 at or below the exact `a + b` (-inf below -f32::MAX), for a finite f64 sum. The
/// error is under half an f64 step of the sum, far under an f32 step, so it matters only when the
/// rounded sum is itself an f32: an exact sum just below it takes the f32 below.
fn f32_at_or_below(a: f64, b: f64) -> f32 {
    let (s, e) = two_sum(a, b);
    let r = s as f32;
    let r = if f64::from(r) > s { r.next_down() } else { r };
    if f64::from(r) == s && e < 0.0 { r.next_down() } else { r }
}

/// The smallest f32 at or above the exact `a + b` (+inf above f32::MAX), for a finite f64 sum.
fn f32_at_or_above(a: f64, b: f64) -> f32 {
    let (s, e) = two_sum(a, b);
    let r = s as f32;
    let r = if f64::from(r) < s { r.next_up() } else { r };
    if f64::from(r) == s && e > 0.0 { r.next_up() } else { r }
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

/// Copies of a weight set a timed stage rotates through, when each of its launches reads
/// `stage_bytes`, so that c x `stage_bytes` is at least 3 x L2. For the grouped bench, whose
/// launches may read their experts in any order, use [`bench_stage_copies`].
pub fn bench_copies(stage_bytes: u64, l2_bytes: u64) -> usize {
    usize::try_from((3 * l2_bytes).div_ceil(stage_bytes.max(1))).unwrap_or(usize::MAX).max(1)
}

/// One expert's `down` weight and scale bytes (H x I at 9/16 byte): what the `down` stage reads
/// per touched expert, over all its N groups (codex-review fp:dfc5fae18bf2). `gate_up` reads twice
/// that, the whole layer three times.
pub fn down_expert_bytes(hidden: u32, inter: u32) -> u64 {
    u64::from(hidden) * u64::from(inter) * 9 / 16
}

/// Copies of the expert table a timed stage rotates over so that no launch reads expert bytes
/// that the previous 3 x L2 bytes of reads could have left in L2, whatever order each launch's
/// blocks run in. `launches` is one step of the rotation: the expert bytes each launch of the stage
/// reads from one copy, all distinct. Step n, every launch of the stage, reads copy n mod c, as the
/// bench binds one copy per timed iteration (codex-review fp:1140edae93e1).
///
/// The blocks of one launch have no fixed order, so a launch may read an expert slice last and the
/// same launch on the same copy, c steps later, read it first. Between those two reads only the
/// launches in between are certain to run: the other c - 1 copies' steps and the rest of this
/// copy's, c x S - b, where S is the step's bytes and b the launch's own (codex-review
/// fp:c59c0b7bd307). The count is the least c for which that is at least 3 x L2 for the step's
/// largest launch.
pub fn order_free_copies(launches: &[u64], l2_bytes: u64) -> usize {
    let step = launches.iter().fold(0u64, |a, &b| a.saturating_add(b)).max(1);
    let largest = launches.iter().copied().max().unwrap_or(0);
    usize::try_from((3 * l2_bytes).saturating_add(largest).div_ceil(step)).unwrap_or(usize::MAX).max(1)
}

/// The grouped bench's timed stages for `touched` experts on plan `p`, each as one rotation step of
/// expert bytes per launch ([`order_free_copies`]): `gate_up` alone (one launch, twice `down`'s bytes
/// per expert); `down` alone, atomic or ordered (one launch per N group, [`MoePrefillPlan::down_groups`],
/// each reading its columns of every touched expert); and the routed layer (`gate_up`, then the
/// `down` launches). The quantizer and the combine read no expert bytes.
pub fn bench_stages(p: &MoePrefillPlan, touched: usize) -> [Vec<u64>; 3] {
    let down = (touched as u64).saturating_mul(down_expert_bytes(p.hidden, p.inter));
    let groups = p.down_groups().max(1);
    let downs = vec![down / u64::from(groups); groups as usize];
    let layer = std::iter::once(2 * down).chain(downs.iter().copied()).collect();
    [vec![2 * down], downs, layer]
}

/// Copies the grouped bench allocates for `touched` experts on plan `p`: the most any timed stage
/// ([`bench_stages`]) needs ([`order_free_copies`]). `gate_up` alone, one launch a step, always needs
/// two, so consecutive launches never read the same copy.
pub fn bench_stage_copies(p: &MoePrefillPlan, touched: usize, l2_bytes: u64) -> usize {
    bench_stages(p, touched).iter().map(|s| order_free_copies(s, l2_bytes)).max().unwrap_or(1)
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
pub use device::{launch, layer, shared_seed, Activations, CheckedIds, DeviceRoutes, Grouped, LayerExperts, LayerWeights, MoePrefillScratch, SharedKernels, SharedSteps, SharedWeights};
/// The bench's single stages of [`layer`], unchecked: for `verify --bench`, after a layer call passed
/// on the same buffers.
#[cfg(feature = "cuda")]
pub(crate) use device::{gemm_launch as bench_gemm, shared as bench_shared, shared_act, shared_down, separate_quantizers, shared_quant};

#[cfg(feature = "cuda")]
mod device {
    use super::{check_compiled, check_launch, check_layer, check_route_reuse, check_shared_plan, check_shared_steps, check_table_build, max_tiles, Bound, Combine, GroupedLayer, RouteShape, RouteTable};
    use crate::plan::{MoeLayerPrefillPlan, MoePrefillPlan};
    use crate::codegen::Mx8Epilogue;
    use crate::prefill::{mx8_gemm, mx8_gemm_act, mx8_gemm_gated, mx8_quantize, Mx8Gemm, Mx8View};
    use crate::runtime::Engine;
    use anyhow::{Context, Result};
    use cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
    use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
    use std::sync::Arc;

    /// One layer's routed experts: the decode GEMV's buffers, by their loader names
    /// (`load_plan`'s `<experts>.gate_up.weight` and so on), with no second copy. A launch takes
    /// them only as a [`GroupedLayer`] ([`GroupedLayer::read_back`]).
    #[derive(Clone, Copy)]
    pub struct LayerExperts<'a> {
        pub gate_up_weight: &'a CudaSlice<u8>,
        pub gate_up_scale: &'a CudaSlice<u8>,
        pub down_weight: &'a CudaSlice<u8>,
        pub down_scale: &'a CudaSlice<u8>,
        /// F32 `[E, 3]` (gate, up, down), as bytes.
        pub weight_scale_2: &'a CudaSlice<u8>,
        pub input_scale: &'a CudaSlice<u8>,
    }

    impl<'a> GroupedLayer<'a, CudaSlice<u8>> {
        /// [`GroupedLayer::check`] on device buffers: copies the two scale buffers, `weight_scale_2`
        /// and `input_scale` to the host once (about 160 MB for a Flash Next layer) and checks them.
        pub fn read_back(stream: &Arc<CudaStream>, p: &MoePrefillPlan, name: &str, w: &LayerExperts<'a>) -> Result<Self> {
            let bufs = [w.gate_up_weight, w.gate_up_scale, w.down_weight, w.down_scale, w.weight_scale_2, w.input_scale];
            let mut l = Self::check(p, name, bufs, |b| (b.num_bytes(), b.device_ptr(stream).0), |b| Ok(stream.memcpy_dtov(b)?))?;
            stream.synchronize()?;
            l.own_reads = true;
            Ok(l)
        }

        /// Fails unless [`GroupedLayer::check_measured`] passes against the six device buffers' own
        /// sizes and addresses, and the layer came from [`GroupedLayer::read_back`], whose scale
        /// checks read those buffers themselves (codex-review fp:bf4562fcc5bc: [`GroupedLayer::check`]
        /// takes the caller's reads, so a layer checked with fabricated ones would launch on the
        /// real scales).
        pub fn check_allocations(&self, s: &CudaStream) -> Result<()> {
            self.check_measured(self.bufs.map(|b| (b.num_bytes(), b.device_ptr(s).0)))?;
            anyhow::ensure!(self.own_reads, "{}: the layer's scales were not read from its own buffers; a device launch takes only a layer from read_back", self.name);
            Ok(())
        }
    }

    /// A chunk's route table on the device, made only by [`DeviceRoutes::upload`] from a table that
    /// passed [`RouteTable::validate`]: its fields are private, so the indices the kernels follow
    /// are the checked ones. SHA-777's device-built table needs its own checked constructor.
    pub struct DeviceRoutes {
        shape: RouteShape,
        row_token: CudaSlice<u32>,
        row_weight: CudaSlice<f32>,
        slot_row: CudaSlice<u32>,
        /// Four u32 per M-tile (expert, first row, rows, 0), at least the grid bound's entries.
        tiles: CudaSlice<u32>,
        tile_count: CudaSlice<u32>,
    }

    impl DeviceRoutes {
        /// Checks `t` ([`RouteTable::validate`]) and copies it to the device, its tiles padded to the
        /// grid bound for its tokens.
        pub fn upload(stream: &Arc<CudaStream>, t: &RouteTable) -> Result<Self> {
            t.validate().context("the route table")?;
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

    impl DeviceRoutes {
        /// Builds a chunk's route table on the device (design.md D3) from `ids`, the only source a
        /// device-built table takes: the prefill top-k's output in this layer call, or host routes
        /// that passed [`RouteTable::build`]. Its buffers are sized for the plan's T, so
        /// [`DeviceRoutes::rebuild`] can reuse them for any chunk up to T. `counts` is the per-block
        /// count scratch (`[blocks][E]` u32). Nothing is launched unless every check passes.
        pub fn build(e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, ids: &CheckedIds, counts: &mut CudaSlice<u32>) -> Result<Self> {
            let mut r = Self::empty(e.stream(), l, g)?;
            r.rebuild(e, l, g, ids, counts)?;
            Ok(r)
        }

        /// A table for no tokens, with buffers for the plan's T. A layer call that finds it in its
        /// scratch allocates nothing, which a graph capture needs.
        pub fn empty(s: &Arc<CudaStream>, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan) -> Result<Self> {
            let rows = l.tokens as usize * l.topk as usize;
            let cap = usize::try_from(max_tiles(l.tokens, l.topk, l.experts, g.bm))?;
            Ok(Self {
                shape: RouteShape { tokens: 0, k: l.topk, bm: g.bm, experts: l.experts },
                row_token: s.alloc_zeros(rows)?, row_weight: s.alloc_zeros(rows)?, slot_row: s.alloc_zeros(rows)?,
                tiles: s.alloc_zeros(cap * 4)?, tile_count: s.alloc_zeros(1)?,
            })
        }

        /// [`check_route_reuse`] on this table's shape and buffers.
        pub fn fits(&self, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, tokens: u32) -> Result<()> {
            let rows = self.row_token.len().min(self.row_weight.len()).min(self.slot_row.len());
            check_route_reuse(self.shape, rows, self.tiles.len() / 4, l, g, tokens)
        }

        /// [`DeviceRoutes::build`] into this table's buffers: `moe_route_count`, `moe_route_scan`,
        /// then `moe_route_scatter`. The table is for `ids`' tokens afterwards; a table made for
        /// another k, BM or expert count is refused ([`check_route_reuse`]).
        pub fn rebuild(&mut self, e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, ids: &CheckedIds, counts: &mut CudaSlice<u32>) -> Result<()> {
            e.check_moe_layer(l, g.bm)?;
            anyhow::ensure!((ids.k, ids.experts) == (l.topk, l.experts), "the ids are for k = {} of {} experts; the layer plan is k = {} of {}", ids.k, ids.experts, l.topk, l.experts);
            anyhow::ensure!((g.tokens, g.topk, g.experts) == (l.tokens, l.topk, l.experts), "the grouped plan is not the layer plan's");
            let tokens = ids.tokens;
            check_table_build(l, tokens, ids.ids.len(), ids.weights.len(), counts.len())?;
            self.fits(l, g, tokens)?;
            for k in ["moe_route_count", "moe_route_scan", "moe_route_scatter"] {
                e.func(k).with_context(|| format!("{k} is not loaded: the engine was built without a MoE-layer prefill plan"))?;
            }
            let (s, t) = (e.stream(), i32::try_from(tokens)?);
            let (blocks, ethreads) = (tokens.div_ceil(l.route_block), super::route_threads(l.experts));
            let c = |grid: u32, block: u32| LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
            // The shape changes first: a failure below leaves a table no launch accepts.
            self.shape.tokens = 0;
            // SAFETY: the buffers passed `check_table_build` and the length checks above for `tokens`
            // tokens, the engine compiled this plan's kernels, and the argument order is each kernel's.
            unsafe {
                s.launch_builder(e.func("moe_route_count").unwrap()).arg(ids.ids).arg(&mut *counts).arg(&t).launch(c(blocks, 256))?;
                s.launch_builder(e.func("moe_route_scan").unwrap()).arg(&mut *counts).arg(&mut self.tiles).arg(&mut self.tile_count).arg(&t).launch(c(1, ethreads))?;
                s.launch_builder(e.func("moe_route_scatter").unwrap()).arg(ids.ids).arg(ids.weights).arg(&*counts)
                    .arg(&mut self.row_token).arg(&mut self.row_weight).arg(&mut self.slot_row).arg(&t).launch(c(blocks, ethreads))?;
            }
            self.shape.tokens = tokens;
            Ok(())
        }

        /// Poisons the table for verification (codex-review fp:5e8f0719fcea): marks it unbuilt first,
        /// as a failed [`DeviceRoutes::rebuild`] leaves it, so neither [`DeviceRoutes::download`] nor
        /// a grouped launch accepts it until a rebuild succeeds (codex-review fp:3134d3edbb6d). Then
        /// fills it with values a rebuild always overwrites: every row names token 0 with a NaN
        /// weight, every slot row 0, and no M-tile, so every index stays in range. The k, BM and
        /// expert count are kept, so the table can still be rebuilt.
        pub(crate) fn invalidate(&mut self, s: &Arc<CudaStream>) -> Result<()> {
            self.shape.tokens = 0;
            s.memset_zeros(&mut self.row_token)?;
            s.memset_zeros(&mut self.slot_row)?;
            s.memset_zeros(&mut self.tiles)?;
            s.memset_zeros(&mut self.tile_count)?;
            let nan = vec![f32::NAN; self.row_weight.len()];
            s.memcpy_htod(&nan, &mut self.row_weight)?;
            Ok(())
        }

        /// The table as the host reads it: its rows, slot rows and the M-tiles up to the tile count.
        /// Fails on a table that is not built: poisoned, or after a failed rebuild.
        pub fn download(&self, s: &Arc<CudaStream>) -> Result<RouteTable> {
            let RouteShape { tokens, k, bm, experts } = self.shape;
            anyhow::ensure!(tokens > 0, "the route table is not built: it was poisoned or its last rebuild failed");
            let rows = tokens as usize * k as usize;
            let count = s.memcpy_dtov(&self.tile_count)?[0] as usize;
            let words = s.memcpy_dtov(&self.tiles)?;
            anyhow::ensure!(count * 4 <= words.len(), "the tile count {count} is past the {} M-tiles the table holds", words.len() / 4);
            Ok(RouteTable {
                tokens, k, bm, experts,
                row_token: s.memcpy_dtov(&self.row_token.slice(0..rows))?,
                row_weight: s.memcpy_dtov(&self.row_weight.slice(0..rows))?,
                slot_row: s.memcpy_dtov(&self.slot_row.slice(0..rows))?,
                tiles: words[..count * 4].chunks_exact(4).map(|w| [w[0], w[1], w[2]]).collect(),
            })
        }

        /// What the table was built for.
        pub fn shape(&self) -> RouteShape {
            self.shape
        }
    }

    /// A chunk's top-k ids and weights on the device (`[T][k]` each), as a route-table build takes
    /// them (kernel-codegen "A device-built route table comes only from checked ids"): made only by
    /// the prefill top-k ([`CheckedIds::topk`]) or from host routes that pass [`RouteTable::build`]
    /// ([`CheckedIds::upload`]). It borrows the buffers, so they cannot change before the build.
    pub struct CheckedIds<'a> {
        ids: &'a CudaSlice<i32>,
        weights: &'a CudaSlice<f32>,
        tokens: u32,
        k: u32,
        experts: u32,
    }

    impl<'a> CheckedIds<'a> {
        /// Runs `moe_prefill_topk` on the f32 router logits of `tokens` tokens into `ids` and
        /// `weights`. Fails before launching unless the buffers hold `tokens` tokens' worth.
        pub fn topk(e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, logits: &CudaSlice<f32>, ids: &'a mut CudaSlice<i32>,
                    weights: &'a mut CudaSlice<f32>, tokens: u32) -> Result<Self> {
            e.check_moe_layer(l, g.bm)?;
            anyhow::ensure!(tokens > 0 && tokens <= l.tokens, "a {tokens}-token top-k is not 1..={} tokens", l.tokens);
            let (n, ne) = (tokens as usize * l.topk as usize, tokens as usize * l.experts as usize);
            anyhow::ensure!(logits.len() >= ne, "the logits buffer holds {} floats; {tokens} tokens of {} experts need {ne}", logits.len(), l.experts);
            anyhow::ensure!(ids.len() >= n, "the ids buffer holds {} entries; {tokens} tokens of {} need {n}", ids.len(), l.topk);
            anyhow::ensure!(weights.len() >= n, "the weights buffer holds {} entries; {tokens} tokens of {} need {n}", weights.len(), l.topk);
            let f = e.func("moe_prefill_topk").context("moe_prefill_topk is not loaded: the engine was built without a MoE-layer prefill plan")?;
            let t = i32::try_from(tokens)?;
            let cfg = LaunchConfig { grid_dim: (tokens.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: the buffers hold `tokens` tokens' logits, ids and weights (checked above), and
            // the argument order is the kernel's.
            unsafe { e.stream().launch_builder(f).arg(logits).arg(&mut *ids).arg(&mut *weights).arg(&t).launch(cfg)? };
            Ok(Self { ids, weights, tokens, k: l.topk, experts: l.experts })
        }

        /// Checks host routes (`[tokens][k]` ids and weights) with [`RouteTable::build`] and
        /// [`RouteTable::validate`] (ids in range and distinct per token, weights finite), then
        /// copies them into `ids` and `weights`. Nothing is copied unless they pass.
        pub fn upload(s: &Arc<CudaStream>, l: &MoeLayerPrefillPlan, host_ids: &[i32], host_weights: &[f32], tokens: u32,
                      ids: &'a mut CudaSlice<i32>, weights: &'a mut CudaSlice<f32>) -> Result<Self> {
            anyhow::ensure!(tokens > 0 && tokens <= l.tokens, "a {tokens}-token route upload is not 1..={} tokens", l.tokens);
            RouteTable::build(host_ids, host_weights, tokens, l.topk, l.experts, 1)?.validate()?;
            let n = host_ids.len();
            anyhow::ensure!(ids.len() >= n && weights.len() >= n, "the ids and weights buffers hold {} and {} entries; {tokens} tokens of {} need {n}", ids.len(), weights.len(), l.topk);
            s.memcpy_htod(host_ids, &mut ids.slice_mut(0..n))?;
            s.memcpy_htod(host_weights, &mut weights.slice_mut(0..n))?;
            Ok(Self { ids, weights, tokens, k: l.topk, experts: l.experts })
        }

        /// The ids and weights as the host reads them, `[tokens][k]` each.
        pub fn download(&self, s: &Arc<CudaStream>) -> Result<(Vec<i32>, Vec<f32>)> {
            let n = self.tokens as usize * self.k as usize;
            Ok((s.memcpy_dtov(&self.ids.slice(0..n))?, s.memcpy_dtov(&self.weights.slice(0..n))?))
        }

        pub fn tokens(&self) -> u32 {
            self.tokens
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
        cfg_block(grid, 256, smem)
    }

    fn cfg_block(grid: [u32; 3], block: u32, smem: u32) -> LaunchConfig {
        LaunchConfig { grid_dim: (grid[0], grid[1], grid[2]), block_dim: (block, 1, 1), shared_mem_bytes: smem }
    }

    /// One layer's grouped launch, bound to its buffers after [`check_launch`] passed on them. It
    /// holds the layer and activations it was checked with, so each stage runs only on checked
    /// buffers; the bench times the stages one by one.
    pub struct Grouped<'r, 'b> {
        e: &'r Engine,
        p: &'r MoePrefillPlan,
        /// The checked layer's buffers.
        w: LayerExperts<'r>,
        routes: &'r DeviceRoutes,
        a: &'r mut Activations<'b>,
        mode: Combine,
        sm: u32,
        tiles: u32,
        tokens: i32,
    }

    impl<'r, 'b> Grouped<'r, 'b> {
        /// Checks that `e` compiled `p`'s grouped kernels ([`check_compiled`]) and the buffers
        /// ([`check_launch`]), and binds them. Nothing is launched.
        #[allow(clippy::too_many_arguments)]
        pub fn bind(e: &'r Engine, p: &'r MoePrefillPlan, l: &'r GroupedLayer<'r, CudaSlice<u8>>, tokens: u32,
                    routes: &'r DeviceRoutes, a: &'r mut Activations<'b>, mode: Combine) -> Result<Self> {
            check_compiled(e.source(), p).with_context(|| l.name().to_string())?;
            let s = e.stream();
            l.check_allocations(s)?;
            let [gate_up_weight, gate_up_scale, down_weight, down_scale, weight_scale_2, input_scale] = l.bufs;
            let w = LayerExperts { gate_up_weight, gate_up_scale, down_weight, down_scale, weight_scale_2, input_scale };
            let mut b = vec![
                bound(s, "x", a.x), bound(s, "q", a.q), bound(s, "inter", a.inter), bound(s, "acc", a.acc),
                bound(s, "row_token", &routes.row_token), bound(s, "row_weight", &routes.row_weight),
                bound(s, "slot_row", &routes.slot_row), bound(s, "tiles", &routes.tiles), bound(s, "tile_count", &routes.tile_count),
            ];
            if let Some(d) = a.down_rows.as_deref() {
                b.push(bound(s, "down_rows", d));
            }
            check_launch(p, l, tokens, routes.shape, mode, &b)?;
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
                    .launch(cfg_block(p.gate_up_grid(self.tiles), p.gate_up_threads(), p.gate_up_smem))?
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
            for g in 0..p.down_groups() {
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
                unsafe { b.arg(&g).launch(cfg(p.down_grid(self.tiles), p.down_smem))? };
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
            self.run_quantized()
        }

        /// [`Grouped::run`] on a `q` that already holds x's rows: [`layer`]'s first shared launch writes them.
        pub fn run_quantized(&mut self) -> Result<()> {
            self.gate_up()?;
            self.down()?;
            if self.mode == Combine::Ordered {
                self.combine()?;
            }
            Ok(())
        }
    }

    /// A MoE layer call's scratch, sized by the plans for their T once and reused across layers
    /// (design.md D6). The fields are public for the checks that read them back; a layer call
    /// checks every one against the plan's size for its chunk before launching.
    pub struct MoePrefillScratch {
        /// F32 `[T][E]` router logits.
        pub logits: CudaSlice<f32>,
        /// The top-k's `[T][k]` ids and weights.
        pub ids: CudaSlice<i32>,
        pub weights: CudaSlice<f32>,
        /// U32 `[blocks][E]`.
        pub counts: CudaSlice<u32>,
        /// F32 `[T]`: each token's shared-expert gate.
        pub shared_gates: CudaSlice<f32>,
        /// The shared expert's quantized inputs, x and then its activation: E4M3 `[T][H]` and `[T][si]`,
        /// with a UE8M0 scale per 32 values.
        pub shared_x_values: CudaSlice<u8>,
        pub shared_x_scales: CudaSlice<u8>,
        pub shared_act_values: CudaSlice<u8>,
        pub shared_act_scales: CudaSlice<u8>,
        /// x's NVFP4 rows, the grouped stage's sorted intermediate, and in ordered mode its f32
        /// sorted `down` rows.
        pub q: CudaSlice<u8>,
        pub inter: CudaSlice<u8>,
        pub down_rows: Option<CudaSlice<f32>>,
        /// The route table, built by the first layer call and rebuilt by each one after it.
        pub routes: Option<DeviceRoutes>,
    }

    impl MoePrefillScratch {
        /// Allocates every buffer at its planned size for T; `ordered` adds the ordered mode's rows
        /// (T k x H f32, 1.68 GB for Flash Next at 16K: verification only).
        pub fn new(s: &Arc<CudaStream>, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, ordered: bool) -> Result<Self> {
            let (t, k, h) = (l.tokens as usize, l.topk as usize, l.hidden as usize);
            let sc = &l.scratch;
            Ok(Self {
                logits: s.alloc_zeros(t * l.experts as usize)?,
                ids: s.alloc_zeros(t * k)?,
                weights: s.alloc_zeros(t * k)?,
                counts: s.alloc_zeros(usize::try_from(sc.counts / 4)?)?,
                shared_gates: s.alloc_zeros(usize::try_from(sc.shared_gates / 4)?)?,
                shared_x_values: s.alloc_zeros(usize::try_from(sc.shared_x_values)?)?,
                shared_x_scales: s.alloc_zeros(usize::try_from(sc.shared_x_scales)?)?,
                shared_act_values: s.alloc_zeros(usize::try_from(sc.shared_act_values)?)?,
                shared_act_scales: s.alloc_zeros(usize::try_from(sc.shared_act_scales)?)?,
                q: s.alloc_zeros(t * crate::fp4::quant_row_bytes(h))?,
                inter: s.alloc_zeros(t * k * crate::fp4::quant_row_bytes(g.inter as usize))?,
                down_rows: if ordered { Some(s.alloc_zeros(t * k * h)?) } else { None },
                routes: None,
            })
        }

        /// The scratch buffers as the layer check sees them.
        fn bound(&self, s: &CudaStream) -> Vec<Bound> {
            let mut b = vec![
                bound(s, "logits", &self.logits), bound(s, "ids", &self.ids), bound(s, "weights", &self.weights), bound(s, "counts", &self.counts),
                bound(s, "shared_gates", &self.shared_gates),
                bound(s, "shared_x_values", &self.shared_x_values), bound(s, "shared_x_scales", &self.shared_x_scales),
                bound(s, "shared_act_values", &self.shared_act_values), bound(s, "shared_act_scales", &self.shared_act_scales),
                bound(s, "q", &self.q), bound(s, "inter", &self.inter),
            ];
            if let Some(d) = &self.down_rows {
                b.push(bound(s, "down_rows", d));
            }
            b
        }
    }

    /// One layer's MXFP8 shared expert, the buffers that decode reads: the packed gate·up (gate rows,
    /// then up rows) and down, E4M3 `[N][K]` and UE8M0 `[N][K / 32]`.
    #[derive(Clone, Copy)]
    pub struct SharedWeights<'a> {
        /// The widths these buffers were loaded or made with, which [`layer`] compares with its plan's.
        pub hidden: u32,
        pub inter: u32,
        pub gate_up_weight: &'a CudaSlice<u8>,
        pub gate_up_scale: &'a CudaSlice<u8>,
        pub down_weight: &'a CudaSlice<u8>,
        pub down_scale: &'a CudaSlice<u8>,
    }

    /// The shared expert's kernels, found once for every layer's call: the three a layer call launches,
    /// and the two plain GEMMs that [`SharedSteps`] launches in place of the folded ones.
    pub struct SharedKernels<'a> {
        quant: &'a CudaFunction,
        act: Mx8Gemm<'a>,
        gated: Mx8Gemm<'a>,
        gate_up: Mx8Gemm<'a>,
        down: Mx8Gemm<'a>,
    }

    impl<'a> SharedKernels<'a> {
        /// Fails unless `g` was generated for `p` and `e` loaded from `g`.
        pub fn new(p: &'a crate::plan::Plan, g: &'a crate::codegen::Generated, e: &'a Engine) -> Result<Self> {
            Ok(Self {
                act: Mx8Gemm::with_epilogue(p, g, e, "shared_gate_up", Mx8Epilogue::Activation)?,
                gated: Mx8Gemm::with_epilogue(p, g, e, "shared_down", Mx8Epilogue::Gated)?,
                quant: e.func("quant_mx8_fp4_rows_gate").context("quant_mx8_fp4_rows_gate is not loaded")?,
                gate_up: Mx8Gemm::new(p, g, e, "shared_gate_up")?,
                down: Mx8Gemm::new(p, g, e, "shared_down")?,
            })
        }
    }

    /// One layer's weights for a MoE prefill call, all as loaded: the BF16 router `[E][H]` and shared
    /// gate `[H]`, the MXFP8 shared expert, and the checked routed experts.
    #[derive(Clone, Copy)]
    pub struct LayerWeights<'a> {
        pub router: &'a CudaSlice<u8>,
        pub gate: &'a CudaSlice<u8>,
        pub shared: SharedWeights<'a>,
        pub experts: &'a GroupedLayer<'a, CudaSlice<u8>>,
    }

    /// Launches the BF16 prefill GEMM `gemm_<tile.linear>`: C = A . W^T for `tokens` rows. The
    /// caller checked the buffers against the tile's N and K.
    pub(crate) fn gemm_launch<W: cudarc::driver::DeviceRepr, C: cudarc::driver::DeviceRepr>(e: &Engine, t: &crate::plan::GemmTile, a: &CudaSlice<u16>, w: &CudaSlice<W>,
                                                                                 c: &mut CudaSlice<C>, tokens: u32) -> Result<()> {
        let name = format!("gemm_{}", t.linear);
        let f = e.func(&name).with_context(|| format!("{name} is not loaded"))?;
        let m = i32::try_from(tokens)?;
        let cfg = LaunchConfig { grid_dim: (t.grid(tokens), 1, 1), block_dim: (t.threads(), 1, 1), shared_mem_bytes: t.smem() };
        // SAFETY: the layer call checked A, W and C for `tokens` rows of this tile's N and K; the
        // argument order is the GEMM's.
        unsafe { e.stream().launch_builder(f).arg(a).arg(w).arg(c).arg(&m).launch(cfg)? };
        Ok(())
    }

    /// One MoE layer at prefill for `tokens` tokens of `x` (BF16 `[T][H]`), written into `acc` (BF16
    /// `[T][H]`, whatever it held): router GEMM, top-k, route table, x's quantizer for both
    /// kinds of expert, the shared expert and its gated write, then `gate_up` and `down` (and in ordered
    /// mode the slot-order combine). Every check runs before the first launch (kernel-codegen "The MoE prefill layer
    /// launches through one checked call").
    #[allow(clippy::too_many_arguments)]
    pub fn layer(e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, sk: &SharedKernels, w: &LayerWeights, x: &CudaSlice<u16>, tokens: u32,
                 scratch: &mut MoePrefillScratch, acc: &mut CudaSlice<u16>, mode: Combine) -> Result<()> {
        preflight(e, l, g, sk, w, x, tokens, scratch, acc, mode)?;
        // The router's f32 logits, the top-k and the route table.
        gemm_launch(e, &l.router, x, w.router, &mut scratch.logits, tokens)?;
        {
            let ids = CheckedIds::topk(e, l, g, &scratch.logits, &mut scratch.ids, &mut scratch.weights, tokens)?;
            match scratch.routes.as_mut() {
                Some(r) => r.rebuild(e, l, g, &ids, &mut scratch.counts)?,
                None => scratch.routes = Some(DeviceRoutes::build(e, l, g, &ids, &mut scratch.counts)?),
            }
        }
        // The shared expert, its gated output written over the accumulator.
        shared(e, sk, w, x, tokens, scratch, acc)?;
        // The routed experts add into it.
        let routes = scratch.routes.as_ref().expect("built above");
        let mut a = Activations { x, q: &mut scratch.q, inter: &mut scratch.inter, acc, down_rows: scratch.down_rows.as_mut() };
        Grouped::bind(e, g, w.experts, tokens, routes, &mut a, mode)?.run_quantized()
    }

    /// The seed a layer call's routed rows add into: the shared expert's gated BF16 output for
    /// `tokens` tokens of `x`, written over `acc` by the same kernels [`layer`] runs, after the
    /// same checks for `mode`. The atomic bound takes it ([`super::atomic_steps`]).
    #[allow(clippy::too_many_arguments)]
    pub fn shared_seed(e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, sk: &SharedKernels, w: &LayerWeights, x: &CudaSlice<u16>, tokens: u32,
                       scratch: &mut MoePrefillScratch, acc: &mut CudaSlice<u16>, mode: Combine) -> Result<()> {
        preflight(e, l, g, sk, w, x, tokens, scratch, acc, mode)?;
        shared(e, sk, w, x, tokens, scratch, acc)
    }

    /// Every check [`layer`] makes before its first launch.
    #[allow(clippy::too_many_arguments)]
    fn preflight(e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, sk: &SharedKernels, w: &LayerWeights, x: &CudaSlice<u16>, tokens: u32,
                 scratch: &MoePrefillScratch, acc: &CudaSlice<u16>, mode: Combine) -> Result<()> {
        let s = e.stream();
        let name = w.experts.name().to_string();
        w.experts.check_allocations(s)?;
        let mut b = scratch.bound(s);
        b.extend([bound(s, "x", x), bound(s, "acc", acc)]);
        let sw = w.shared;
        b.extend([bound(s, "shared gate_up.weight", sw.gate_up_weight), bound(s, "shared gate_up.weight_scale", sw.gate_up_scale),
                  bound(s, "shared down.weight", sw.down_weight), bound(s, "shared down.weight_scale", sw.down_scale)]);
        super::check_shared_shape(l, sw.hidden, sw.inter).with_context(|| name.clone())?;
        check_layer(l, g, w.experts, tokens, mode, &b)?;
        check_shared_plan(l, sk.act.tile(), sk.gated.tile()).with_context(|| name.clone())?;
        check_compiled(e.source(), g).with_context(|| name.clone())?;
        e.check_moe_layer(l, g.bm).with_context(|| name.clone())?;
        let (h, ex) = (l.hidden as usize, l.experts as usize);
        anyhow::ensure!(w.router.len() == ex * h * 2, "{name}: the router holds {} B; {ex} x {h} BF16 is {} B", w.router.len(), ex * h * 2);
        anyhow::ensure!(w.gate.len() == h * 2, "{name}: the shared gate holds {} B; {h} BF16 is {} B", w.gate.len(), h * 2);
        for k in crate::codegen::MOE_LAYER_PREFILL_KERNELS.iter().chain(&crate::codegen::MOE_PREFILL_KERNELS) {
            e.func(k).with_context(|| format!("{name}: {k} is not loaded"))?;
        }
        // A route table the scratch reuses is rebuilt in place: it must fit before anything launches.
        if let Some(r) = &scratch.routes {
            r.fits(l, g, tokens).with_context(|| name.clone())?;
        }
        Ok(())
    }

    fn view<'a>(values: &'a CudaSlice<u8>, scales: &'a CudaSlice<u8>) -> Mx8View<'a> {
        Mx8View { values: values.as_view(), scales: scales.as_view() }
    }

    /// The shared expert at prefill in its three launches, the last writing its gated output over `acc`.
    /// The caller ran `preflight`.
    pub(crate) fn shared(e: &Engine, sk: &SharedKernels, w: &LayerWeights, x: &CudaSlice<u16>, tokens: u32,
                         scratch: &mut MoePrefillScratch, acc: &mut CudaSlice<u16>) -> Result<()> {
        shared_quant(e, sk, w, x, tokens, scratch)?;
        shared_act(e, sk, w, tokens, scratch)?;
        shared_down(e, sk, w, tokens, scratch, acc)
    }

    /// `quant_mx8_fp4_rows_gate`: x to MXFP8 for the shared expert and to NVFP4 for the routed ones, and each token's gate.
    pub(crate) fn shared_quant(e: &Engine, sk: &SharedKernels, w: &LayerWeights, x: &CudaSlice<u16>, tokens: u32, scratch: &mut MoePrefillScratch) -> Result<()> {
        let t = i32::try_from(tokens)?;
        let cfg = LaunchConfig { grid_dim: (tokens.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let [.., input_scale] = w.experts.bufs;
        // SAFETY: `preflight` checked x, the gate row, the experts' scales and the scratch for `tokens` rows of H.
        unsafe { e.stream().launch_builder(sk.quant).arg(x).arg(w.gate).arg(&mut scratch.shared_x_values).arg(&mut scratch.shared_x_scales)
            .arg(&mut scratch.shared_gates).arg(input_scale).arg(&mut scratch.q).arg(&t).launch(cfg)? };
        Ok(())
    }

    /// `gemm_shared_act`: gate·up and SiLU(gate) x up, in MXFP8.
    pub(crate) fn shared_act(e: &Engine, sk: &SharedKernels, w: &LayerWeights, tokens: u32, scratch: &mut MoePrefillScratch) -> Result<()> {
        mx8_gemm_act(e.stream(), &sk.act, &view(&scratch.shared_x_values, &scratch.shared_x_scales), &view(w.shared.gate_up_weight, w.shared.gate_up_scale),
            &mut scratch.shared_act_values.as_view_mut(), &mut scratch.shared_act_scales.as_view_mut(), tokens as usize)
    }

    /// `gemm_shared_down_gated`: down times each token's gate, into `acc`.
    pub(crate) fn shared_down(e: &Engine, sk: &SharedKernels, w: &LayerWeights, tokens: u32, scratch: &MoePrefillScratch, acc: &mut CudaSlice<u16>) -> Result<()> {
        mx8_gemm_gated(e.stream(), &sk.gated, &view(&scratch.shared_act_values, &scratch.shared_act_scales), &view(w.shared.down_weight, w.shared.down_scale),
            &scratch.shared_gates.as_view(), &mut acc.as_view_mut(), tokens as usize)
    }

    /// The shared expert run as six separate launches on buffers of its own, each sized for the call's
    /// tokens. Only checks run it: each step can be compared with f64, and the three folded kernels a
    /// layer call launches must give the same bytes (gpu-verification "The folded shared expert equals
    /// its separate steps").
    pub struct SharedSteps {
        /// The quantized x: E4M3 `[T][H]` and UE8M0 `[T][H / 32]`.
        pub x_mx8: [CudaSlice<u8>; 2],
        /// BF16 gate·up `[T][2 si]` and activation `[T][si]`.
        pub gate_up: CudaSlice<u16>,
        pub act: CudaSlice<u16>,
        /// The quantized activation: E4M3 `[T][si]` and UE8M0 `[T][si / 32]`.
        pub act_mx8: [CudaSlice<u8>; 2],
        /// BF16 `[T][H]`: down's output, then the same times each token's gate.
        pub out: CudaSlice<u16>,
        pub gated: CudaSlice<u16>,
    }

    /// The two separate quantizers that `quant_mx8_fp4_rows_gate` does the work of, into the same buffers: the
    /// checks' reference for it.
    pub(crate) fn separate_quantizers(e: &Engine, sk: &SharedKernels, w: &LayerWeights, x: &CudaSlice<u16>, tokens: u32, scratch: &mut MoePrefillScratch) -> Result<()> {
        let (s, t) = (e.stream(), i32::try_from(tokens)?);
        mx8_quantize(s, &sk.gate_up, &x.as_view(), &mut scratch.shared_x_values.as_view_mut(), &mut scratch.shared_x_scales.as_view_mut(), tokens as usize)?;
        let quant = e.func("quant_fp4_rows").context("quant_fp4_rows is not loaded")?;
        let sm = u32::try_from(e.ctx().attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?;
        let [.., input_scale] = w.experts.bufs;
        // SAFETY: x and the scratch hold `tokens` rows of H, as the caller's merged launch needed too.
        unsafe { s.launch_builder(quant).arg(x).arg(input_scale).arg(&mut scratch.q).arg(&t).launch(cfg([8 * sm, 1, 1], 0))? };
        Ok(())
    }

    impl SharedSteps {
        /// Launches the six steps on `e`'s stream for `tokens` rows of `x` with `w`'s shared expert and gate.
        pub fn run(e: &Engine, l: &MoeLayerPrefillPlan, bm: u32, sk: &SharedKernels, w: &LayerWeights, x: &CudaSlice<u16>, tokens: u32) -> Result<Self> {
            check_shared_steps(l, tokens, x.len(), w.gate.len())?;
            super::check_shared_shape(l, w.shared.hidden, w.shared.inter)?;
            check_shared_plan(l, sk.gate_up.tile(), sk.down.tile())?;
            e.check_moe_layer(l, bm)?;
            let (silu, comb) = (e.func("silu_mul").context("silu_mul is not loaded")?, e.func("moe_prefill_shared_combine").context("moe_prefill_shared_combine is not loaded")?);
            let s = e.stream();
            let (m, h, si, block) = (tokens as usize, l.hidden as usize, l.shared_inter as usize, crate::mx8::BLOCK);
            let mut r = Self {
                x_mx8: [s.alloc_zeros(m * h)?, s.alloc_zeros(m * h / block)?], gate_up: s.alloc_zeros(m * 2 * si)?, act: s.alloc_zeros(m * si)?,
                act_mx8: [s.alloc_zeros(m * si)?, s.alloc_zeros(m * si / block)?], out: s.alloc_zeros(m * h)?, gated: s.alloc_zeros(m * h)?,
            };
            let cfg = |grid: (u32, u32, u32)| LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let [xv, xs] = &mut r.x_mx8;
            mx8_quantize(s, &sk.gate_up, &x.as_view(), &mut xv.as_view_mut(), &mut xs.as_view_mut(), m)?;
            mx8_gemm(s, &sk.gate_up, &view(xv, xs), &view(w.shared.gate_up_weight, w.shared.gate_up_scale), &mut r.gate_up.as_view_mut(), m)?;
            // SAFETY: both buffers hold `tokens` rows; the kernel was compiled at the shared width
            // (`check_layer_compiled`), one row per grid y.
            unsafe { s.launch_builder(silu).arg(&r.gate_up).arg(&mut r.act).launch(cfg(super::silu_grid(l.shared_inter, tokens).into()))? };
            let [av, a_s] = &mut r.act_mx8;
            mx8_quantize(s, &sk.down, &r.act.as_view(), &mut av.as_view_mut(), &mut a_s.as_view_mut(), m)?;
            mx8_gemm(s, &sk.down, &view(av, a_s), &view(w.shared.down_weight, w.shared.down_scale), &mut r.out.as_view_mut(), m)?;
            let t = i32::try_from(tokens)?;
            // SAFETY: x, the gate row, the output and `gated` hold `tokens` rows of H (checked and allocated above).
            unsafe { s.launch_builder(comb).arg(x).arg(w.gate).arg(&r.out).arg(&mut r.gated).arg(&t).launch(cfg((tokens.div_ceil(8), 1, 1)))? };
            Ok(r)
        }
    }

    /// Runs one layer's routed experts for `tokens` tokens on `e`'s stream, adding their output into
    /// `a.acc`: `quant_fp4_rows`, `gemm_moe_gate_up_fp4`, then `down` in `mode` (one atomic launch
    /// per N group, or the ordered rows and `moe_prefill_combine`). Nothing is launched unless
    /// [`check_launch`] passes on the bound buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(e: &Engine, p: &MoePrefillPlan, l: &GroupedLayer<CudaSlice<u8>>, tokens: u32, routes: &DeviceRoutes,
                  a: &mut Activations, mode: Combine) -> Result<()> {
        Grouped::bind(e, p, l, tokens, routes, a, mode)?.run()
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

/// The values, in block-scale units, that round to E2M1 `code` (round to nearest even,
/// saturating): halfway to each neighbour on the grid 0, 0.5, 1, 1.5, 2, 3, 4, 6, up to infinity
/// for 6, signed by the code's sign bit; zero's range is +-0.25 either sign. The grid's gaps differ
/// on either side of 2 and 4, so the range is not symmetric about the code (codex-review
/// fp:641a50338e6e on #155).
pub fn code_bounds(code: u8) -> (f64, f64) {
    const GRID: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let i = (code & 7) as usize;
    let lo = if i == 0 { -0.25 } else { (GRID[i - 1] + GRID[i]) / 2.0 };
    let hi = if i == 7 { f64::INFINITY } else { (GRID[i] + GRID[i + 1]) / 2.0 };
    if code & 8 != 0 && i != 0 { (-hi, -lo) } else { (lo, hi) }
}

/// The largest finite E4M3 byte (448): the block scale the quantizer saturates to.
pub const E4M3_MAX: u8 = 0x7e;

/// The largest block scale (amax / 6 / `input_scale`) that rounds to E4M3 zero: half the smallest
/// subnormal, 2^-9, where the tie goes to the even code, 0. A block whose largest value is at most
/// 6 x this x `input_scale` gets scale byte 0 and zero codes.
pub const SCALE_UNDERFLOW: f64 = 1.0 / 1024.0;

/// How far one stored intermediate row (`fp4::quant_row_bytes(inter)` bytes, as `gate_up` wrote it)
/// is from the f64 values `refs` at columns `cols`, outside the values that round to each stored
/// code ([`code_bounds`]) at its block scale (D8): the largest absolute excess, infinite for a
/// non-finite decoded value.
///
/// The quantizer saturates (D9), so in a block whose scale byte is [`E4M3_MAX`] a reference beyond
/// the block's range, +-6 x 448 x `input_scale`, is compared as that bound.
///
/// The code ranges are at the kernel's own block scale, so a value check alone would pass a block
/// given too large a scale (its codes all round to 0 within half a step). When `cols` is the whole
/// row, each block's scale byte must also be within one E4M3 code of [`scale_code`] of the f64
/// scale amax / 6 / `input_scale` (codes, not a relative bound, so the check is one step wide at
/// an exponent boundary too: codex-review fp:1a794cd8e363); a block that is not counts as an
/// infinite excess.
///
/// A block of scale byte 0 holds only zero codes, whichever columns `cols` samples, or the excess
/// is infinite (codex-review fp:5bc270d33879), and a reference there
/// is compared with the largest value whose block the quantizer rounds to scale 0,
/// 6 x [`SCALE_UNDERFLOW`] x `input_scale` (codex-review fp:fec323f76ad2).
pub fn intermediate_excess(stored: &[u8], inter: usize, input_scale: f32, cols: &[usize], refs: &[f64]) -> f64 {
    intermediate_excess_counted(stored, inter, input_scale, cols, refs).0
}

/// The non-negative E4M3 code nearest `scale` (ties to the even code), saturating to
/// [`E4M3_MAX`]: the block scale byte an exact quantizer stores. Positive E4M3 codes are in value
/// order, so one code apart is one representable step, subnormals included.
pub fn scale_code(scale: f64) -> u8 {
    if !(scale > 0.0) {
        return 0;
    }
    if scale >= 448.0 {
        return E4M3_MAX;
    }
    let lo = (0..E4M3_MAX).rev().find(|&c| crate::fp4::e4m3(c) <= scale).unwrap_or(0);
    let (a, b) = (scale - crate::fp4::e4m3(lo), crate::fp4::e4m3(lo + 1) - scale);
    if a < b || (a == b && lo & 1 == 0) { lo } else { lo + 1 }
}

/// Whether a stored block scale byte is within one E4M3 code of [`scale_code`]`(want)`: the
/// kernel computes amax in f32 from its own SiLU and product, so its scale may round to the
/// neighbouring code, but not two away. A sign bit or NaN byte is never within.
pub fn scale_within_one_code(byte: u8, want: f64) -> bool {
    byte <= E4M3_MAX && (i16::from(byte) - i16::from(scale_code(want))).abs() <= 1
}

/// [`intermediate_excess`], and how many of the values were beyond a saturated block's range.
pub fn intermediate_excess_counted(stored: &[u8], inter: usize, input_scale: f32, cols: &[usize], refs: &[f64]) -> (f64, usize) {
    let (codes, scales) = crate::fp4::unpermute_rows(stored, inter);
    if cols.len() == inter && cols.iter().enumerate().all(|(j, &c)| j == c) {
        for (b, blk) in refs.chunks_exact(16).enumerate() {
            let want = blk.iter().fold(0f64, |a, &v| a.max(v.abs())) / 6.0 / f64::from(input_scale);
            if !scale_within_one_code(scales[b], want) {
                return (f64::INFINITY, 0);
            }
        }
    }
    // The quantizer stores scale 0 only for a block whose scale rounds to E4M3 zero, and writes
    // zero codes there (`fp4::quantize_block`, the kernels' `mp_quant16`). The code ranges below
    // would give such a block [0, 0], or [0, inf) for code 7 (codex-review fp:fec323f76ad2), so it
    // is held to that rule instead: every code of every such block, sampled column or not
    // (codex-review fp:5bc270d33879).
    if scales.iter().zip(codes.chunks_exact(8)).any(|(&s, c)| s == 0 && c.iter().any(|&b| b != 0)) {
        return (f64::INFINITY, 0);
    }
    let mut saturated = 0;
    let worst = cols.iter().zip(refs).map(|(&c, &r)| {
        let code = (codes[c / 2] >> (4 * (c & 1))) & 15;
        let byte = scales[c / 16];
        if byte == 0 {
            let limit = 6.0 * SCALE_UNDERFLOW * f64::from(input_scale);
            return if r.abs() > limit { r.abs() - limit } else { 0.0 };
        }
        let scale = crate::fp4::e4m3(byte) * f64::from(input_scale);
        let r = if byte == E4M3_MAX && r.abs() > 6.0 * scale {
            saturated += 1;
            r.clamp(-6.0 * scale, 6.0 * scale)
        } else {
            r
        };
        let v = crate::fp4::e2m1(code) * scale;
        // How far the reference is outside the values that round to the stored code.
        let at = |b: f64| if b.is_infinite() { b } else { b * scale };
        let (lo, hi) = code_bounds(code);
        let (lo, hi) = (at(lo), at(hi));
        let d = if r < lo { lo - r } else if r > hi { r - hi } else { 0.0 };
        if v.is_finite() && d.is_finite() { d } else { f64::INFINITY }
    }).fold(0.0, f64::max);
    (worst, saturated)
}

/// GB10 tests of crate-only device calls (`DeviceRoutes::invalidate` is the verify helper's alone).
/// Run on spark-5: `cargo test --release --features cuda --lib moe_prefill::gpu_tests`.
#[cfg(all(test, feature = "cuda"))]
mod gpu_tests {
    use super::*;
    use crate::{codegen, config::ModelSpec, plan, runtime::Engine, target::GB10};
    use cudarc::driver::CudaSlice;

    // ---- codex-review fp:3134d3edbb6d: a poisoned table is unusable until a rebuild ----

    #[test]
    fn a_poisoned_route_table_is_refused_until_a_rebuild_succeeds() {
        let spec = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap(), None).unwrap();
        let p = plan::build(&spec, &GB10, &plan::PlanOpts { prefill_tokens: 16_384, ctx: 4096, verify_rows: vec![], mtp: None });
        let e = Engine::load(&codegen::generate(&p), "/usr/local/cuda/include").expect("Flash Next's kernels compile and load");
        let (l, g) = (p.moe_layer_prefill.unwrap(), p.moe_prefill.unwrap());
        let s = e.stream();
        let (tokens, k, ex, h) = (4096u32, l.topk as usize, l.experts as usize, l.hidden as usize);
        // Token t routes to experts t k + j (mod E), j < k: distinct within a token.
        let ids: Vec<i32> = (0..tokens as usize * k).map(|i| (i % ex) as i32).collect();
        let w = vec![0.1f32; ids.len()];
        let host = RouteTable::build(&ids, &w, tokens, l.topk, l.experts, g.bm).unwrap();
        let mut sc = MoePrefillScratch::new(s, &l, &g, false).unwrap();
        let MoePrefillScratch { ids: d_ids, weights: d_w, counts, q, inter, .. } = &mut sc;
        let c = CheckedIds::upload(s, &l, &ids, &w, tokens, d_ids, d_w).unwrap();
        let mut routes = DeviceRoutes::build(&e, &l, &g, &c, counts).unwrap();
        assert!(routes.download(s).unwrap().first_difference(&host).is_none());
        // Neutral experts at the plan's sizes, read back so a launch would take them.
        let n = needs(&g, 1, Combine::Atomic);
        let bufs: Vec<CudaSlice<u8>> = LAYER_ARGS.iter().map(|arg| {
            let bytes = n.iter().find(|n| n.arg == *arg).unwrap().bytes;
            let v = if matches!(*arg, "weight_scale_2" | "input_scale") { 1f32.to_le_bytes().repeat(bytes / 4) } else { vec![0x78; bytes] };
            s.memcpy_stod(&v).unwrap()
        }).collect();
        let lx = LayerExperts { gate_up_weight: &bufs[0], gate_up_scale: &bufs[1], down_weight: &bufs[2], down_scale: &bufs[3],
                                weight_scale_2: &bufs[4], input_scale: &bufs[5] };
        let layer = GroupedLayer::read_back(s, &g, "layer", &lx).unwrap();
        let x = s.alloc_zeros::<u16>(tokens as usize * h).unwrap();
        let mut acc = s.alloc_zeros::<u16>(tokens as usize * h).unwrap();
        let mut bind = |r: &DeviceRoutes| -> Result<()> {
            let mut a = Activations { x: &x, q: &mut *q, inter: &mut *inter, acc: &mut acc, down_rows: None };
            Grouped::bind(&e, &g, &layer, tokens, r, &mut a, Combine::Atomic).map(|_| ())
        };
        bind(&routes).unwrap();

        routes.invalidate(s).unwrap();
        let err = format!("{:#}", routes.download(s).unwrap_err());
        assert!(err.contains("the route table is not built"), "{err}");
        let err = format!("{:#}", bind(&routes).unwrap_err());
        assert!(err.contains("the route table was built for 0 tokens"), "{err}");

        routes.rebuild(&e, &l, &g, &c, counts).unwrap();
        assert!(routes.download(s).unwrap().first_difference(&host).is_none());
        bind(&routes).unwrap();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::open_checked;

    /// fp:3d6c66a35b6a: a route path replaced between its lookup and its open, the one window left
    /// after the lookup rejects anything but a regular file. The production open must neither block
    /// on a named pipe put there nor read another regular file put there.
    #[test]
    fn a_route_path_replaced_after_its_lookup_fails_the_open() {
        // A directory this test creates (`create_dir` fails on one that exists) and alone removes.
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let d = std::env::temp_dir().join(format!("sparkforge-route-open-{}-{nanos}", std::process::id()));
        std::fs::create_dir(&d).unwrap();
        let p = d.join("l00.bin");
        std::fs::write(&p, b"looked up").unwrap();
        let found = std::fs::metadata(&p).unwrap();
        assert!(open_checked(&p, &found).is_ok());
        // Another regular file: the same type, but not the file the lookup found. The original is
        // moved aside rather than deleted, so its inode stays in use and cannot be handed to the
        // replacement (Linux reuses a freed inode number at once).
        std::fs::rename(&p, d.join("kept.bin")).unwrap();
        std::fs::write(d.join("other.bin"), b"other").unwrap();
        std::fs::rename(d.join("other.bin"), &p).unwrap();
        let want = format!("route file {} changed between its lookup and its open", p.display());
        let e = format!("{:#}", open_checked(&p, &found).unwrap_err());
        assert!(e.starts_with(&want), "{e}");
        // A named pipe with no writer: the open must return at once, on a thread with a deadline.
        std::fs::remove_file(&p).unwrap();
        let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: a NUL-terminated path this test owns.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0, "mkfifo");
        let (tx, rx) = std::sync::mpsc::channel();
        let q = p.clone();
        std::thread::spawn(move || tx.send(open_checked(&q, &found).map(|_| ()).map_err(|e| format!("{e:#}"))).unwrap());
        let got = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("the route open blocked on a named pipe");
        assert!(got.as_ref().unwrap_err().starts_with(&want), "{got:?}");
        std::fs::remove_dir_all(&d).unwrap();
    }
}

//! The MoE-layer prefill checks (OpenSpec change `add-moe-prefill-layer`, gpu-verification, design
//! D8): one layer call on random experts, a random shared expert, router and gate, each stage checked
//! against a reference that starts from the device's output of the stage before it, so a tie or a
//! rounding upstream cannot fail a stage downstream. Then the shared copy on synthetic edge codes,
//! and with `--moe-routes` the device route table on every present layer's replayed routes.
use super::moe_prefill::par_map;
use super::{kernel, max_err_scaled, Ctx, Row, TOL};
use crate::codegen::MOE_LAYER_PREFILL_KERNELS;
use crate::moe_prefill::{self as mp, Combine, RouteTable, Synthetic};
use crate::plan::{MoeLayerPrefillPlan, MoePrefillPlan};
use crate::reference::bf2f;
use crate::runtime::Engine;
use crate::shared_bf16::{self, SharedBf16, SharedMx8};
use anyhow::{ensure, Context, Result};
use cudarc::driver::CudaSlice;

/// The plan the checks compile for: the production chunk, so a 16,384-token table fits it.
pub const PLAN_TOKENS: u32 = 16_384;
/// The layer call's chunk, or the plan's tokens if fewer (gpu-verification "The MoE prefill layer
/// is checked against a staged f64 reference").
pub const LAYER_TOKENS: u32 = 4096;
/// The replayed-route chunks whose device tables are checked.
pub const TABLE_CHUNKS: [u32; 2] = [4096, 16_384];
/// Tokens whose every column is checked; every other token is checked at sampled columns.
const SAMPLED_TOKENS: usize = 8;
const SAMPLED_COLS: usize = 16;
/// A top-k weight is checked against `moe::route`'s f64 weight on the same logits within this.
const WEIGHT_TOL: f64 = 1e-5;

/// The route-table kernels, which one table check covers.
const TABLE_KERNELS: [&str; 3] = ["moe_route_count", "moe_route_scan", "moe_route_scatter"];

fn bytes_of_u16(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// A random MXFP8 matrix of `rows` x `k`: E4M3 codes of either sign with exponent fields 5..=8 (0.25
/// to 3.75) and scale bytes 119..=122, near the checkpoint's 111..=119, so values are of order 0.02.
fn random_mx8(rng: &mut crate::reference::Rng, rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let w = (0..rows * k).map(|_| {
        let r = rng.next_u64();
        (((r & 1) << 7) | ((5 + (r >> 1) % 4) << 3) | ((r >> 3) % 8)) as u8
    }).collect();
    let s = (0..rows * k / shared_bf16::BLOCK).map(|_| 119 + (rng.next_u64() % 4) as u8).collect();
    (w, s)
}

/// One random layer, host side: routed experts, the shared expert's MXFP8 matrices (gate·up
/// `[2 si][H]`, down `[H][si]`), the router `[E][H]` and the shared gate `[H]` in BF16.
pub(super) struct RandomLayer {
    pub syn: Synthetic,
    pub packed: [Vec<u8>; 4],
    pub shared: [Vec<u8>; 4],
    pub router: Vec<u16>,
    pub gate: Vec<u16>,
}

impl RandomLayer {
    pub fn generate(rng: &mut crate::reference::Rng, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, seed: u64) -> Result<Self> {
        let (h, si) = (l.hidden as usize, l.shared_inter as usize);
        let sample = rng.bf16(64 * h);
        let syn = Synthetic::generate(g.experts as usize, h, g.inter as usize, &sample, seed)?;
        let (packed, _) = syn.packed()?;
        let (guw, gus) = random_mx8(rng, 2 * si, h);
        let (dnw, dns) = random_mx8(rng, h, si);
        // Uniform in +-0.035 (sigma 0.02): logits and the gate's dot of order 0.6 on unit activations.
        let router = rng.bf16_scaled(l.experts as usize * h, 0.035);
        let gate = rng.bf16_scaled(h, 0.035);
        Ok(Self { syn, packed, shared: [guw, gus, dnw, dns], router, gate })
    }
}

/// A random layer's device buffers.
pub(super) struct DeviceLayer {
    experts: [CudaSlice<u8>; 6],
    shared: [CudaSlice<u8>; 4],
    router: CudaSlice<u8>,
    gate: CudaSlice<u8>,
}

impl DeviceLayer {
    pub fn upload(e: &Engine, r: &RandomLayer) -> Result<Self> {
        let s = e.stream();
        let [a, b, c, d] = &r.packed;
        let experts = [s.memcpy_stod(a)?, s.memcpy_stod(b)?, s.memcpy_stod(c)?, s.memcpy_stod(d)?,
            s.memcpy_stod(&f32_bytes(&r.syn.ws2))?, s.memcpy_stod(&f32_bytes(&r.syn.input_scale))?];
        let [a, b, c, d] = &r.shared;
        let shared = [s.memcpy_stod(a)?, s.memcpy_stod(b)?, s.memcpy_stod(c)?, s.memcpy_stod(d)?];
        Ok(Self { experts, shared, router: s.memcpy_stod(&bytes_of_u16(&r.router))?, gate: s.memcpy_stod(&bytes_of_u16(&r.gate))? })
    }

    pub fn experts(&self) -> mp::LayerExperts<'_> {
        let [a, b, c, d, ws2, is] = &self.experts;
        mp::LayerExperts { gate_up_weight: a, gate_up_scale: b, down_weight: c, down_scale: d, weight_scale_2: ws2, input_scale: is }
    }

    pub fn shared_mx8(&self) -> SharedMx8<'_> {
        let [a, b, c, d] = &self.shared;
        SharedMx8 { gate_up_weight: a, gate_up_scale: b, down_weight: c, down_scale: d }
    }

    pub fn router(&self) -> &CudaSlice<u8> {
        &self.router
    }

    pub fn gate(&self) -> &CudaSlice<u8> {
        &self.gate
    }
}

/// The name the random layer's checks give it.
pub(super) const LAYER_NAME: &str = "random MoE layer";

/// What one layer call left in its scratch and accumulator, read back.
struct Outputs {
    logits: Vec<f32>,
    ids: Vec<i32>,
    weights: Vec<f32>,
    table: RouteTable,
    /// The ordered mode's f32 `down` rows, weighted, in sorted-row order.
    down_rows: Vec<f32>,
    inter: Vec<u8>,
    shared_gate_up: Vec<u16>,
    shared_act: Vec<u16>,
    shared_out: Vec<u16>,
    acc: Vec<u16>,
}

/// A layer call's routing as read back: logits and weights as bits, ids, and the route table.
type Routing = (Vec<u32>, Vec<i32>, Vec<u32>, RouteTable);

/// BF16 NaN, the accumulator's preset: a layer call overwrites every element it owns.
const NAN_BF16: u16 = 0x7fc0;

/// Fills every scratch buffer a layer call writes. The buffers after the route table get 0xff
/// bytes: NaN in f32 and BF16, and in NVFP4 rows a NaN block scale. The routing buffers get values
/// that keep every index the kernels take from them in range (codex-review fp:5e8f0719fcea): logits
/// of -7, ids 0..k for every token (distinct experts, as the count kernel needs), NaN weights, zero
/// counts and an invalidated route table ([`mp::DeviceRoutes::invalidate`]).
fn poison(s: &std::sync::Arc<cudarc::driver::CudaStream>, sc: &mut mp::MoePrefillScratch, k: usize) -> Result<()> {
    fn fill<T>(s: &std::sync::Arc<cudarc::driver::CudaStream>, b: &mut CudaSlice<T>) -> Result<()> {
        use cudarc::driver::DevicePtrMut;
        let n = b.num_bytes();
        let (ptr, _sync) = b.device_ptr_mut(s);
        // SAFETY: the whole allocation, on its own stream.
        unsafe { cudarc::driver::result::memset_d8_async(ptr, 0xff, n, s.cu_stream())? };
        Ok(())
    }
    s.memcpy_htod(&vec![-7.0f32; sc.logits.len()], &mut sc.logits)?;
    let ids: Vec<i32> = (0..sc.ids.len()).map(|i| (i % k) as i32).collect();
    s.memcpy_htod(&ids, &mut sc.ids)?;
    fill(s, &mut sc.weights)?;
    s.memset_zeros(&mut sc.counts)?;
    if let Some(r) = sc.routes.as_mut() {
        r.invalidate(s)?;
    }
    fill(s, &mut sc.q)?;
    fill(s, &mut sc.inter)?;
    fill(s, &mut sc.shared_gate_up)?;
    fill(s, &mut sc.shared_act)?;
    fill(s, &mut sc.shared_out)?;
    if let Some(d) = sc.down_rows.as_mut() {
        fill(s, d)?;
    }
    Ok(())
}

impl Ctx<'_> {
    /// The MoE-layer prefill checks on this run's own engine and plan (codex-review
    /// fp:589b74101d6e: they are the kernels the run credits), on a chunk of [`LAYER_TOKENS`] or the
    /// plan's tokens if fewer. When the plan is not [`PLAN_TOKENS`], the same checks run again on
    /// kernels generated for it, which then replay the route tables and run the bench. A kernel
    /// missing from the engine is reported by the coverage guard.
    pub(super) fn moe_layer_prefill(&mut self) -> Result<()> {
        let (Some(l), Some(g)) = (self.p.moe_layer_prefill.clone(), self.p.moe_prefill.clone()) else { return Ok(()) };
        if MOE_LAYER_PREFILL_KERNELS.iter().any(|k| kernel(self.g, self.e, k).is_none()) {
            return Ok(());
        }
        let own = l.tokens == PLAN_TOKENS;
        let e = self.e;
        self.layer_suite(e, &l, &g, own).with_context(|| format!("the {}-token plan", l.tokens))?;
        if own {
            return Ok(());
        }
        let op = crate::plan::build(&self.p.model, &self.p.target, &crate::plan::PlanOpts { prefill_tokens: PLAN_TOKENS, ctx: self.p.budget.ctx, verify_rows: vec![] });
        let (Some(l), Some(g)) = (op.moe_layer_prefill.clone(), op.moe_prefill.clone()) else {
            for k in MOE_LAYER_PREFILL_KERNELS.iter().filter(|k| **k != "silu_mul") {
                self.rows.push(Row { kernel: (*k).into(), case: format!("no MoE-layer prefill plan at {PLAN_TOKENS} tokens"), err: f64::INFINITY,
                    us: None, gbs: None, covers: vec![(*k).into()], skipped: false });
            }
            return Ok(());
        };
        let oe = Engine::load(&crate::codegen::generate(&op), &self.o.cuda_include).context("compiling the MoE-layer kernels for 16,384 tokens")?;
        // SAFETY: as for the grouped checks' second engine, one stream and no cross-stream use.
        unsafe { oe.ctx().disable_event_tracking() };
        self.layer_suite(&oe, &l, &g, true).context("the 16,384-token plan")
    }

    /// The shared copy and the layer call on `e`'s kernels for `l`; with `routes`, the replayed
    /// route tables and (with `--bench`) the bench as well.
    fn layer_suite(&mut self, e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, routes: bool) -> Result<()> {
        self.shared_copy_check(e, l).context("BF16 shared copy")?;
        let random = RandomLayer::generate(&mut self.rng, l, g, self.o.seed)?;
        let dev = DeviceLayer::upload(e, &random)?;
        let mut scratch = mp::MoePrefillScratch::new(e.stream(), l, g, true)?;
        let check_err = self.layer_check(e, l, g, &random, &dev, &mut scratch).context("MoE prefill layer")?;
        if !routes {
            return Ok(());
        }
        match self.o.moe_routes.clone() {
            Some(dir) => {
                // One list for both phases (codex-review fp:7a8c23bab7ea): the bench times the layers
                // the table check replayed, and a file gone in between fails its read.
                let files = mp::route_files(&dir, self.p.model.layers);
                ensure!(!files.is_empty(), "{}: no route files l00.bin..l{:02}.bin", dir.display(), self.p.model.layers - 1);
                self.replayed_tables(e, l, g, &files, &mut scratch).context("replayed route tables")?;
                if self.o.bench {
                    self.layer_bench(e, l, g, &random, &dev, &mut scratch, &files, check_err).context("MoE prefill bench")?;
                }
            }
            None => self.rows.push(Row::skip("moe_route_scatter", format!("replayed tables {}", mp::SKIP_NO_ROUTES))),
        }
        Ok(())
    }

    /// `mx8_to_bf16` on synthetic matrices of the layer's shapes holding every finite E4M3 code under
    /// scale bytes 10, 127 and 246, bitwise against the host copy; then scale bytes 9 and 247 must be
    /// refused naming the byte.
    fn shared_copy_check(&mut self, e: &Engine, l: &MoeLayerPrefillPlan) -> Result<()> {
        let s = e.stream();
        let (h, si) = (l.hidden as usize, l.shared_inter as usize);
        let scales = [10u8, 127, 246];
        let (gw, gs) = shared_bf16::edge_matrix(2 * si, h, &scales);
        let (dw, ds) = shared_bf16::edge_matrix(h, si, &scales);
        let mut d = [s.memcpy_stod(&gw)?, s.memcpy_stod(&gs)?, s.memcpy_stod(&dw)?, s.memcpy_stod(&ds)?];
        fn mx8(d: &[CudaSlice<u8>; 4]) -> SharedMx8<'_> {
            SharedMx8 { gate_up_weight: &d[0], gate_up_scale: &d[1], down_weight: &d[2], down_scale: &d[3] }
        }
        let copy = SharedBf16::build(e, l, &[("edge codes".into(), mx8(&d))])?;
        let (got_gu, got_dn) = (s.memcpy_dtov(copy.layers[0].gate_up())?, s.memcpy_dtov(copy.layers[0].down())?);
        let differ = shared_bf16::dequant(&gw, &gs, h).iter().zip(&got_gu).filter(|(a, b)| a != b).count()
            + shared_bf16::dequant(&dw, &ds, si).iter().zip(&got_dn).filter(|(a, b)| a != b).count();
        drop(copy);
        // One out-of-range byte at row 3, block 1 of each matrix in turn.
        let mut refused = vec![];
        for (bad, at, k) in [(9u8, 3usize, si), (247, 1, h)] {
            let mut sc = if at == 3 { ds.clone() } else { gs.clone() };
            let good = sc.clone();
            sc[3 * (k / shared_bf16::BLOCK) + 1] = bad;
            s.memcpy_htod(&sc, &mut d[at])?;
            let r = SharedBf16::build(e, l, &[("edge codes".into(), mx8(&d))]);
            refused.push(matches!(&r, Err(err) if format!("{err:#}").contains(&format!("row 3, block 1 is {bad},"))));
            s.memcpy_htod(&good, &mut d[at])?;
        }
        let ok = differ == 0 && refused.iter().all(|&r| r);
        self.push("mx8_to_bf16", format!("every finite code at scale bytes 10, 127, 246: {differ} differ; bytes 9 and 247 refused: {}",
            if refused.iter().all(|&r| r) { "yes" } else { "NO" }), if ok { 0.0 } else { f64::INFINITY }, None, 0.0);
        Ok(())
    }

    /// One layer call in each mode on [`LAYER_TOKENS`] random tokens (the plan's tokens if fewer),
    /// every stage checked. Every scratch buffer is poisoned before each call, so a stage that did
    /// not run in one mode leaves NaN or out-of-range bytes for the checks to find.
    fn layer_check(&mut self, e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, r: &RandomLayer, dev: &DeviceLayer,
                   scratch: &mut mp::MoePrefillScratch) -> Result<f64> {
        let s = e.stream().clone();
        let t = LAYER_TOKENS.min(l.tokens);
        let (tu, k, h, si, ne) = (t as usize, l.topk as usize, l.hidden as usize, l.shared_inter as usize, l.experts as usize);
        let x = self.rng.bf16(tu * h);
        let d_x = s.memcpy_stod(&x)?;
        let copy = SharedBf16::build(e, l, &[(LAYER_NAME.into(), dev.shared_mx8())])?;
        let experts = mp::GroupedLayer::read_back(&s, g, LAYER_NAME, &dev.experts())?;
        let w = mp::LayerWeights { router: dev.router(), gate: dev.gate(), shared: &copy.layers[0], experts: &experts };
        let mut acc = s.memcpy_stod(&vec![NAN_BF16; tu * h])?;
        let run = |mode: Combine, scratch: &mut mp::MoePrefillScratch, acc: &mut CudaSlice<u16>| -> Result<Vec<u16>> {
            s.memcpy_htod(&vec![NAN_BF16; tu * h], acc)?;
            poison(&s, scratch, k)?;
            mp::layer(e, l, g, &w, &d_x, t, scratch, acc, mode)?;
            s.synchronize()?;
            Ok(s.memcpy_dtov(acc)?)
        };
        let acc_ordered = run(Combine::Ordered, scratch, &mut acc)?;
        let n = tu * k;
        let out = Outputs {
            logits: s.memcpy_dtov(&scratch.logits.slice(0..tu * ne))?,
            ids: s.memcpy_dtov(&scratch.ids.slice(0..n))?,
            weights: s.memcpy_dtov(&scratch.weights.slice(0..n))?,
            table: scratch.routes.as_ref().context("the layer call built no route table")?.download(&s)?,
            down_rows: s.memcpy_dtov(&scratch.down_rows.as_ref().context("ordered scratch without down rows")?.slice(0..n * h))?,
            inter: s.memcpy_dtov(&scratch.inter.slice(0..n * crate::fp4::quant_row_bytes(g.inter as usize)))?,
            shared_gate_up: s.memcpy_dtov(&scratch.shared_gate_up.slice(0..tu * 2 * si))?,
            shared_act: s.memcpy_dtov(&scratch.shared_act.slice(0..tu * si))?,
            shared_out: s.memcpy_dtov(&scratch.shared_out.slice(0..tu * h))?,
            acc: acc_ordered,
        };
        let qn = tu * crate::fp4::quant_row_bytes(h);
        let q = s.memcpy_dtov(&scratch.q.slice(0..qn))?;
        // What a later call left in the routing buffers: its logits (as bits), ids, weights and table.
        let routing = |scratch: &mp::MoePrefillScratch| -> Result<Routing> {
            Ok((s.memcpy_dtov(&scratch.logits.slice(0..tu * ne))?.iter().map(|v| v.to_bits()).collect(),
                s.memcpy_dtov(&scratch.ids.slice(0..n))?,
                s.memcpy_dtov(&scratch.weights.slice(0..n))?.iter().map(|v| v.to_bits()).collect(),
                scratch.routes.as_ref().context("the layer call built no route table")?.download(&s)?))
        };
        let ordered_routing = (out.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), out.ids.clone(),
                               out.weights.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), out.table.clone());
        let acc_repeat = run(Combine::Ordered, scratch, &mut acc)?;
        let repeat_routing = routing(scratch)? == ordered_routing;
        let acc_atomic = run(Combine::Atomic, scratch, &mut acc)?;
        let atomic_routing = routing(scratch)? == ordered_routing;
        // The atomic call's quantized x and intermediate are the ordered call's, bitwise: the same x
        // and routes, and each was poisoned before the call.
        let atomic_same = s.memcpy_dtov(&scratch.q.slice(0..qn))? == q && s.memcpy_dtov(&scratch.inter.slice(0..out.inter.len()))? == out.inter;
        // The seed the routed rows add into, for the atomic bound.
        mp::shared_seed(e, l, g, &w, &d_x, t, scratch, &mut acc)?;
        s.synchronize()?;
        let seed = s.memcpy_dtov(&acc)?;
        drop(experts);
        let gu_bf16 = shared_bf16::dequant(&r.shared[0], &r.shared[1], h);
        let dn_bf16 = shared_bf16::dequant(&r.shared[2], &r.shared[3], si);
        // The copy the layer ran on is the host's, bitwise (checked on edge codes above; here on the
        // layer's own bytes, so the references below may use the host copy).
        ensure!(s.memcpy_dtov(copy.layers[0].gate_up())? == gu_bf16 && s.memcpy_dtov(copy.layers[0].down())? == dn_bf16,
            "the layer's BF16 shared copy differs from the host dequantization");
        drop(copy);

        // Each call's routing is the ordered call's, bitwise: each started from poisoned buffers, so a
        // stage one call skipped leaves its poison.
        let same = repeat_routing && atomic_routing;
        let routing_err = if same { 0.0 } else { f64::INFINITY };
        let routing_kernels = ["gemm_moe_router", "moe_prefill_topk", "moe_route_count", "moe_route_scan", "moe_route_scatter"];
        self.push_covering("moe_prefill_topk", &routing_kernels, format!("{tu} tok: the repeat and atomic calls' logits, ids, weights and route table {} the ordered call's, from poisoned buffers{}",
            if same { "equal" } else { "DIFFER from" }, match (repeat_routing, atomic_routing) { (false, _) => " (repeat differs)", (_, false) => " (atomic differs)", _ => "" }),
            routing_err, None, 0.0);
        let errs = [
            routing_err,
            self.router_rows(l, r, &x, &out)?,
            self.table_row(g, &out, "router ids")?,
            self.routed_rows(g, r, &x, &q, &out, atomic_same)?,
            self.shared_rows(l, &x, &gu_bf16, &dn_bf16, &out),
            self.layer_rows(l, g, r, &x, &gu_bf16, &dn_bf16, &out, &acc_repeat, &acc_atomic, &seed)?,
        ];
        Ok(errs.into_iter().fold(0.0, f64::max))
    }

    /// `gemm_moe_router` against f64 within the f32 accumulation bound, and `moe_prefill_topk`
    /// against `moe::route` on the device's logits and against a routing of the f64 logits up to
    /// cutoff ties.
    fn router_rows(&mut self, l: &MoeLayerPrefillPlan, r: &RandomLayer, x: &[u16], out: &Outputs) -> Result<f64> {
        let (h, ne, k) = (l.hidden as usize, l.experts as usize, l.topk as usize);
        let tu = out.logits.len() / ne;
        let wf: Vec<f64> = r.router.iter().map(|&v| f64::from(bf2f(v))).collect();
        // Per token: the f64 logits and each logit's bound, K 2^-23 sum |w x| (truncating f32
        // accumulation of exact BF16 products) plus the f32 store's half ulp.
        let unit = h as f64 * 2f64.powi(-23);
        let per = par_map(tu, |t| {
            let xr: Vec<f64> = x[t * h..][..h].iter().map(|&v| f64::from(bf2f(v))).collect();
            let (mut l64, mut b) = (vec![0f64; ne], vec![0f64; ne]);
            for e in 0..ne {
                let w = &wf[e * h..][..h];
                let (dot, abs) = w.iter().zip(&xr).fold((0f64, 0f64), |(d, a), (w, x)| (d + w * x, a + (w * x).abs()));
                l64[e] = dot;
                b[e] = unit * abs + dot.abs() * 2f64.powi(-24);
            }
            (l64, b)
        });
        let (mut ratio, mut worst, mut amax) = (0f64, 0f64, 0f64);
        for (t, (l64, b)) in per.iter().enumerate() {
            for e in 0..ne {
                let d = (f64::from(out.logits[t * ne + e]) - l64[e]).abs();
                ratio = ratio.max(if d.is_finite() { d / b[e].max(1e-300) } else { f64::INFINITY });
                worst = worst.max(d);
                amax = amax.max(l64[e].abs());
            }
        }
        let err = if ratio <= 1.0 { worst / amax.max(1e-30) } else { f64::INFINITY };
        self.push("gemm_moe_router", format!("{tu} tok x {ne}: f32 logits at {ratio:.3} of the accumulation bound"), err, None, 0.0);
        let router_err = err;

        // The top-k: exactly moe::route on the device logits; then ties against the f64 logits.
        let (mut bad, mut werr, mut ties, mut f64_bad) = (None, 0f64, 0usize, None);
        for t in 0..tu {
            let lg = &out.logits[t * ne..][..ne];
            let (want, ww) = crate::moe::route(lg, k, l.norm_topk_prob);
            let got: Vec<u32> = out.ids[t * k..][..k].iter().map(|&i| i as u32).collect();
            if got != want && bad.is_none() {
                bad = Some(format!("token {t}: ids {got:?}, moe::route {want:?}"));
            }
            match mp::weight_error(&out.weights[t * k..][..k], &ww) {
                Ok(e) => werr = werr.max(e),
                Err(j) => {
                    werr = f64::INFINITY;
                    if bad.is_none() {
                        bad = Some(format!("token {t}, slot {j}: weight {}", out.weights[t * k + j]));
                    }
                }
            }
            match mp::ids_match_f64(&got, &per[t].0, &per[t].1) {
                Ok(tie) => ties += usize::from(tie),
                Err(e) if f64_bad.is_none() => f64_bad = Some(format!("token {t}: {e:#}")),
                Err(_) => {}
            }
        }
        let ok = bad.is_none() && f64_bad.is_none() && werr <= WEIGHT_TOL;
        let why = bad.or(f64_bad).map_or(String::new(), |b| format!("; FAILS at {b}"));
        self.push("moe_prefill_topk", format!("{tu} tok: ids = moe::route on the device logits, weights within {werr:.1e}; {ties} tokens with a cutoff tie against the f64 logits{why}"),
            if ok { werr } else { f64::INFINITY }, None, 0.0);
        Ok(router_err.max(if ok { werr } else { f64::INFINITY }))
    }

    /// The device route table against [`RouteTable::build`] on the same ids and weights, bitwise: one
    /// row for the scatter, and a row for count and scan carrying its result.
    fn table_row(&mut self, g: &MoePrefillPlan, out: &Outputs, what: &str) -> Result<f64> {
        let t = out.table.tokens;
        let host = RouteTable::build(&out.ids, &out.weights, t, g.topk, g.experts, g.bm)?;
        let (case, err) = table_case(&format!("{what}, {t} tok"), &out.table, &host);
        for k in TABLE_KERNELS {
            self.push_covering(k, &TABLE_KERNELS, case.clone(), err, None, 0.0);
        }
        Ok(err)
    }

    /// The routed experts' quantized x and intermediate against the host, from x alone
    /// ([`mp::routed_check`]), and the atomic call's against the ordered call's.
    fn routed_rows(&mut self, g: &MoePrefillPlan, r: &RandomLayer, x: &[u16], q: &[u8], out: &Outputs, atomic_same: bool) -> Result<f64> {
        let tu = out.table.tokens as usize;
        let tokens = super::moe_prefill::distinct(&mut self.rng, tu, SAMPLED_TOKENS);
        let cols = super::moe_prefill::distinct(&mut self.rng, g.inter as usize, SAMPLED_COLS);
        let c = mp::routed_check(&r.syn.bank(), x, r.syn.input_scale[0], &out.table, q, &out.inter, &tokens, &cols)?;
        let err_q = if c.quant_bad == 0 { 0.0 } else { f64::INFINITY };
        self.push("quant_fp4_rows", format!("{tu} tok, in the layer call: {} bytes differ from the host quantizer", c.quant_bad), err_q, None, 0.0);
        let err_gu = if atomic_same { c.gate_up_err } else { f64::INFINITY };
        self.push("gemm_moe_gate_up_fp4", format!("{tu} tok, in the layer call: {} rows from the host's quantized x ({SAMPLED_TOKENS} tok every column, the rest at {SAMPLED_COLS}), {} saturated; atomic call's q and intermediate {}",
            c.rows, c.saturated, if atomic_same { "equal the ordered call's" } else { "DIFFER from the ordered call's" }), err_gu, None, 0.0);
        Ok(err_q.max(err_gu))
    }

    /// The shared GEMMs, each against f64 from the device's own input: gate·up from x and the BF16
    /// copy; down from the device's activation.
    fn shared_rows(&mut self, l: &MoeLayerPrefillPlan, x: &[u16], gu: &[u16], dn: &[u16], out: &Outputs) -> f64 {
        let (h, si) = (l.hidden as usize, l.shared_inter as usize);
        let tu = x.len() / h;
        let tokens = super::moe_prefill::distinct(&mut self.rng, tu, SAMPLED_TOKENS);
        let picks = |rng: &mut crate::reference::Rng, n: usize| -> Vec<(usize, Vec<usize>)> {
            let cols = super::moe_prefill::distinct(rng, n, SAMPLED_COLS);
            tokens.iter().map(|&t| (t, (0..n).collect())).chain((0..tu).map(|t| (t, cols.clone()))).collect()
        };
        let dot = |w: &[u16], a: &[u16]| -> f64 { w.iter().zip(a).map(|(&w, &a)| f64::from(bf2f(w)) * f64::from(bf2f(a))).sum() };
        let stage = |rng: &mut crate::reference::Rng, n: usize, kk: usize, w: &[u16], input: &[u16], got: &[u16]| -> f64 {
            let p = picks(rng, n);
            let want: Vec<f64> = par_map(p.len(), |i| {
                let (t, cols) = &p[i];
                cols.iter().map(|&c| dot(&w[c * kk..][..kk], &input[t * kk..][..kk])).collect::<Vec<_>>()
            }).into_iter().flatten().collect();
            let g: Vec<f32> = p.iter().flat_map(|(t, cols)| cols.iter().map(move |&c| bf2f(got[t * n + c]))).collect();
            max_err_scaled(&g, &want)
        };
        let e_gu = stage(&mut self.rng, 2 * si, h, gu, x, &out.shared_gate_up);
        let e_dn = stage(&mut self.rng, h, si, dn, &out.shared_act, &out.shared_out);
        self.push("gemm_moe_shared_gate_up", format!("{tu} tok x {}: {SAMPLED_TOKENS} tok every column, the rest at {SAMPLED_COLS}", 2 * si), e_gu, None, 0.0);
        self.push("gemm_moe_shared_down", format!("{tu} tok x {h}, from the device's activation"), e_dn, None, 0.0);
        e_gu.max(e_dn)
    }

    /// The whole layer in ordered mode against f64 (the shared expert from x through the BF16 copy
    /// and the gate's sigmoid, plus the routed experts from the device's ids, weights and
    /// intermediate, checked from x alone in [`Ctx::routed_rows`]); a repeat bitwise; the atomic mode
    /// within its bound ([`mp::atomic_steps`]).
    #[allow(clippy::too_many_arguments)]
    fn layer_rows(&mut self, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, r: &RandomLayer, x: &[u16], gu: &[u16], dn: &[u16], out: &Outputs,
                  repeat: &[u16], atomic: &[u16], seed: &[u16]) -> Result<f64> {
        let (h, si, k) = (l.hidden as usize, l.shared_inter as usize, l.topk as usize);
        let tu = x.len() / h;
        let tokens = super::moe_prefill::distinct(&mut self.rng, tu, SAMPLED_TOKENS);
        let cols = super::moe_prefill::distinct(&mut self.rng, h, SAMPLED_COLS);
        let mut picks: Vec<(usize, Vec<usize>)> = (0..tu).map(|t| (t, if tokens.contains(&t) { (0..h).collect() } else { cols.clone() })).collect();
        picks.sort_by_key(|p| p.0);
        let bank = r.syn.bank();
        let table = &out.table;
        let row_expert = table.row_expert()?;
        let gate: Vec<f64> = r.gate.iter().map(|&v| f64::from(bf2f(v))).collect();
        let want = par_map(picks.len(), |i| -> Result<Vec<f64>> {
            let (t, cols) = &picks[i];
            let xr: Vec<f64> = x[t * h..][..h].iter().map(|&v| f64::from(bf2f(v))).collect();
            let dot = |w: &[u16]| -> f64 { w.iter().zip(&xr).map(|(&w, x)| f64::from(bf2f(w)) * x).sum() };
            let act: Vec<f64> = (0..si).map(|j| {
                let (gv, uv) = (dot(&gu[j * h..][..h]), dot(&gu[(si + j) * h..][..h]));
                gv / (1.0 + (-gv).exp()) * uv
            }).collect();
            let sg = crate::moe::sigmoid(gate.iter().zip(&xr).map(|(a, b)| a * b).sum());
            let routed = bank.down_with(table, &row_expert, &out.inter, *t, cols)?;
            Ok(cols.iter().zip(routed).map(|(&c, rv)| {
                let shared: f64 = dn[c * si..][..si].iter().zip(&act).map(|(&w, a)| f64::from(bf2f(w)) * a).sum();
                sg * shared + rv
            }).collect())
        }).into_iter().collect::<Result<Vec<_>>>()?;
        let amax = want.iter().flatten().fold(0f64, |a, &v| a.max(v.abs())).max(1e-30);
        let (mut err, mut first) = (0f64, None);
        for ((t, cols), wv) in picks.iter().zip(&want) {
            for (&c, &w) in cols.iter().zip(wv) {
                let d = (f64::from(bf2f(out.acc[t * h + c])) - w).abs() / amax;
                let d = if d.is_finite() { d } else { f64::INFINITY };
                if d >= TOL && first.is_none() {
                    first = Some(format!("; first token over 1/64: {t} (col {c}: got {:.4e}, want {w:.4e})", bf2f(out.acc[t * h + c])));
                }
                err = err.max(d);
            }
        }
        let covers: Vec<&str> = MOE_LAYER_PREFILL_KERNELS.iter().chain(&["quant_fp4_rows", "gemm_moe_gate_up_fp4", "gemm_moe_down_fp4_ordered", "moe_prefill_combine"])
            .copied().collect();
        self.push_covering("moe_prefill_shared_combine", &covers, format!("{tu} tok, BM {}: ordered layer against f64 ({SAMPLED_TOKENS} tok every column, the rest at {SAMPLED_COLS}){}",
            g.bm, first.unwrap_or_default()), err, None, 0.0);
        let differ = out.acc.iter().zip(repeat).filter(|(a, b)| a != b).count();
        self.push_covering("moe_prefill_shared_combine", &covers, format!("{tu} tok: ordered repeat over a NaN accumulator, {differ} differ"),
            if differ == 0 { 0.0 } else { f64::INFINITY }, None, 0.0);
        // Atomic: within its bound, column by column (`atomic_steps`).
        let (mut worst, mut at) = (0f64, 0usize);
        for t in 0..tu {
            let rows: Vec<&[f32]> = out.table.slot_row[t * k..][..k].iter().map(|&r| &out.down_rows[r as usize * h..][..h]).collect();
            let ratio = crate::moe_prefill::atomic_steps(&seed[t * h..][..h], &out.acc[t * h..][..h], &atomic[t * h..][..h], &rows);
            if ratio > worst {
                (worst, at) = (ratio, t);
            }
        }
        let atomic_err = if worst <= 1.0 { 0.0 } else { f64::INFINITY };
        self.push_covering("moe_prefill_shared_combine", &covers, format!("{tu} tok: atomic at {worst:.2} of its bound from the ordered (worst token {at})"),
            atomic_err, None, 0.0);
        Ok(err.max(if differ == 0 { 0.0 } else { f64::INFINITY }).max(atomic_err))
    }

    /// The device table on every present layer's replayed routes at each of [`TABLE_CHUNKS`],
    /// bitwise against the host table from the same routes.
    fn replayed_tables(&mut self, e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, files: &[(u32, std::path::PathBuf)], scratch: &mut mp::MoePrefillScratch) -> Result<()> {
        let s = e.stream().clone();
        let present = format!("{} of {} layers' route files", files.len(), self.p.model.layers);
        let (mut tables, mut first_bad) = (0usize, None::<String>);
        for (layer, path) in files {
            let routes = mp::read_routes(path, g.experts)?;
            ensure!(routes.k == g.topk, "{}: {} experts per token, but the model routes {}", path.display(), routes.k, g.topk);
            for t in TABLE_CHUNKS {
                let (ids, weights, repeated) = routes.chunk(t);
                let checked = mp::CheckedIds::upload(&s, l, &ids, &weights, t, &mut scratch.ids, &mut scratch.weights)?;
                match scratch.routes.as_mut() {
                    Some(r) => r.rebuild(e, l, g, &checked, &mut scratch.counts)?,
                    None => scratch.routes = Some(mp::DeviceRoutes::build(e, l, g, &checked, &mut scratch.counts)?),
                }
                let dev = scratch.routes.as_ref().expect("built above").download(&s)?;
                let host = RouteTable::build(&ids, &weights, t, g.topk, g.experts, g.bm)?;
                let rep = if repeated > 0 { format!(" ({repeated} rep)") } else { String::new() };
                let (case, err) = table_case(&format!("layer {layer}, {t} tok{rep}"), &dev, &host);
                if err > 0.0 && first_bad.is_none() {
                    first_bad = Some(case.clone());
                }
                tables += 1;
                self.push_covering("moe_route_scatter", &TABLE_KERNELS, case, err, None, 0.0);
            }
        }
        // Count and scan get one row for all the replayed tables, carrying the first failure.
        let case = format!("{tables} replayed tables ({present}, {:?} tok): {}", TABLE_CHUNKS, first_bad.as_deref().unwrap_or("all equal to the host tables"));
        let err = if first_bad.is_none() { 0.0 } else { f64::INFINITY };
        for k in ["moe_route_count", "moe_route_scan"] {
            self.push_covering(k, &TABLE_KERNELS, case.clone(), err, None, 0.0);
        }
        Ok(())
    }
}

/// A table row's case and error: equal, or the first field and index where the device table differs.
fn table_case(label: &str, dev: &RouteTable, host: &RouteTable) -> (String, f64) {
    match dev.first_difference(host) {
        None => (format!("{label}: equal to the host table, {} M-tiles", host.tiles.len()), 0.0),
        Some(d) => (format!("{label}: differs from the host table at {d}"), f64::INFINITY),
    }
}

/// The bench's row name: no single kernel, every stage of the layer.
const BENCH_ROW: &str = "moe prefill layer bench";

impl Ctx<'_> {
    /// Times the layer at the plan's tokens (design.md D9): the router GEMM, top-k and shared expert
    /// once, weights rotated out of L2; then on every present layer's replayed routes the device
    /// route table and the routed stages, from DRAM. Prints a row per layer and the sums beside
    /// vLLM's routed-only bars. Every row carries the checks' error, so a fast but wrong stage fails.
    #[allow(clippy::too_many_arguments)]
    fn layer_bench(&mut self, e: &Engine, l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, r: &RandomLayer, dev: &DeviceLayer,
                   scratch: &mut mp::MoePrefillScratch, files: &[(u32, std::path::PathBuf)], check_err: f64) -> Result<()> {
        let s = e.stream().clone();
        let t = l.tokens;
        let (tu, h) = (t as usize, l.hidden as usize);
        let l2 = self.p.target.l2_bytes;
        let x = s.memcpy_stod(&self.rng.bf16(tu * h))?;
        let mut acc = s.alloc_zeros::<u16>(tu * h)?;
        let experts = mp::GroupedLayer::read_back(&s, g, LAYER_NAME, &dev.experts())?;
        // Rotated copies: the router's weights, and the shared expert's BF16 copy (one per "layer").
        let router_bytes = bytes_of_u16(&r.router);
        let rc = mp::rotation_copies(router_bytes.len() as u64, l2);
        let routers: Vec<CudaSlice<u8>> = (0..rc).map(|_| s.memcpy_stod(&router_bytes)).collect::<std::result::Result<_, _>>()?;
        let [sc, gc, dc] = mp::shared_rotation(l.hidden.into(), l.shared_inter.into(), l2);
        let shared = SharedBf16::build(e, l, &(0..sc.max(gc).max(dc)).map(|i| (format!("{LAYER_NAME} copy {i}"), dev.shared_mx8())).collect::<Vec<_>>())?;
        let weights = |i: usize| mp::LayerWeights { router: &routers[i % rc], gate: dev.gate(), shared: &shared.layers[i % sc], experts: &experts };
        // One checked call at the plan's tokens before anything is timed.
        mp::layer(e, l, g, &weights(0), &x, t, scratch, &mut acc, Combine::Atomic)?;
        s.synchronize()?;
        let whole = |c: usize| (10usize.div_ceil(c) * c) as u32;
        let router_us = super::time_us_rotated(&s, self.ev()?, whole(rc), |i| mp::bench_gemm(e, &l.router, &x, &routers[i as usize % rc], &mut scratch.logits, t))?;
        let topk_us = super::time_us(&s, 10, |_| mp::CheckedIds::topk(e, l, g, &scratch.logits, &mut scratch.ids, &mut scratch.weights, t).map(|_| ()))?;
        let gu_us = super::time_us_rotated(&s, self.ev()?, whole(gc), |i| mp::bench_gemm(e, &l.shared_gate_up, &x, shared.layers[i as usize % gc].gate_up(), &mut scratch.shared_gate_up, t))?;
        let dn_us = super::time_us_rotated(&s, self.ev()?, whole(dc), |i| mp::bench_gemm(e, &l.shared_down, &scratch.shared_act, shared.layers[i as usize % dc].down(), &mut scratch.shared_out, t))?;
        let shared_us = super::time_us_rotated(&s, self.ev()?, whole(sc), |i| mp::bench_shared(e, l, &weights(i as usize), &x, t, scratch, &mut acc))?;
        let once = mp::OnceTimes { router_us, topk_us, shared_us };
        let tf = |n: u32, k: u32, us: f64| 2.0 * f64::from(t) * f64::from(n) * f64::from(k) / (us * 1e-6) / 1e12;
        self.push("gemm_moe_router", format!("{t} tok: bench, {:.0} TFLOP/s, {rc} weight copies", tf(l.router.n, l.router.k, router_us)), check_err, Some(router_us), 0.0);
        self.push("moe_prefill_topk", format!("{t} tok: bench"), check_err, Some(topk_us), (tu * l.experts as usize * 4) as f64);
        self.push("gemm_moe_shared_gate_up", format!("{t} tok: bench, {:.0} TFLOP/s, {gc} weight copies", tf(l.shared_gate_up.n, l.shared_gate_up.k, gu_us)), check_err, Some(gu_us), 0.0);
        self.push("gemm_moe_shared_down", format!("{t} tok: bench, {:.0} TFLOP/s, {dc} weight copies", tf(l.shared_down.n, l.shared_down.k, dn_us)), check_err, Some(dn_us), 0.0);
        self.push_covering(BENCH_ROW, &["gemm_moe_shared_gate_up", "silu_mul", "gemm_moe_shared_down", "moe_prefill_shared_combine"],
            format!("{t} tok: shared expert (gate_up, silu_mul, down, gated write) {:.2} ms", shared_us / 1e3), check_err, Some(shared_us), 0.0);

        // The replayed layers: tables first (the copies the routed stages rotate over depend on the
        // experts the busiest layer touches), then each layer's table and routed stages.
        let mut chunks = vec![];
        for (layer, path) in files {
            let routes = mp::read_routes(path, g.experts).with_context(|| format!("{}: listed for the table check, unreadable for the bench", path.display()))?;
            let (ids, w, _) = routes.chunk(t);
            let host = RouteTable::build(&ids, &w, t, g.topk, g.experts, g.bm)?;
            chunks.push((*layer, ids, w, host));
        }
        let copies = chunks.iter().map(|c| mp::bench_stage_copies(c.3.touched(), g.hidden, g.inter, l2)).max().unwrap_or(1);
        let [guw, gus, dnw, dns] = &r.packed;
        let need = (copies as u64 - 1) * [guw, gus, dnw, dns].iter().map(|b| b.len() as u64).sum::<u64>();
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        ensure!(need <= free as u64 / 2, "the bench's {} extra expert-table copies need {:.1} GB, over half the {:.1} GB free", copies - 1, need as f64 / 1e9, free as f64 / 1e9);
        let extra: Vec<[CudaSlice<u8>; 4]> = (1..copies).map(|_| Ok([s.memcpy_stod(guw)?, s.memcpy_stod(gus)?, s.memcpy_stod(dnw)?, s.memcpy_stod(dns)?]))
            .collect::<Result<_>>()?;
        let base = dev.experts();
        let mut ws = vec![base];
        ws.extend(extra.iter().map(|[a, b, c, d]| mp::LayerExperts { gate_up_weight: a, gate_up_scale: b, down_weight: c, down_scale: d,
            weight_scale_2: base.weight_scale_2, input_scale: base.input_scale }));
        let layers: Vec<mp::GroupedLayer<CudaSlice<u8>>> = ws.iter().map(|w| mp::GroupedLayer::read_back(&s, g, LAYER_NAME, w)).collect::<Result<_>>()?;
        let iters = whole(copies);
        let mut rows = vec![];
        let mut worst = check_err;
        for (layer, ids, w, host) in &chunks {
            let checked = mp::CheckedIds::upload(&s, l, ids, w, t, &mut scratch.ids, &mut scratch.weights)?;
            let routes = scratch.routes.as_mut().context("the layer call built no route table")?;
            let counts = &mut scratch.counts;
            let table_us = super::time_us(&s, 10, |_| routes.rebuild(e, l, g, &checked, counts))?;
            let (_, table_err) = table_case("", &routes.download(&s)?, host);
            let routes = scratch.routes.as_ref().expect("rebuilt above");
            let mut a = mp::Activations { x: &x, q: &mut scratch.q, inter: &mut scratch.inter, acc: &mut acc, down_rows: None };
            let mut time = |stage: fn(&mut mp::Grouped) -> Result<()>| -> Result<f64> {
                super::time_us_rotated(&s, self.ev()?, iters, |i| stage(&mut mp::Grouped::bind(e, g, &layers[i as usize % copies], t, routes, &mut a, Combine::Atomic)?))
            };
            let lt = mp::LayerTimes { layer: *layer, table_us, quant_us: time(|g| g.quant())?, gate_up_us: time(|g| g.gate_up())?, down_us: time(|g| g.down())?,
                routed_us: time(|g| g.run())? };
            let err = check_err.max(table_err);
            worst = worst.max(err);
            let floor = mp::weight_floor_ms(host.touched(), g.hidden, g.inter);
            self.push_covering(BENCH_ROW, &["moe_route_count", "moe_route_scan", "moe_route_scatter", "quant_fp4_rows", "gemm_moe_gate_up_fp4", "gemm_moe_down_fp4"],
                format!("{}, floor {floor:.2} ms ({} experts)", lt.line(), host.touched()), err, Some(lt.routed_us + lt.table_us), 0.0);
            rows.push(lt);
        }
        let sums = mp::BenchSums::new(&rows, &once, self.p.model.layers)?;
        let covers: Vec<&str> = MOE_LAYER_PREFILL_KERNELS.iter().chain(&["quant_fp4_rows", "gemm_moe_gate_up_fp4", "gemm_moe_down_fp4"]).copied().collect();
        self.push_covering(BENCH_ROW, &covers, sums.line(t), worst, Some(sums.total_ms * 1e3), 0.0);
        Ok(())
    }
}

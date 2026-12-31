//! The grouped NVFP4 prefill checks (OpenSpec change `add-nvfp4-prefill-gemm`, gpu-verification):
//! routes replayed from a real prefill, random experts whose scales span the checkpoint's range,
//! and each stage against its own reference, through the checked launch (`moe_prefill::launch`).
use super::{kernel, max_err_scaled, Ctx, Row};
use crate::codegen::MOE_PREFILL_KERNELS;
use crate::moe_prefill::{self as mp, Combine, RouteTable, Synthetic};
use crate::plan::MoePrefillPlan;
use crate::runtime::Engine;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaSlice, DevicePtrMut};

/// The route file the checks replay: layer 47's, the layer whose checkpoint `down` input scales are
/// the most spread (742.6x), which the random experts copy.
pub const ROUTE_LAYER: usize = 47;

/// The chunk sizes checked besides the plan's own (gpu-verification): the layer's first 4,096
/// tokens, and all of them followed by repeats up to 16,384.
pub const CHUNKS: [u32; 2] = [4096, 16_384];

/// Sampled tokens whose every column is checked.
const SAMPLED_TOKENS: usize = 8;

/// `f(0..n)` over the machine's cores, in order.
pub(super) use crate::moe_prefill::par_map;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Distinct values in `0..n`, `count` of them (all of `0..n` when `count >= n`), sorted.
pub(super) fn distinct(rng: &mut crate::reference::Rng, n: usize, count: usize) -> Vec<usize> {
    let mut picked = std::collections::BTreeSet::new();
    while picked.len() < count.min(n) {
        picked.insert((rng.next_u64() % n as u64) as usize);
    }
    picked.into_iter().collect()
}

/// One chunk's inputs, shared by every engine that runs it.
pub(super) struct Inputs<'a> {
    pub routes: &'a mp::LayerRoutes,
    pub syn: &'a Synthetic,
    pub packed: &'a [Vec<u8>; 4],
}

impl Ctx<'_> {
    /// Replays one layer's routes on the grouped kernels, at the plan's own tokens and at 4K and
    /// 16K, each on kernels generated for that chunk size. Without `--moe-routes` each grouped
    /// kernel gets a skipped row naming the flag.
    pub(super) fn moe_prefill(&mut self) -> Result<()> {
        let Some(gp) = self.p.moe_prefill.clone() else { return Ok(()) };
        // A kernel missing from the engine is reported by the coverage guard.
        if MOE_PREFILL_KERNELS.iter().any(|k| kernel(self.g, self.e, k).is_none()) {
            return Ok(());
        }
        let Some(dir) = self.o.moe_routes.clone() else {
            for k in MOE_PREFILL_KERNELS {
                self.rows.push(Row::skip(k, mp::SKIP_NO_ROUTES.into()));
            }
            return Ok(());
        };
        let path = dir.join(format!("l{ROUTE_LAYER:02}.bin"));
        let routes = mp::read_routes(&path, gp.experts)?;
        ensure!(routes.k == gp.topk, "{}: {} experts per token, but the model routes {}", path.display(), routes.k, gp.topk);
        let (h, i) = (gp.hidden as usize, gp.inter as usize);
        let sample = self.rng.bf16(64 * h);
        let syn = Synthetic::generate(gp.experts as usize, h, i, &sample, self.o.seed)?;
        // The launch's layer check counts non-normal scale bytes itself.
        let (packed, _) = syn.packed()?;
        let inputs = Inputs { routes: &routes, syn: &syn, packed: &packed };
        let mut sizes = CHUNKS.to_vec();
        if !sizes.contains(&gp.tokens) {
            sizes.insert(0, gp.tokens);
        }
        for t in sizes {
            if t == gp.tokens {
                let e = self.e;
                self.moe_prefill_chunk(e, &gp, &inputs).with_context(|| format!("grouped prefill, {t} tokens"))?;
                continue;
            }
            // Kernels generated for this chunk size, as a plan for it would run them.
            let op = crate::plan::build(&self.p.model, &self.p.target, &crate::plan::PlanOpts { prefill_tokens: t, ctx: self.p.budget.ctx, verify_rows: vec![], mtp: None });
            let Some(og) = op.moe_prefill.clone() else {
                self.rows.push(Row { kernel: "gemm_moe_gate_up_fp4".into(), case: format!("{t} tok: no grouped plan at this size"), err: f64::INFINITY,
                    us: None, gbs: None, covers: vec!["gemm_moe_gate_up_fp4".into()], skipped: false });
                continue;
            };
            let generated = crate::codegen::generate(&op);
            let oe = Engine::load(&generated, &self.o.cuda_include).with_context(|| format!("compiling the grouped kernels for {t} tokens"))?;
            unsafe { oe.ctx().disable_event_tracking() };
            self.moe_prefill_chunk(&oe, &og, &inputs).with_context(|| format!("grouped prefill, {t} tokens"))?;
        }
        Ok(())
    }

    /// One chunk of `gp.tokens` tokens on `e`'s grouped kernels: the atomic path once over a
    /// preset accumulator, then the ordered path twice, the second time over NaN sentinel rows.
    fn moe_prefill_chunk(&mut self, e: &Engine, gp: &MoePrefillPlan, inp: &Inputs) -> Result<()> {
        let s = e.stream().clone();
        let (t, k, ne) = (gp.tokens, gp.topk, gp.experts);
        let (tu, ku, h, i) = (t as usize, k as usize, gp.hidden as usize, gp.inter as usize);
        let (qh, qi) = (crate::fp4::quant_row_bytes(h), crate::fp4::quant_row_bytes(i));
        let (ids, weights, repeated) = inp.routes.chunk(t);
        let table = RouteTable::build(&ids, &weights, t, k, ne, gp.bm)?;
        let row_expert = table.row_expert()?;
        let r = table.rows();
        let label = if repeated > 0 { format!("{t} tok ({repeated} rep), BM {}", gp.bm) } else { format!("{t} tok, BM {}", gp.bm) };
        // Random BF16 activations with one all-zero 16-value block in 32.
        let mut x = self.rng.bf16(tu * h);
        for b in (0..tu * h / 16).step_by(32) {
            x[b * 16..b * 16 + 16].fill(0);
        }
        // The accumulator's preset, of the order of the experts' output (`Synthetic` scales one
        // routed row's median output to 1).
        // BF16, as the accumulator is.
        let preset: Vec<u16> = (0..tu * h).map(|_| crate::reference::f2bf(self.rng.unif())).collect();
        let syn = inp.syn;
        let [guw, gus, dnw, dns] = inp.packed;
        let (d_guw, d_gus, d_dnw, d_dns) = (s.memcpy_stod(guw)?, s.memcpy_stod(gus)?, s.memcpy_stod(dnw)?, s.memcpy_stod(dns)?);
        let (d_ws2, d_is) = (s.memcpy_stod(&f32_bytes(&syn.ws2))?, s.memcpy_stod(&f32_bytes(&syn.input_scale))?);
        let w = mp::LayerExperts { gate_up_weight: &d_guw, gate_up_scale: &d_gus, down_weight: &d_dnw, down_scale: &d_dns,
            weight_scale_2: &d_ws2, input_scale: &d_is };
        let d_routes = mp::DeviceRoutes::upload(&s, &table)?;
        let d_x = s.memcpy_stod(&x)?;
        let mut d_q = s.alloc_zeros::<u8>(tu * qh)?;
        let mut d_inter = s.alloc_zeros::<u8>(r * qi)?;
        let mut d_acc = s.memcpy_stod(&preset)?;
        let layer = mp::GroupedLayer::read_back(&s, gp, &format!("random experts on layer {ROUTE_LAYER}'s routes"), &w)?;
        let run = |mode: Combine, acc: &mut CudaSlice<u16>, rows: Option<&mut CudaSlice<f32>>, q: &mut CudaSlice<u8>, inter: &mut CudaSlice<u8>| -> Result<()> {
            let mut a = mp::Activations { x: &d_x, q, inter, acc, down_rows: rows };
            mp::launch(e, gp, &layer, t, &d_routes, &mut a, mode)?;
            s.synchronize()?;
            Ok(())
        };
        run(Combine::Atomic, &mut d_acc, None, &mut d_q, &mut d_inter)?;
        let (q, inter, acc_atomic) = (s.memcpy_dtov(&d_q)?, s.memcpy_dtov(&d_inter)?, s.memcpy_dtov(&d_acc)?);
        // The ordered path over the same preset, then again over NaN sentinel rows.
        let mut d_rows = s.alloc_zeros::<f32>(r * h)?;
        s.memcpy_htod(&preset, &mut d_acc)?;
        run(Combine::Ordered, &mut d_acc, Some(&mut d_rows), &mut d_q, &mut d_inter)?;
        let (inter_again, acc_ordered) = (s.memcpy_dtov(&d_inter)?, s.memcpy_dtov(&d_acc)?);
        {
            let (ptr, _sync) = d_rows.device_ptr_mut(&s);
            // SAFETY: the whole allocation, on its own stream; 0xffffffff is a NaN f32.
            unsafe { cudarc::driver::result::memset_d8_async(ptr, 0xff, r * h * 4, s.cu_stream())? };
        }
        s.memcpy_htod(&preset, &mut d_acc)?;
        run(Combine::Ordered, &mut d_acc, Some(&mut d_rows), &mut d_q, &mut d_inter)?;
        // The rows the repeat wrote over the sentinel: each token's adds, for the atomic bound.
        let (acc_repeat, down_rows) = (s.memcpy_dtov(&d_acc)?, s.memcpy_dtov(&d_rows)?);
        drop(d_rows);
        drop(layer);
        let bench = if self.o.bench { Some(self.moe_prefill_bench(e, gp, inp, &table, &w, &d_routes, &d_x, &mut d_q, &mut d_inter, &mut d_acc)?) } else { None };
        drop((d_guw, d_gus, d_dnw, d_dns));

        // quant_fp4_rows: bitwise against the host quantizer, every byte (the pad is zero on both).
        let want = crate::fp4::quantize_rows(&x, h, crate::fp4::global_scale(syn.input_scale[0]));
        let bad = q.iter().zip(&want).filter(|(a, b)| a != b).count();
        let err_quant = if bad == 0 { 0.0 } else { f64::INFINITY };
        self.push("quant_fp4_rows", format!("{label}: {bad} bytes differ"), err_quant, None, 0.0);

        // gate_up: sampled tokens' every column, and every row at sampled columns, within half a
        // the values that round to each stored code (`code_bounds`) of the f64 SiLU(gate) x up at the row's block scale, plus the scaled tolerance.
        let bank = syn.bank();
        let tokens = distinct(&mut self.rng, tu, SAMPLED_TOKENS);
        let ncols = if tu <= 4096 { 16 } else { 4 };
        let gu_cols = distinct(&mut self.rng, i, ncols);
        let all_i: Vec<usize> = (0..i).collect();
        let isd = |e: usize| syn.input_scale[e * 3 + 2];
        let (slot_row, every_col) = (&table.slot_row, &all_i[..]);
        let gu_rows: Vec<(usize, &[usize])> = tokens.iter().flat_map(|&tok| (0..ku).map(move |sl| (slot_row[tok * ku + sl] as usize, every_col)))
            .chain((0..r).map(|row| (row, &gu_cols[..]))).collect();
        let gu = par_map(gu_rows.len(), |n| -> Result<(f64, f64, usize)> {
            let (row, cols) = gu_rows[n];
            let (tok, ex) = (table.row_token[row] as usize, row_expert[row] as usize);
            let want = bank.gate_up(&q[tok * qh..(tok + 1) * qh], ex, cols)?;
            let amax = want.iter().fold(0f64, |a, &v| a.max(v.abs()));
            let (excess, saturated) = mp::intermediate_excess_counted(&inter[row * qi..(row + 1) * qi], i, isd(ex), cols, &want);
            Ok((excess, amax, saturated))
        }).into_iter().collect::<Result<Vec<_>>>()?;
        let saturated: usize = gu.iter().map(|g| g.2).sum();
        let gu: Vec<(f64, f64)> = gu.into_iter().map(|(x, a, _)| (x, a)).collect();
        let (excess, amax) = gu.iter().fold((0f64, 0f64), |(a, b), &(x, y)| (a.max(x), b.max(y)));
        let same = inter_again == inter;
        let err_gu = if same { excess / amax.max(1e-30) } else { f64::INFINITY };
        // A failing row names its worst element, so the failure says where to look.
        let mut worst = String::new();
        if err_gu >= super::TOL {
            let over = gu.iter().filter(|&&(x, _)| x / amax.max(1e-30) >= super::TOL).count();
            let n = (0..gu.len()).max_by(|&a, &b| gu[a].0.total_cmp(&gu[b].0)).unwrap_or(0);
            let (row, cols) = gu_rows[n];
            let (tok, ex) = (table.row_token[row] as usize, row_expert[row] as usize);
            let tile = table.tiles.iter().position(|tl| (tl[1] as usize..(tl[1] + tl[2]) as usize).contains(&row)).unwrap_or(usize::MAX);
            let refs = bank.gate_up(&q[tok * qh..(tok + 1) * qh], ex, cols)?;
            let stored = &inter[row * qi..(row + 1) * qi];
            let (codes, scales) = crate::fp4::unpermute_rows(stored, i);
            let at = (0..cols.len()).max_by(|&a, &b| {
                let x = |j: usize| mp::intermediate_excess(stored, i, isd(ex), &cols[j..j + 1], &refs[j..j + 1]);
                x(a).total_cmp(&x(b))
            }).unwrap_or(0);
            let c = cols[at];
            let code = (codes[c / 2] >> (4 * (c & 1))) & 15;
            let sc = crate::fp4::e4m3(scales[c / 16]) * f64::from(isd(ex));
            worst = format!("; {over} rows over, worst row {row} (token {tok}, expert {ex}, tile {tile} of {}, row {} of it), col {c}: got {:.4e} (code {code:#x}, scale byte {:#04x}), want {:.4e}",
                table.tiles.len(), row - table.tiles.get(tile).map_or(0, |tl| tl[1] as usize), crate::fp4::e2m1(code) * sc, scales[c / 16], refs[at]);
        }
        self.push("gemm_moe_gate_up_fp4", format!("{label}: {} tok x {i}, {r} rows x {ncols}, {saturated} saturated{}{worst}", tokens.len(), if same { "" } else { ", REPEAT DIFFERS" }),
            err_gu, None, 0.0);

        // down: sampled tokens' every column and every token at sampled columns, against the preset
        // plus the f64 sum over the token's slots, starting from the kernel's own intermediate.
        let dn_cols = distinct(&mut self.rng, h, ncols);
        let all_h: Vec<usize> = (0..h).collect();
        let picks: Vec<(usize, &[usize])> = tokens.iter().map(|&tok| (tok, &all_h[..])).chain((0..tu).map(|tok| (tok, &dn_cols[..]))).collect();
        let want = par_map(picks.len(), |n| -> Result<Vec<f64>> {
            let (tok, cols) = picks[n];
            let d = bank.down_with(&table, &row_expert, &inter, tok, cols)?;
            Ok(d.iter().zip(cols).map(|(v, &c)| v + f64::from(crate::reference::bf2f(preset[tok * h + c]))).collect())
        }).into_iter().collect::<Result<Vec<_>>>()?;
        let want: Vec<f64> = want.into_iter().flatten().collect();
        let got = |acc: &[u16]| -> Vec<f32> { picks.iter().flat_map(|&(tok, cols)| cols.iter().map(move |&c| crate::reference::bf2f(acc[tok * h + c]))).collect() };
        let ordered = got(&acc_ordered);
        // Atomic: every add rounds to BF16, so it is held to its own adds' bound around the ordered
        // output, every token and column (`atomic_worst`); the ordered output is held to the reference.
        let (worst, at) = mp::atomic_worst(&table, h, &preset, &acc_ordered, &acc_atomic, &down_rows)?;
        drop(down_rows);
        let err_down = if worst <= 1.0 { 0.0 } else { f64::INFINITY };
        let off = max_err_scaled(&got(&acc_atomic), &want);
        self.push("gemm_moe_down_fp4", format!("{label}: atomic, preset acc, at {worst:.2} of its bound from the ordered (worst token {at}), {off:.2e} from f64"), err_down, None, 0.0);
        self.push_covering("gemm_moe_down_fp4_ordered", &["gemm_moe_down_fp4_ordered", "moe_prefill_combine"], format!("{label}: ordered, preset acc"),
            max_err_scaled(&ordered, &want), None, 0.0);
        let differ = acc_ordered.iter().zip(&acc_repeat).filter(|(a, b)| a != b).count();
        self.push_covering("moe_prefill_combine", &["gemm_moe_down_fp4_ordered", "moe_prefill_combine"],
            format!("{label}: repeat over NaN rows, {differ} differ"), if differ == 0 { 0.0 } else { f64::INFINITY }, None, 0.0);

        // The bench rows carry their stage's check error, so a fast but wrong stage still fails.
        if let Some(b) = bench {
            let tflops = |flops: f64, us: f64| flops / (us * 1e-6) / 1e12;
            let pct = |tf: f64| 100.0 * tf / mp::FP4_MMA_PEAK_TFLOPS;
            let (gu_tf, dn_tf) = (tflops(mp::gate_up_flops(r, gp.hidden, gp.inter), b.gate_up_us), tflops(mp::down_flops(r, gp.hidden, gp.inter), b.down_us));
            self.push("quant_fp4_rows", format!("{label}: bench"), err_quant, Some(b.quant_us), (tu * h * 2 + tu * qh) as f64);
            self.push("gemm_moe_gate_up_fp4", format!("{label}: bench, {gu_tf:.0} TFLOP/s ({:.0}% of peak)", pct(gu_tf)), err_gu, Some(b.gate_up_us), 0.0);
            self.push("gemm_moe_down_fp4", format!("{label}: bench atomic, {dn_tf:.0} TFLOP/s ({:.0}% of peak)", pct(dn_tf)), err_down, Some(b.down_us), 0.0);
            self.push_covering("gemm_moe_down_fp4_ordered", &["gemm_moe_down_fp4_ordered", "moe_prefill_combine"],
                format!("{label}: bench ordered with its combine, {:.2}x the atomic", b.ordered_us / b.down_us), max_err_scaled(&ordered, &want), Some(b.ordered_us), 0.0);
            let floor = mp::weight_floor_ms(b.touched, gp.hidden, gp.inter);
            let copies = if b.copies > 1 { format!(", {} copies", b.copies) } else { String::new() };
            self.push_covering("grouped moe layer", &["quant_fp4_rows", "gemm_moe_gate_up_fp4", "gemm_moe_down_fp4"],
                format!("{label}: {:.2} ms, floor {floor:.2} ms ({} experts{copies})", b.layer_us / 1e3, b.touched),
                err_quant.max(err_gu).max(err_down), Some(b.layer_us), b.touched as f64 * mp::expert_bytes(gp.hidden, gp.inter) as f64);
        }
        Ok(())
    }

    /// Times one chunk's atomic path stage by stage and whole, and the ordered `down` with its
    /// combine, from DRAM: when a timed stage's touched weights are under 3 x L2 bytes, the launches rotate over copies of the expert table,
    /// as many as the stage that needs most, whatever order a launch's blocks run in ([`mp::bench_stage_copies`]).
    #[allow(clippy::too_many_arguments)]
    fn moe_prefill_bench(&mut self, e: &Engine, gp: &MoePrefillPlan, inp: &Inputs, table: &RouteTable, w: &mp::LayerExperts, routes: &mp::DeviceRoutes,
                         x: &CudaSlice<u16>, q: &mut CudaSlice<u8>, inter: &mut CudaSlice<u8>, acc: &mut CudaSlice<u16>) -> Result<Bench> {
        let s = e.stream().clone();
        let touched = table.touched();
        let copies = mp::bench_stage_copies(gp, touched, self.p.target.l2_bytes);
        let [guw, gus, dnw, dns] = inp.packed;
        // The copies are whole expert tables: refuse before copying more than the GPU has free
        // (codex-review fp:c2c1da6e832b on #155).
        let need = (copies as u64 - 1) * [guw, gus, dnw, dns].iter().map(|b| b.len() as u64).sum::<u64>();
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        ensure!(need <= free as u64 / 2, "the bench's {} extra expert-table copies for {touched} touched experts need {:.1} GB, over half the {:.1} GB free",
            copies - 1, need as f64 / 1e9, free as f64 / 1e9);
        let extra: Vec<[CudaSlice<u8>; 4]> = (1..copies).map(|_| Ok([s.memcpy_stod(guw)?, s.memcpy_stod(gus)?, s.memcpy_stod(dnw)?, s.memcpy_stod(dns)?]))
            .collect::<Result<_>>()?;
        let mut ws = vec![mp::LayerExperts { gate_up_weight: w.gate_up_weight, gate_up_scale: w.gate_up_scale, down_weight: w.down_weight,
            down_scale: w.down_scale, weight_scale_2: w.weight_scale_2, input_scale: w.input_scale }];
        ws.extend(extra.iter().map(|[a, b, c, d]| mp::LayerExperts { gate_up_weight: a, gate_up_scale: b, down_weight: c, down_scale: d,
            weight_scale_2: w.weight_scale_2, input_scale: w.input_scale }));
        // Whole rotations, at least 10 launches.
        let iters = (10usize.div_ceil(copies) * copies) as u32;
        let name = format!("random experts on layer {ROUTE_LAYER}'s routes");
        let layers: Vec<mp::GroupedLayer<CudaSlice<u8>>> = ws.iter().map(|w| mp::GroupedLayer::read_back(&s, gp, &name, w)).collect::<Result<_>>()?;
        let mut down_rows = s.alloc_zeros::<f32>(table.rows() * gp.hidden as usize)?;
        let mut a = mp::Activations { x, q, inter, acc, down_rows: Some(&mut down_rows) };
        let mut time = |mode: Combine, stage: fn(&mut mp::Grouped) -> Result<()>| -> Result<f64> {
            super::time_us_rotated(&s, self.ev()?, iters, |i| {
                let mut g = mp::Grouped::bind(e, gp, &layers[i as usize % copies], gp.tokens, routes, &mut a, mode)?;
                stage(&mut g)
            })
        };
        Ok(Bench {
            quant_us: time(Combine::Atomic, |g| g.quant())?,
            gate_up_us: time(Combine::Atomic, |g| g.gate_up())?,
            down_us: time(Combine::Atomic, |g| g.down())?,
            layer_us: time(Combine::Atomic, |g| g.run())?,
            ordered_us: time(Combine::Ordered, |g| { g.down()?; g.combine() })?,
            touched,
            copies,
        })
    }
}

/// One chunk's timings ([`Ctx::moe_prefill_bench`]), in microseconds.
struct Bench {
    quant_us: f64,
    gate_up_us: f64,
    down_us: f64,
    layer_us: f64,
    /// The ordered `down` and `moe_prefill_combine`, which do what `down_us` times.
    ordered_us: f64,
    touched: usize,
    copies: usize,
}

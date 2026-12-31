//! `load-weights --check-moe-prefill` (OpenSpec change `add-moe-prefill-layer`, design D10,
//! gpu-verification "Real-weight MoE prefill matches decode"): after the checkpoint is loaded and
//! read back, one MoE prefill layer call for layers 0 and 47 on 64 random tokens of unit RMS, each
//! token compared with the decode chain (`moe_router`, `moe_mixed_gate_up`, `moe_mixed_down`) run on
//! that token alone, on the same loaded bytes. Decode's routed experts are W4A16 and the prefill's
//! W4A4, and re-rounding an intermediate on one side flips codes near thresholds (about 0.01-0.02 of
//! a token's largest value: probes `SHA-777-moe-prefill-layer/real-check`), so the comparison is
//! staged, as design D8 stages the synthetic checks. gate·up: decode runs on x rounded to NVFP4 at
//! the layer's gate/up `input_scale` ([`mp::nvfp4_round_bf16`]), and each routed slot's stored
//! intermediate row is held within [`mp::INTER_STEPS`] block steps of decode's activation
//! ([`mp::inter_stage`]). The shared expert is W8A16 in decode and W8A8 here, so its slot takes a
//! decode run on x rounded to MXFP8, which the prefill's BF16 activation is held to below 1/64, and the
//! stored quantized activation is compared with the host quantizer's byte for byte. That BF16 activation
//! is the separate steps' ([`mp::SharedSteps`]): the layer call's folded kernels never store it, so their
//! quantized x, quantized activation and gated output must equal the steps' byte for byte. down: decode's down
//! runs on the stored routed and shared rows, dequantized, and the
//! ordered-mode output is held below 1/64; the production atomic output is held to its bound
//! against the ordered one ([`mp::atomic_steps`]), as its BF16 adds round at the running sum (about
//! 0.01 of a token's largest value), column by column. The plain W4A16 gap (about 0.1) is printed beside them.
use crate::config::ModelSpec;
use crate::load_plan::LoadPlan;
use crate::moe_prefill::{self as mp, Combine};
use crate::plan::{self, MoePath};
use crate::reference::{bf2f, f2bf};
use crate::runtime::Engine;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

/// The layers checked: the first and the last.
pub const LAYERS: [u32; 2] = [0, 47];
/// Tokens per layer call.
pub const TOKENS: usize = 64;
/// The plan the kernels are generated for: the production chunk.
const PLAN_TOKENS: u32 = 16_384;

/// One layer's result over the tokens whose experts agree: each token's largest difference between
/// the prefill output and decode's fed the same NVFP4-rounded activations, scaled by the token's
/// largest decode value, summarized as the largest (and its token), the median and the count at or
/// over 1/64; the tokens whose experts differ only by a cutoff tie; and, for information, the median
/// and largest difference from plain W4A16 decode (the activation-rounding gap, about 0.1 on Flash
/// Next: probes `SHA-777-moe-prefill-layer/real-check`).
#[derive(Debug, Clone, Copy)]
pub struct LayerResult {
    pub layer: u32,
    pub max_diff: f64,
    pub worst_token: usize,
    pub median_diff: f64,
    pub over: usize,
    pub ties: usize,
    pub w4a16_median: f64,
    pub w4a16_max: f64,
    /// Stage 1 (gate·up): the largest |stored - decode| over the block step
    /// ([`mp::InterStage::worst_steps`]), its token and expert, the values whose rounding differs
    /// from decode's, and the values compared.
    pub gu_worst_steps: f64,
    pub gu_worst_token: usize,
    pub gu_worst_expert: u32,
    pub gu_flips: usize,
    pub gu_values: usize,
    /// Blocks whose stored scale no quantizer within the bar could pick ([`mp::scale_fits`]).
    pub gu_bad_scales: usize,
    /// The shared expert's BF16 activation against decode's on x rounded to MXFP8, scaled by the token's
    /// largest decode value: the largest and its token; and the tokens whose stored quantized
    /// activation is not the host quantizer's.
    pub shared_max: f64,
    pub shared_worst_token: usize,
    pub shared_unquantized: usize,
    /// Bytes of the layer call's quantized x, quantized shared activation and gated shared output that differ
    /// from the separate steps', over both calls.
    pub shared_folded_differ: usize,
    /// The production (atomic) output against the ordered one, in units of its bound
    /// ([`mp::atomic_steps`]: at most 1 passes), and its worst token.
    pub atomic_steps: f64,
    pub atomic_worst_token: usize,
    /// Tokens whose staged comparison ran (their experts agree).
    pub compared: usize,
}

impl LayerResult {
    /// Whether both stages pass: at least one token compared (a layer whose every token is a cutoff
    /// tie compared nothing: codex-review fp:91d9791f254e), the intermediate within
    /// [`mp::INTER_STEPS`], no token's output at or over 1/64, and the atomic output within its bound.
    pub fn passed(&self) -> bool {
        self.compared > 0 && self.over == 0 && self.gu_worst_steps <= mp::INTER_STEPS && self.gu_bad_scales == 0
            && self.shared_max < crate::verify::TOL && self.shared_unquantized == 0 && self.shared_folded_differ == 0 && self.atomic_steps <= 1.0
    }
}

impl LayerResult {
    /// The line `load-weights` prints for the layer.
    pub fn line(&self) -> String {
        format!("MoE prefill check, layer {}: {} of {TOKENS} tokens compared ({} with a cutoff tie); gate·up: intermediate within {:.2} steps of decode's (token {}, expert {}; bar {}), {} of {} values rounded differently, {} blocks with a scale over its bound or out of reach of its codes; shared activation: largest difference {:.3e} (token {}), {} tokens not as the host quantizes them; folded shared expert: {} bytes differ from its separate steps; down on the prefill's rows: ordered output's largest difference {:.3e} (token {}), median {:.3e}, {} at or over 1/64; atomic output at {:.2} of its bound from the ordered (token {}); against plain W4A16 decode: median {:.3e}, largest {:.3e}",
            self.layer, self.compared, self.ties, self.gu_worst_steps, self.gu_worst_token, self.gu_worst_expert, mp::INTER_STEPS, self.gu_flips, self.gu_values, self.gu_bad_scales, self.shared_max, self.shared_worst_token, self.shared_unquantized, self.shared_folded_differ,
            self.max_diff, self.worst_token, self.median_diff, self.over, self.atomic_steps, self.atomic_worst_token, self.w4a16_median, self.w4a16_max)
    }
}

/// Largest |got - want| over `want`'s largest magnitude, both BF16 rows; a NaN or infinity anywhere
/// is infinite.
pub fn rel_diff(got: &[u16], want: &[u16]) -> f64 {
    let dmax = want.iter().map(|&v| f64::from(bf2f(v)).abs()).fold(0f64, f64::max).max(1e-30);
    got.iter().zip(want).map(|(&g, &w)| (f64::from(bf2f(g)) - f64::from(bf2f(w))).abs() / dmax).fold(0f64, |m, d| if d.is_finite() { m.max(d) } else { f64::INFINITY })
}

fn median(v: &[f64]) -> f64 {
    let mut sorted = v.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.is_empty() { 0.0 } else { sorted[sorted.len() / 2] }
}

/// Summarizes one layer's per-token differences (`(token, difference)` against decode on the same
/// rounded activations, and the plain W4A16 gaps; tied tokens left out).
pub fn summarize(layer: u32, diffs: &[(usize, f64)], w4a16: &[f64], ties: usize) -> LayerResult {
    let (worst_token, max_diff) = diffs.iter().copied().fold((0, 0f64), |(wt, m), (t, d)| if d > m || d.is_nan() && !m.is_nan() { (t, d) } else { (wt, m) });
    let median_diff = median(&diffs.iter().map(|d| d.1).collect::<Vec<_>>());
    let over = diffs.iter().filter(|d| d.1.is_nan() || d.1 >= crate::verify::TOL).count();
    let w4a16_max = w4a16.iter().copied().fold(0f64, |m, d| if d.is_nan() { d } else { m.max(d) });
    LayerResult { layer, max_diff, worst_token, median_diff, over, ties, w4a16_median: median(w4a16), w4a16_max,
                  gu_worst_steps: 0.0, gu_worst_token: 0, gu_worst_expert: 0, gu_flips: 0, gu_values: 0, gu_bad_scales: 0, shared_max: 0.0, shared_worst_token: 0, shared_unquantized: 0, shared_folded_differ: 0, atomic_steps: 0.0, atomic_worst_token: 0, compared: diffs.len() }
}

/// The index of the load plan's buffer `layers.<layer>.mlp.<suffix>` (or a name ending in
/// `.layers.<layer>.mlp.<suffix>`), outside the MTP layers.
fn index(lp: &LoadPlan, layer: u32, suffix: &str) -> Result<usize> {
    let tail = format!("layers.{layer}.mlp.{suffix}");
    let dotted = format!(".{tail}");
    let hits: Vec<usize> = lp.buffers.iter().enumerate()
        .filter(|(_, b)| (b.name == tail || b.name.ends_with(&dotted)) && !b.name.starts_with("mtp.") && !b.name.contains(".mtp."))
        .map(|(i, _)| i).collect();
    ensure!(hits.len() == 1, "{} loaded buffers are {tail}, not one", hits.len());
    Ok(hits[0])
}

fn find<'a>(lp: &LoadPlan, bufs: &'a [CudaSlice<u8>], layer: u32, suffix: &str) -> Result<&'a CudaSlice<u8>> {
    Ok(&bufs[index(lp, layer, suffix)?])
}

/// The plans the check runs on: the model's at a 16K prefill chunk.
fn plans(spec: &ModelSpec) -> Result<plan::Plan> {
    Ok(plan::build(spec, &crate::target::GB10, &plan::PlanOpts { prefill_tokens: PLAN_TOKENS, ctx: 4096, verify_rows: vec![], mtp: None }))
}

/// Memory the check adds to a `load-weights` run, for admission: the layer call's scratch at the
/// 16K plan with its ordered rows, one layer's stacked MXFP8 gate·up, the host read-back of one
/// layer's routed scales and the router, and 256 MiB for the compiled module and small buffers.
pub fn overhead_bytes(spec: &ModelSpec, lp: &LoadPlan) -> Result<u64> {
    let p = plans(spec)?;
    let (Some(l), Some(g)) = (p.moe_layer_prefill.as_ref(), p.moe_prefill.as_ref()) else {
        anyhow::bail!("{}: no MoE-layer prefill plan at {PLAN_TOKENS} tokens", spec.arch);
    };
    let (h, si) = (u64::from(l.hidden), u64::from(l.shared_inter));
    // The ordered call's f32 rows (T k H) are 1.68 GB of it at 16K.
    let scratch = mp::scratch_bytes(l, g, Combine::Ordered);
    let shared = 2 * si * h + 2 * si * h / 32;
    let host = ["experts.gate_up.scale", "experts.down.scale", "experts.weight_scale_2", "experts.input_scale", "gate.weight"].iter()
        .map(|x| Ok(lp.buffers[index(lp, LAYERS[0], x)?].bytes)).sum::<Result<u64>>()?;
    Ok(scratch + shared + host + (256 << 20))
}

/// Runs the check on the loaded checkpoint (`lp`'s buffers, in its order) and returns one result per
/// layer of [`LAYERS`], every token measured. Fails naming the layer and token when a token's experts
/// differ beyond a cutoff tie; the caller fails a result that has not [`LayerResult::passed`].
pub fn check(spec: &ModelSpec, lp: &LoadPlan, bufs: &[CudaSlice<u8>], cuda_include: &str, seed: u64) -> Result<Vec<LayerResult>> {
    ensure!(bufs.len() == lp.buffers.len(), "{} buffers loaded for a plan of {}", bufs.len(), lp.buffers.len());
    let p = plans(spec)?;
    let (Some(l), Some(g), Some(dec), Some(router)) = (p.moe_layer_prefill.clone(), p.moe_prefill.clone(), p.moe_layer.clone(), p.moe_router.clone()) else {
        anyhow::bail!("{}: no MoE-layer prefill plan, grouped plan or decode MoE layer at {PLAN_TOKENS} tokens", spec.arch);
    };
    ensure!(dec.path == MoePath::MixedFused, "the decode reference is the fused mixed MoE path; this model plans {:?}", dec.path);
    let mixed = dec.mixed.clone().context("a MixedFused layer carries its F9 geometry")?;
    ensure!(LAYERS.iter().all(|&x| x < spec.layers), "{} has {} layers", spec.arch, spec.layers);
    let generated = crate::codegen::generate(&p);
    let e = Engine::load(&generated, cuda_include).context("compiling the MoE kernels")?;
    let s = e.stream().clone();
    let entry = |name: &str| -> Result<(&crate::codegen::KernelEntry, &cudarc::driver::CudaFunction)> {
        let k = generated.kernels.iter().find(|k| k.entry == name).with_context(|| format!("{name} is not in the manifest"))?;
        Ok((k, e.func(name).with_context(|| format!("{name} is not loaded"))?))
    };
    let (kr, kg, kd) = (entry("moe_router")?, entry("moe_mixed_gate_up")?, entry("moe_mixed_down")?);
    let cfg = |k: &crate::codegen::KernelEntry| LaunchConfig { grid_dim: (k.grid[0], k.grid[1], k.grid[2]), block_dim: (k.block, 1, 1), shared_mem_bytes: k.dyn_smem };
    let (h, si, ne, k) = (l.hidden as usize, l.shared_inter as usize, l.experts as usize, l.topk as usize);
    ensure!(router.experts as usize == ne && dec.topk as usize == k && dec.hidden as usize == h, "the decode and prefill plans disagree on the layer's shape");

    // The shared expert's activation is decode's last slot, at the routed experts' width.
    ensure!(dec.slots as usize == k + 1 && dec.inter as usize == si, "decode holds {} activation rows of {}, not {} of {si}", dec.slots, dec.inter, k + 1);
    let kernels = mp::SharedKernels::new(&p, &generated, &e)?;

    // 64 random tokens, each scaled to unit RMS, then rounded to BF16.
    let mut rng = crate::reference::Rng(seed.max(1));
    let x: Vec<u16> = (0..TOKENS).flat_map(|_| {
        let row: Vec<f32> = (0..h).map(|_| rng.unif()).collect();
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / h as f32).sqrt();
        row.into_iter().map(move |v| f2bf(v / rms)).collect::<Vec<_>>()
    }).collect();
    let d_x = s.memcpy_stod(&x)?;
    // The rows as the prefill's shared expert reads them, for its slot of decode's gate·up.
    let round = |(values, scales): (Vec<u8>, Vec<u8>)| -> Vec<u16> { crate::mx8::decode_rows(&values, &scales).into_iter().map(f2bf).collect() };
    let d_xm = s.memcpy_stod(&round(crate::mx8::quantize_rows(&x)))?;
    // Ordered rows too: the decode comparison is on the ordered output (one rounding), and the
    // atomic output is held to its own bound against it.
    let mut scratch = mp::MoePrefillScratch::new(&s, &l, &g, true)?;
    let (mut acc, mut acc_atomic) = (s.alloc_zeros::<u16>(TOKENS * h)?, s.alloc_zeros::<u16>(TOKENS * h)?);
    // Decode's per-token buffers.
    let words = |bytes: u64| (bytes as usize / 4).max(1);
    let (mut logits, mut counter, mut ids, mut weights) = (s.alloc_zeros::<f32>(ne)?, s.alloc_zeros::<u32>(1)?, s.alloc_zeros::<i32>(k)?, s.alloc_zeros::<f32>(k)?);
    let (mut act, mut sg, mut out) = (s.alloc_zeros::<u16>(dec.slots as usize * dec.inter as usize)?, s.alloc_zeros::<f32>(1)?, s.alloc_zeros::<u16>(h)?);
    let (mut part1, mut cnt1) = (s.alloc_zeros::<u8>((mixed.gu_workspace_bytes as usize).max(4))?, s.alloc_zeros::<u32>(words(mixed.gu_counter_bytes))?);
    let (mut part2, mut cnt2) = (s.alloc_zeros::<u8>((mixed.dn_workspace_bytes as usize).max(4))?, s.alloc_zeros::<u32>(words(mixed.dn_counter_bytes))?);

    let mut results = vec![];
    for layer in LAYERS {
        let name = format!("layer {layer}");
        let w_router = find(lp, bufs, layer, "gate.weight")?;
        let w_gate = find(lp, bufs, layer, "shared_expert_gate.weight")?;
        let (gpw, gps) = (find(lp, bufs, layer, "shared_expert.gate_proj.weight")?, find(lp, bufs, layer, "shared_expert.gate_proj.weight_scale")?);
        let (upw, ups) = (find(lp, bufs, layer, "shared_expert.up_proj.weight")?, find(lp, bufs, layer, "shared_expert.up_proj.weight_scale")?);
        let (dnw, dns) = (find(lp, bufs, layer, "shared_expert.down_proj.weight")?, find(lp, bufs, layer, "shared_expert.down_proj.weight_scale")?);
        // The shared gate and up rows stacked, as decode's packed `shared_gate_up` holds them.
        ensure!(gpw.len() == si * h && upw.len() == si * h && gps.len() == si * h / 32 && ups.len() == si * h / 32,
            "{name}: the shared gate and up projections are not {si} x {h} MXFP8");
        let (mut guw, mut gus) = (s.alloc_zeros::<u8>(2 * si * h)?, s.alloc_zeros::<u8>(2 * si * h / 32)?);
        s.memcpy_dtod(gpw, &mut guw.slice_mut(0..si * h))?;
        s.memcpy_dtod(upw, &mut guw.slice_mut(si * h..2 * si * h))?;
        s.memcpy_dtod(gps, &mut gus.slice_mut(0..si * h / 32))?;
        s.memcpy_dtod(ups, &mut gus.slice_mut(si * h / 32..2 * si * h / 32))?;
        let shared = mp::SharedWeights { hidden: dec.hidden, inter: dec.inter, gate_up_weight: &guw, gate_up_scale: &gus, down_weight: dnw, down_scale: dns };
        let ex = mp::LayerExperts {
            gate_up_weight: find(lp, bufs, layer, "experts.gate_up.weight")?, gate_up_scale: find(lp, bufs, layer, "experts.gate_up.scale")?,
            down_weight: find(lp, bufs, layer, "experts.down.weight")?, down_scale: find(lp, bufs, layer, "experts.down.scale")?,
            weight_scale_2: find(lp, bufs, layer, "experts.weight_scale_2")?, input_scale: find(lp, bufs, layer, "experts.input_scale")?,
        };
        let experts = mp::GroupedLayer::read_back(&s, &g, &format!("{name} experts"), &ex)?;
        let w = mp::LayerWeights { router: w_router, gate: w_gate, shared, experts: &experts };
        // Atomic (production) first, then ordered, so the scratch holds the ordered call's rows.
        mp::layer(&e, &l, &g, &kernels, &w, &d_x, TOKENS as u32, &mut scratch, &mut acc_atomic, Combine::Atomic).with_context(|| format!("{name}: the atomic prefill layer call"))?;
        s.synchronize()?;
        let folded = |sc: &mp::MoePrefillScratch| -> Result<[Vec<u8>; 4]> {
            Ok([s.memcpy_dtov(&sc.shared_x_values.slice(0..TOKENS * h))?, s.memcpy_dtov(&sc.shared_x_scales.slice(0..TOKENS * h / 32))?,
                s.memcpy_dtov(&sc.shared_act_values.slice(0..TOKENS * si))?, s.memcpy_dtov(&sc.shared_act_scales.slice(0..TOKENS * si / 32))?])
        };
        let atomic_folded = folded(&scratch)?;
        mp::layer(&e, &l, &g, &kernels, &w, &d_x, TOKENS as u32, &mut scratch, &mut acc, Combine::Ordered).with_context(|| format!("{name}: the ordered prefill layer call"))?;
        s.synchronize()?;
        let got = s.memcpy_dtov(&acc)?;
        let got_atomic = s.memcpy_dtov(&acc_atomic)?;
        let ordered_folded = folded(&scratch)?;
        let (act_values, act_scales) = (ordered_folded[2].clone(), ordered_folded[3].clone());
        let shared_rows = round((act_values.clone(), act_scales.clone()));
        // The seed the routed rows add into, for the atomic bound.
        mp::shared_seed(&e, &l, &g, &kernels, &w, &d_x, TOKENS as u32, &mut scratch, &mut acc_atomic, Combine::Atomic).with_context(|| format!("{name}: the shared seed"))?;
        s.synchronize()?;
        let seed = s.memcpy_dtov(&acc_atomic)?;
        // The shared expert's separate steps on the same x and weights.
        let steps = mp::SharedSteps::run(&e, &l, g.bm, &kernels, &w, &d_x, TOKENS as u32).with_context(|| format!("{name}: the shared expert's separate steps"))?;
        s.synchronize()?;
        let shared_act = s.memcpy_dtov(&steps.act)?;
        let want = [s.memcpy_dtov(&steps.x_mx8[0])?, s.memcpy_dtov(&steps.x_mx8[1])?, s.memcpy_dtov(&steps.act_mx8[0])?, s.memcpy_dtov(&steps.act_mx8[1])?];
        let differ = |a: &[Vec<u8>; 4]| a.iter().zip(&want).map(|(a, b)| a.iter().zip(b).filter(|(a, b)| a != b).count()).sum::<usize>();
        let gated_differ = seed.iter().zip(&s.memcpy_dtov(&steps.gated)?).flat_map(|(a, b)| a.to_le_bytes().into_iter().zip(b.to_le_bytes())).filter(|(a, b)| a != b).count();
        let shared_folded_differ = differ(&atomic_folded) + differ(&ordered_folded) + gated_differ;
        drop(steps);
        let pids = s.memcpy_dtov(&scratch.ids.slice(0..TOKENS * k))?;

        // Logit bounds for the tie check, from the router's bytes: K 2^-23 sum |w x| per logit.
        let wr: Vec<f64> = s.memcpy_dtov(w_router)?.as_chunks::<2>().0.iter().map(|&b| f64::from(bf2f(u16::from_le_bytes(b)))).collect();
        // The prefill's activation scales: `[E, 3]` (gate, up, down) f32. Gate/up quantize x at
        // entry 0 (`quant_mx8_fp4_rows_gate`); each expert's down quantizes its intermediate at its own.
        let in_scale: Vec<f32> = s.memcpy_dtov(ex.input_scale)?.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
        ensure!(in_scale.len() == ne * 3, "{name}: input_scale holds {} values, not {ne} x 3", in_scale.len());
        let xq: Vec<u16> = x.chunks_exact(h).flat_map(|r| mp::nvfp4_round_bf16(&r.iter().map(|&v| bf2f(v)).collect::<Vec<_>>(), in_scale[0])).collect();
        let d_xq = s.memcpy_stod(&xq)?;
        let inter = dec.inter as usize;
        ensure!(inter == g.inter as usize, "decode's width {inter} is not the grouped plan's {}", g.inter);
        // The prefill's route table and its sorted intermediate rows, as the layer call left them.
        let table = scratch.routes.as_ref().context("the layer call builds the route table")?.download(&s)?;
        let qi = crate::fp4::quant_row_bytes(inter);
        let inter_rows = s.memcpy_dtov(&scratch.inter.slice(0..TOKENS * k * qi))?;
        let down_rows = s.memcpy_dtov(&scratch.down_rows.as_ref().context("an ordered scratch has down rows")?.slice(0..TOKENS * k * h))?;
        let mut atomic_worst = (0usize, 0f64);
        for t in 0..TOKENS {
            let rows: Vec<&[f32]> = table.slot_row[t * k..][..k].iter().map(|&r| &down_rows[r as usize * h..][..h]).collect();
            let ratio = mp::atomic_steps(&seed[t * h..][..h], &got[t * h..][..h], &got_atomic[t * h..][..h], &rows);
            if ratio > atomic_worst.1 || ratio.is_nan() {
                atomic_worst = (t, ratio);
            }
        }
        let (mut diffs, mut gaps, mut ties) = (Vec::with_capacity(TOKENS), Vec::with_capacity(TOKENS), 0usize);
        let (mut gu_worst, mut gu_flips, mut gu_bad_scales) = ((0usize, 0f64, 0u32), 0usize, 0usize);
        let (mut shared_worst, mut shared_unquantized) = ((0usize, 0f64), 0usize);
        for t in 0..TOKENS {
            let [xt, xqt, xmt] = [&d_x, &d_xq, &d_xm].map(|d| d.slice(t * h..(t + 1) * h));
            // SAFETY (every launch below): the loaded buffers are the decode binding's (router
            // [E][H], routed experts in the decode layout, shared gate·up stacked as decode packs it,
            // shared down), each sized by the load plan; x and its two rounded copies are [T][H]
            // BF16; the scratch is sized from the decode plan's F9 geometry; the argument orders are
            // the kernels' (`MOE_ROUTER`, `MOE_MIXED_*_ARGS`).
            unsafe {
                s.launch_builder(kr.1).arg(w_router).arg(&xt).arg(&mut logits).arg(&mut counter).arg(&mut ids).arg(&mut weights).launch(cfg(kr.0))?;
                // gate·up on the NVFP4-rounded x: the routed slots as the prefill's input gives them.
                s.launch_builder(kg.1).arg(ex.gate_up_weight).arg(ex.gate_up_scale).arg(ex.weight_scale_2).arg(&ids).arg(&xqt).arg(&guw).arg(&gus).arg(w_gate)
                    .arg(&mut act).arg(&mut sg).arg(&mut part1).arg(&mut cnt1).launch(cfg(kg.0))?;
            }
            let act_q = s.memcpy_dtov(&act)?;
            // SAFETY: as above. gate·up on the MXFP8-rounded x: the shared slot.
            unsafe {
                s.launch_builder(kg.1).arg(ex.gate_up_weight).arg(ex.gate_up_scale).arg(ex.weight_scale_2).arg(&ids).arg(&xmt).arg(&guw).arg(&gus).arg(w_gate)
                    .arg(&mut act).arg(&mut sg).arg(&mut part1).arg(&mut cnt1).launch(cfg(kg.0))?;
            }
            let act_m = s.memcpy_dtov(&act)?;
            // SAFETY: as above. gate·up on x itself: the shared gate, and every slot of plain decode
            // (W4A16, the shared expert W8A16).
            unsafe {
                s.launch_builder(kg.1).arg(ex.gate_up_weight).arg(ex.gate_up_scale).arg(ex.weight_scale_2).arg(&ids).arg(&xt).arg(&guw).arg(&gus).arg(w_gate)
                    .arg(&mut act).arg(&mut sg).arg(&mut part1).arg(&mut cnt1).launch(cfg(kg.0))?;
                s.launch_builder(kd.1).arg(ex.down_weight).arg(ex.down_scale).arg(ex.weight_scale_2).arg(&ids).arg(&weights).arg(&act).arg(dnw).arg(dns).arg(&sg)
                    .arg(&mut out).arg(&mut part2).arg(&mut cnt2).launch(cfg(kd.0))?;
            }
            let plain = s.memcpy_dtov(&out)?;
            let act_x = s.memcpy_dtov(&act)?;
            let dids: Vec<u32> = s.memcpy_dtov(&ids)?.into_iter().map(|v| v as u32).collect();
            let pt: Vec<u32> = pids[t * k..][..k].iter().map(|&v| v as u32).collect();
            let (mut a, mut b) = (pt.clone(), dids.clone());
            a.sort_unstable();
            b.sort_unstable();
            if a != b {
                let xr: Vec<f64> = x[t * h..][..h].iter().map(|&v| f64::from(bf2f(v))).collect();
                let (mut l64, mut bound) = (vec![0f64; ne], vec![0f64; ne]);
                for ei in 0..ne {
                    let (d, abs) = wr[ei * h..][..h].iter().zip(&xr).fold((0f64, 0f64), |(d, a), (w, x)| (d + w * x, a + (w * x).abs()));
                    l64[ei] = d;
                    bound[ei] = h as f64 * 2f64.powi(-23) * abs + d.abs() * 2f64.powi(-24);
                }
                mp::ids_match_f64(&pt, &l64, &bound).with_context(|| format!("{name}, token {t}: the prefill experts {pt:?} against decode's {dids:?}"))?;
                mp::ids_match_f64(&dids, &l64, &bound).with_context(|| format!("{name}, token {t}: decode's experts {dids:?} against the prefill's {pt:?}"))?;
                ties += 1;
                continue;
            }
            // Stage 1, gate·up: each routed slot's stored intermediate row (found through the
            // prefill's route table by expert) against decode's activation on the same rounded x.
            // Stage 2, down: decode's down on those rows and the stored shared activation, dequantized,
            // against the prefill's output.
            let mut staged = act_x.clone();
            for (slot, &e) in dids.iter().enumerate() {
                let j = pt.iter().position(|&p| p == e).context("the id sets are equal")?;
                let row = table.slot_row[t * k + j] as usize;
                let stage = mp::inter_stage(&inter_rows[row * qi..][..qi], &act_q[slot * inter..][..inter], in_scale[e as usize * 3 + 2])
                    .with_context(|| format!("{name}, token {t}, expert {e}"))?;
                // A NaN is kept once seen: it fails the layer.
                if !gu_worst.1.is_nan() && (stage.worst_steps.is_nan() || stage.worst_steps > gu_worst.1) {
                    gu_worst = (t, stage.worst_steps, e);
                }
                gu_flips += stage.flips;
                gu_bad_scales += stage.bad_scales;
                for (dst, &v) in staged[slot * inter..][..inter].iter_mut().zip(&stage.values) {
                    *dst = f2bf(v as f32);
                }
            }
            let mine = t * si..(t + 1) * si;
            let d = rel_diff(&shared_act[mine.clone()], &act_m[k * inter..][..si]);
            if d > shared_worst.1 {
                shared_worst = (t, d);
            }
            let (values, scales) = crate::mx8::quantize_rows(&shared_act[mine.clone()]);
            shared_unquantized += usize::from(values != act_values[mine.clone()] || scales != act_scales[mine.start / 32..mine.end / 32]);
            staged[k * inter..][..si].copy_from_slice(&shared_rows[mine]);
            s.memcpy_htod(&staged, &mut act)?;
            // SAFETY: as above.
            unsafe {
                s.launch_builder(kd.1).arg(ex.down_weight).arg(ex.down_scale).arg(ex.weight_scale_2).arg(&ids).arg(&weights).arg(&act).arg(dnw).arg(dns).arg(&sg)
                    .arg(&mut out).arg(&mut part2).arg(&mut cnt2).launch(cfg(kd.0))?;
            }
            let want = s.memcpy_dtov(&out)?;
            diffs.push((t, rel_diff(&got[t * h..][..h], &want)));
            gaps.push(rel_diff(&got[t * h..][..h], &plain));
        }
        let mut r = summarize(layer, &diffs, &gaps, ties);
        (r.gu_worst_token, r.gu_worst_steps, r.gu_worst_expert, r.gu_flips, r.gu_values, r.gu_bad_scales) = (gu_worst.0, gu_worst.1, gu_worst.2, gu_flips, (TOKENS - ties) * k * inter, gu_bad_scales);
        (r.shared_worst_token, r.shared_max) = shared_worst;
        (r.shared_unquantized, r.shared_folded_differ) = (shared_unquantized, shared_folded_differ);
        (r.atomic_worst_token, r.atomic_steps) = atomic_worst;
        results.push(r);
    }
    Ok(results)
}

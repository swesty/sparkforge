//! Host side of the Gated DeltaNet decode checks: the f64 reference and the plan. The GPU half runs
//! in `sparkforge verify` on a GB10.
use serde_json::Value;
use sparkforge::fp4::Rng;
use sparkforge::gdn::{conv_step, decay, random_input, recurrence_err, same_bits, step, unwritten, Params, Shape, SENTINEL};
use sparkforge::hc::{bf16_round, bf2f, f2bf};
use sparkforge::{codegen, config::ModelSpec, plan, target::GB10};

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap()).unwrap()
}

fn plan_of(v: &Value) -> plan::Plan {
    plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None })
}

fn generated(p: &plan::Plan) -> Vec<String> {
    codegen::generate(p).kernels.iter().filter(|k| k.status == "generated").map(|k| k.entry.clone()).collect()
}

#[test]
fn the_conv_step_sums_oldest_first_then_applies_silu_and_shifts() {
    let (c, w, p) = ([f2bf(1.0), f2bf(-2.0), f2bf(0.5)], [f2bf(0.25), f2bf(0.5), f2bf(-1.0), f2bf(2.0)], f2bf(0.75));
    let (out, state) = conv_step(c, w, p);
    let a = 1.0 * 0.25 + -2.0 * 0.5 + 0.5 * -1.0 + 0.75 * 2.0;
    assert_eq!(out, a / (1.0 + (-a as f64).exp()));
    assert_eq!(state, [c[1], c[2], p], "the state drops the oldest input and keeps this step's projection");
}

/// A small layer: 2 key heads, 4 value heads (2 per key head), heads of 8.
const SMALL: Shape = Shape { key_heads: 2, value_heads: 4, key_head_dim: 8, value_head_dim: 8 };

#[test]
fn the_reference_follows_the_gated_delta_rule() {
    let mut rng = Rng(7);
    let par = Params::random(&SMALL, &mut rng);
    let input = random_input(&SMALL, &mut rng);
    assert_eq!(input.len(), 2 * 16 + 32 + 32 + 8);
    let h0: Vec<f64> = (0..SMALL.state_len()).map(|i| ((i * 37 % 19) as f64 - 9.0) / 50.0).collect();
    let mut h = h0.clone();
    let eps = 1e-6;
    let out = step(&SMALL, &par, &mut h, &input, eps).unwrap();
    let x = |i: usize| bf2f(input[i]);
    // Value head 3 reads key head 1 (value heads 2 and 3 share it).
    let (hv, kh, d) = (3usize, 1usize, 8usize);
    let norm = |v: Vec<f64>| { let n = (v.iter().map(|a| a * a).sum::<f64>() + 1e-6).sqrt(); v.into_iter().map(|a| a / n).collect::<Vec<f64>>() };
    let q: Vec<f64> = norm((0..d).map(|j| x(kh * d + j)).collect()).into_iter().map(|a| a / (d as f64).sqrt()).collect();
    let k = norm((0..d).map(|j| x(16 + kh * d + j)).collect());
    let xa = x(64 + 32 + hv) + bf2f(par.dt_bias[hv]);
    let e = (-bf2f(par.a_log[hv]).exp() * xa.exp().ln_1p()).exp();
    let beta = 1.0 / (1.0 + (-x(64 + 32 + 4 + hv)).exp());
    let mut o = vec![0.0; d];
    for r in 0..d {
        let old = &h0[(hv * d + r) * d..(hv * d + r + 1) * d];
        let hk: f64 = old.iter().zip(&k).map(|(a, b)| e * a * b).sum();
        let dv = beta * (x(32 + hv * d + r) - hk);
        let new: Vec<f64> = old.iter().zip(&k).map(|(a, b)| e * a + dv * b).collect();
        for j in 0..d {
            assert!((h[(hv * d + r) * d + j] - new[j]).abs() <= 1e-12, "state row {r}");
        }
        o[r] = bf16_round(new.iter().zip(&q).map(|(a, b)| a * b).sum());
        assert_eq!(out.o[hv * d + r], o[r], "o is rounded to BF16");
    }
    let rstd = 1.0 / (o.iter().map(|a| a * a).sum::<f64>() / d as f64 + eps).sqrt();
    for r in 0..d {
        let z = x(64 + hv * d + r);
        let want = o[r] * rstd * bf2f(par.norm[r]) / (1.0 + (-z).exp());
        assert!((out.y[hv * d + r] - want).abs() <= 1e-12 * want.abs().max(1e-30), "y row {r}");
    }
}

#[test]
fn softplus_is_linear_above_20_and_the_state_decays_without_input() {
    let mut rng = Rng(3);
    let mut par = Params::random(&SMALL, &mut rng);
    par.a_log = vec![f2bf(0.0); 4]; // A = 1
    par.dt_bias = vec![f2bf(24.0); 4];
    let mut input = random_input(&SMALL, &mut rng);
    // a = 0 (so a + dt_bias = 24, past the threshold: g = -24) and k, v zero: no update.
    for i in 16..32 + 32 { input[i] = 0; }
    for i in 96..100 { input[i] = 0; }
    let h0 = vec![1.0; SMALL.state_len()];
    let mut h = h0.clone();
    step(&SMALL, &par, &mut h, &input, 1e-6).unwrap();
    assert!(h.iter().all(|&v| (v - (-24f64).exp()).abs() <= 1e-24), "exp(g) with g = -softplus(24) = -24");
}

#[test]
fn flash_next_plans_the_gated_deltanet_kernels() {
    let p = plan_of(&raw());
    let d = p.gdn.as_ref().expect("Flash Next has a Gated DeltaNet plan");
    assert_eq!((d.key_heads, d.value_heads, d.key_head_dim, d.value_head_dim, d.conv_kernel), (16, 48, 128, 128, 4));
    assert_eq!((d.qkv_rows, d.in_proj_rows, d.ctas, d.warps, d.gate), (10240, 16480, 48, 16, "sigmoid"));
    assert_eq!((d.state_bytes, d.conv_state_bytes), (3_145_728, 61_440));
    let g = generated(&p);
    assert!(g.contains(&"gemv_gdn_in_proj".into()) && g.contains(&"gdn_recurrence".into()), "{g:?}");
}

#[test]
fn gated_deltanet_shapes_the_kernels_do_not_cover_stay_planned() {
    // Each edit breaks one precondition; the conv and gated norm then stay their own planned op
    // classes, and gdn_in_proj stays a plain MXFP8 GEMV.
    for (key, val) in [("linear_key_head_dim", 64), ("linear_value_head_dim", 136), ("linear_conv_kernel_dim", 3), ("linear_num_value_heads", 40)] {
        let mut v = raw();
        v["text_config"][key] = val.into();
        let p = plan_of(&v);
        assert!(p.gdn.is_none(), "{key} {val}");
        for n in ["gdn_conv1d", "gdn_recurrence", "gdn_gated_norm"] {
            assert!(p.ops.iter().any(|o| o.name == n), "{key} {val}: {n} stays an op class");
        }
        let gen = codegen::generate(&p);
        assert!(gen.kernels.iter().any(|k| k.entry == "gdn_recurrence" && k.status == "planned"), "{key} {val}");
        let ip = gen.kernels.iter().find(|k| k.entry == "gemv_gdn_in_proj");
        assert!(ip.is_none_or(|k| k.args.len() == 4), "{key} {val}: no conv epilogue");
    }
    // Unfused input projections (layer 0's q/k/v in BF16) leave no fused GEMV for the epilogue.
    let mut v = raw();
    v["quantization_config"]["quantized_layers"].as_object_mut().unwrap().remove("model.language_model.layers.0.linear_attn.in_proj_qkv");
    assert!(plan_of(&v).gdn.is_none());
}

#[test]
fn packed_inputs_start_16_byte_aligned() {
    // One key head and three value heads of 128: 1,030 rows, whose second packed row would start
    // 2,060 bytes in, breaking the kernel's 8-byte q and k loads.
    let odd = Shape { key_heads: 1, value_heads: 3, key_head_dim: 128, value_head_dim: 128 };
    assert_eq!((odd.in_rows(), odd.in_stride()), (1030, 1032));
    let flash = Shape { key_heads: 16, value_heads: 48, key_head_dim: 128, value_head_dim: 128 };
    assert_eq!((flash.in_rows(), flash.in_stride()), (16480, 16480));
    for s in [odd, flash, SMALL] {
        assert!(s.in_stride() >= s.in_rows() && (s.in_stride() * 2).is_multiple_of(16));
    }
}

#[test]
fn every_state_drift_sample_counts() {
    let tol = 1.0 / 64.0;
    // A bad first out-of-place step fails even when later steps decay the error away.
    assert!(recurrence_err(&[1e-3], &[0.02, 1e-6, 1e-6, 1e-6], true) > tol);
    assert_eq!(recurrence_err(&[1e-3], &[1e-7, 2e-7, 1e-6, 2e-6], true), 1e-3);
    assert_eq!(recurrence_err(&[1e-3], &[1e-7], false), f64::INFINITY, "the second slot's source was written");
    assert_eq!(recurrence_err(&[1e-3], &[1e-7, f64::NAN], true), f64::INFINITY);
    assert_eq!(recurrence_err(&[f64::NAN], &[1e-7], true), f64::INFINITY);
    assert_eq!(recurrence_err(&[1e-3], &[], true), f64::INFINITY, "no samples is not a pass");
    assert_eq!(recurrence_err(&[], &[1e-7], true), f64::INFINITY, "no outputs is not a pass");
    // A NaN long-run output error next to finite crafted-step errors, in either order, still fails:
    // folding the outputs first with f64::max (NaN.max(x) = x) would have hidden it.
    assert!(f64::NAN.max(1e-3) == 1e-3);
    assert_eq!(recurrence_err(&[f64::NAN, 1e-3, 2e-3], &[1e-7], true), f64::INFINITY);
    assert_eq!(recurrence_err(&[1e-3, 2e-3, f64::NAN], &[1e-7], true), f64::INFINITY);
    assert_eq!(recurrence_err(&[1e-3, 4e-3, 2e-3], &[1e-7], true), 4e-3);
}

#[test]
fn a_state_near_the_fp32_limit_stays_finite_when_the_decay_comes_first() {
    // The verify case: h = 2^126, q = k = 1, v = b = z = 0, A_log = dt_bias = 0, a = 64.
    let s = Shape { key_heads: 1, value_heads: 1, key_head_dim: 128, value_head_dim: 16 };
    let one = f2bf(1.0);
    let mut x = vec![0u16; s.in_rows()];
    x[..2 * s.qk()].fill(one);
    x[s.qkv() + s.vd()] = f2bf(64.0);
    let par = Params { a_log: vec![0], dt_bias: vec![0], norm: vec![one; 16] };
    let mut h = vec![2f64.powi(126); s.state_len()];
    assert!((2f64.powi(126) * 128.0 / 128f64.sqrt()) as f32 == f32::INFINITY, "the undecayed h k overflows FP32");
    let out = step(&s, &par, &mut h, &x, 1e-6).unwrap();
    assert!(h.iter().all(|&v| (v as f32).is_finite() && v > 0.0) && out.y.iter().all(|v| v.is_finite()));
    // e h = 2^126 e^-64 everywhere; beta = 1/2: h' = e h (1 - k.k / 2), with k.k = 128 / (128 + 1e-6)
    // (the L2 eps sits inside the root), so about half of e h.
    let (eh, kk) = (2f64.powi(126) * (-64f64).exp(), 128.0 / (128.0 + 1e-6));
    let want = eh * (1.0 - kk / 2.0);
    assert!(h.iter().all(|&v| (v - want).abs() <= 1e-12 * want), "{} vs {want}", h[0]);
}

#[test]
fn the_recurrence_kernel_decays_the_state_before_its_reductions() {
    let g = codegen::generate(&plan_of(&raw()));
    let all: String = g.files.iter().map(|(_, s)| s.as_str()).collect();
    let src = &all[all.find("gdn_recurrence(const bf16*").expect("the recurrence kernel")..];
    let src = &src[..src.find("\n}\n").unwrap()];
    let (decay, reduce) = (src.find("hs[r].x *= e").expect("decay"), src.find("a[r] = hs[r].x * k[0]").expect("reduction"));
    assert!(decay < reduce);
    assert!(!src.contains("e * a[r]") && !src.contains("e * c[r]"), "nothing decays after the reduction");
    // The output is reduced from the stored, updated state (as the fork does), not reassociated.
    let (store, out) = (src.find("__stcs(ho + r * (DK / 4), hs[r])").expect("store"), src.find("c[r] = hs[r].x * q[0]").expect("output"));
    assert!(reduce < store && store < out);
    assert!(!src.contains("kq"), "no (k q) term");
    // The sum of squares is rescaled by exact powers of two, and the rstd undoes the scale.
    assert!(src.contains("ldexpf(ob[r], -ew)") && src.contains("ldexpf(rsqrtf(tot / DV + ldexpf(EPS, -2 * e2)), -e2)"));
}

#[test]
fn the_recurrence_kernel_scales_q_and_k_before_squaring_and_sums_the_gate_exponent() {
    let g = codegen::generate(&plan_of(&raw()));
    let all: String = g.files.iter().map(|(_, s)| s.as_str()).collect();
    let src = &all[all.find("gdn_recurrence(const bf16*").expect("the recurrence kernel")..];
    let src = &src[..src.find("\n}\n").unwrap()];
    // q and k are scaled by an exact 2^-e before their squares, and eps by 2^-2e inside the root.
    let (scale, square) = (src.find("q[j] *= uq; k[j] *= uk;").expect("scale"), src.find("warp_sum(q[0] * q[0]").expect("squares"));
    assert!(scale < square && src.contains("rsqrtf(sq + L2_EPS * uq * uq)") && src.contains("rsqrtf(sk + L2_EPS * uk * uk)"));
    // g = -exp(u), u = A_log + log softplus, never the product exp(A_log) softplus, and x = a +
    // dt_bias as an exact two-sum of halves, never a rounded FP32 sum. The halves and the two-sum
    // use IEEE ops (no .ftz), so fast math cannot flush a subnormal half or low part.
    assert!(src.contains("const float e = __expf(-__expf(u));"));
    assert!(src.contains("const float ha = half_ieee(in[QKV + VD + hv]), hd = half_ieee(dt_bias[hv]);"));
    assert!(src.contains("const float xs = add_ieee(ha, hd), xb = sub_ieee(xs, ha);"));
    assert!(src.contains("xt = isfinite(xs) ? add_ieee(sub_ieee(ha, sub_ieee(xs, xb)), sub_ieee(hd, xb)) : 0.f;"));
    assert!(src.contains("fmaf(2.f, xs, al) + 2.f * xt"));
    for op in ["asm(\"add.rn.f32 %0, %1, %2;\"", "asm(\"sub.rn.f32 %0, %1, %2;\"", "asm(\"mul.rn.f32 %0, %1, %2;\""] {
        assert!(all.contains(op), "{op}");
    }
    assert!(all.contains("__uint_as_float((unsigned)__bfloat16_as_ushort(v) << 16)"), "BF16 widened by its bits");
    // The softplus side is decided from the exact x, low part included, its sign read from the bits
    // (an f32 comparison would flush a subnormal xt to 0).
    assert!(src.contains("xt_pos = __float_as_int(xt) > 0, xt_neg = __float_as_uint(xt) > 0x80000000u;"));
    assert!(src.contains("xs > 10.f || (xs == 10.f && xt_pos) ?") && src.contains("xs < -10.f || (xs == -10.f && xt_neg) ?"));
    assert!(!src.contains("__expf(__bfloat162float(A_log[hv])) *") && !src.contains("+ __bfloat162float(dt_bias[hv])"));
}

/// The kernel's decay factor in f32, step for step: x = a + dt_bias as 2 (xs + xt) from the halves,
/// then exp(-exp(u)) with u = A_log + log softplus(x).
fn gate(a_log: f32, a: f32, dt_bias: f32) -> f32 {
    let (xs, xt, side) = gate_side(a, dt_bias);
    let u = match side {
        Side::LogX => a_log + (xs.ln() + std::f32::consts::LN_2),
        Side::X => 2f32.mul_add(xs, a_log) + 2.0 * xt,
        Side::General => a_log + (2.0 * (xs + xt)).exp().ln_1p().ln(),
    };
    (-u.exp()).exp()
}

/// Which form of log softplus(x) the kernel's gate takes: log x above 20, x below -20.
#[derive(Debug, PartialEq)]
enum Side {
    LogX,
    X,
    General,
}

/// The kernel's x = a + dt_bias as 2 (xs + xt) from the FP32 halves, and the side it decides from
/// both parts (the kernel source's `xs > 10.f || (xs == 10.f && xt_pos)` and its -10 mirror). Rust's
/// f32 keeps subnormals, as the kernel's IEEE ops and bit tests do under fast math.
fn gate_side(a: f32, dt_bias: f32) -> (f32, f32, Side) {
    let (ha, hd) = (0.5 * a, 0.5 * dt_bias);
    let xs = ha + hd;
    let xb = xs - ha;
    let xt = if xs.is_finite() { (ha - (xs - xb)) + (hd - xb) } else { 0.0 };
    let side = if xs > 10.0 || (xs == 10.0 && xt > 0.0) {
        Side::LogX
    } else if xs < -10.0 || (xs == -10.0 && xt < 0.0) {
        Side::X
    } else {
        Side::General
    };
    (xs, xt, side)
}

#[test]
fn the_summed_gate_exponent_matches_the_product_and_stays_finite() {
    // Ordinary inputs (the verifier draws A_log from ln 1 to ln 16): the same decay as the fork's
    // exp(-exp(A_log) softplus(x)), including across both thresholds, in f32 and in the reference.
    for a_log in [0.0f32, 1.0, 16f32.ln()] {
        for i in -120..=120 {
            let (a, dt) = (i as f32 / 4.0 - 0.75, 0.75);
            let x = a + dt;
            let sp = if x <= 20.0 { x.exp().ln_1p() } else { x };
            let product = (-a_log.exp() * sp).exp();
            assert!((gate(a_log, a, dt) - product).abs() <= 1e-6, "A_log {a_log}, x {x}: {} vs {product}", gate(a_log, a, dt));
            let (a_log, x) = (a_log as f64, x as f64);
            let sp = if x <= 20.0 { x.exp().ln_1p() } else { x };
            assert!((decay(a_log, a as f64, dt as f64) - (-a_log.exp() * sp).exp()).abs() <= 1e-14, "reference at x {x}");
        }
    }
    // The verify triggers, against the analytic decay:
    // - exp(128) is past FP32 and softplus(-128) underflows, so the product is inf x 0 = NaN; the true
    //   g is -e^128 e^-128 = -1 (to 1e-56).
    let sp = (-128f32).exp().ln_1p();
    assert!(128f32.exp() == f32::INFINITY && sp == 0.0 && (-128f32.exp() * sp).is_nan());
    assert!((gate(128.0, -128.0, 0.0) - (-1f32).exp()).abs() <= 1e-6);
    // - a = dt_bias = 2^127: the FP32 sum is inf; u = -89 + 128 ln 2.
    let want = (-(-89.0 + 128.0 * std::f64::consts::LN_2).exp()).exp();
    assert!(2f32.powi(127) + 2f32.powi(127) == f32::INFINITY && (want - 0.469).abs() < 1e-3);
    assert!((gate(-89.0, 2f32.powi(127), 2f32.powi(127)) as f64 - want).abs() <= 1e-6);
    assert!((decay(-89.0, 2f64.powi(127), 2f64.powi(127)) - want).abs() <= 1e-15);
    // - a = -2^100, dt_bias = -1, A_log = 2^100: the rounded sum (f32 or f64) drops the -1, which
    //   leaves u = 0; kept, u = -1.
    let want = (-(-1f64).exp()).exp();
    assert!(-(2f32.powi(100)) - 1.0 == -(2f32.powi(100)) && -(2f64.powi(100)) - 1.0 == -(2f64.powi(100)));
    assert!((gate(2f32.powi(100), -(2f32.powi(100)), -1.0) as f64 - want).abs() <= 1e-6);
    assert!((decay(2f64.powi(100), -(2f64.powi(100)), -1.0) - want).abs() <= 1e-15);
    // A g past FP32 decays the state to zero, not NaN.
    assert_eq!(gate(100.0, 0.0, 0.0), 0.0);
    assert_eq!(decay(800.0, 0.0, 0.0), 0.0);
    // An infinite gate input: softplus(-inf) = 0 (no decay) and softplus(+inf) = inf (full decay),
    // never the NaN of inf - inf in the two-sum. The fork's product exp(A_log) softplus(x) agrees only
    // while exp(A_log) is finite in FP32: at A_log = 128 it is inf x 0 = NaN, and the gate still gives 1.
    assert!(gate(0.0, f32::NEG_INFINITY, 0.0) == 1.0 && decay(0.0, f64::NEG_INFINITY, 0.0) == 1.0);
    assert!(gate(0.0, f32::INFINITY, 0.0) == 0.0 && decay(0.0, f64::INFINITY, 0.0) == 0.0);
    assert!(128f32.exp() == f32::INFINITY && (128f32.exp() * 0.0).is_nan());
    assert!(gate(128.0, f32::NEG_INFINITY, 0.0) == 1.0 && decay(128.0, f64::NEG_INFINITY, 0.0) == 1.0);
    assert!(gate(128.0, f32::NEG_INFINITY, -5.0) == 1.0 && decay(128.0, f64::NEG_INFINITY, -5.0) == 1.0);
    // The f64 helper on f64 inputs whose sum overflows f64: log x = log(MAX) + ln 2, decay about 0.2.
    let want = (-(-710.0 + f64::MAX.ln() + std::f64::consts::LN_2).exp()).exp();
    assert!(f64::MAX + f64::MAX == f64::INFINITY && (want - 0.2).abs() < 1e-2);
    assert!((decay(-710.0, f64::MAX, f64::MAX) - want).abs() <= 1e-12, "{}", decay(-710.0, f64::MAX, f64::MAX));
}

/// One value head of 128 under the verify edge-case inputs (unit norm weights, z = 0, v = A_log = 0).
fn edge_case(state: impl Fn(usize) -> f64, q: &[(usize, f64)], k: &[(usize, f64)], a: f64, b: f64) -> (Vec<f64>, sparkforge::gdn::Step) {
    edge_case_with(state, q, k, 0.0, a, b, 0.0, 0.0)
}

/// `edge_case` with every v row, A_log and dt_bias set.
#[allow(clippy::too_many_arguments)]
fn edge_case_with(state: impl Fn(usize) -> f64, q: &[(usize, f64)], k: &[(usize, f64)], v: f64, a: f64, b: f64, a_log: f64, dt_bias: f64) -> (Vec<f64>, sparkforge::gdn::Step) {
    let s = Shape { key_heads: 1, value_heads: 1, key_head_dim: 128, value_head_dim: 128 };
    let mut x = vec![0u16; s.in_rows()];
    q.iter().for_each(|&(j, v)| x[j] = f2bf(v));
    k.iter().for_each(|&(j, v)| x[s.qk() + j] = f2bf(v));
    x[2 * s.qk()..2 * s.qk() + s.vd()].fill(f2bf(v));
    (x[s.qkv() + s.vd()], x[s.qkv() + s.vd() + 1]) = (f2bf(a), f2bf(b));
    let par = Params { a_log: vec![f2bf(a_log)], dt_bias: vec![f2bf(dt_bias)], norm: vec![f2bf(1.0); 128] };
    let mut h: Vec<f64> = (0..s.state_len()).map(|i| state(i % 128)).collect();
    let out = step(&s, &par, &mut h, &x, 1e-6).unwrap();
    (h, out)
}

#[test]
fn a_cancelled_large_term_leaves_the_small_one_in_the_output() {
    // h[0] = 2^24, h[4] = 2^-4, q[0] = q[4] = k[0] = 2^10, b = 64 (beta = 1), a = -64 (exp(g) = 1).
    let (h, out) = edge_case(|j| match j { 0 => 2f64.powi(24), 4 => 2f64.powi(-4), _ => 0.0 }, &[(0, 1024.0), (4, 1024.0)], &[(0, 1024.0)], -64.0, 64.0);
    // f64: the update cancels h[0] (to about 1.6e-5, the L2 eps) and keeps h[4]; o is h'[4] q[4] plus that remainder.
    assert!(h[0].abs() < 2e-5 && h[4] == 2f64.powi(-4), "{} {}", h[0], h[4]);
    // Equal rows: y = o sigmoid(0) / sqrt(o^2 + eps), about 0.48 (o is about 4e-3, so eps shows); a
    // kernel that loses the small term outputs 0.
    let o = out.o[0];
    assert!(out.y.iter().all(|&y| (y - 0.5 * o / (o * o + 1e-6).sqrt()).abs() < 1e-12 && y > 0.4), "{} for o = {o}", out.y[0]);
    // FP32, as the kernel sees it (k[0] = 1, beta = exp(g) = 1): reassociated, (e h) q loses h[4] q[4]
    // and d (k q) cancels the rest; from the updated state the small term survives.
    let q = 1.0f32 / 2f32.sqrt() / 128f32.sqrt();
    let (h0, h4, d) = (2f32.powi(24), 2f32.powi(-4), -(2f32.powi(24)));
    assert_eq!((h0 * q + h4 * q) + d * q, 0.0);
    assert!(((h0 + d) * q + h4 * q) > 0.0);
}

#[test]
fn a_finite_output_whose_square_overflows_fp32_still_normalizes() {
    // h[0] = 2^80, q[0] = 1, k = v = a = b = 0: exp(g) = 1/2, d = 0, o = 2^79 q[0], about 5.3e22.
    let (_, out) = edge_case(|j| if j == 0 { 2f64.powi(80) } else { 0.0 }, &[(0, 1.0)], &[], 0.0, 0.0);
    assert!(out.o.iter().all(|&o| o > 5e22 && (o as f32).is_finite() && (o as f32) * (o as f32) == f32::INFINITY));
    assert!(out.y.iter().all(|&y| (y - 0.5).abs() < 1e-6), "{}", out.y[0]);
}

#[test]
fn the_residual_comes_from_the_decayed_state_as_in_the_fork() {
    // Prior state 1 along the key, v = 0, a = b = A_log = dt_bias = 0: exp(g) = beta = 1/2. From the
    // decayed state, h' = 1/2 - (1/2)(1/2) k.k, about 1/4; from the prior state it would be
    // 1/2 - (1/2) k.k, about 0. The fork values are its packed decode kernel (vLLM
    // 0.1.dev21553+gab86b7073, fused_recurrent.py lines 331-335) run once under the Triton
    // interpreter: 0.2500002384185791 for a unit key (the L2 eps keeps k.k just under 1) and 0.25
    // for k = 1024.
    let h1 = |j: usize| if j == 0 { 1.0 } else { 0.0 };
    for (k0, fork) in [(1.0, 0.2500002384185791), (1024.0, 0.25)] {
        let (h, _) = edge_case_with(h1, &[(0, 1.0)], &[(0, k0)], 0.0, 0.0, 0.0, 0.0, 0.0);
        let kk = k0 * k0 / (k0 * k0 + 1e-6);
        assert!((h[0] - (0.5 - 0.25 * kk)).abs() <= 1e-15, "{}", h[0]);
        assert!((h[0] - fork).abs() <= 2f64.powi(-24), "{} vs the fork's {fork}", h[0]);
        assert!((h[0] - (0.5 - 0.5 * kk)).abs() > 0.2, "not the prior-state order");
    }
}

#[test]
fn huge_q_and_k_normalize_and_a_huge_gate_decays_finitely() {
    let h1 = |j: usize| if j == 0 { 1.0 } else { 0.0 };
    // "2^64 q": its square is past FP32 (so an unscaled FP32 norm zeroes q and the output); exp(g) =
    // 1/2, k = 0, so h' = 1/2 in every row, o = bf16(2^-1 128^-1/2) (about 0.044) and, with equal rows,
    // y = o sigmoid(0) / sqrt(o^2 + eps), about 0.4999.
    assert_eq!(2f32.powi(64) * 2f32.powi(64), f32::INFINITY);
    let (h, out) = edge_case_with(h1, &[(0, 2f64.powi(64))], &[], 0.0, 0.0, 0.0, 0.0, 0.0);
    let y = |o: f64| 0.5 * o / (o * o + 1e-6).sqrt();
    assert!(h[0] == 0.5 && out.o[0] > 0.04 && out.y.iter().all(|&v| (v - y(out.o[0])).abs() < 1e-12), "{} {}", h[0], out.y[0]);
    // "2^64 k": k normalizes to the unit vector, beta = sigmoid(64) = 1 to 1e-28: h' = 1/2 + (1 - 1/2) = 1.
    let (h, _) = edge_case_with(h1, &[(0, 1.0)], &[(0, 2f64.powi(64))], 1.0, 0.0, 64.0, 0.0, 0.0);
    assert!((h[0] - 1.0).abs() < 1e-12, "{}", h[0]);
    // "huge gate": A_log = 128, a = -128: exp(g) = exp(-1), and k = 0 leaves h' = exp(-1).
    let (h, out) = edge_case_with(h1, &[(0, 1.0)], &[], 0.0, -128.0, 0.0, 128.0, 0.0);
    assert!((h[0] - (-1f64).exp()).abs() < 1e-12 && out.y.iter().all(|&v| (v - y(out.o[0])).abs() < 1e-12), "{}", h[0]);
    // "huge gate input": a = dt_bias = 2^127, A_log = -89: exp(g) = exp(-exp(-89 + 128 ln 2)), about 0.469.
    let (h, out) = edge_case_with(h1, &[(0, 1.0)], &[], 0.0, 2f64.powi(127), 0.0, -89.0, 2f64.powi(127));
    let want = (-(-89.0 + 128.0 * std::f64::consts::LN_2).exp()).exp();
    assert!((h[0] - want).abs() < 1e-12 && out.y.iter().all(|v| v.is_finite()), "{}", h[0]);
    // "cancelled gate": a = -2^100, dt_bias = -1, A_log = 2^100: exp(g) = exp(-exp(-1)), about 0.692.
    let (h, out) = edge_case_with(h1, &[(0, 1.0)], &[], 0.0, -(2f64.powi(100)), 0.0, 2f64.powi(100), -1.0);
    assert!((h[0] - (-(-1f64).exp()).exp()).abs() < 1e-12 && out.y.iter().all(|v| v.is_finite()), "{}", h[0]);
    // "-inf gate input": softplus(-inf) = 0, so exp(g) = 1: no decay, but the delta update still runs.
    // A_log = 128, where the fork's product exp(A_log) softplus(x) is inf x 0 = NaN. k[0] = 1, v = 0,
    // beta = 1/2: h'[0] = 1 - k.k / 2, with k.k = 1 / (1 + 1e-6), about 0.5000005, not the 1 an
    // unchanged state would keep.
    let (h, out) = edge_case_with(h1, &[(0, 1.0)], &[(0, 1.0)], 0.0, f64::NEG_INFINITY, 0.0, 128.0, 0.0);
    let kk = 1.0 / (1.0 + 1e-6);
    assert!((h[0] - (1.0 - kk / 2.0)).abs() <= 1e-15 && h[1] == 0.0 && out.y.iter().all(|v| v.is_finite()), "{}", h[0]);
    assert!((h[0] - 1.0).abs() > 0.4, "the update ran");
}

#[test]
fn the_softplus_side_follows_the_exact_gate_input_at_20() {
    // x = a + dt_bias is held as s + t (a finite sum, so unscaled). With a = 20 and dt_bias = 2^-60,
    // s rounds to exactly 20 and t = 2^-60: x is above 20, so log softplus(x) is log x (t far below
    // its precision), not log(log1p(e^x)), which differs by about 1e-10 in u.
    let (a_log, tiny) = (-3.0, 2f64.powi(-60));
    assert!(20.0 + tiny == 20.0, "s rounds to 20; only t carries dt_bias");
    let at = |u: f64| (-u.exp()).exp();
    let (linear, smooth) = (at(a_log + 20f64.ln()), at(a_log + 20f64.exp().ln_1p().ln()));
    assert_eq!(decay(a_log, 20.0, tiny), linear, "just above 20");
    assert!((linear - smooth).abs() > 1e-12, "the two branches differ here");
    assert_eq!(decay(a_log, 20.0, 0.0), smooth, "exactly 20 is not above it");
    // The smallest positive subnormal: halving it first (2^-1075) rounds to 0 and loses the side.
    let sub = f64::from_bits(1);
    assert!(sub > 0.0 && sub / 2.0 == 0.0);
    assert_eq!(decay(a_log, 20.0, sub), linear, "a subnormal dt_bias still puts x above 20");
    // Below -20 likewise: a = -20, dt_bias = -2^-60 gives s = -10, t = -2^-61 and the x - e^x / 2 form;
    // exactly -20 takes the general one. A_log = 20 puts u near 0, where the general form's 20 +
    // log(...) cancellation shows (about 6e-16 in exp(g)) and the fused 2 s + A_log does not.
    let below = at(2f64.mul_add(-10.0, 20.0) + (-tiny - (-20f64).exp() / 2.0));
    assert_eq!(decay(20.0, -20.0, -tiny), below, "just below -20");
    assert_ne!(below, at(20.0 + (-20f64 - tiny).exp().ln_1p().ln()), "the two branches differ here");
    assert_eq!(decay(20.0, -20.0, 0.0), at(20.0 + (-20f64).exp().ln_1p().ln()), "exactly -20 is not below it");
    let below_sub = at(2f64.mul_add(-10.0, 20.0) + (-sub - (-20f64).exp() / 2.0));
    assert_eq!(decay(20.0, -20.0, -sub), below_sub, "a negative subnormal dt_bias still puts x below -20");
    assert_ne!(below_sub, at(20.0 + (-20f64).exp().ln_1p().ln()), "the two branches differ here");
    // A sum past f64 still goes through the halves (log x = log s + ln 2).
    assert!(f64::MAX + f64::MAX == f64::INFINITY && decay(-710.0, f64::MAX, f64::MAX) > 0.1);
    // A finite sum whose two-sum step s - a overflows (s is within an ulp of -MAX): the low part
    // would be NaN, so the reference takes the halves and the decay is 1, not NaN.
    let p = 3.0 * 2f64.powi(970);
    assert!((p - f64::MAX).is_finite() && (p - f64::MAX) - p == f64::NEG_INFINITY);
    assert_eq!(decay(0.0, p, -f64::MAX), 1.0);
    assert_eq!(decay(0.0, -f64::MAX, p), 1.0);
    // The kernel's f32 model decides its side from both parts. With dt_bias = ±2^-30, xs rounds to
    // exactly ±10 and xt = ±2^-31; the two forms round to the same f32 there, so the side itself is
    // checked: dropping either tie-breaker fails one of these.
    let tiny32 = 2f32.powi(-30);
    let side = |a: f32, dt: f32| gate_side(a, dt).2;
    assert_eq!(gate_side(20.0, tiny32).0, 10.0);
    assert_eq!(side(20.0, tiny32), Side::LogX, "just above 20");
    assert_eq!(side(20.0, 0.0), Side::General, "exactly 20");
    assert_eq!(side(20.0, -tiny32), Side::General, "just below 20");
    assert_eq!(side(-20.0, -tiny32), Side::X, "just below -20");
    assert_eq!(side(-20.0, 0.0), Side::General, "exactly -20");
    assert_eq!(side(-20.0, tiny32), Side::General, "just above -20");
    // A BF16 dt_bias below 2^-125 has a subnormal half, which fast math would flush to 0 (leaving x
    // at exactly +-20, the general side). The kernel keeps it, so xt is that half and decides the side,
    // down to the smallest BF16 subnormal, 2^-133.
    for e in [-126, -130, -133] {
        let d = f32::from_bits(1 << (149 + e)); // 2^e (powi would go through an overflowing 2^-e)
        assert!(d.to_bits() & 0xffff == 0 && 0.5 * d > 0.0 && 0.5 * d < f32::MIN_POSITIVE, "2^{e} is BF16, its half subnormal");
        assert_eq!(gate_side(20.0, d), (10.0, 0.5 * d, Side::LogX), "20 + 2^{e}");
        assert_eq!(gate_side(-20.0, -d), (-10.0, -0.5 * d, Side::X), "-20 - 2^{e}");
    }
    let at32 = |u: f32| (-u.exp()).exp();
    assert_eq!(gate(-3.0, 20.0, 2f32.powi(-30)), at32(-3.0 + (10f32.ln() + std::f32::consts::LN_2)));
    assert_eq!(gate(-3.0, 20.0, 0.0), at32(-3.0 + 20f32.exp().ln_1p().ln()));
    assert_eq!(gate(-3.0, -20.0, -(2f32.powi(-30))), at32(2f32.mul_add(-10.0, -3.0) + -(2f32.powi(-30))));
}

#[test]
fn the_second_slot_source_is_compared_bit_for_bit() {
    // A kernel that writes -0.0 over a +0.0 source element changes the source, though == says not.
    let h0 = [1.0f32, 0.0, 0.0, 2.0];
    assert!(-0.0f32 == 0.0);
    assert!(same_bits(&h0, &h0));
    assert!(!same_bits(&h0, &[1.0, -0.0, 0.0, 2.0]), "a sign flip on a zero is a write");
    assert!(!same_bits(&h0, &[1.0, 0.0, 0.0]), "a shorter state is not the same");
    assert!(same_bits(&[f32::NAN], &[f32::NAN]) && !same_bits(&[f32::NAN], &[f32::from_bits(SENTINEL)]));
}

#[test]
fn the_second_slot_sentinel_is_a_nan_no_arithmetic_produces() {
    // A separate destination starts as this NaN; verify counts elements still holding these bits.
    let s = f32::from_bits(SENTINEL);
    // A quiet NaN, but not CUDA's canonical NaN (0x7fffffff, what a NaN result is) nor Rust's.
    assert!(s.is_nan() && SENTINEL & 0x0040_0000 != 0 && SENTINEL != 0x7fff_ffff && SENTINEL != f32::NAN.to_bits());
    // Only the exact bits count: stored zeros, other NaNs and infinities are not "unwritten" (the
    // drift check rejects the non-finite ones itself).
    let mut v = vec![s; 8];
    (v[0], v[1], v[2], v[3]) = (0.0, -0.0, f32::NAN, f32::INFINITY);
    assert_eq!(unwritten(&v), 4);
}

#[test]
fn hybrid_configs_with_another_output_gate_are_rejected() {
    // GdnPlan::gate is always sigmoid because the parser stops any other gate before planning.
    let mut v = raw();
    v["text_config"]["output_gate_type"] = "silu".into();
    let e = ModelSpec::from_json(&v.to_string(), None).unwrap_err();
    assert!(format!("{e:#}").contains("output_gate_type \"silu\" is not supported"), "{e:#}");
}

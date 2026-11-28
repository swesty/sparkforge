//! Host side of the Gated DeltaNet decode checks: the f64 reference and the plan. The GPU half runs
//! in `sparkforge verify` on a GB10.
use serde_json::Value;
use sparkforge::fp4::Rng;
use sparkforge::gdn::{conv_step, random_input, step, Params, Shape};
use sparkforge::hc::{bf16_round, bf2f, f2bf};
use sparkforge::{codegen, config::ModelSpec, plan, target::GB10};

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap()).unwrap()
}

fn plan_of(v: &Value) -> plan::Plan {
    plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768 })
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

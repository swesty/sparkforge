//! Host side of the HyperConnection mixer check: the f64 `GatedResidual` reference and the plan.
//! The GPU half runs in `sparkforge verify` on a GB10.
use serde_json::Value;
use sparkforge::fp4::Rng;
use sparkforge::hc::{bf16_round, bf2f, f2bf, Operands};
use sparkforge::{config::ModelSpec, plan, target::GB10};

#[test]
fn bf16_rounding_is_round_to_nearest_even() {
    assert_eq!(bf16_round(1.0 + 2f64.powi(-8)), 1.0, "a tie rounds to even");
    assert_eq!(bf16_round(1.0 + 3.0 * 2f64.powi(-8)), 1.0 + 2f64.powi(-6));
    assert_eq!(bf2f(f2bf(-0.15625)), -0.15625);
    assert_eq!(f2bf(1.0), 0x3f80);
}

#[test]
fn the_reference_follows_the_gated_residual_math() {
    // A small mixer: 2 streams of 8, bottleneck 8, 2 injection rows.
    let o = Operands::random(2, 8, 8, 2, &mut Rng(5)).unwrap();
    let eps = 1e-6;
    let d = o.down(true, eps);
    for s in 0..2 {
        let g = 2.0 / (1.0 + (-bf2f(o.injection[s]) / 2.0).exp());
        let comb: Vec<f64> = (0..8).map(|j| bf16_round(bf2f(o.state[s * 8 + j]) + g * bf2f(o.block[j]))).collect();
        let rr = 1.0 / (comb.iter().map(|c| c * c).sum::<f64>() / 8.0 + eps).sqrt();
        for j in 0..8 {
            assert_eq!(d.state_out[s * 8 + j], comb[j]);
            assert_eq!(d.normalized[s * 8 + j], bf16_round(comb[j] * rr * (1.0 + o.norm[s * 8 + j] as f64)));
        }
    }
    assert_eq!(d.y.len(), 10, "8 down rows, then 2 injection rows");
    let row = |w: &[u16], i: usize| (0..16).map(|k| bf2f(w[i * 16 + k]) * d.normalized[k]).sum::<f64>();
    assert_eq!(d.y[9], row(&o.w_inject, 1));
    // Without a pending combine the state passes through unchanged.
    let plain = o.down(false, eps);
    assert!(plain.state_out.iter().zip(&o.state).all(|(a, &b)| *a == bf2f(b)));
    // Up: scaled SiLU with the stream count (4 in Flash Next, 2 here), rounded logits, gated mean.
    let down: Vec<f64> = d.y.iter().map(|&v| bf16_round(v)).collect();
    let out = o.up(&down, &d.normalized);
    let b: Vec<f64> = down[..8].iter().map(|&x| { let x = x / 2.0; bf16_round(x / (1.0 + (-x).exp())) }).collect();
    for h in 0..8 {
        let want: f64 = (0..2).map(|s| {
            let logit = bf16_round((0..8).map(|k| bf2f(o.w_up[(s * 8 + h) * 8 + k]) * b[k]).sum());
            d.normalized[s * 8 + h] / (1.0 + (-logit).exp())
        }).sum::<f64>() / 2.0;
        assert!((out[h] - want).abs() <= 1e-12 * want.abs(), "{h}: {} vs {want}", out[h]);
    }
}

fn flash_next() -> plan::Plan {
    let v: Value = serde_json::from_str(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap()).unwrap();
    plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None })
}

#[test]
fn flash_next_plans_two_kernels_per_mixer() {
    let p = flash_next();
    let g = |n: &str| p.gemv.iter().find(|g| g.linear == n).unwrap().hc.clone().unwrap_or_else(|| panic!("{n} has no HC plan"));
    let (di, df, up) = (g("hc_down_inject"), g("hc_down_final"), g("hc_up"));
    assert_eq!((di.kind, di.streams, di.hidden, di.lowrank, di.inject, di.grid), ("down", 4, 2560, 320, 4, [324, 1, 1]));
    assert_eq!((df.inject, df.grid), (0, [320, 1, 1]), "the final mixer has no injection rows");
    assert_eq!((up.kind, up.grid), ("up", [320, 1, 1]));
    // One CTA per down row with hidden / 8 = 320 threads (10 warps), so no partials or counters.
    let warps = |n: &str| p.gemv.iter().find(|g| g.linear == n).unwrap().warps_per_block;
    assert_eq!((warps("hc_down_inject"), warps("hc_down_final"), warps("hc_up")), (10, 10, 8));
    // The combine and grouped norm are part of the down kernels: no separate op classes, and the
    // same decode bytes as when they were (1,283.2 MB of HyperConnection per token).
    assert!(p.ops.iter().all(|o| o.name != "hc_combine_norm" && o.name != "hc_final_norm"));
    let mb: f64 = p.ops.iter().filter(|o| o.group == "hyperconnection").map(|o| o.bytes_per_token).sum::<f64>() / 1e6;
    let weights = (96.0 * 324.0 + 320.0) * 10240.0 * 2.0 + 97.0 * 10240.0 * 320.0 * 2.0;
    assert!((mb - (weights + 97.0 * 10240.0 * 4.0) / 1e6).abs() < 1e-6, "{mb}");
}

#[test]
fn shapes_the_kernels_cannot_compile_stay_planned() {
    // codex-review fp:f995b71596db: the up kernel holds a bottleneck row in at most 64 16-byte
    // chunks (lowrank <= 512); the down kernel needs hidden a multiple of 256.
    let with = |key: &str, val: u32| {
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap()).unwrap();
        v["text_config"][key] = val.into();
        plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None })
    };
    let has = |p: &plan::Plan, n: &str| p.gemv.iter().find(|g| g.linear == n).unwrap().hc.is_some();
    let p = with("hc_lowrank", 520);
    assert!(!has(&p, "hc_up") && has(&p, "hc_down_inject") && has(&p, "hc_down_final"), "lowrank 520: up stays planned");
    let g = sparkforge::codegen::generate(&p);
    // A hybrid manifest lists a planned op class under its op name, with no source.
    assert_eq!(g.kernels.iter().find(|k| k.entry == "hc_up").unwrap().status, "planned");
    assert!(g.kernels.iter().all(|k| k.entry != "gemv_hc_up"));
    assert!(!g.files[0].1.contains("gemv_hc_up("), "no source for a kernel that would not compile");
    let p = with("hidden_size", 2688);
    assert!(has(&p, "hc_up") && !has(&p, "hc_down_inject") && !has(&p, "hc_down_final"), "hidden 2688: the downs stay planned");
    // The default shape still gets all three.
    let p = flash_next();
    assert!(has(&p, "hc_up") && has(&p, "hc_down_inject") && has(&p, "hc_down_final"));
}

#[test]
fn without_a_combine_the_block_output_is_never_read() {
    // codex-review fp:9b6284361a80: a NaN in the unused block output must not reach the reference.
    let o = Operands::random(2, 8, 8, 2, &mut Rng(13)).unwrap();
    let mut poisoned = o.clone();
    poisoned.block.iter_mut().for_each(|b| *b = 0x7fc0);
    let (a, b) = (o.down(false, 1e-6), poisoned.down(false, 1e-6));
    assert!(b.state_out.iter().chain(&b.normalized).chain(&b.y).all(|v| v.is_finite()));
    assert_eq!((a.state_out, a.normalized, a.y), (b.state_out, b.normalized, b.y));
}

#[test]
fn down_kernels_exist_at_ranks_the_up_kernel_cannot_take_and_fit_one_row_per_cta() {
    let with = |key: &str, val: u32| {
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap()).unwrap();
        v["text_config"][key] = val.into();
        plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None })
    };
    let has = |p: &plan::Plan, n: &str| p.gemv.iter().find(|g| g.linear == n).unwrap().hc.is_some();
    // codex-review fp:129b185e723a: rank 321 has down kernels (and their operands), no up kernel.
    let p = with("hc_lowrank", 321);
    assert!(has(&p, "hc_down_inject") && has(&p, "hc_down_final") && !has(&p, "hc_up"));
    let o = Operands::random(4, 256, 321, 4, &mut Rng(3)).unwrap();
    assert_eq!(o.down(true, 1e-6).y.len(), 325);
    // A row's CTA has hidden / 8 threads, at most 1024: wider streams leave the down kernels planned.
    let p = with("hidden_size", 65536);
    assert!(!has(&p, "hc_down_inject") && !has(&p, "hc_down_final"));
    let p = with("hidden_size", 8448); // 1056 threads
    assert!(!has(&p, "hc_down_inject") && !has(&p, "hc_down_final") && has(&p, "hc_up"), "hidden 8448: only the downs stay planned");
    let p = with("hidden_size", 8192); // 1024 threads
    assert!(has(&p, "hc_down_inject") && has(&p, "hc_down_final"));
}

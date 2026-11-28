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
    plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768 })
}

#[test]
fn flash_next_plans_two_kernels_per_mixer() {
    let p = flash_next();
    let g = |n: &str| p.gemv.iter().find(|g| g.linear == n).unwrap().hc.clone().unwrap_or_else(|| panic!("{n} has no HC plan"));
    let (di, df, up) = (g("hc_down_inject"), g("hc_down_final"), g("hc_up"));
    assert_eq!((di.kind, di.streams, di.hidden, di.lowrank, di.inject, di.grid), ("down", 4, 2560, 320, 4, [41, 4, 1]));
    assert_eq!((df.inject, df.grid), (0, [40, 4, 1]), "the final mixer has no injection rows");
    assert_eq!((up.kind, up.grid), ("up", [320, 1, 1]));
    // Stream partials 4 x 324 f32 and one counter per row block.
    assert_eq!((di.workspace_bytes, di.counter_bytes), (4 * 324 * 4, 41 * 4));
    // The combine and grouped norm are part of the down kernels: no separate op classes, and the
    // same decode bytes as when they were (1,283.2 MB of HyperConnection per token).
    assert!(p.ops.iter().all(|o| o.name != "hc_combine_norm" && o.name != "hc_final_norm"));
    let mb: f64 = p.ops.iter().filter(|o| o.group == "hyperconnection").map(|o| o.bytes_per_token).sum::<f64>() / 1e6;
    let weights = (96.0 * 324.0 + 320.0) * 10240.0 * 2.0 + 97.0 * 10240.0 * 320.0 * 2.0;
    assert!((mb - (weights + 97.0 * 10240.0 * 4.0) / 1e6).abs() < 1e-6, "{mb}");
}

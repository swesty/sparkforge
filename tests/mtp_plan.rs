//! The MTP layer's plan for speculative decoding (`PlanOpts::mtp`, design D9 and D10): off by
//! default and then absent, its linears, widths and BF16-shared F9 layer when on, and its refusals.
//! `verify_rows.rs`'s `no_widths_plans_and_generates_what_main_did` pins every config's plan.json
//! and cache key without it.
use sparkforge::config::{ModelSpec, WeightFormat};
use sparkforge::plan::{self, MoePath, Plan, PlanOpts};
use sparkforge::target::GB10;

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn spec(config: &str) -> ModelSpec {
    ModelSpec::from_json(&std::fs::read_to_string(config).unwrap(), None).unwrap()
}

fn build(config: &str, rows: &[u32], mtp: Option<u32>) -> anyhow::Result<Plan> {
    plan::build_stored(&spec(config), &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: rows.to_vec(), mtp }, plan::Bf16Storage::Checkpoint)
}

#[test]
fn without_mtp_the_plan_has_no_mtp_section() {
    let p = build(FLASH_NEXT, &[], None).unwrap();
    assert!(p.mtp.is_none());
    let text = serde_json::to_string(&p).unwrap();
    assert!(!text.contains("\"mtp\"") && !text.contains("shared_bf16"), "plan.json names nothing of the MTP plan");
}

/// Turning MTP on adds the `mtp` section, its notes, the verify width drafts + 1 and the exact mixer
/// its blocks run, and nothing else: the rest of the plan equals the plan built with that width and no MTP.
#[test]
fn mtp_adds_only_its_section_and_the_verify_width() {
    for k in 1..=plan::MAX_MTP_DRAFTS {
        let on = build(FLASH_NEXT, &[], Some(k)).unwrap();
        let off = build(FLASH_NEXT, &[k + 1], None).unwrap();
        assert_eq!(on.verify_rows, vec![k + 1]);
        let exact_too = |p: &Plan| p.hc_prefill.as_ref().unwrap().exact_too;
        assert!(exact_too(&on) && !exact_too(&off), "k = {k}");
        let strip = |p: &Plan| {
            let mut v = serde_json::to_value(p).unwrap();
            let o = v.as_object_mut().unwrap();
            o.remove("mtp");
            o["hc_prefill"].as_object_mut().unwrap().remove("exact_too");
            let notes: Vec<_> = o["notes"].as_array().unwrap().iter().filter(|n| !n.as_str().unwrap().starts_with("MTP layer: ")).cloned().collect();
            o.insert("notes".into(), notes.into());
            v
        };
        assert_eq!(strip(&on), strip(&off), "k = {k}");
    }
}

#[test]
fn flash_next_mtp_plans_every_mtp_linear_at_its_format() {
    let p = build(FLASH_NEXT, &[], Some(4)).unwrap();
    let m = p.mtp.as_ref().unwrap();
    assert_eq!(m.drafts, 4);
    let got: Vec<(&str, u32, u32, WeightFormat, u32)> = m.linears.iter().map(|l| (l.name.as_str(), l.n, l.k, l.format, l.per_token)).collect();
    use WeightFormat::{Bf16, Nvfp4WeightOnly};
    // q (with its output gate) 2 x 24 x 256, k and v 2 x 256 each, the indexer's q and k.
    let in_proj = 12_288 + 512 + 512 + p.model.hybrid.as_ref().unwrap().qsa.index_qk_dim();
    assert_eq!(got, vec![
        ("mtp_fc_embedding", 2560, 2560, Bf16, 1),
        ("mtp_fc_hidden", 2560, 2560, Bf16, 4),
        ("mtp_qsa_in_proj", in_proj, 2560, Bf16, 1),
        ("mtp_qsa_o_proj", 2560, 6144, Bf16, 1),
        ("mtp_hc_down_inject", p.model.hybrid.as_ref().unwrap().hc.lowrank + 4, 10_240, Bf16, 2),
        ("mtp_hc_down_final", p.model.hybrid.as_ref().unwrap().hc.lowrank, 10_240, Bf16, 1),
        ("mtp_hc_up", 10_240, p.model.hybrid.as_ref().unwrap().hc.lowrank, Bf16, 3),
        ("mtp_router", 512, 2560, Bf16, 1),
        ("mtp_expert_gate_up", 1280, 2560, Nvfp4WeightOnly, 1),
        ("mtp_expert_down", 2560, 640, Nvfp4WeightOnly, 1),
        ("mtp_shared_gate_up", 1280, 2560, Bf16, 1),
        ("mtp_shared_down", 2560, 640, Bf16, 1),
        ("mtp_shared_expert_gate", 1, 2560, Bf16, 1),
    ]);
    assert_eq!(m.ops.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), m.linears.iter().map(|l| l.name.as_str()).collect::<Vec<_>>());
    assert!(m.ops.iter().all(|o| o.group == "mtp"));
    // Routed experts read 10 of 512 per draft; the BF16 projections at 2 bytes a weight.
    let bytes = |n: &str| m.ops.iter().find(|o| o.name == n).unwrap().bytes_per_token;
    assert_eq!(bytes("mtp_fc_hidden"), 2560.0 * 2560.0 * 2.0 * 4.0);
    assert_eq!(bytes("mtp_expert_down"), 2560.0 * 640.0 * (0.5 + 1.0 / 16.0) * 10.0);
    assert_eq!(m.gemv.iter().map(|g| g.linear.as_str()).collect::<Vec<_>>(), m.linears.iter().map(|l| l.name.as_str()).collect::<Vec<_>>());
    assert!(m.gemv.iter().filter(|g| g.linear.starts_with("mtp_hc_")).all(|g| g.hc.is_some()), "the mixers take the HyperConnection kernels");
}

#[test]
fn flash_next_mtp_moe_is_f9_with_a_bf16_shared_expert() {
    let p = build(FLASH_NEXT, &[], Some(4)).unwrap();
    let m = p.mtp.as_ref().unwrap();
    let l = m.moe_layer.as_ref().unwrap();
    assert_eq!((l.path, l.shared_bf16, l.topk, l.inter, l.hidden), (MoePath::MixedFused, true, 10, 640, 2560));
    // The main layers keep their MXFP8 shared expert, and their plan.json does not name the flag.
    assert!(!p.moe_layer.as_ref().unwrap().shared_bf16);
    // The F9 geometry depends on shape only, so it is the main layers'.
    assert_eq!(l.mixed, p.moe_layer.as_ref().unwrap().mixed);
    let w = 3 * 2560u64 * 640;
    assert_eq!(m.moe_mixed_widths.iter().map(|x| (x.rows, x.shared_bytes)).collect::<Vec<_>>(), vec![(5, 2 * w), (8, 2 * w)]);
    assert_eq!(m.moe_router_widths.iter().map(|x| (x.rows, x.u_max)).collect::<Vec<_>>(), vec![(5, 50), (8, 80)]);
}

#[test]
fn mtp_widths_cover_the_catch_up_and_the_prefill() {
    for k in 1..=plan::MAX_MTP_DRAFTS {
        let p = build(FLASH_NEXT, &[], Some(k)).unwrap();
        let m = p.mtp.as_ref().unwrap();
        for g in &m.gemv {
            let rows: Vec<u32> = m.gemv_widths.iter().filter(|w| w.linear == g.linear).map(|w| w.rows).collect();
            let want: Vec<u32> = if g.linear.starts_with("mtp_expert_") {
                vec![]  // the routed experts' widths are F9's
            } else if g.linear == "mtp_fc_hidden" {
                vec![4, 8]
            } else if k + 1 == 8 {
                vec![8]
            } else {
                vec![k + 1, 8]
            };
            assert_eq!(rows, want, "{} at k = {k}", g.linear);
        }
    }
}

#[test]
fn drafts_outside_1_to_4_are_refused_by_name() {
    for k in [0, 5, 7] {
        let e = build(FLASH_NEXT, &[], Some(k)).unwrap_err().to_string();
        assert!(e.contains(&format!("--mtp {k} ")) && e.contains("1..4"), "{e}");
    }
}

#[test]
fn a_model_without_an_mtp_layer_is_refused() {
    for config in ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json"] {
        let e = build(config, &[], Some(4)).unwrap_err().to_string();
        assert!(e.contains("has no MTP layer"), "{config}: {e}");
    }
}

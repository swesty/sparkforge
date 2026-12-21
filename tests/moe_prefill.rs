//! Grouped NVFP4 W4A4 prefill of the routed experts (OpenSpec change `add-nvfp4-prefill-gemm`):
//! the plan (kernel-planning), the host numerics and route table (kernel-codegen), and the checked
//! launch's refusals.
use serde_json::{json, Value};
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, MoePrefillPlan};
use sparkforge::target::{Target, GB10};

const CFG: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(CFG).unwrap()).unwrap()
}

fn spec_of(v: &Value) -> ModelSpec {
    ModelSpec::from_json(&v.to_string(), None).unwrap()
}

fn plan_at(v: &Value, tokens: u32, t: &Target) -> plan::Plan {
    plan::build(&spec_of(v), t, &plan::PlanOpts { prefill_tokens: tokens, ctx: 4096 })
}

fn grouped(tokens: u32) -> MoePrefillPlan {
    plan_at(&raw(), tokens, &GB10).moe_prefill.expect("Flash Next has a grouped prefill plan")
}

fn note_with<'a>(p: &'a plan::Plan, needle: &str) -> Option<&'a String> {
    p.notes.iter().find(|n| n.contains(needle))
}

#[test]
fn flash_next_gets_a_grouped_prefill_plan_with_its_expert_shapes() {
    let g = grouped(16_384);
    assert_eq!((g.experts, g.topk, g.hidden, g.inter), (512, 10, 2560, 640));
    assert_eq!((g.bn, g.bk, g.warps), (128, 128, 8));
    // gate_up is N = 2I = 1,280 by K = 2,560; down N = 2,560 by K = 640.
    assert_eq!((2 * g.inter, g.hidden), (1280, 2560));
}

#[test]
fn weight_only_experts_get_no_grouped_plan_and_a_note() {
    let mut v = raw();
    let ql = v["quantization_config"]["quantized_layers"].as_object_mut().unwrap();
    for (k, e) in ql.iter_mut() {
        if k.ends_with("mlp.experts") {
            *e = json!({"quant_algo": "W4A16_NVFP4", "group_size": 16});
        }
    }
    let p = plan_at(&v, 16_384, &GB10);
    assert!(p.moe_prefill.is_none());
    assert!(note_with(&p, "no activation scale for W4A4 prefill").is_some(), "{:#?}", p.notes);
}

#[test]
fn an_expert_width_that_does_not_tile_gets_no_grouped_plan_and_a_note() {
    let mut v = raw();
    v["text_config"]["moe_intermediate_size"] = json!(704);
    v["text_config"]["shared_expert_intermediate_size"] = json!(704);
    let p = plan_at(&v, 16_384, &GB10);
    assert!(p.moe_prefill.is_none());
    let n = note_with(&p, "expert width").expect("a note names the expert width");
    assert!(n.contains("704") && n.contains("multiple of 128"), "{n}");
}

#[test]
fn block_rows_follow_the_average_rows_per_expert() {
    // 16,384 x 10 / 512 = 320 rows per expert: BM = 128. 4,096 x 10 / 512 = 80: BM = 64.
    assert_eq!(grouped(16_384).bm, 128);
    assert_eq!(grouped(4_096).bm, 64);
    // The threshold itself: 13,108 x 10 / 512 = 256.02, 13,107 x 10 / 512 = 255.99.
    assert_eq!(grouped(13_108).bm, 128);
    assert_eq!(grouped(13_107).bm, 64);
}

#[test]
fn stages_are_the_most_that_fit_a_gb10_block() {
    // BM = 128: a stage is 128 x 80 (A) + 128 x 8 (A scales) + 16 x 544 (packed tiles) + 8 x 128
    // (weight scales) = 20,992 B; 4 stages plus 128 x 8 B of row tokens and weights = 84,992 B.
    let g = grouped(16_384);
    assert_eq!((g.gate_up_stages, g.gate_up_smem), (4, 84_992));
    assert_eq!((g.down_stages, g.down_smem), (4, 84_992));
    assert!(g.gate_up_smem <= GB10.smem_per_block_optin && g.down_smem <= GB10.smem_per_block_optin);
    // BM = 64: 5,120 + 512 + 8,704 + 1,024 = 15,360 B a stage; 4 of them plus 512 = 61,952 B.
    let g = grouped(4_096);
    assert_eq!((g.gate_up_stages, g.gate_up_smem), (4, 61_952));
}

#[test]
fn a_49152_byte_target_gets_two_stages() {
    let small = Target { smem_per_block_optin: 49_152, ..GB10 };
    let g = plan_at(&raw(), 16_384, &small).moe_prefill.expect("2 stages fit in 49,152 B");
    // 2 x 20,992 + 1,024 = 43,008 B; 3 stages would be 64,000.
    assert_eq!((g.gate_up_stages, g.gate_up_smem, g.down_stages), (2, 43_008, 2));
}

#[test]
fn a_target_that_cannot_hold_two_stages_gets_a_note() {
    let tiny = Target { smem_per_block_optin: 40_000, ..GB10 };
    let p = plan_at(&raw(), 16_384, &tiny);
    assert!(p.moe_prefill.is_none());
    let n = note_with(&p, "grouped W4A4 prefill GEMMs need 43008 B").expect("a note names the shared memory");
    assert!(n.contains("40000 B per-block limit"), "{n}");
}

#[test]
fn a_target_without_the_a_architecture_gets_no_grouped_plan() {
    let plain = Target { arch: "sm_121", ..GB10 };
    let p = plan_at(&raw(), 16_384, &plain);
    assert!(p.moe_prefill.is_none());
    assert!(note_with(&p, "only the `a` architecture has").is_some(), "{:#?}", p.notes);
}

#[test]
fn the_grid_bounds_m_tiles_without_the_route_table() {
    // floor(16,384 x 10 / 128) + min(512, 163,840) = 1,280 + 512.
    assert_eq!(grouped(16_384).max_tiles, 1_792);
    // floor(40,960 / 64) + 512 = 1,152.
    assert_eq!(grouped(4_096).max_tiles, 1_152);
}

#[test]
fn the_down_group_keeps_the_accumulator_slice_in_half_the_l2() {
    // 20 N-tiles. 16,384 x 128 x 4 B = 8 MiB per tile: G = 2 would be 16 MiB > 12 MiB, so G = 1.
    assert_eq!(grouped(16_384).down_group, 1);
    // 4,096 x 128 x 4 B = 2 MiB per tile: G = 5 is 10 MiB; the next divisor, 10, is 20 MiB.
    assert_eq!(grouped(4_096).down_group, 5);
}

#[test]
fn sparkforge_plan_prints_both_grouped_kernels() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).args(["plan", CFG]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    // `plan` sizes for 2,048-token chunks: 40 rows per expert, so BM = 64; 2,048 x 128 x 4 B = 1 MiB
    // per N-tile, so G = 10 (10 MiB).
    let line = |k: &str| text.lines().find(|l| l.trim_start().starts_with(k)).unwrap_or_else(|| panic!("no {k} line in:\n{text}"));
    let gu = line("gemm_moe_gate_up_fp4");
    assert!(gu.contains("tile 64x128x128") && gu.contains("stages 4") && gu.contains("smem  61952"), "{gu}");
    let dn = line("gemm_moe_down_fp4");
    assert!(dn.contains("tile 64x128x128") && dn.contains("stages 4") && dn.contains("smem  61952") && dn.contains("G=10"), "{dn}");
}

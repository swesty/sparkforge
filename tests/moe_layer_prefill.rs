//! The whole MoE layer at prefill (OpenSpec change `add-moe-prefill-layer`): the MoE-layer prefill
//! plan (kernel-planning), the generated kernels (kernel-codegen) and the host checks of the layer
//! call, the device route table and the shared expert's BF16 copy.
use serde_json::{json, Value};
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, MoeLayerPrefillPlan};
use sparkforge::target::{Target, GB10};

const CFG: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(CFG).unwrap()).unwrap()
}

fn plan_at(v: &Value, tokens: u32, t: &Target) -> plan::Plan {
    plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), t, &plan::PlanOpts { prefill_tokens: tokens, ctx: 4096 })
}

fn layer_plan(tokens: u32) -> MoeLayerPrefillPlan {
    plan_at(&raw(), tokens, &GB10).moe_layer_prefill.expect("Flash Next has a MoE-layer prefill plan")
}

fn note_with<'a>(p: &'a plan::Plan, needle: &str) -> Option<&'a String> {
    p.notes.iter().find(|n| n.contains(needle))
}

// ---- 2.1: the plan ----

#[test]
fn flash_next_at_16k_gets_three_bf16_tiles_at_m_16384() {
    let p = layer_plan(16_384);
    assert_eq!((p.tokens, p.experts, p.topk, p.hidden, p.shared_inter), (16_384, 512, 10, 2560, 640));
    assert!(p.norm_topk_prob);
    for (tile, name, n, k) in [(&p.router, "moe_router", 512, 2560), (&p.shared_gate_up, "moe_shared_gate_up", 1280, 2560), (&p.shared_down, "moe_shared_down", 2560, 640)] {
        assert_eq!((tile.linear.as_str(), tile.m, tile.n, tile.k), (name, 16_384, n, k));
        assert!(tile.smem_bytes <= GB10.smem_per_block_optin, "{name}: {} B", tile.smem_bytes);
        // The BF16 GEMM is generated only for a BN that divides N and a BK that divides K.
        assert!(n % tile.bn == 0 && k % tile.bk == 0, "{name}: {}x{}x{}", tile.bm, tile.bn, tile.bk);
    }
}

#[test]
fn flash_next_at_16k_routes_in_512_blocks_of_32_tokens() {
    let p = layer_plan(16_384);
    assert_eq!((p.route_block, p.route_blocks), (32, 512));
    // 512 blocks x 512 experts u32 counts.
    assert_eq!(p.scratch.counts, 262_144 * 4);
    // A chunk that is not whole blocks rounds up: ceil(4,000 / 32) = 125.
    assert_eq!(layer_plan(4_000).route_blocks, 125);
}

#[test]
fn flash_next_at_16k_sizes_the_layer_scratch() {
    let s = layer_plan(16_384).scratch;
    assert_eq!(s.logits, 33_554_432);
    assert_eq!(s.shared_gate_up, 41_943_040);
    assert_eq!(s.shared_act, 20_971_520);
    assert_eq!(s.shared_out, 83_886_080);
    // 16,384 x 10 routed rows, 4 bytes each, for ids, weights and the table's three row lists.
    for b in [s.ids, s.weights, s.row_token, s.row_weight, s.slot_row] {
        assert_eq!(b, 655_360);
    }
    // Route-table space for the grouped plan's 1,792 M-tiles, four u32 each, and the tile count.
    assert_eq!(layer_plan(16_384).max_tiles, 1_792);
    assert_eq!((s.tiles, s.tile_count), (1_792 * 16, 4));
    assert_eq!(s.total(), 33_554_432 + 5 * 655_360 + 1_048_576 + 28_672 + 4 + 41_943_040 + 20_971_520 + 83_886_080);
}

#[test]
fn a_router_stored_in_mxfp8_gets_no_layer_plan_and_a_note() {
    let mut v = raw();
    let ql = v["quantization_config"]["quantized_layers"].as_object_mut().unwrap();
    for l in 0..48 {
        ql.insert(format!("model.language_model.layers.{l}.mlp.gate"), json!({"quant_algo": "MXFP8", "group_size": 32}));
    }
    let p = plan_at(&v, 16_384, &GB10);
    assert!(p.moe_prefill.is_some(), "the routed experts still get their grouped plan");
    assert!(p.moe_layer_prefill.is_none());
    let n = note_with(&p, "no MoE-layer prefill plan").expect("a note says why");
    assert!(n.contains("router") && n.contains("MXFP8"), "{n}");
}

#[test]
fn without_a_grouped_plan_there_is_no_layer_plan_and_no_layer_note() {
    let mut v = raw();
    let ql = v["quantization_config"]["quantized_layers"].as_object_mut().unwrap();
    for (k, e) in ql.iter_mut() {
        if k.ends_with("mlp.experts") {
            *e = json!({"quant_algo": "W4A16_NVFP4", "group_size": 16});
        }
    }
    let p = plan_at(&v, 16_384, &GB10);
    assert!(p.moe_prefill.is_none() && p.moe_layer_prefill.is_none());
    assert!(note_with(&p, "no MoE-layer prefill plan").is_none(), "{:#?}", p.notes);
}

#[test]
fn the_layer_tiles_stay_out_of_the_dense_gemm_list() {
    let p = plan_at(&raw(), 16_384, &GB10);
    assert!(p.moe_layer_prefill.is_some());
    assert!(p.gemm.is_empty(), "Flash Next plans no per-linear prefill GEMM: {:?}", p.gemm.iter().map(|g| &g.linear).collect::<Vec<_>>());
    assert!(note_with(&p, "prefill GEMM tiles are not planned for this model yet").is_some());
    let g = sparkforge::codegen::generate(&p);
    let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    assert!(sparkforge::codegen::kernel_body(src, "gemm_shared_gate_up").is_none(), "gemm_shared_gate_up has no source");
    assert!(g.kernels.iter().filter(|e| e.entry == "gemm_shared_gate_up").all(|e| e.status != "generated"), "gemm_shared_gate_up is not generated");
}

// ---- 2.2: `sparkforge plan` ----

#[test]
fn sparkforge_plan_prints_the_layer_tiles_and_scratch_at_16k() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).args(["plan", CFG, "--prefill-tokens", "16384"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    let line = |k: &str| text.lines().find(|l| l.trim_start().starts_with(k)).unwrap_or_else(|| panic!("no {k} line in:\n{text}"));
    let p = layer_plan(16_384);
    for (k, t, n, kk) in [("gemm_moe_router ", &p.router, 512, 2560), ("gemm_moe_shared_gate_up", &p.shared_gate_up, 1280, 2560), ("gemm_moe_shared_down", &p.shared_down, 2560, 640)] {
        let l = line(k);
        let tile = format!("tile {}x{}x{} stages {}", t.bm, t.bn, t.bk, t.stages);
        assert!(l.contains("M=16384") && l.contains(&format!("N={n} ")) && l.contains(&format!("K={kk} ")) && l.contains(&tile), "{l}");
    }
    assert!(line("gemm_moe_router ").ends_with("f32 logits"));
    let head = line("MoE layer at prefill");
    assert!(head.contains(&format!("scratch {} B for 16384 tokens", p.scratch.total())), "{head}");
    assert!(line("routing:").contains("512 blocks of 32 tokens, 262144 per-block expert counts, route table for <= 1792 M-tiles"));
}

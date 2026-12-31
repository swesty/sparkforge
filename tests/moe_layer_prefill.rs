//! The whole MoE layer at prefill (OpenSpec change `add-moe-prefill-layer`): the MoE-layer prefill
//! plan (kernel-planning), the generated kernels (kernel-codegen) and the host checks of the layer
//! call, the device route table and the shared expert's MXFP8 buffers.
mod common;

use serde_json::{json, Value};
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, MoeLayerPrefillPlan};
use sparkforge::target::{Target, GB10};

const CFG: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(CFG).unwrap()).unwrap()
}

fn plan_at(v: &Value, tokens: u32, t: &Target) -> plan::Plan {
    plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), t, &plan::PlanOpts { prefill_tokens: tokens, ctx: 4096, verify_rows: vec![], mtp: None })
}

fn layer_plan(tokens: u32) -> MoeLayerPrefillPlan {
    plan_at(&raw(), tokens, &GB10).moe_layer_prefill.expect("Flash Next has a MoE-layer prefill plan")
}

fn note_with<'a>(p: &'a plan::Plan, needle: &str) -> Option<&'a String> {
    p.notes.iter().find(|n| n.contains(needle))
}

// ---- 2.1: the plan ----

#[test]
fn flash_next_at_16k_gets_a_bf16_router_tile_and_the_plans_mxfp8_gemms() {
    let plan = plan_at(&raw(), 16_384, &GB10);
    let p = plan.moe_layer_prefill.as_ref().unwrap();
    assert_eq!((p.tokens, p.experts, p.topk, p.hidden, p.shared_inter), (16_384, 512, 10, 2560, 640));
    assert!(p.norm_topk_prob);
    let r = &p.router;
    assert_eq!((r.linear.as_str(), r.m, r.n, r.k), ("moe_router", 16_384, 512, 2560));
    assert!(r.smem_bytes <= GB10.smem_per_block_optin, "{} B", r.smem_bytes);
    // The BF16 GEMM is generated only for a BN that divides N and a BK that divides K.
    assert!(512 % r.bn == 0 && 2560 % r.bk == 0, "{}x{}x{}", r.bm, r.bn, r.bk);
    for (gemm, name, n, k) in [(&p.shared_gate_up, "shared_gate_up", 1280, 2560), (&p.shared_down, "shared_down", 2560, 640)] {
        assert_eq!((gemm.linear.as_str(), gemm.m, gemm.n, gemm.k), (name, 16_384, n, k));
        assert!(gemm.smem_bytes <= GB10.smem_per_block_optin, "{name}: {} B", gemm.smem_bytes);
        assert_eq!(plan.mx8_gemm.iter().find(|g| g.linear == name), Some(gemm));
    }
}

#[test]
fn a_shared_projection_without_an_mxfp8_gemm_gets_no_layer_plan_and_a_note() {
    let (p, m) = (plan_at(&raw(), 16_384, &GB10), ModelSpec::from_json(&raw().to_string(), None).unwrap());
    for name in ["shared_gate_up", "shared_down"] {
        let others: Vec<_> = p.mx8_gemm.iter().filter(|g| g.linear != name).cloned().collect();
        let mut notes = vec![];
        assert!(plan::plan_moe_prefill_layer(&m, &p.linears, p.moe_prefill.as_ref(), &others, &GB10, &mut notes).is_none());
        assert_eq!(notes, [format!("no MoE-layer prefill plan (router, top-k, device route table, MXFP8 shared expert): {name} has no MXFP8 prefill GEMM")]);
    }
}

#[test]
fn shared_projections_planned_for_another_token_count_or_shape_get_no_layer_plan_and_a_note() {
    let (p, m) = (plan_at(&raw(), 16_384, &GB10), ModelSpec::from_json(&raw().to_string(), None).unwrap());
    let note = |mx8: &[plan::Mx8GemmPlan]| {
        let mut notes = vec![];
        assert!(plan::plan_moe_prefill_layer(&m, &p.linears, p.moe_prefill.as_ref(), mx8, &GB10, &mut notes).is_none());
        notes.concat()
    };
    let short = note(&plan_at(&raw(), 4096, &GB10).mx8_gemm);
    assert!(short.ends_with("shared_gate_up's MXFP8 prefill GEMM is 1280 x 2560 at 4096 tokens, not 1280 x 2560 at 16384; \
                             shared_down's MXFP8 prefill GEMM is 2560 x 640 at 4096 tokens, not 2560 x 640 at 16384"), "{short}");
    let mut other = p.mx8_gemm.clone();
    let down = other.iter_mut().find(|g| g.linear == "shared_down").unwrap();
    (down.n, down.k) = (1280, 1280);
    let shape = note(&other);
    assert!(shape.ends_with("shared_down's MXFP8 prefill GEMM is 1280 x 1280 at 16384 tokens, not 2560 x 640 at 16384"), "{shape}");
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
    // One f32 gate per token, and no BF16 rows of the shared expert.
    assert_eq!(s.shared_gates, 65_536);
    // An E4M3 byte per value and a scale byte per 32, of x and of the activation.
    let quantized = [s.shared_x_values, s.shared_x_scales, s.shared_act_values, s.shared_act_scales];
    assert_eq!(quantized, [41_943_040, 1_310_720, 10_485_760, 327_680]);
    // 16,384 x 10 routed rows, 4 bytes each, for ids, weights and the table's three row lists.
    for b in [s.ids, s.weights, s.row_token, s.row_weight, s.slot_row] {
        assert_eq!(b, 655_360);
    }
    // Route-table space for the grouped plan's 1,792 M-tiles, four u32 each, and the tile count.
    assert_eq!(layer_plan(16_384).max_tiles, 1_792);
    assert_eq!((s.tiles, s.tile_count), (1_792 * 16, 4));
    assert_eq!(s.total(), 33_554_432 + 5 * 655_360 + 1_048_576 + 28_672 + 4 + 65_536 + quantized.iter().sum::<u64>());
}

#[test]
fn a_shared_width_that_splits_a_gate_and_up_tile_gets_no_layer_plan_and_a_note() {
    let mut v = raw();
    v["text_config"]["shared_expert_intermediate_size"] = json!(672);
    let p = plan_at(&v, 16_384, &GB10);
    assert!(p.moe_prefill.is_some() && p.moe_layer_prefill.is_none());
    let n = note_with(&p, "no MoE-layer prefill plan").expect("a note says why");
    assert!(n.contains("the shared expert is 672 wide, not a multiple of 64 (whole gate and up tiles)"), "{n}");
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
    assert!(note_with(&p, "prefill for this model is not wired yet").is_some());
    // The shared expert has two MXFP8 GEMMs for each of its two linears, the plain one and the one with the
    // layer's folded epilogue, and no kernel copies its weights.
    let g = sparkforge::codegen::generate(&p);
    for e in codegen::MOE_LAYER_CALL_KERNELS.into_iter().chain(codegen::MOE_SHARED_STEP_KERNELS) {
        assert_eq!(g.kernels.iter().filter(|k| k.entry == e && k.status == "generated").count(), 1, "{e}");
    }
    let gemms: Vec<_> = g.kernels.iter().map(|k| k.entry.as_str()).filter(|e| e.starts_with("gemm_") && e.contains("shared")).collect();
    assert_eq!(gemms, ["gemm_shared_gate_up", "gemm_shared_down", "gemm_shared_act", "gemm_shared_down_gated"]);
    assert!(!model_cu(&g).contains("mx8_to_bf16"));
}

// ---- 2.2: `sparkforge plan` ----

#[test]
fn sparkforge_plan_prints_the_layer_tiles_and_scratch_at_16k() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).args(["plan", CFG, "--prefill-tokens", "16384"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    let line = |k: &str| text.lines().find(|l| l.trim_start().starts_with(k)).unwrap_or_else(|| panic!("no {k} line in:\n{text}"));
    let p = layer_plan(16_384);
    // The MXFP8 GEMMs are also in the plan's own list, so look below the layer's heading.
    let layer = &text[text.find("MoE layer at prefill").unwrap()..];
    let (r, gu, dn) = (&p.router, &p.shared_gate_up, &p.shared_down);
    for (k, tile, n, kk) in [("gemm_moe_router ", (r.bm, r.bn, r.bk, r.stages), 512, 2560), ("gemm_shared_gate_up", (gu.bm, gu.bn, gu.bk, gu.stages), 1280, 2560),
                             ("gemm_shared_down", (dn.bm, dn.bn, dn.bk, dn.stages), 2560, 640)] {
        let l = layer.lines().find(|l| l.trim_start().starts_with(k)).unwrap_or_else(|| panic!("no {k} line in:\n{layer}"));
        let tile = format!("tile {}x{}x{} stages {}", tile.0, tile.1, tile.2, tile.3);
        assert!(l.contains("M=16384") && l.contains(&format!("N={n} ")) && l.contains(&format!("K={kk} ")) && l.contains(&tile), "{l}");
    }
    assert!(line("gemm_moe_router ").ends_with("bf16, f32 logits"));
    let head = line("MoE layer at prefill");
    assert!(head.contains(&format!("scratch {} B for 16384 tokens", p.scratch.total())), "{head}");
    assert!(line("routing:").contains("512 blocks of 32 tokens, 262144 per-block expert counts, route table for <= 1792 M-tiles"));
}

// ---- 3.1: the GEMM output type and the layer's three GEMMs ----

use sparkforge::codegen::{self, GemmOut, MOE_LAYER_PREFILL_KERNELS};

fn model_cu(g: &codegen::Generated) -> &str {
    &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1
}

#[test]
fn the_dense_models_source_and_cache_key_are_unchanged() {
    // `bf12_storage` pins Llama's key from before this change; Qwen3-30B-A3B (dense attention, MoE)
    // is pinned here at its value before the GEMM template gained an output type,
    // apart from SHA-1466's plain step inputs in both.
    for (config, key) in [("configs/llama-3.1-8b.json", "49adf2582b2c7199"), ("configs/qwen3-30b-a3b.json", "9a523785302552ea")] {
        let s = ModelSpec::from_json(&std::fs::read_to_string(config).unwrap(), None).unwrap();
        let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
        assert!(p.moe_layer_prefill.is_none(), "{config}");
        let g = codegen::generate(&p);
        assert_eq!(g.cache_key, key, "{config}");
        let src = model_cu(&g);
        assert!(!src.contains("@C_T@") && !src.contains("@PACK2@") && !src.contains("float2*>(C"), "{config}: every GEMM stores BF16");
        for t in &p.gemm {
            assert!(src.contains(&codegen::gemm_source(t, GemmOut::Bf16)), "{config}: gemm_{} is the BF16 form", t.linear);
        }
    }
}

#[test]
fn flash_next_generates_the_layers_gemms_with_the_plans_launch() {
    let p = plan_at(&raw(), 16_384, &GB10);
    let l = p.moe_layer_prefill.as_ref().unwrap();
    let g = codegen::generate(&p);
    let src = model_cu(&g);
    for k in MOE_LAYER_PREFILL_KERNELS.into_iter().chain(codegen::MOE_LAYER_CALL_KERNELS).chain(codegen::MOE_SHARED_STEP_KERNELS) {
        let e = g.kernels.iter().find(|e| e.entry == k).unwrap_or_else(|| panic!("{k} not in the manifest"));
        assert_eq!(e.status, "generated", "{k}");
        assert!(codegen::kernel_body(src, k).is_some(), "{k} has a body in model.cu");
    }
    // One block per BM x BN tile of the planned T, the tile's warps and shared memory.
    let (r, gu, dn) = (&l.router, &l.shared_gate_up, &l.shared_down);
    for (name, grid, warps, smem) in [("gemm_moe_router", r.grid(16_384), r.warps, r.smem_bytes), ("gemm_shared_gate_up", gu.grid(16_384), gu.warps, gu.smem_bytes),
                                      ("gemm_shared_down", dn.grid(16_384), dn.warps, dn.smem_bytes), ("quant_mx8_fp4_rows_gate", 16_384 / 8, 8, 0),
                                      ("gemm_shared_act", gu.grid(16_384), gu.warps, gu.smem_bytes), ("gemm_shared_down_gated", dn.grid(16_384), dn.warps, dn.smem_bytes)] {
        let e = g.kernels.iter().find(|e| e.entry == name).unwrap();
        assert_eq!((e.grid, e.block, e.dyn_smem), ([grid, 1, 1], warps * 32, smem), "{name}");
    }
    // A layer call launches each kernel of its list as the manifest gives it.
    let launches = layer_launches(l, p.moe_prefill.as_ref().unwrap(), 16_384);
    for k in codegen::MOE_LAYER_CALL_KERNELS {
        let (c, e) = (launches.iter().find(|c| c.kernel == k).unwrap(), g.kernels.iter().find(|e| e.entry == k).unwrap());
        assert_eq!((c.grid, c.block), (e.grid, e.block), "{k}");
    }
    assert!(!launches.iter().any(|c| codegen::MOE_SHARED_STEP_KERNELS.contains(&c.kernel)), "a layer call launches no separate step");
    // Each folded GEMM's source is the plain one's but for its epilogue, and the activation's W boxes.
    let args = |k: &str| g.kernels.iter().find(|e| e.entry == k).unwrap().args.clone();
    assert_eq!(args("gemm_shared_act"), codegen::GEMM_MX8_ACT_ARGS);
    assert_eq!(args("gemm_shared_down_gated"), codegen::GEMM_MX8_GATED_ARGS);
    assert_eq!(codegen::kernel_body(src, "gemm_shared_act").unwrap().matches("mx8_tma_box(").count(), 3);
    // The router stores f32 pairs.
    let body = |k: &str| codegen::kernel_body(src, k).unwrap();
    assert!(src.contains("gemm_moe_router(const bf16* __restrict__ A, const bf16* __restrict__ W, float* __restrict__ C, int M)"));
    assert!(body("gemm_moe_router").contains("*reinterpret_cast<float2*>(C + (size_t)r * N + c) = make_float2(acc[i][j][0], acc[i][j][1]);"));
    assert!(src.contains("constexpr int N = 512, K = 2560, BM = 128, BN = 256, BK = 32, STAGES = 3"), "the router's shapes are the plan's");
}

// ---- 3.3: the device route-table build's host check ----

use sparkforge::moe_prefill::{check_layer, check_shared_plan, check_shared_shape, check_shared_steps, check_table_build, layer_launches, layer_needs, needs, shared_needs, Bound, Combine, GroupedLayer, LAYER_ARGS, ROUTE_ARGS};
use sparkforge::plan::MoePrefillPlan;

#[test]
fn a_route_table_build_refuses_short_buffers_naming_both_lengths() {
    let l = layer_plan(16_384);
    let (n, c) = (163_840, 512 * 512);
    check_table_build(&l, 16_384, n, n, c).unwrap();
    check_table_build(&l, 1, 10, 10, 512).unwrap();
    let e = |t, i, w, k| format!("{:#}", check_table_build(&l, t, i, w, k).unwrap_err());
    assert_eq!(e(16_384, n - 1, n, c), "the ids buffer holds 163839 entries; 16384 tokens of 10 need 163840");
    assert_eq!(e(16_384, n, n - 1, c), "the weights buffer holds 163839 entries; 16384 tokens of 10 need 163840");
    assert_eq!(e(16_384, n, n, c - 1), "the counts buffer holds 262143 entries; 512 blocks of 512 experts need 262144");
    assert_eq!(e(0, n, n, c), "a route-table build needs at least one token");
    assert_eq!(e(16_385, 2 * n, 2 * n, 2 * c), "a 16385-token route-table build is over the 16384-token plan");
}

#[test]
fn a_replayed_route_naming_expert_512_is_refused_on_the_host() {
    let (l, g) = plans(16_384);
    let mut ids: Vec<i32> = (0..4 * 10).map(|i| i % 10).collect();
    ids[2 * 10 + 7] = 512;
    let e = sparkforge::moe_prefill::RouteTable::build(&ids, &[0.1; 40], 4, l.topk, l.experts, g.bm).unwrap_err();
    assert_eq!(format!("{e:#}"), "token 2, slot 7: expert id 512 is not in 0..512");
}

// ---- 4.1: the layer call's host check ----

const EXPERTS: &str = "layers.7.mlp.experts";

/// One of a layer's six expert buffers: its size, its address and what reading it back returns.
struct Fake {
    bytes: usize,
    addr: u64,
    data: Option<Vec<u8>>,
}

/// The grouped plan's six expert buffers at their sizes, 256-byte aligned, with normal scale bytes
/// and unit f32 scales.
fn fakes(g: &MoePrefillPlan) -> Vec<Fake> {
    let n = needs(g, 1, Combine::Atomic);
    LAYER_ARGS.iter().enumerate().map(|(i, arg)| {
        let bytes = n.iter().find(|n| n.arg == *arg).unwrap().bytes;
        let data = matches!(*arg, "weight_scale_2" | "input_scale").then(|| 1f32.to_le_bytes().repeat(bytes / 4));
        Fake { bytes, addr: 0x7e00_0000_0000 + (i as u64) * (1 << 36), data }
    }).collect()
}

fn experts<'a>(g: &MoePrefillPlan, f: &'a [Fake]) -> GroupedLayer<'a, Fake> {
    GroupedLayer::check(g, EXPERTS, std::array::from_fn(|i| &f[i]), |b| (b.bytes, b.addr), |b| Ok(b.data.clone().unwrap_or_else(|| vec![0x78; b.bytes])))
        .unwrap()
}

/// Every buffer a layer call of `tokens` tokens binds besides the experts' and the route table it
/// builds, at its size, 256-byte aligned.
fn bind_layer(l: &MoeLayerPrefillPlan, g: &MoePrefillPlan, tokens: u32) -> Vec<Bound> {
    let grouped = needs(g, tokens, Combine::Atomic).into_iter().filter(|n| !LAYER_ARGS.contains(&n.arg) && !ROUTE_ARGS.contains(&n.arg));
    let mut out: Vec<Bound> = vec![];
    for (i, n) in grouped.chain(layer_needs(l, tokens)).chain(shared_needs(l)).enumerate() {
        if !out.iter().any(|b| b.arg == n.arg) {
            out.push(Bound { arg: n.arg, bytes: n.bytes, addr: 0x7f00_0000_0000 + (i as u64) * (1 << 36) });
        }
    }
    out
}

#[test]
fn a_layer_checked_with_false_measurements_fails_against_its_buffers() {
    // fp:6ed7125dd877: `check` takes the caller's sizes, so the device calls compare them with the
    // buffers' own before the first launch.
    let (_, g) = plans(16_384);
    let f = fakes(&g);
    let ex = experts(&g, &f);
    let measured: [(usize, u64); 6] = std::array::from_fn(|i| (f[i].bytes, f[i].addr));
    ex.check_measured(measured).unwrap();
    let mut short = measured;
    short[2].0 -= 256;
    let e = format!("{:#}", ex.check_measured(short).unwrap_err());
    assert!(e.starts_with(&format!("{EXPERTS}: the down.weight buffer is {} B at", f[2].bytes - 256)) && e.contains(&format!("checked as {} B", f[2].bytes)), "{e}");
    let mut moved = measured;
    moved[5].1 += 16;
    assert!(format!("{:#}", ex.check_measured(moved).unwrap_err()).contains("the input_scale buffer"));
}

fn plans(tokens: u32) -> (MoeLayerPrefillPlan, MoePrefillPlan) {
    let p = plan_at(&raw(), tokens, &GB10);
    (p.moe_layer_prefill.unwrap(), p.moe_prefill.unwrap())
}

#[test]
fn a_layer_call_at_the_plans_tokens_and_below_passes() {
    let (l, g) = plans(16_384);
    let f = fakes(&g);
    let x = experts(&g, &f);
    for t in [1, 31, 4096, 16_384] {
        check_layer(&l, &g, &x, t, Combine::Atomic, &bind_layer(&l, &g, t)).unwrap_or_else(|e| panic!("{t} tokens: {e:#}"));
    }
}

#[test]
fn a_layer_call_refuses_a_chunk_over_the_plan_and_zero_tokens() {
    let (l, g) = plans(16_384);
    let f = fakes(&g);
    let x = experts(&g, &f);
    let b = bind_layer(&l, &g, 16_384);
    let e = |t| format!("{:#}", check_layer(&l, &g, &x, t, Combine::Atomic, &b).unwrap_err());
    assert_eq!(e(16_385), format!("{EXPERTS}: a 16385-token chunk is over the 16384-token MoE-layer plan"));
    assert_eq!(e(0), format!("{EXPERTS}: a layer call needs at least one token"));
}

#[test]
fn a_layer_call_refuses_logits_one_float_short() {
    let (l, g) = plans(16_384);
    let f = fakes(&g);
    let x = experts(&g, &f);
    let mut b = bind_layer(&l, &g, 16_384);
    let logits = b.iter_mut().find(|b| b.arg == "logits").unwrap();
    assert_eq!(logits.bytes, 16_384 * 512 * 4);
    logits.bytes -= 4;
    let e = format!("{:#}", check_layer(&l, &g, &x, 16_384, Combine::Atomic, &b).unwrap_err());
    assert!(e.starts_with(&format!("{EXPERTS}: ")) && e.contains("logits") && e.contains(&(16_384 * 512 * 4 - 4).to_string()), "{e}");
    // Without it at all, the refusal names the missing buffer.
    b.retain(|b| b.arg != "logits");
    assert_eq!(format!("{:#}", check_layer(&l, &g, &x, 16_384, Combine::Atomic, &b).unwrap_err()), format!("{EXPERTS}: no logits buffer is bound"));
}

#[test]
fn a_layer_call_refuses_experts_checked_for_another_shape() {
    let (l, g) = plans(16_384);
    let mut v = raw();
    v["text_config"]["moe_intermediate_size"] = json!(512);
    let other = plan_at(&v, 16_384, &GB10).moe_prefill.unwrap();
    assert_eq!(other.inter, 512);
    let f = fakes(&other);
    let x = experts(&other, &f);
    let e = format!("{:#}", check_layer(&l, &g, &x, 16_384, Combine::Atomic, &bind_layer(&l, &g, 16_384)).unwrap_err());
    assert_eq!(e, format!("{EXPERTS}: the experts were checked for 512 experts of 2560 x 512, but the plan is 512 experts of 2560 x 640"));
}

// ---- The shared expert's buffers and kernels (OpenSpec change `run-shared-expert-mxfp8`) ----

#[test]
fn a_layer_call_refuses_shared_buffers_of_another_size_or_alignment() {
    let (l, g) = plans(16_384);
    let f = fakes(&g);
    let x = experts(&g, &f);
    let check = |arg: &str, change: &dyn Fn(&mut Bound)| {
        let mut b = bind_layer(&l, &g, 16_384);
        change(b.iter_mut().find(|b| b.arg == arg).unwrap_or_else(|| panic!("no {arg}")));
        format!("{:#}", check_layer(&l, &g, &x, 16_384, Combine::Atomic, &b).unwrap_err())
    };
    // The weights are exactly one layer's: 20 bytes is one row of down's scales.
    for (arg, bytes, align) in [("shared gate_up.weight", 1280 * 2560, 16), ("shared gate_up.weight_scale", 1280 * 80, 16),
                                ("shared down.weight", 2560 * 640, 16), ("shared down.weight_scale", 2560 * 20, 4)] {
        for wrong in [bytes - 20, bytes + 20] {
            assert_eq!(check(arg, &|b| b.bytes = wrong), format!("{EXPERTS}: {arg} holds {wrong} B; one layer's is {bytes} B"));
        }
        assert!(check(arg, &|b| b.addr += align / 2).contains(&format!("is not {align}-byte aligned")), "{arg}");
    }
    // The scratch may be longer, but not shorter.
    for (arg, bytes, align) in [("shared_gates", 16_384 * 4, 4), ("shared_x_values", 16_384 * 2560, 16), ("shared_x_scales", 16_384 * 80, 16),
                                ("shared_act_values", 16_384 * 640, 16), ("shared_act_scales", 16_384 * 20, 4)] {
        assert_eq!(check(arg, &|b| b.bytes -= 1), format!("{EXPERTS}: {arg} holds {} B, short of the {bytes} B 16384 tokens need", bytes - 1));
        assert!(check(arg, &|b| b.addr += align / 2).contains(&format!("is not {align}-byte aligned")), "{arg}");
    }
}

#[test]
fn shared_kernels_built_for_another_plan_are_refused() {
    let (l, _) = plans(16_384);
    let (other, _) = plans(4096);
    check_shared_plan(&l, &l.shared_gate_up, &l.shared_down).unwrap();
    let e = format!("{:#}", check_shared_plan(&l, &l.shared_gate_up, &other.shared_down).unwrap_err());
    assert_eq!(e, "gemm_shared_down was built for another plan (2560 x 640 at 4096 tokens) than the layer's gemm_shared_down (2560 x 640 at 16384 tokens)");
    assert!(check_shared_plan(&l, &l.shared_down, &l.shared_gate_up).is_err(), "gate·up and down swapped");
}

#[test]
fn a_shared_expert_of_another_shape_with_buffers_of_the_same_sizes_is_refused() {
    let (l, _) = plans(16_384);
    check_shared_shape(&l, 2560, 640).unwrap();
    let mut square = l.clone();
    (square.hidden, square.shared_inter) = (1280, 1280);
    assert_eq!(shared_needs(&l).map(|n| n.bytes), shared_needs(&square).map(|n| n.bytes));
    let e = check_shared_shape(&l, 1280, 1280).unwrap_err().to_string();
    assert_eq!(e, "the shared expert's down is 1280 x 1280; the layer's is 2560 x 640");
}

#[test]
fn rows_quantize_block_by_block() {
    use sparkforge::mx8::{decode_rows, edge_activations, quantize_block, quantize_rows};
    let x = edge_activations(640);
    let (values, scales) = quantize_rows(&x);
    assert_eq!((values.len(), scales.len()), (640, 20));
    for (i, block) in x.chunks(32).enumerate() {
        assert_eq!((scales[i], &values[i * 32..][..32]), (quantize_block(block).0, &quantize_block(block).1[..]), "block {i}");
    }
    // Block 2 holds 448 and -1, which E4M3 holds exactly.
    assert_eq!(decode_rows(&values, &scales)[64..66], [448.0, -1.0]);
}

// ---- 5.1 and 5.2: the verify rows' host comparisons ----

use sparkforge::moe_prefill::{ids_match_f64, read_route_dir, read_routes, RouteTable};

#[test]
fn ids_equal_to_the_f64_top_k_are_not_a_tie() {
    let l64: Vec<f64> = (0..16).map(|e| e as f64).collect();
    let b = vec![1e-6; 16];
    assert!(!ids_match_f64(&[15, 14, 13], &l64, &b).unwrap());
    // Order within the selection does not matter for the f64 comparison.
    assert!(!ids_match_f64(&[13, 15, 14], &l64, &b).unwrap());
}

#[test]
fn a_swap_at_the_cutoff_within_the_bound_is_a_tie_and_outside_it_fails_naming_the_expert() {
    let mut l64: Vec<f64> = (0..16).map(|e| e as f64).collect();
    l64[12] = 13.0 - 1e-7; // 12 and 13 level within the bounds
    let b = vec![1e-6; 16];
    assert!(ids_match_f64(&[15, 14, 12], &l64, &b).unwrap());
    let e = format!("{:#}", ids_match_f64(&[15, 14, 3], &l64, &b).unwrap_err());
    // 12 and 13 reach down to the same f32, 13 - 2^-20, so the lower id is named.
    assert!(e.starts_with("expert 3 is selected over expert 12, which its bound cannot reach"), "{e}");
    let e = format!("{:#}", ids_match_f64(&[15, 14, 14], &l64, &b).unwrap_err());
    assert!(e.contains("not 3 distinct experts"), "{e}");
}

#[test]
fn a_selection_the_per_expert_bounds_rule_out_is_not_a_tie() {
    // fp:e265bbc450aa: expert 2 (at most 0.998) cannot displace expert 0 (at least 1.002), though
    // each is within the cutoff's bound plus its own of the cutoff 1.000.
    let (l64, b) = ([1.005, 1.000, 0.995], [0.003, 0.010, 0.003]);
    let e = format!("{:#}", ids_match_f64(&[1, 2], &l64, &b).unwrap_err());
    assert!(e.starts_with("expert 2 is selected over expert 0"), "{e}");
    // Expert 2 can displace expert 1, whose wide bound reaches down to 0.990.
    assert!(ids_match_f64(&[0, 2], &l64, &b).unwrap());
    // A displaced expert's own bound counts, not only the cutoff's: 1 can reach below 2 here.
    let (l64, b) = ([2.0, 1.0, 0.9, 0.0], [0.0, 0.08, 0.03, 0.0]);
    assert!(ids_match_f64(&[0, 2], &l64, &b).unwrap());
    assert!(ids_match_f64(&[0, 3], &l64, &b).is_err());
    // A NaN bound is never a tie.
    assert!(ids_match_f64(&[0, 2], &l64, &[0.0, f64::NAN, 0.03, 0.0]).is_err());
}

#[test]
fn touching_interval_ends_follow_the_lower_id_tie_rule() {
    // fp:16a90adc4436: equal logits with zero bounds are an exact tie, which expert 0 wins.
    let e = format!("{:#}", ids_match_f64(&[1], &[0.0, 0.0], &[0.0, 0.0]).unwrap_err());
    assert!(e.starts_with("expert 1 is selected over expert 0, which its bound cannot reach (an exact tie goes to the lower id)"), "{e}");
    // The f64 routing picks expert 1 for logits [0, 1]; selecting 0 is reachable only through
    // the touching ends 0 + 0.5 and 1 - 0.5, where expert 0 wins: a tie, not a mismatch.
    assert!(ids_match_f64(&[0], &[0.0, 1.0], &[0.5, 0.5]).unwrap());
    // The same touching ends with the ids the other way round: expert 1 cannot win the exact tie.
    let e = format!("{:#}", ids_match_f64(&[1], &[1.0, 0.0], &[0.5, 0.5]).unwrap_err());
    assert!(e.contains("(an exact tie goes to the lower id)"), "{e}");
    // Several experts share each extreme end: the highest selected id and the lowest unselected
    // id are compared. Selected {0, 3} against unselected {1, 2}, all at exactly 1.0: 3 loses to 1.
    let e = format!("{:#}", ids_match_f64(&[0, 3], &[1.0; 4], &[0.0; 4]).unwrap_err());
    assert!(e.starts_with("expert 3 is selected over expert 1"), "{e}");
    // Selected {0, 1} is the f64 routing itself.
    assert!(!ids_match_f64(&[0, 1], &[1.0; 4], &[0.0; 4]).unwrap());
    // fp:65087a3a3e52: -0 and +0 are one value in the f64 routing too, so expert 0 at -0 is the
    // routing itself and expert 1 at +0 cannot win the tie.
    assert!(!ids_match_f64(&[0], &[-0.0, 0.0], &[0.0, 0.0]).unwrap());
    let e = format!("{:#}", ids_match_f64(&[1], &[-0.0, 0.0], &[0.0, 0.0]).unwrap_err());
    assert!(e.starts_with("expert 1 is selected over expert 0, which its bound cannot reach (an exact tie goes to the lower id)"), "{e}");
    // An infinite end is refused when the selections differ.
    let e = format!("{:#}", ids_match_f64(&[0], &[0.0, 1.0], &[f64::INFINITY, 0.0]).unwrap_err());
    assert!(e.contains("expert 0's interval is not finite"), "{e}");
}

#[test]
fn interval_ends_are_compared_at_the_f32_logits_they_hold() {
    // fp:56f2c6c795f6: [1, 1 + 2^-23] with bounds 2^-24 touch at 1 + 2^-24, halfway between two
    // f32s. Expert 0's logit is at most 1.0 and expert 1's at least 1 + 2^-23, so 0 cannot win.
    let (u, h) = (2f64.powi(-23), 2f64.powi(-24));
    let e = format!("{:#}", ids_match_f64(&[0], &[1.0, 1.0 + u], &[h, h]).unwrap_err());
    assert!(e.starts_with("expert 0 is selected over expert 1, which its bound cannot reach: "), "{e}");
    // Widening expert 1's bound to 2^-23 lets it reach 1.0, an f32 tie that expert 0 wins.
    assert!(ids_match_f64(&[0], &[1.0, 1.0 + u], &[h, u]).unwrap());
    // An interval that holds no f32 is refused: 1 + 2^-24 with a zero bound.
    let e = format!("{:#}", ids_match_f64(&[1], &[1.0 + h, 0.0], &[0.0, 2.0]).unwrap_err());
    assert!(e.contains("no f32 logit lies within expert 0's bound"), "{e}");
    // fp:1d43ee683c60: 0.75 + (0.25 - 2^-55) rounds to 1.0 in f64, but the exact end is below 1,
    // so expert 0 reaches only 1 - 2^-24 and cannot tie expert 1 at 1. With a bound of exactly
    // 0.25 it reaches 1.0, a tie expert 0 wins.
    let e = format!("{:#}", ids_match_f64(&[0], &[0.75, 1.0], &[0.25f64.next_down(), 0.0]).unwrap_err());
    assert!(e.starts_with("expert 0 is selected over expert 1, which its bound cannot reach: "), "{e}");
    assert!(ids_match_f64(&[0], &[0.75, 1.0], &[0.25, 0.0]).unwrap());
    // The same for a lower end: 1.25 - (0.25 - 2^-55) rounds to 1.0, but the exact end is above 1,
    // so expert 1 cannot go below 1 + 2^-23 and expert 0 at 1.0 cannot reach it.
    let e = format!("{:#}", ids_match_f64(&[0], &[1.0, 1.25], &[0.0, 0.25f64.next_down()]).unwrap_err());
    assert!(e.starts_with("expert 0 is selected over expert 1, which its bound cannot reach: "), "{e}");
    assert!(ids_match_f64(&[0], &[1.0, 1.25], &[0.0, 0.25]).unwrap());
    // fp:bc25bad1b82d: [1, 1 + 2^-23] with bounds 3 x 2^-25 overlap in f64 (up to 1 + 3 x 2^-25
    // against down from 1 + 2^-25), but no f32 lies in the overlap: expert 0 reaches only 1 and
    // expert 1 only down to 1 + 2^-23, so expert 0 cannot win.
    let b = 3.0 * 2f64.powi(-25);
    let e = format!("{:#}", ids_match_f64(&[0], &[1.0, 1.0 + u], &[b, b]).unwrap_err());
    assert!(e.starts_with("expert 0 is selected over expert 1, which its bound cannot reach: "), "{e}");
    // Ends beyond f32::MAX clamp to it: both experts can reach f32::MAX, a tie expert 0 wins.
    let big = f64::from(f32::MAX);
    assert!(ids_match_f64(&[0], &[big, big * 1.5], &[big, big]).unwrap());
}

#[test]
fn first_difference_names_the_field_and_index() {
    let ids: Vec<i32> = (0..8 * 2).map(|i| i * 7 % 13).collect();
    let w: Vec<f32> = (0..16).map(|i| 0.1 * (1 + i % 3) as f32).collect();
    let a = RouteTable::build(&ids, &w, 8, 2, 16, 4).unwrap();
    assert_eq!(a.first_difference(&a.clone()), None);
    let mut b = a.clone();
    b.row_weight[5] = -b.row_weight[5];
    assert_eq!(a.first_difference(&b).as_deref(), Some("row_weight[5]"));
    let mut b = a.clone();
    b.tiles.pop();
    assert_eq!(a.first_difference(&b), Some(format!("tiles[{}]", a.tiles.len() - 1)));
    let mut b = a.clone();
    b.bm = 8;
    assert!(a.first_difference(&b).unwrap().starts_with("shape"));
    // -0 and +0 weights differ bitwise.
    let mut z = a.clone();
    z.row_weight[0] = 0.0;
    let mut nz = z.clone();
    nz.row_weight[0] = -0.0;
    assert_eq!(z.first_difference(&nz).as_deref(), Some("row_weight[0]"));
}

#[test]
fn an_expert_whose_bound_holds_no_f32_fails_the_check_away_from_the_cutoff() {
    // fp:ae19d18adb8d: the f64 routing picks expert 1 and the device picked 0, which expert 0's
    // bound of 2 allows. Expert 2 is far below the cutoff, but f32s near 4 are 2^-21 apart, so
    // -4 - 2^-22 lies halfway between two and a zero bound holds neither: no device logit could
    // meet that bound, so the check refuses it.
    let l64 = [0.0, 1.0, -4.0 - 2f64.powi(-22)];
    let e = format!("{:#}", ids_match_f64(&[0], &l64, &[2.0, 0.25, 0.0]).unwrap_err());
    assert!(e.contains("no f32 logit lies within expert 2's bound"), "{e}");
    // A bound of one f32 step there holds -4 - 2^-21, and the selection passes as a cutoff tie.
    assert!(ids_match_f64(&[0], &l64, &[2.0, 0.25, 2f64.powi(-21)]).unwrap());
}

/// A valid route file of 2 tokens routing 2 experts each, with expert ids `ids`.
fn route_bytes(ids: &[i32; 4]) -> Vec<u8> {
    let mut b = vec![];
    b.extend(2u32.to_le_bytes()); // 2 tokens
    b.extend(2u32.to_le_bytes()); // of 2 experts
    ids.iter().for_each(|i| b.extend(i.to_le_bytes()));
    [0.5f32; 4].iter().for_each(|w| b.extend(w.to_le_bytes()));
    b
}

#[test]
fn the_route_directory_reads_only_the_present_layers_in_order() {
    // A directory this test creates and alone removes (codex-review fp:11df6fa222ea).
    let d = common::dir("route-files");
    for l in [47, 0, 7] {
        std::fs::write(d.join(format!("l{l:02}.bin")), route_bytes(&[0, 1, 2, 3])).unwrap();
    }
    let got: Vec<u32> = read_route_dir(&d, 48, 8, 2).unwrap().into_iter().map(|(l, _)| l).collect();
    assert_eq!(got, [0, 7, 47]);
    assert_eq!(read_route_dir(&d, 8, 8, 2).unwrap().len(), 2);
    std::fs::remove_dir_all(&d).unwrap();
}

#[cfg(unix)]
#[test]
fn a_route_file_lookup_that_fails_is_not_an_absent_layer() {
    // fp:e5c8204401aa: l05.bin is a symlink to itself, so looking it up fails (too many links)
    // rather than finding nothing; it must not leave l00.bin to pass as the whole directory.
    let d = common::dir("route-lookup");
    std::fs::write(d.join("l00.bin"), route_bytes(&[0, 1, 2, 3])).unwrap();
    std::os::unix::fs::symlink("l05.bin", d.join("l05.bin")).unwrap();
    let e = format!("{:#}", read_route_dir(&d, 48, 8, 2).unwrap_err());
    assert!(e.starts_with(&format!("looking up route file {}", d.join("l05.bin").display())), "{e}");
    // fp:2fe53df1e03d: a path that exists but is not a regular file fails too: a named pipe, a
    // directory.
    std::fs::remove_file(d.join("l05.bin")).unwrap();
    mkfifo(&d.join("l05.bin"));
    let e = format!("{:#}", read_route_dir(&d, 48, 8, 2).unwrap_err());
    assert!(e.starts_with(&format!("route file {} exists but is not a regular file", d.join("l05.bin").display())), "{e}");
    std::fs::remove_file(d.join("l05.bin")).unwrap();
    std::fs::create_dir(d.join("l05.bin")).unwrap();
    let e = format!("{:#}", read_route_dir(&d, 48, 8, 2).unwrap_err());
    assert!(e.contains("l05.bin exists but is not a regular file"), "{e}");
    std::fs::remove_dir(d.join("l05.bin")).unwrap();
    // A symlink to nothing is an absent layer, as a missing file is.
    std::os::unix::fs::symlink("nowhere.bin", d.join("l05.bin")).unwrap();
    assert_eq!(read_route_dir(&d, 48, 8, 2).unwrap().len(), 1);
    std::fs::remove_dir_all(&d).unwrap();
}

/// Makes a named pipe at `p` (SAFETY: a NUL-terminated path the calling test owns).
#[cfg(unix)]
fn mkfifo(p: &std::path::Path) {
    let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0, "mkfifo {}", p.display());
}

/// Runs `test` alone in a child copy of this test binary, with `var` set to `dir`, and fails unless
/// it passes. The child changes process-wide limits the other tests must not see.
#[cfg(unix)]
fn run_in_child(test: &str, var: &str, dir: &std::path::Path) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--test-threads=1"])
        .env(var, dir)
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success() && text.contains("1 passed"), "{text}");
}

/// Lowers this process's soft open-file limit to `want`, or to its hard limit if that is lower, and
/// keeps the hard limit it inherited: an unprivileged process cannot raise its hard limit, so a
/// test that asked for more would fail in setup (codex-review fp:72d6a3a1ebf1).
#[cfg(unix)]
fn lower_open_file_limit(want: libc::rlim_t) {
    let mut lim = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: getrlimit writes into the rlimit this passes.
    assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) }, 0, "getrlimit");
    lim.rlim_cur = want.min(lim.rlim_max);
    // SAFETY: a valid rlimit for this process alone, with the hard limit unchanged.
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &lim) }, 0, "setrlimit");
}

/// The environment variable that runs [`a_route_path_that_is_not_a_regular_file_fails_before_any_open`]'s
/// child half.
const ROUTE_NO_FD_CHILD: &str = "SPARKFORGE_ROUTE_NO_FD_CHILD";

#[cfg(unix)]
#[test]
fn a_route_path_that_is_not_a_regular_file_fails_before_any_open() {
    // fp:ef4e1203d884, fp:6863a24d2bc1: a path whose lookup finds a named pipe, a directory or a
    // device fails without being opened. The child takes every free descriptor, so any open fails
    // with "Too many open files"; the lookup needs none, so each path still fails as not a regular
    // file. A regular file, which must be opened, shows the open is the one starved.
    let cases = ["fifo", "dir", "dev"];
    if let Some(d) = std::env::var_os(ROUTE_NO_FD_CHILD) {
        let d = std::path::PathBuf::from(d);
        lower_open_file_limit(64);
        // SAFETY: dup of stderr, which is open; the copies are never closed, so no descriptor is free.
        while unsafe { libc::dup(2) } >= 0 {}
        let reg = d.join("reg").join("l00.bin");
        let e = format!("{:#}", read_routes(&reg, 8).unwrap_err());
        assert!(e.starts_with(&format!("opening route file {}", reg.display())), "{e}");
        for case in cases {
            let p = d.join(case).join("l00.bin");
            let want = format!("route file {} exists but is not a regular file", p.display());
            let one = format!("{:#}", read_routes(&p, 8).unwrap_err());
            assert!(one.starts_with(&want), "{one}");
            let all = format!("{:#}", read_route_dir(&d.join(case), 48, 8, 2).unwrap_err());
            assert!(all.starts_with(&want), "{all}");
        }
        return;
    }
    let d = common::dir("route-no-fd");
    for sub in ["reg", "fifo", "dir", "dev"] {
        std::fs::create_dir(d.join(sub)).unwrap();
    }
    std::fs::write(d.join("reg/l00.bin"), route_bytes(&[0, 1, 2, 3])).unwrap();
    mkfifo(&d.join("fifo/l00.bin"));
    std::fs::create_dir(d.join("dir/l00.bin")).unwrap();
    std::os::unix::fs::symlink("/dev/null", d.join("dev/l00.bin")).unwrap();
    run_in_child("a_route_path_that_is_not_a_regular_file_fails_before_any_open", ROUTE_NO_FD_CHILD, &d);
    // A path that does not exist is not a layer to read.
    let e = format!("{:#}", read_routes(&d.join("reg/l01.bin"), 8).unwrap_err());
    assert!(e.ends_with("l01.bin does not exist"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
}

/// The environment variable that runs [`a_full_route_directory_reads_under_a_low_descriptor_limit`]'s
/// child half.
const ROUTE_FD_CHILD: &str = "SPARKFORGE_ROUTE_FD_CHILD";

#[cfg(unix)]
#[test]
fn a_full_route_directory_reads_under_a_low_descriptor_limit() {
    // fp:f803fa072aec: the read holds one route file open at a time, so 48 layers read with only a
    // few descriptors free. The limit is lowered in a child process (this test binary, running this
    // test alone), so it cannot starve the other tests.
    if let Some(dir) = std::env::var_os(ROUTE_FD_CHILD) {
        let dir = std::path::PathBuf::from(dir);
        // The descriptors open now, plus 8: fewer than the 48 files.
        let open = std::fs::read_dir("/dev/fd").unwrap().count() as libc::rlim_t;
        lower_open_file_limit(open + 8);
        let got: Vec<u32> = read_route_dir(&dir, 48, 8, 2).unwrap().into_iter().map(|(l, _)| l).collect();
        assert_eq!(got, (0..48).collect::<Vec<_>>());
        return;
    }
    let d = common::dir("route-fd");
    for l in 0..48 {
        std::fs::write(d.join(format!("l{l:02}.bin")), route_bytes(&[0, 1, 2, 3])).unwrap();
    }
    run_in_child("a_full_route_directory_reads_under_a_low_descriptor_limit", ROUTE_FD_CHILD, &d);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn the_route_directory_is_read_once_and_later_replacements_do_not_reach_the_routes() {
    // fp:16557e21750a: the table check and the bench share these routes, so a file replaced after
    // the read changes nothing they time.
    let d = common::dir("route-dir");
    let e = format!("{:#}", read_route_dir(&d, 48, 8, 2).unwrap_err());
    assert!(e.ends_with("no route files l00.bin..l47.bin"), "{e}");
    std::fs::write(d.join("l00.bin"), route_bytes(&[0, 1, 2, 3])).unwrap();
    std::fs::write(d.join("l05.bin"), route_bytes(&[4, 5, 6, 7])).unwrap();
    let routes = read_route_dir(&d, 48, 8, 2).unwrap();
    std::fs::write(d.join("l05.bin"), route_bytes(&[7, 6, 5, 4])).unwrap();
    let got: Vec<(u32, Vec<i32>)> = routes.iter().map(|(l, r)| (*l, r.ids.clone())).collect();
    assert_eq!(got, [(0, vec![0, 1, 2, 3]), (5, vec![4, 5, 6, 7])]);
    // Every file is checked against the model's experts per token.
    let e = format!("{:#}", read_route_dir(&d, 48, 8, 10).unwrap_err());
    assert!(e.ends_with("l00.bin: 2 experts per token, but the model routes 10"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
}

// ---- 6.1: the bench's sums and labels, from fixed row times ----

use sparkforge::moe_prefill::{rotation_copies, BenchSums, LayerTimes, OnceTimes, VLLM_ROUTED_BARS};

fn times(layer: u32, routed_ms: f64, table_ms: f64) -> LayerTimes {
    LayerTimes { layer, table_us: table_ms * 1e3, gate_up_us: 12e3, down_us: 7e3, routed_us: routed_ms * 1e3 }
}

const ONCE: OnceTimes = OnceTimes { router_us: 600.0, topk_us: 150.0, shared_us: 1250.0 };

#[test]
fn the_48_layer_sums_charge_router_and_shared_once_per_layer() {
    let layers: Vec<LayerTimes> = (0..48).map(|l| times(l, 20.0 + f64::from(l) / 8.0, 0.25)).collect();
    let s = BenchSums::new(&layers, &ONCE, 48).unwrap();
    // routed: 48 x 20 + (0 + ... + 47) / 8 = 960 + 141 = 1101 ms.
    assert!((s.routed_ms - 1101.0).abs() < 1e-9, "{}", s.routed_ms);
    assert!((s.router_ms - 48.0 * 0.75).abs() < 1e-9 && (s.shared_ms - 48.0 * 1.25).abs() < 1e-9 && (s.routing_ms - 12.0).abs() < 1e-9);
    assert!((s.total_ms - (1101.0 + 36.0 + 12.0 + 60.0)).abs() < 1e-9);
    assert_eq!(s.line(16_384), format!("MoE ms per 16K prefill (48 layers): routed 1101.0 [{VLLM_ROUTED_BARS}], router 36.0 (GEMM + top-k), \
routing 12.0 (route table), shared 60.0 (with x's quantizer for both experts), total 1209.0"));
    assert!(VLLM_ROUTED_BARS.contains("1,766 ms real text (36.8 ms x 48 layers, 14,568 tokens)") && VLLM_ROUTED_BARS.contains("1,366 ms random tokens (16K)"));
}

#[test]
fn a_bench_that_timed_no_layer_has_no_sums() {
    // fp:7a8c23bab7ea: route files gone between the table check and the bench left no layer, and
    // the sums read 0 ms.
    let e = format!("{:#}", BenchSums::new(&[], &ONCE, 48).unwrap_err());
    assert_eq!(e, "the bench timed no layer, so it has no sums");
}

#[test]
fn one_layer_says_the_sums_cover_1_of_48() {
    let s = BenchSums::new(&[times(47, 21.5, 0.3)], &ONCE, 48).unwrap();
    assert_eq!((s.layers, s.of), (1, 48));
    assert!((s.total_ms - (21.5 + 0.75 + 0.3 + 1.25)).abs() < 1e-9);
    assert!(s.line(16_384).starts_with("MoE ms per 16K prefill (the sums cover 1 of 48 layers): routed 21.5 ["), "{}", s.line(16_384));
    assert_eq!(times(47, 21.5, 0.3).line(), "layer 47: routed 21.50 ms (gate_up 12.00, down 7.00), route table 0.300 ms");
}

#[test]
fn rotated_weights_span_three_l2s() {
    let l2 = 24 << 20;
    // The router, 512 x 2560 BF16 (2.6 MB): 29 copies; the shared expert, 5.1 MB of MXFP8: 15; 1 GB: 1.
    assert_eq!(rotation_copies(512 * 2560 * 2, l2), 29);
    let l = layer_plan(16_384);
    let bytes: usize = shared_needs(&l).iter().map(|n| n.bytes).sum();
    assert_eq!((bytes, sparkforge::moe_prefill::shared_rotation(&l, l2)), (5_068_800, 15));
    assert_eq!(rotation_copies(1 << 30, l2), 1);
}

// ---- Task 7.1: `load-weights --check-moe-prefill` (design D10) ----

fn sparkforge(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).args(args).output().unwrap()
}

#[cfg(not(feature = "cuda"))]
#[test]
fn the_moe_prefill_check_is_refused_without_cuda() {
    // `load-weights` exists only in a CUDA build, so the check's flag is refused with it.
    let out = sparkforge(&["load-weights", "/nonexistent", "--check-moe-prefill"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("unrecognized subcommand 'load-weights'"), "{err}");
}

#[cfg(feature = "cuda")]
#[test]
fn load_weights_parses_the_moe_prefill_check() {
    let out = sparkforge(&["load-weights", "--help"]);
    let help = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && help.contains("--check-moe-prefill") && help.contains("--cuda-include"), "{help}");
    // The check needs the weights on the GPU, which --gather-only skips: refused before any file is read.
    let out = sparkforge(&["load-weights", "/nonexistent", "--check-moe-prefill", "--gather-only"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("cannot be used with"), "{err}");
}

#[cfg(feature = "cuda")]
#[test]
fn the_moe_prefill_check_summary_counts_every_token_over_the_bar() {
    use sparkforge::moe_prefill_real::{summarize, TOKENS};
    let tol = 1.0 / 64.0;
    let diffs = [(0, 1e-3), (1, tol), (2, 2e-3), (4, 5e-4), (5, f64::NAN), (6, 3e-3)];
    let gaps = [0.09, 0.12, 0.08, 0.2, 0.1, 0.11];
    let r = summarize(47, &diffs, &gaps, 1);
    // A NaN is the worst token; exactly 1/64 is over the bar, as is the NaN.
    assert_eq!((r.layer, r.worst_token, r.over, r.ties), (47, 5, 2, 1));
    assert!(r.max_diff.is_nan());
    // total_cmp puts the NaN last: sorted 5e-4, 1e-3, 2e-3, 3e-3, 1/64, NaN; the median is the 4th.
    assert_eq!(r.median_diff, 3e-3);
    // The W4A16 gap is information: sorted 0.08, 0.09, 0.1, 0.11, 0.12, 0.2.
    assert_eq!((r.w4a16_median, r.w4a16_max), (0.11, 0.2));
    let line = r.line();
    assert!(line.contains(&format!("6 of {TOKENS} tokens compared (1 with a cutoff tie)")) && line.contains("token 5") && line.contains("2 at or over 1/64")
        && line.contains("plain W4A16 decode: median 1.100e-1, largest 2.000e-1"), "{line}");
    assert!(!r.passed());
    let mut clean = summarize(0, &[(0, 1e-3), (1, 2e-3)], &[0.1, 0.1], 0);
    assert_eq!((clean.worst_token, clean.over, clean.max_diff), (1, 0, 2e-3));
    assert!(clean.passed());
    // The gate·up stage fails a layer on its own, and a NaN step count fails it.
    clean.gu_worst_steps = 3.5;
    assert!(!clean.passed());
    clean.gu_worst_steps = f64::NAN;
    assert!(!clean.passed());
    // So does the atomic output past its bound from the ordered one.
    clean.gu_worst_steps = 1.0;
    clean.atomic_steps = 1.01;
    assert!(!clean.passed());
    clean.atomic_steps = 1.0;
    assert!(clean.passed());
    // codex-review fp:91d9791f254e: every token a cutoff tie compares nothing, which is not a pass.
    let none = summarize(0, &[], &[], TOKENS);
    assert_eq!((none.compared, none.ties), (0, TOKENS));
    assert!(!none.passed());
}

#[cfg(feature = "cuda")]
#[test]
fn the_check_scores_a_token_by_its_largest_value() {
    use sparkforge::moe_prefill_real::rel_diff;
    use sparkforge::reference::f2bf;
    let want: Vec<u16> = [4.0f32, -2.0, 1.0].iter().map(|&v| f2bf(v)).collect();
    let got: Vec<u16> = [4.0f32, -1.5, 1.0].iter().map(|&v| f2bf(v)).collect();
    assert_eq!(rel_diff(&got, &want), 0.125);
    let nan: Vec<u16> = [f32::NAN, -2.0, 1.0].iter().map(|&v| f2bf(v)).collect();
    assert_eq!(rel_diff(&nan, &want), f64::INFINITY);
}

#[test]
fn nvfp4_rounding_matches_the_stored_rows_the_prefill_reads() {
    // The real-weight check feeds decode x and each slot's SiLU·up rounded as the W4A4 prefill
    // rounds them: the stored row's codes x E4M3 scale x input_scale, here checked against
    // `quantize_rows_f32` and `fp4::dequant` (the staged references' reading of a stored row).
    use sparkforge::fp4;
    use sparkforge::moe_prefill::nvfp4_round_bf16;
    use sparkforge::reference::{bf2f, Rng};
    let mut rng = Rng(0x77);
    let (k, input_scale) = (64usize, 3.5807e-3f32);
    let x: Vec<f32> = (0..k).map(|i| rng.unif() * if i < 16 { 0.01 } else { 3.0 }).collect();
    let got = nvfp4_round_bf16(&x, input_scale);
    let stored = fp4::quantize_rows_f32(&x, k, fp4::global_scale(input_scale));
    let (codes, scales) = fp4::unpermute_rows(&stored, k);
    for (j, &g) in got.iter().enumerate() {
        let want = fp4::dequant(&codes, &scales, k, 0, j) * f64::from(input_scale);
        assert!((f64::from(bf2f(g)) - want).abs() <= want.abs() * 2f64.powi(-8), "value {j}: {} against {want}", bf2f(g));
    }
    // Rounding twice changes nothing beyond BF16's own step, and a block of zeros stays zero.
    let again = nvfp4_round_bf16(&got.iter().map(|&v| bf2f(v)).collect::<Vec<_>>(), input_scale);
    assert!(again.iter().zip(&got).all(|(&a, &b)| (bf2f(a) - bf2f(b)).abs() <= bf2f(b).abs() * 2f32.powi(-7)));
    assert!(nvfp4_round_bf16(&[0.0; 16], input_scale).iter().all(|&v| v == 0));
}

#[test]
fn the_intermediate_stage_scores_flips_in_steps_and_a_shuffled_row_fails() {
    use sparkforge::fp4;
    use sparkforge::moe_prefill::{inter_stage, INTER_STEPS};
    use sparkforge::reference::{f2bf, Rng};
    let mut rng = Rng(0x1777);
    let (n, is) = (640usize, 7.301e-3f32);
    let act: Vec<u16> = (0..n).map(|_| f2bf(rng.unif() * 0.5)).collect();
    let act_f: Vec<f32> = act.iter().map(|&v| sparkforge::reference::bf2f(v)).collect();
    let stored = fp4::quantize_rows_f32(&act_f, n, fp4::global_scale(is));
    // The prefill's row is decode's activation rounded: no flips, within half a step plus a little.
    let same = inter_stage(&stored, &act, is).unwrap();
    assert_eq!(same.flips, 0);
    assert!(same.worst_steps <= 1.0 + 1e-9, "{}", same.worst_steps);
    // One code moved one step (the low nibble of stored byte 0 is value 0): one flip, within the bound.
    let mut flipped = stored.clone();
    let c = flipped[0] & 7;
    flipped[0] = (flipped[0] & 0xf8) | if c < 7 { c + 1 } else { c - 1 };
    let one = inter_stage(&flipped, &act, is).unwrap();
    assert_eq!(one.flips, 1);
    assert!(one.worst_steps <= INTER_STEPS, "{}", one.worst_steps);
    // Another token's row in this slot (a wrong row from the route table) is far outside it.
    let other: Vec<f32> = (0..n).map(|_| rng.unif() * 0.5).collect();
    let wrong = fp4::quantize_rows_f32(&other, n, fp4::global_scale(is));
    let bad = inter_stage(&wrong, &act, is).unwrap();
    assert!(bad.worst_steps > INTER_STEPS && bad.flips > n / 2, "{} {}", bad.worst_steps, bad.flips);
    assert!(inter_stage(&stored[1..], &act, is).is_err());
}

#[test]
fn the_atomic_output_is_scored_in_half_steps_at_a_bound_on_every_running_sum() {
    use sparkforge::moe_prefill::atomic_steps;
    use sparkforge::reference::f2bf;
    // Two rows of 3.0 on a seed of 2.0: the ordered output is 8.0, M = |seed| + sum |row| = 8.0, and
    // U = (1 + 2^-8)^3 M is in [8, 16), whose BF16 half step is 2^(3-8) = 1/32. Both rows are exact
    // in BF16, so the bound is 3/32 plus the f32 sum's 2 * 2^-24 * U.
    let rows: [&[f32]; 2] = [&[3.0], &[3.0]];
    let (seed, ordered) = ([f2bf(2.0)], [f2bf(8.0)]);
    let allow = 3.0 / 32.0 + 2.0 * 2f64.powi(-24) * 8.0 * (1.0 + 2f64.powi(-8)).powi(3);
    assert_eq!(atomic_steps(&seed, &ordered, &ordered, &rows), 0.0);
    assert!((atomic_steps(&seed, &ordered, &[f2bf(8.0625)], &rows) - 0.0625 / allow).abs() < 1e-12);
    assert!(atomic_steps(&seed, &ordered, &[f2bf(8.125)], &rows) > 1.0);
    assert_eq!(atomic_steps(&seed, &ordered, &[f2bf(f32::NAN)], &rows), f64::INFINITY);
    // Two columns: each is held to its own bound, and the result is the worse one.
    let rows2: [&[f32]; 2] = [&[3.0, 0.5], &[3.0, 0.5]];
    // Column 1 sums to 1 (H = 2^-8, bound 3/256): 2^-7 passes there, and 2^-6 fails, though both are
    // under column 0's bound of 3/32.
    let r = atomic_steps(&[f2bf(2.0), f2bf(0.0)], &[f2bf(8.0), f2bf(1.0)], &[f2bf(8.0), f2bf(1.0078125)], &rows2);
    assert!(r > 0.6 && r < 0.7, "{r}");
    let r = atomic_steps(&[f2bf(2.0), f2bf(0.0)], &[f2bf(8.0), f2bf(1.0)], &[f2bf(8.0), f2bf(1.015625)], &rows2);
    assert!(r > 1.0, "a 2^-6 error at a sum of 1 is over its own bound, {r}");
}

#[test]
fn the_atomic_bound_takes_the_real_seed_not_one_inferred_below_a_power_of_two() {
    // codex-review fp:fbf452fceaf6: a zero seed and rows of 1023/1024 then nine zeros, ordered output
    // 1. M = 1023/1024 and U = (1 + 2^-8)^11 M is in [1, 2): H = 2^-8. One nonzero row, which rounds
    // to 1 in BF16 (an error of 1/1024): the bound is 2 H + 1/1024 + 10 * 2^-24 * U, about 2.25/256,
    // and an atomic output of 1.03125 (8/256 away) fails.
    use sparkforge::moe_prefill::atomic_steps;
    use sparkforge::reference::f2bf;
    let mut v: Vec<Vec<f32>> = vec![vec![1023.0 / 1024.0]];
    v.extend((0..9).map(|_| vec![0.0]));
    let rows: Vec<&[f32]> = v.iter().map(|r| r.as_slice()).collect();
    let u = (1.0 + 2f64.powi(-8)).powi(11) * 1023.0 / 1024.0;
    let allow = 2.0 / 256.0 + 1.0 / 1024.0 + 10.0 * 2f64.powi(-24) * u;
    let r = atomic_steps(&[f2bf(0.0)], &[f2bf(1.0)], &[f2bf(1.03125)], &rows);
    assert!((r - (1.0 / 32.0) / allow).abs() < 1e-12 && r > 1.0, "{r}");
}

#[test]
fn the_atomic_bound_holds_when_running_sums_cross_a_power_of_two_above_the_exact_sum() {
    // codex-review fp:a9d3a2c36843: a seed of 1.9453125, then seven rows of 33/8192 and three of
    // 66/8192, added in that order. The exact sum 1.99768... rounds to 2 in ordered mode. Each of the
    // first seven BF16 adds rounds up to 2, after which the spacing is 2^-6, and the last three round
    // up to 2.046875: 12/256 away. The old bound took its step at M < 2 (11/256) and failed it; the
    // step taken at U = (1 + 2^-8)^11 M >= 2 is 2^-7, so the bound is 11 * 2^-7 = 22/256.
    use sparkforge::moe_prefill::atomic_steps;
    use sparkforge::reference::{bf2f, f2bf};
    let mut v: Vec<f32> = vec![33.0 / 8192.0; 7];
    v.extend([66.0 / 8192.0; 3]);
    let seed = f2bf(1.9453125);
    let atomic = v.iter().fold(seed, |s, &r| f2bf(bf2f(s) + bf2f(f2bf(r))));
    let ordered = f2bf(bf2f(seed) + v.iter().sum::<f32>());
    assert_eq!((bf2f(ordered), bf2f(atomic)), (2.0, 2.046875), "the device's add order, replayed");
    let rows: Vec<[f32; 1]> = v.iter().map(|&r| [r]).collect();
    let rows: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
    let r = atomic_steps(&[seed], &[ordered], &[atomic], &rows);
    let allow = 22.0 / 256.0 + 10.0 * 2f64.powi(-24) * (1.0 + 2f64.powi(-8)).powi(11) * (1.9453125 + 429.0 / 8192.0);
    assert!((r - (12.0 / 256.0) / allow).abs() < 1e-12 && r <= 1.0, "{r}");
}

#[test]
fn the_atomic_bound_takes_bf16s_subnormal_spacing_below_the_smallest_normal() {
    // codex-review fp:917970487377: a zero seed, four rows of 2^-134 and six zero rows. The ordered
    // f32 sum 2^-132 rounds to itself; each atomic add rounds 2^-134, exactly half BF16's subnormal
    // spacing 2^-133, to 0 (to even), so the atomic output is 0. The half step is floored at 2^-134
    // (the exponent at -126), not 2^-140: no row is nonzero in BF16, and the rows' own rounding
    // (4 x 2^-134) is counted, so the bound is 5 x 2^-134 and the difference 4 x 2^-134 passes.
    use sparkforge::moe_prefill::atomic_steps;
    use sparkforge::reference::{bf2f, f2bf};
    // From the bits: `2f32.powi(-134)` is 0 (2^134 overflows f32 before the reciprocal).
    let r = f32::from_bits(1 << 15);
    assert_eq!(f64::from(r), 2f64.powi(-134));
    assert_eq!(f2bf(r), 0, "half the smallest subnormal rounds to even, 0");
    let mut v: Vec<[f32; 1]> = vec![[r]; 4];
    v.extend([[0.0]; 6]);
    let rows: Vec<&[f32]> = v.iter().map(|r| r.as_slice()).collect();
    let ordered = f2bf(4.0 * r);
    assert_eq!(f64::from(bf2f(ordered)), 2f64.powi(-132));
    let ratio = atomic_steps(&[0], &[ordered], &[0], &rows);
    assert!((ratio - 0.8).abs() < 1e-6, "{ratio}");
    // Two subnormal steps further off fails.
    assert!(atomic_steps(&[0], &[f2bf(8.0 * r)], &[0], &rows) > 1.0);
}

#[test]
fn a_tile_launches_the_threads_and_shared_memory_its_pinned_fields_make() {
    // codex-review fp:e920ba112dff: the launch derives both from BM, BN, BK, stages and the warp
    // width (which the compiled source pins), so they must equal what the planner stored, on every
    // tile it plans.
    for tokens in [2048, 16_384] {
        let p = plan_at(&raw(), tokens, &GB10);
        let l = p.moe_layer_prefill.as_ref().unwrap();
        for t in p.gemm.iter().chain([&l.router]) {
            assert_eq!((t.threads(), t.smem()), (t.warps * 32, t.smem_bytes), "{}", t.linear);
        }
    }
    // A plan changed after the engine was built is refused, whichever field changed.
    let (l0, g) = plans(16_384);
    let f = fakes(&g);
    let x = experts(&g, &f);
    let mut l = l0.clone();
    l.router.smem_bytes = 0;
    let e = format!("{:#}", check_layer(&l, &g, &x, 16_384, Combine::Atomic, &bind_layer(&l, &g, 16_384)).unwrap_err());
    assert!(e.contains(&format!("the router GEMM tile stores {} warps and 0 bytes of shared memory; its BM, BN, BK, stages and warp width make {} and {}",
        l0.router.warps, l0.router.warps, l0.router.smem_bytes)), "{e}");
    let mut l = l0.clone();
    l.shared_down.warps += 1;
    assert!(check_shared_plan(&l, &l0.shared_gate_up, &l0.shared_down).is_err());
}

#[test]
fn a_chunk_over_the_grid_height_gets_no_layer_plan_and_a_call_over_it_is_refused() {
    // codex-review fp:d2f0092d5750: the shared silu_mul runs one token per grid row, so 65,535 tokens
    // is the largest chunk. The planner refuses 65,536 with a note.
    let p = plan_at(&raw(), 65_536, &GB10);
    assert!(p.moe_prefill.is_some() && p.moe_layer_prefill.is_none());
    assert!(p.notes.iter().any(|n| n.contains("a 65536-token chunk is over CUDA's grid height of 65535, one token per row of the shared silu_mul")), "{:?}", p.notes);
    let (l, g) = plans(65_535);
    let f = fakes(&g);
    let x = experts(&g, &f);
    check_layer(&l, &g, &x, 65_535, Combine::Atomic, &bind_layer(&l, &g, 65_535)).unwrap();
    // Only the shared expert's separate steps launch silu_mul. A plan stretched past the limit is refused
    // before they launch, naming the kernel.
    check_shared_steps(&l, 65_535, 65_535 * 2560, 5120).unwrap();
    let mut l = l;
    l.tokens = 65_536;
    let e = format!("{:#}", check_shared_steps(&l, 65_536, 65_536 * 2560, 5120).unwrap_err());
    assert_eq!(e, "65536 tokens launch silu_mul over CUDA's grid height of 65535");
}

#[test]
fn the_separate_steps_refuse_a_chunk_x_or_gate_that_is_not_the_plans() {
    let (l, _) = plans(4096);
    let e = |t, x, gate| format!("{:#}", check_shared_steps(&l, t, x, gate).unwrap_err());
    check_shared_steps(&l, 4096, 4096 * 2560, 5120).unwrap();
    assert_eq!(e(0, 2560, 5120), "the shared expert's steps take 1 to 4096 tokens, not 0");
    assert_eq!(e(4097, 4097 * 2560, 5120), "the shared expert's steps take 1 to 4096 tokens, not 4097");
    assert_eq!(e(2, 5119, 5120), "x holds 5119 values; 2 rows of 2560 need 5120");
    assert_eq!(e(2, 5120, 5118), "the shared gate holds 5118 B; 2560 BF16 is 5120 B");
}

#[test]
fn a_layer_plan_whose_shared_width_disagrees_with_its_gemm_tiles_is_refused() {
    // codex-review fp:5dded52454a4: the shared width changed without the tiles; the buffers are
    // bound for the changed width, so only the tile check can catch it.
    let (mut l, g) = plans(16_384);
    let f = fakes(&g);
    let x = experts(&g, &f);
    l.shared_inter = 512;
    let e = format!("{:#}", check_layer(&l, &g, &x, 16_384, Combine::Atomic, &bind_layer(&l, &g, 16_384)).unwrap_err());
    assert_eq!(e, format!("{EXPERTS}: the shared gate_up GEMM tile is N = 1280, K = 2560; the layer's dimensions make it N = 1024, K = 2560"));
    let (mut l, _) = plans(16_384);
    l.router.k = 2048;
    let e = format!("{:#}", check_layer(&l, &g, &x, 16_384, Combine::Atomic, &bind_layer(&l, &g, 16_384)).unwrap_err());
    assert!(e.contains("the router GEMM tile is N = 512, K = 2048"), "{e}");
}

#[test]
fn the_compiled_silu_mul_must_have_the_shared_width() {
    use sparkforge::moe_prefill::check_layer_compiled;
    let p = plan_at(&raw(), 16_384, &GB10);
    let (l, g) = (p.moe_layer_prefill.clone().unwrap(), p.moe_prefill.clone().unwrap());
    let src = sparkforge::codegen::generate(&p).files.into_iter().find(|(n, _)| n == "model.cu").unwrap().1;
    check_layer_compiled(&src, &l, g.bm).unwrap();
    let at = "namespace silu_ns { constexpr int INTER = 640; ";
    assert_eq!(src.matches(at).count(), 1);
    let other = src.replace(at, "namespace silu_ns { constexpr int INTER = 512; ");
    let e = format!("{:#}", check_layer_compiled(&other, &l, g.bm).unwrap_err());
    assert!(e.contains("silu_mul was not generated for the shared expert's width 640"), "{e}");
}

#[test]
fn the_silu_mul_width_is_read_from_the_generated_kernel() {
    // SHA-1343: the prefill layer generates `silu_mul` at the shared expert's width, which need not be
    // the routed one that `verify` used to assume. Its grid has one row per token.
    use sparkforge::codegen::{generate, silu_mul_inter};
    let mut v = raw();
    v["text_config"]["shared_expert_intermediate_size"] = json!(1280);
    let p = plan_at(&v, 2048, &GB10);
    assert_eq!((p.moe_layer_prefill.as_ref().unwrap().shared_inter, p.model.moe.as_ref().unwrap().expert_intermediate), (1280, 640));
    let g = generate(&p);
    assert_eq!(silu_mul_inter(&g.files[0].1), Some(1280));
    assert_eq!(g.kernels.iter().find(|k| k.entry == "silu_mul").unwrap().grid, [1, 2048, 1]);
    // No kernel, or two of them, state no one width.
    assert_eq!(silu_mul_inter("void other() {}"), None);
    assert_eq!(silu_mul_inter(&g.files[0].1.repeat(2)), None);
}

#[test]
fn a_reused_route_table_must_match_the_plans_shape_and_hold_the_chunk() {
    // codex-review fp:481d3ccd71ca and fp:a0783ac4b4bf.
    use sparkforge::moe_prefill::{check_route_reuse, max_tiles, RouteShape};
    let (l, g) = plans(16_384);
    let shape = RouteShape { tokens: 4096, k: l.topk, bm: g.bm, experts: l.experts };
    let (rows, tiles) = (16_384 * 10, max_tiles(16_384, 10, 512, g.bm) as usize);
    check_route_reuse(shape, rows, tiles, &l, &g, 16_384).unwrap();
    // Built under a plan with 64-row M-tiles: refused even though its buffers are large enough.
    let other = RouteShape { bm: 64, ..shape };
    let e = format!("{:#}", check_route_reuse(other, rows, 2 * tiles, &l, &g, 4096).unwrap_err());
    assert_eq!(e, format!("the route table was made for k = 10, BM = 64, 512 experts; this plan is k = 10, BM = {}, 512 experts", g.bm));
    // A table for one token, reused for 4,096: refused naming both sizes.
    let one = max_tiles(1, 10, 512, g.bm) as usize;
    let e = format!("{:#}", check_route_reuse(shape, 10, one, &l, &g, 4096).unwrap_err());
    assert_eq!(e, format!("the route table's buffers hold 10 rows and {one} M-tiles; 4096 tokens need 40960 and {}", max_tiles(4096, 10, 512, g.bm)));
}

// ---- codex-review fp:247f27d74360: the routed intermediate, from x alone ----

#[test]
fn the_routed_check_rebuilds_the_intermediate_from_x_and_catches_one_that_never_ran() {
    use sparkforge::fp4::{self, quantize_rows, quantize_rows_f32};
    use sparkforge::moe_prefill::{routed_check, RouteTable, Synthetic};
    let (e, h, i, k, t) = (8usize, 256usize, 128usize, 2usize, 16usize);
    let mut rng = sparkforge::reference::Rng(0x777);
    let sample = rng.bf16(64 * h);
    let s = Synthetic::generate(e, h, i, &sample, 5).unwrap();
    let bank = s.bank();
    let x = rng.bf16(t * h);
    let ids: Vec<i32> = (0..t).flat_map(|tok| [(tok % e) as i32, ((tok + 3) % e) as i32]).collect();
    let weights = vec![0.5f32; t * k];
    let table = RouteTable::build(&ids, &weights, t as u32, k as u32, e as u32, 64).unwrap();
    let row_expert = table.row_expert().unwrap();
    let (qh, all) = (fp4::quant_row_bytes(h), (0..i).collect::<Vec<_>>());
    // What the device stores: x quantized at the layer's gate/up input scale, then each sorted row's
    // SiLU(gate) x up quantized at its expert's down input scale.
    let inter_of = |x: &[u16]| -> Vec<u8> {
        let q = quantize_rows(x, h, fp4::global_scale(s.input_scale[0]));
        (0..table.rows()).flat_map(|r| {
            let (tok, ex) = (table.row_token[r] as usize, row_expert[r] as usize);
            let v: Vec<f32> = bank.gate_up(&q[tok * qh..][..qh], ex, &all).unwrap().iter().map(|&v| v as f32).collect();
            quantize_rows_f32(&v, i, fp4::global_scale(s.input_scale[ex * 3 + 2]))
        }).collect()
    };
    let q = quantize_rows(&x, h, fp4::global_scale(s.input_scale[0]));
    let inter = inter_of(&x);
    let (tokens, cols) = ([1usize, 9], [0usize, 17, 64, 127]);
    let good = routed_check(&bank, &x, s.input_scale[0], &table, &q, &inter, &tokens, &cols).unwrap();
    assert_eq!((good.quant_bad, good.gate_up_err, good.rows), (0, 0.0, tokens.len() * k + table.rows()));
    // A gate_up that never ran: a zeroed intermediate, or the poison bytes left in place.
    for stale in [vec![0u8; inter.len()], vec![0xffu8; inter.len()]] {
        let r = routed_check(&bank, &x, s.input_scale[0], &table, &q, &stale, &tokens, &cols).unwrap();
        assert!(r.gate_up_err > 1.0 / 64.0, "{r:?}");
    }
    // An intermediate computed from another x, and a quantized x one byte off.
    let other = inter_of(&rng.bf16(t * h));
    assert!(routed_check(&bank, &x, s.input_scale[0], &table, &q, &other, &tokens, &cols).unwrap().gate_up_err > 1.0 / 64.0);
    let mut q1 = q.clone();
    q1[5] ^= 0x10;
    assert_eq!(routed_check(&bank, &x, s.input_scale[0], &table, &q1, &inter, &tokens, &cols).unwrap().quant_bad, 1);
}

// ---- codex-review cycle 4 ----

#[test]
fn an_inflated_block_scale_over_zero_codes_fails_the_intermediate_stage() {
    // fp:b3a8c345f9c6: 640 decode activations of 1.0 at input scale 1.0, and a stored row of zero
    // codes under the finite scale 448 in every block. Its values are all 0, 1/448 steps from 1.0,
    // under the 3-step bar; the scale bound catches every block.
    use sparkforge::fp4::{quant_row_bytes, unpermute_rows};
    use sparkforge::moe_prefill::{inter_stage, scale_fits, E4M3_MAX, INTER_STEPS};
    use sparkforge::reference::f2bf;
    let n = 640;
    let act = vec![f2bf(1.0); n];
    // A stored row: n/2 code bytes, then n/16 block scales, then the pad.
    let mut row = vec![0u8; quant_row_bytes(n)];
    row[n / 2..n / 2 + n / 16].fill(E4M3_MAX);
    let (codes, scales) = unpermute_rows(&row, n);
    assert!(codes.iter().all(|&c| c == 0) && scales == vec![E4M3_MAX; n / 16]);
    let stage = inter_stage(&row, &act, 1.0).unwrap();
    assert!((stage.worst_steps - 1.0 / 448.0).abs() < 1e-12 && stage.worst_steps <= INTER_STEPS, "the steps alone pass it: {}", stage.worst_steps);
    assert_eq!(stage.bad_scales, n / 16);
    // The bound: a saturated scale fits a block whose values reach its range, not one of 1.0.
    assert!(!scale_fits(E4M3_MAX, 1.0, 1.0) && scale_fits(E4M3_MAX, 448.0 * 6.0, 1.0));
    assert!(!scale_fits(0x7f, 1e9, 1.0), "a NaN byte never fits");
}

#[test]
fn zero_codes_under_a_scale_no_quantizer_pairs_with_them_fail_the_intermediate_stage() {
    // fp:150deb030315: a block of ones at input scale 1.0 stored as zero codes under the scale 0.5.
    // Each value is 2 steps from decode's, under the 3-step bar, and 0.5 fits a block of ones; but
    // the quantizer codes a block's largest value near 6 under any normal scale, never 0.
    use sparkforge::fp4::{e4m3, e4m3_encode, quant_row_bytes};
    use sparkforge::moe_prefill::{inter_stage, min_top_code, scale_fits, E4M3_MAX};
    use sparkforge::reference::f2bf;
    let n = 16;
    let act = vec![f2bf(1.0); n];
    let half = e4m3_encode(0.5);
    assert_eq!(e4m3(half), 0.5);
    assert!(scale_fits(half, 1.0, 1.0), "the scale alone passes");
    let mut row = vec![0u8; quant_row_bytes(n)];
    row[n / 2] = half;
    let stage = inter_stage(&row, &act, 1.0).unwrap();
    assert_eq!(stage.worst_steps, 2.0);
    assert_eq!(stage.bad_scales, 1);
    // Every normal scale needs the top code 6 (magnitude code 7); zero codes need scale byte 0.
    assert!((8..=E4M3_MAX).all(|b| min_top_code(b) == 7), "{:?}", (1..8).map(min_top_code).collect::<Vec<_>>());
    assert_eq!((min_top_code(0), min_top_code(0x7f), min_top_code(0x80)), (0, 0, 0));
    // The subnormal scales: 2^-9 is reached from y just over 2^-10 (code 3, magnitude 5).
    assert_eq!(min_top_code(1), 5);
}

#[test]
fn nonzero_codes_under_scale_byte_zero_fail_the_intermediate_stage() {
    // fp:c1a8b5550875: 16 zero activations stored as codes 0x77 (6 in every value) under scale 0.
    // Every value dequantizes to 0, no steps from decode's; but the quantizer writes scale 0 only
    // with zero codes.
    use sparkforge::fp4::quant_row_bytes;
    use sparkforge::moe_prefill::inter_stage;
    use sparkforge::reference::f2bf;
    let n = 16;
    let act = vec![f2bf(0.0); n];
    let mut row = vec![0u8; quant_row_bytes(n)];
    row[..n / 2].fill(0x77);
    let stage = inter_stage(&row, &act, 1.0).unwrap();
    assert_eq!((stage.worst_steps, stage.bad_scales), (0.0, 1));
    // The quantizer's own row for zeros: zero codes under scale 0 pass. Sign bits alone (negative
    // zero) carry no magnitude, so they pass too.
    let zero = vec![0u8; quant_row_bytes(n)];
    assert_eq!(inter_stage(&zero, &act, 1.0).unwrap().bad_scales, 0);
    let mut signs = zero.clone();
    signs[..n / 2].fill(0x88);
    assert_eq!(inter_stage(&signs, &act, 1.0).unwrap().bad_scales, 0);
}

#[test]
fn a_quantizer_within_the_bar_never_trips_the_scale_bound() {
    // Random activation blocks spanning normal and subnormal scales; the stored row quantizes the
    // decode block moved by up to one step per value (more than the real check's 1.04), and the
    // decode block alone (no move). No block's scale may fail.
    use sparkforge::fp4::{e4m3, quantize_rows_f32, unpermute_rows};
    use sparkforge::moe_prefill::{inter_stage, scale_fits};
    use sparkforge::reference::{bf2f, f2bf, Rng};
    let mut rng = Rng(0x5ca1e);
    let n = 64;
    let mut checked = 0;
    for trial in 0..4000 {
        let mag = 2f64.powi(-14 + (trial % 24) as i32);
        let d: Vec<f32> = (0..n).map(|_| bf2f(f2bf(((rng.next_u64() % 2001) as f64 / 1000.0 - 1.0) as f32 * mag as f32))).collect();
        let is = [1.0f32, 0.0123, 3.5][trial % 3];
        let base = quantize_rows_f32(&d, n, 1.0 / is);
        let (_, sc) = unpermute_rows(&base, n);
        let moved: Vec<f32> = d.iter().enumerate().map(|(j, &v)| {
            let step = (e4m3(sc[j / 16]).max(2f64.powi(-9)) * f64::from(is)) as f32;
            v + step * (((rng.next_u64() % 2001) as f32 / 1000.0) - 1.0)
        }).collect();
        for stored in [base.clone(), quantize_rows_f32(&moved, n, 1.0 / is)] {
            let act: Vec<u16> = d.iter().map(|&v| f2bf(v)).collect();
            let st = inter_stage(&stored, &act, is).unwrap();
            if st.worst_steps <= sparkforge::moe_prefill::INTER_STEPS {
                assert_eq!(st.bad_scales, 0, "trial {trial}, scale {is}, magnitude {mag:e}");
                checked += 1;
            }
        }
        let _ = scale_fits;
    }
    assert!(checked > 7000, "{checked}");
}

#[test]
fn a_nan_top_k_weight_fails_naming_its_slot() {
    // fp:74fe8ee1835c: f64::max drops a NaN, so the weight check passed one.
    use sparkforge::moe_prefill::weight_error;
    assert_eq!(weight_error(&[0.5, 0.25], &[0.5, 0.25]), Ok(0.0));
    assert_eq!(weight_error(&[0.5, f32::NAN, 0.25], &[0.5, 0.25, 0.25]), Err(1));
    assert_eq!(weight_error(&[f32::INFINITY], &[0.5]), Err(0));
    assert!((weight_error(&[0.5, 0.26], &[0.5, 0.25]).unwrap() - 0.01).abs() < 1e-7);
}

#[test]
fn a_zero_route_block_is_refused_without_a_panic() {
    // fp:3b05719aabaf: the scratch sizes and the table's checks divide by it.
    let (mut l, g) = plans(16_384);
    let f = fakes(&g);
    let x = experts(&g, &f);
    l.route_block = 0;
    let e = format!("{:#}", check_layer(&l, &g, &x, 16_384, Combine::Atomic, &bind_layer(&plans(16_384).0, &g, 16_384)).unwrap_err());
    assert!(e.contains("the layer plan's route block is 0 tokens"), "{e}");
    let e = format!("{:#}", check_table_build(&l, 16_384, 1 << 20, 1 << 20, 1 << 24).unwrap_err());
    assert!(e.contains("the layer plan's route block is 0 tokens"), "{e}");
}

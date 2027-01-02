//! Qwen3.8 Flash Next (`qwen4_exp`): parsing, planning and the decode byte budget.
//!
//! `configs/qwen3.8-flash-next-nvfp4.json` is the checkpoint's config.json verbatim, from
//! `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` at revision 6909a5bed089a48fa07e956d3915af2537de9368.
//! The byte figures below come from summing that revision's safetensors headers (Linear plan
//! "Qwen3.8 Flash Next engine plan (2026-11-20)", research section 2.2).
use serde_json::{json, Value};
use sparkforge::config::{LayerKind, ModelSpec, WeightFormat};
use sparkforge::{codegen, plan, target::GB10};

mod common;

const CFG: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(CFG).unwrap()).unwrap()
}

fn spec_of(v: &Value) -> anyhow::Result<ModelSpec> {
    ModelSpec::from_json(&v.to_string(), None)
}

fn plan_of(s: &ModelSpec) -> plan::Plan {
    plan::build(s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None })
}

/// The quantized_layers entries a plan reports as unused.
fn unused_entries(p: &plan::Plan) -> Vec<String> {
    p.notes.iter().find_map(|n| n.split_once("not used by the plan (no module of this model at that path): "))
        .map_or(vec![], |(_, list)| list.split(", ").map(str::to_owned).collect())
}

fn close(got: f64, want: f64, tol: f64) -> bool {
    (got - want).abs() <= tol * want
}

#[test]
fn flash_next_config_parses_into_a_hybrid_spec() {
    let s = spec_of(&raw()).unwrap();
    let h = s.hybrid.as_ref().expect("qwen4_exp is hybrid");
    assert_eq!((s.layers, s.hidden, s.heads, s.kv_heads, s.head_dim, s.vocab), (48, 2560, 24, 2, 256, 248_320));
    assert_eq!((h.count(LayerKind::LinearAttention), h.count(LayerKind::FullAttention)), (36, 12));
    for (i, k) in h.schedule.iter().enumerate() {
        assert_eq!(*k == LayerKind::FullAttention, i % 4 == 3, "layer {i}");
    }
    assert_eq!((h.gdn.qkv_dim(), h.gdn.value_dim(), h.gdn.state_bytes()), (10_240, 6144, 48 * 128 * 128 * 4));
    assert_eq!((h.qsa.selected_positions(), h.qsa.index_qk_dim()), (2051, 640));
    assert_eq!((h.hc.streams, h.hc.lowrank, h.hc_mixers()), (4, 320, 97));
    assert_eq!((h.ple.heads(), h.ple.head_dim(), h.ple.table_rows(), h.ple.layer_ids.clone()), (16, 160, 320_000_000, vec![2]));
    assert_eq!((h.mrope.sections.clone(), h.mrope.interleaved, h.mtp_layers), (vec![11, 11, 10], true, 1));
    assert_eq!((s.rope_theta, s.max_pos, s.tie_embeddings), (1e7, 262_144, false));
    let e = s.moe.as_ref().unwrap();
    assert_eq!((e.num_experts, e.experts_per_tok, e.expert_intermediate, e.shared_intermediate), (512, 10, 640, 640));
    // MIXED_PRECISION: everything unlisted is BF16; the map holds 435 modules in three schemes.
    assert_eq!((s.weights, s.formats.modules.len()), (WeightFormat::Bf16, 435));
    assert_eq!(s.formats.get("model.language_model.layers.0.mlp.experts"), Some(WeightFormat::Nvfp4));
    assert_eq!(s.formats.get("model.language_model.layers.0.linear_attn.in_proj_qkv"), Some(WeightFormat::Mxfp8));
    assert_eq!(s.formats.get("mtp.layers.0.mlp.experts"), Some(WeightFormat::Nvfp4WeightOnly));
    assert!(!s.qk_norm && !s.qkv_bias, "dense-path flags stay off; the sparse-attention norm is part of the hybrid plan");
}

#[test]
fn flash_next_decode_bytes_match_the_checkpoint_headers() {
    let p = plan_of(&spec_of(&raw()).unwrap());
    // Context-free decode bytes per token from the safetensors headers: 7,338 MB.
    let free = p.budget.decode_bytes_per_token_ctx_free_gb.unwrap();
    assert!(close(free, 7.338, 0.01), "{free}");
    // At 32K: plus FP8 KV for the 2,048 selected positions (512 groups of 4; no trailing tokens, and
    // the 3 padding entries read nothing) and the scan of the bf16 indexer keys (8,192 groups of
    // 128 x 2 bytes), in 12 layers.
    let ctx_mb = (p.budget.decode_bytes_per_token_gb - free) * 1e3;
    assert!(close(ctx_mb, 2048.0 * 1024.0 * 12.0 / 1e6 + 8192.0 * 256.0 * 12.0 / 1e6, 1e-9), "{ctx_mb}");
    // Per-group figures from the headers, in MB per token.
    let g = plan::bytes_by_group(&p);
    let mb = |name: &str| g.iter().find(|(k, _)| *k == name).map(|(_, b)| b / 1e6).unwrap();
    for (name, want, tol) in [("gdn_projections", 2153.0, 0.01), ("routed_experts", 1327.0, 0.01), ("hyperconnection", 1283.0, 0.01),
        ("lm_head", 1271.0, 0.01), ("qsa_projections", 637.0, 0.01), ("shared_experts", 244.0, 0.01), ("routers", 126.0, 0.01),
        ("ple", 66.0, 0.02), ("gdn_state", 231.0, 0.02)] {
        assert!(close(mb(name), want, tol), "{name}: {} MB, headers {want} MB", mb(name));
    }
    // Resident text weights with the PLE table: 105.4 GB from the headers.
    assert!(close(p.budget.weight_gib * (1u64 << 30) as f64 / 1e9, 105.4, 0.01), "{}", p.budget.weight_gib);
    assert!(p.budget.fits);
}

#[test]
fn flash_next_plans_one_op_per_distinct_kernel() {
    let p = plan_of(&spec_of(&raw()).unwrap());
    let names: std::collections::BTreeSet<&str> = p.ops.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names.len(), p.ops.len(), "op names are unique");
    assert!((20..=40).contains(&p.ops.len()), "about 25 distinct kernels, not one per layer: {}", p.ops.len());
    let op = |n: &str| p.ops.iter().find(|o| o.name == n).unwrap_or_else(|| panic!("missing op {n}"));
    // The projections that share an input are one GEMV over their stacked rows: GDN q/k/v, z, a, b
    // (10240 + 6144 + 48 + 48) and sparse-attention q (with its gate), k, v, indexer (12288 + 512 +
    // 512 + 640).
    assert_eq!((op("gdn_in_proj").per_token, op("gdn_in_proj").format, op("gdn_in_proj").shape.as_str()), (36, Some(WeightFormat::Mxfp8), "N=16480 K=2560"));
    assert_eq!((op("qsa_in_proj").per_token, op("qsa_in_proj").shape.as_str()), (12, "N=13952 K=2560"));
    for n in ["gdn_in_proj_qkv", "gdn_in_proj_z", "gdn_in_proj_a", "gdn_in_proj_b", "qsa_q_proj", "qsa_k_proj", "qsa_v_proj", "qsa_index_qk_proj"] {
        assert!(p.ops.iter().all(|o| o.name != n), "{n} is fused");
    }
    // Fusing changes no byte: the fused classes read exactly what their members did.
    let mb = |n: &str| op(n).bytes_per_token / 1e6;
    // The conv1d runs in gdn_in_proj's epilogue: its op class adds the conv state read and written
    // (10240 x 3 BF16) and the conv weights (10240 x 4 BF16) per layer.
    let conv = 2.0 * 10240.0 * 3.0 * 2.0 + 10240.0 * 4.0 * 2.0;
    assert!(close(mb("gdn_in_proj"), 36.0 * (16480.0 * 2560.0 * 1.03125 + conv) / 1e6, 1e-9) && close(mb("qsa_in_proj"), 12.0 * 13952.0 * 2560.0 * 1.03125 / 1e6, 1e-9));
    // The gated RMSNorm runs at the end of the recurrence: the FP32 state read and written, plus its
    // 128-wide norm counted at 4 bytes per element.
    assert!(close(mb("gdn_recurrence"), 36.0 * (2.0 * 48.0 * 128.0 * 128.0 * 4.0 + 128.0 * 4.0) / 1e6, 1e-9));
    for n in ["gdn_conv1d", "gdn_gated_norm"] {
        assert!(p.ops.iter().all(|o| o.name != n), "{n} is folded");
    }
    let g = p.gemv.iter().find(|g| g.linear == "gdn_in_proj").unwrap();
    assert_eq!((g.mxfp8, g.warps_per_block, g.rows_per_warp, g.grid, g.smem_bytes), (true, 8, 1, 2060, 5120));
    assert_eq!(op("expert_gate_up").format, Some(WeightFormat::Nvfp4));
    assert_eq!((op("hc_down_inject").per_token, op("hc_down_final").per_token, op("hc_up").per_token), (96, 1, 97));
    assert_eq!((op("lm_head").per_token, op("lm_head").format), (1, Some(WeightFormat::Bf16)));
    for n in ["gdn_recurrence", "qsa_sparse_attention", "qsa_indexer_score_topk", "ple_ngram_gather", "hc_down_inject", "hc_up"] {
        op(n);
    }
    // Sparse attention splits are sized for the selected positions, not the whole context.
    assert_eq!(p.attn.ref_ctx, 2051);
    assert!(p.gemm.is_empty(), "no BF16 prefill tile is planned for this model yet");
}

/// Entries of a hybrid manifest that are generated, and the number of kernels in its source.
fn generated(g: &codegen::Generated) -> (Vec<&str>, usize) {
    let src: usize = g.files.iter().map(|(_, s)| s.matches("__global__").count()).sum();
    (g.kernels.iter().filter(|k| k.status == "generated").map(|k| k.entry.as_str()).collect(), src)
}

/// The Flash Next config with every routed-expert entry in MXFP8 instead of NVFP4.
fn mxfp8_experts() -> Value {
    let mut v = raw();
    for (k, e) in ql(&mut v).iter_mut() {
        if k.ends_with(".mlp.experts") {
            *e = json!({"quant_algo": "MXFP8", "group_size": 32});
        }
    }
    v
}

/// Flash Next's HyperConnection mixer kernels, in op order (generated for every hybrid: the planner
/// refuses quantized HyperConnection weights).
const HC_KERNELS: [&str; 3] = ["gemv_hc_down_inject", "gemv_hc_down_final", "gemv_hc_up"];

/// Flash Next's generated kernels in manifest order (without the indexer): the HyperConnection
/// mixers, its GEMVs, the MoE layer kernels (F9: the mixed gate/up and down) and the Gated DeltaNet
/// recurrence.
const FLASH_NEXT_KERNELS: [&str; 15] = ["gemv_hc_down_inject", "gemv_hc_down_final", "gemv_hc_up", "gemv_gdn_in_proj", "gemv_gdn_out_proj",
    "gemv_qsa_in_proj", "gemv_qsa_o_proj", "moe_router", "gemv_expert_gate_up", "gemv_expert_down", "gemv_shared_gate_up", "gemv_shared_down",
    "gdn_recurrence", "moe_mixed_gate_up", "moe_mixed_down"];

/// The MoE layer kernels a mixed layer generates at `moe_route_topk`: F9's two, or the composed
/// fallback's two.
const MOE_LAYER_KERNELS: [&str; 4] = ["moe_mixed_gate_up", "moe_mixed_down", "silu_mul", "moe_combine"];

/// The QSA indexer's two kernels, generated in place of the `qsa_indexer_score_topk` op.
const INDEXER: [&str; 2] = ["qsa_index_prep", "qsa_index_select"];

/// `kernels` with the indexer kernels where a hybrid manifest puts them: at the indexer op, after
/// the GEMVs and before the MoE layer kernels (at `moe_route_topk`).
fn with_indexer(kernels: &[&'static str]) -> Vec<&'static str> {
    let at = kernels.iter().position(|k| MOE_LAYER_KERNELS.contains(k)).unwrap_or(kernels.len());
    kernels[..at].iter().chain(INDEXER.iter()).chain(kernels[at..].iter()).copied().collect()
}

/// `kernels` followed by the grouped NVFP4 prefill kernels (SHA-759), which a model with NVFP4
/// routed experts and a planned prefill tile gets after everything else.
fn with_grouped_prefill(mut kernels: Vec<&'static str>) -> Vec<&'static str> {
    kernels.extend(["quant_fp4_rows", "gemm_moe_gate_up_fp4", "gemm_moe_down_fp4", "gemm_moe_down_fp4_ordered", "moe_prefill_combine"]);
    // The MoE layer at prefill around them (add-moe-prefill-layer).
    kernels.extend(codegen::MOE_LAYER_PREFILL_KERNELS);
    kernels
}

/// `kernels` followed by the token embedding's and PLE's prefill kernels.
/// The input stages' prefill kernels, then the chunk row copy from a resident PLE table (SHA-1458).
const INPUT_PREFILL: [&str; 7] = [codegen::INPUT_PREFILL_KERNELS[0], codegen::INPUT_PREFILL_KERNELS[1], codegen::INPUT_PREFILL_KERNELS[2],
    codegen::INPUT_PREFILL_KERNELS[3], codegen::INPUT_PREFILL_KERNELS[4], codegen::INPUT_PREFILL_KERNELS[5], "ple_prefill_rows"];

fn with_input_prefill(mut kernels: Vec<&'static str>) -> Vec<&'static str> {
    kernels.extend(INPUT_PREFILL);
    kernels
}

/// The mixers' prefill kernels in a default plan with BF16 weights; the third only where an MXFP8 GEMM reads a mixer's output.
const HC_PREFILL: [&str; 6] = [codegen::HC_PREFILL_ONE_PASS_KERNEL, codegen::HC_PREFILL_SKIP_KERNEL, codegen::HC_PREFILL_TWO_KERNEL, "hc_prefill_up", codegen::HC_PREFILL_UP_MX8_KERNEL, codegen::HC_PREFILL_REPACK_KERNEL];
/// QSA's and Gated DeltaNet's.
const QSA_PREFILL: [&str; 4] = [codegen::QSA_PREFILL_KERNELS[0], codegen::QSA_PREFILL_KERNELS[1], codegen::QSA_PREFILL_KERNELS[2], codegen::QSA_PREFILL_ATTENTION_MX8_KERNEL];
const GDN_PREFILL: [&str; 2] = [codegen::GDN_PREFILL_KERNEL, codegen::GDN_PREFILL_MX8_KERNEL];

/// `kernels` followed by the mixers' prefill kernels `mixers`, which come after the input stages'.
fn with_hc_prefill(mut kernels: Vec<&'static str>, mixers: &[&'static str]) -> Vec<&'static str> {
    kernels.extend(mixers);
    kernels
}

/// `kernels` followed by QSA's prefill kernels, which come after the mixers'.
fn with_qsa_prefill(mut kernels: Vec<&'static str>) -> Vec<&'static str> {
    kernels.extend(QSA_PREFILL);
    kernels
}

/// `kernels` followed by Gated DeltaNet's prefill kernels, which come last of all.
fn with_gdn_prefill(mut kernels: Vec<&'static str>) -> Vec<&'static str> {
    kernels.extend(GDN_PREFILL);
    kernels
}

/// `kernels` followed by the MXFP8 prefill GEMMs (SHA-776) of `linears` and their quantizer, which
/// come after the decode kernels and before the grouped NVFP4 prefill ones.
fn with_mx8_gemms(mut kernels: Vec<&'static str>, linears: &[&'static str]) -> Vec<&'static str> {
    kernels.push("quant_mx8_rows");
    kernels.extend(linears);
    kernels
}

/// The six MXFP8 linears of the shipped config.
const MX8_GEMMS: [&str; 6] =
    ["gemm_gdn_in_proj", "gemm_gdn_out_proj", "gemm_qsa_in_proj", "gemm_qsa_o_proj", "gemm_shared_gate_up", "gemm_shared_down"];

/// The decode runtime kernels and projections in manifest order around the existing kernels.
fn with_decode_runtime(kernels: Vec<&'static str>, qsa: bool, packed_ple: bool) -> Vec<&'static str> {
    let mut out = vec!["argmax_advance", "sample_temperature_partials", "sample_temperature_advance"];
    if qsa {
        out.extend(["qsa_qk_norm_rope_kv_append", "qsa_sparse_attention"]);
    }
    if packed_ple {
        out.extend(["ple_ngram_gather", "ple_conv_norm_apply"]);
    }
    let at = kernels.iter().position(|k| matches!(*k, "gdn_recurrence" | "qsa_index_prep")).unwrap_or(kernels.len());
    out.extend_from_slice(&kernels[..at]);
    out.extend(["gemv_ple_key_proj", "gemv_ple_value_proj", "gemv_lm_head", "embed_gather"]);
    out.extend_from_slice(&kernels[at..]);
    out
}

#[test]
fn flash_next_generates_its_nvfp4_and_mxfp8_gemvs() {
    let p = plan_of(&spec_of(&raw()).unwrap());
    let g = codegen::generate(&p);
    // One manifest entry per op class, except that `router` and `moe_route_topk` are `moe_router`,
    // `moe_mixed_gate_up` and `moe_mixed_down`, the QSA indexer op is two kernels, three entries implement sampling,
    // the MXFP8 prefill GEMMs and their quantizer add seven, the grouped NVFP4 prefill adds five, and the MoE layer, the input stages, the mixers, QSA and Gated DeltaNet at prefill their own.
    let layer = codegen::MOE_LAYER_PREFILL_KERNELS.len() + INPUT_PREFILL.len() + HC_PREFILL.len() + QSA_PREFILL.len() + GDN_PREFILL.len();
    assert_eq!(g.kernels.len(), p.ops.len() + 10 + 7 + layer);
    assert_eq!(generated(&g), (with_gdn_prefill(with_qsa_prefill(with_hc_prefill(with_input_prefill(with_grouped_prefill(with_mx8_gemms(with_decode_runtime(with_indexer(&FLASH_NEXT_KERNELS), true, true), &MX8_GEMMS))), &HC_PREFILL))), 33 + 7 + layer));
    let router = g.kernels.iter().find(|k| k.entry == "moe_router").unwrap();
    assert_eq!((router.grid, router.block, router.dyn_smem), ([64, 1, 1], 256, 5120));
    // F9: 10 splits x 10 slots x 10 (gate, up) tile pairs = 125 routed CTAs, then 641 shared warps
    // (640 row pairs and the gate's sigmoid); down 3 splits x 10 slots x 40 tiles = 150 routed CTAs,
    // then one shared row per warp (320 CTAs). x and the shared activation are staged.
    let l = p.moe_layer.as_ref().unwrap();
    assert_eq!(l.path, plan::MoePath::MixedFused);
    let f = l.mixed.as_ref().unwrap();
    assert_eq!((f.gu_splits, f.gu_kt_per_split, f.gu_routed_ctas, f.gu_shared_ctas), (10, 16, 125, 81));
    assert_eq!((f.dn_splits, f.dn_kt_per_split, f.dn_routed_ctas, f.dn_shared_ctas), (3, 14, 150, 320));
    assert_eq!((f.gu_workspace_bytes, f.gu_counter_bytes), (10 * 10 * 1280 * 4, 10 * 10 * 4));
    // f32 routed down partials, then the shared rows in f64.
    assert_eq!((f.dn_workspace_bytes, f.dn_counter_bytes), (10 * 3 * 2560 * 4 + 2560 * 8, 40 * 4));
    let (gu, dn) = (g.kernels.iter().find(|k| k.entry == "moe_mixed_gate_up").unwrap(), g.kernels.iter().find(|k| k.entry == "moe_mixed_down").unwrap());
    assert_eq!((gu.grid, gu.block, gu.dyn_smem, gu.args.len()), ([206, 1, 1], 256, 5120, 12));
    assert_eq!((dn.grid, dn.block, dn.dyn_smem, dn.args.len()), ([470, 1, 1], 256, 1280, 12));
    assert!(!g.kernels.iter().any(|k| k.entry == "qsa_indexer_score_topk"), "the indexer op is its two kernels");
    let qi = p.qsa_indexer.as_ref().unwrap();
    assert_eq!((qi.heads, qi.head_dim, qi.compress_ratio, qi.group_budget, qi.width, qi.rotary_dim, qi.max_groups), (4, 128, 4, 512, 2051, 64, 65536));
    let sel = g.kernels.iter().find(|k| k.entry == "qsa_index_select").unwrap();
    assert_eq!((sel.grid, sel.block), ([96, 1, 1], 256));
    let qkvz = g.kernels.iter().find(|k| k.entry == "gemv_gdn_in_proj").unwrap();
    assert_eq!((qkvz.grid, qkvz.block, qkvz.dyn_smem, qkvz.args.clone()), ([2060, 1, 1], 256, 5120, vec!["W", "S", "x", "y", "conv_w", "conv_in", "conv_out"]));
    let rec = g.kernels.iter().find(|k| k.entry == "gdn_recurrence").unwrap();
    assert_eq!((rec.grid, rec.block, rec.dyn_smem, rec.args.len()), ([48, 1, 1], 512, 0, 7));
    let up = g.kernels.iter().find(|k| k.entry == "gemv_expert_gate_up").unwrap();
    assert_eq!((up.grid, up.block, up.dyn_smem), ([3, 5, 10], 256, 0));
    // The fused gate/up rows take gate and up scales from the [E, 3] table; down reads column 2.
    let src = &g.files[0].1;
    assert!(src.contains("seg_col(int row) { return row < 640 ? 0 : 1; }"), "{src}");
    assert!(src.contains("seg_col(int /*row*/) { return 2; }"));
    assert!(src.contains("constexpr int GS_STRIDE = 3, X_STRIDE = 640;") && src.contains("constexpr int GS_STRIDE = 3, X_STRIDE = 0;"));
    assert!(src.contains("constexpr int N = 16480, K = 2560, WARPS = 8;"), "{src}");
    assert!(src.contains("constexpr int GU_SPLITS = 10, GU_KTPS = 16, GU_RCTAS = 125, GU_U = 2;")
        && src.contains("constexpr int DN_SPLITS = 3, DN_KTPS = 14, DN_RCTAS = 150, DN_U = 4;"), "{src}");
    let note = p.notes.iter().find(|n| n.contains("planned, not generated")).unwrap();
    assert!(note.contains("the NVFP4 GEMVs gemv_expert_gate_up, gemv_expert_down, the MXFP8 GEMVs gemv_gdn_out_proj, \
        gemv_qsa_in_proj, gemv_qsa_o_proj, gemv_shared_gate_up, gemv_shared_down, the MoE kernels moe_router, moe_mixed_gate_up, moe_mixed_down, \
        the QSA indexer kernels qsa_index_prep, qsa_index_select, the HyperConnection kernels gemv_hc_down_inject, gemv_hc_down_final, \
        gemv_hc_up and the Gated DeltaNet kernels gemv_gdn_in_proj (with the conv1d epilogue), gdn_recurrence are generated"), "{note}");
    // The conv epilogue covers the q, k and v rows (the first 10,240 of gdn_in_proj).
    assert!(src.contains("namespace gemv_gdn_in_proj_ns {\nconstexpr int QKV = 10240;") && src.contains("conv_out[(size_t)row * 3 + 2] = yv;"), "{src}");
    assert!(src.contains("constexpr int HK = 16, HV = 48, DK = 128, DV = 128, WARPS = 16,"), "{src}");
    let k = |e: &str| g.kernels.iter().find(|k| k.entry == e).unwrap();
    // One CTA per down row (320 threads); the up kernel keeps one output per warp.
    assert_eq!((k("gemv_hc_down_inject").grid, k("gemv_hc_down_final").grid, k("gemv_hc_up").grid), ([324, 1, 1], [320, 1, 1], [320, 1, 1]));
    assert_eq!((k("gemv_hc_down_inject").block, k("gemv_hc_up").block), (320, 256));
    assert_eq!(k("gemv_hc_down_inject").args.len(), 9);
    assert!(src.contains("constexpr int N = 324, H = 2560, S = 4, L = 320") && src.contains("constexpr float EPS = 1e-6f;"));
}

#[test]
fn a_mixed_moe_layer_that_is_not_whole_tiles_composes_from_its_gemvs() {
    // Expert width 672 (routed and shared): its grouped NVFP4 GEMVs tile (1,344 and 2,560 rows),
    // but gate and up rows meet mid-tile, so F9 can't pair them; the layer composes in 7 launches.
    let mut v = raw();
    v["text_config"]["moe_intermediate_size"] = json!(672);
    v["text_config"]["shared_expert_intermediate_size"] = json!(672);
    let p = plan_of(&spec_of(&v).unwrap());
    let l = p.moe_layer.as_ref().unwrap();
    assert_eq!((l.path, l.slots, l.inter, l.mixed.is_none()), (plan::MoePath::Composed, 11, 672, true));
    let g = codegen::generate(&p);
    let names: Vec<&str> = g.kernels.iter().filter(|k| k.status == "generated").map(|k| k.entry.as_str()).collect();
    assert!(names.contains(&"silu_mul") && names.contains(&"moe_combine") && !names.iter().any(|n| n.starts_with("moe_mixed")), "{names:?}");
    let src = &g.files[0].1;
    assert!(!src.contains("moe_mixed_gate_up"), "no F9 source for a composed layer");
    let note = p.notes.iter().find(|n| n.contains("planned, not generated")).unwrap();
    assert!(note.contains("the MoE kernels moe_router, silu_mul, moe_combine"), "{note}");
    assert_eq!(moe_sequence(&p, &g), COMPOSED_SEQUENCE.to_vec());
    // A target with 4 KiB per block can't stage x (2 x 2,560 bytes) for F9, nor for the router
    // (plus its 4,320 B of static keys and maxima) or the shared gate/up GEMV, so neither the router nor a layer
    // is planned. The GEMVs that fit stay generated as standalone kernels.
    let small = sparkforge::target::Target { smem_per_block_optin: 4096, ..GB10 };
    let s = spec_of(&raw()).unwrap();
    let p = plan::build(&s, &small, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None });
    assert!(p.moe_router.is_none() && p.moe_layer.is_none());
    assert_eq!(moe_sequence(&p, &codegen::generate(&p)), ["gemv_expert_gate_up", "gemv_expert_down", "gemv_shared_down"]);
    assert!(p.notes.iter().any(|n| n.starts_with("moe_router needs 9440 B of shared memory per block (5120 B for x, 4320 B static), above the 4096 B")), "{:?}", p.notes);
    assert!(!p.notes[0].contains("MoE"), "{}", p.notes[0]);
}

/// The 7 launches of a composed layer, in order.
const COMPOSED_SEQUENCE: [&str; 7] = ["moe_router", "gemv_expert_gate_up", "gemv_shared_gate_up", "silu_mul", "gemv_expert_down", "gemv_shared_down", "moe_combine"];

/// The generated kernels of the MoE layer's launch sequence (router, composed or F9), in
/// `COMPOSED_SEQUENCE` order then F9's, after checking that each one's shared memory (dynamic, plus
/// the router's static) fits the plan's target.
fn moe_sequence(p: &plan::Plan, g: &codegen::Generated) -> Vec<String> {
    let limit = p.target.smem_per_block_optin;
    COMPOSED_SEQUENCE.iter().chain(["moe_mixed_gate_up", "moe_mixed_down"].iter())
        .filter_map(|n| g.kernels.iter().find(|k| k.entry == *n && k.status == "generated"))
        .map(|k| {
            let stat = p.moe_router.as_ref().filter(|_| k.entry == "moe_router").map_or(0, |r| plan::moe_router_smem(r.experts, r.hidden, r.topk, r.warps).1);
            assert!(k.dyn_smem + stat <= limit, "{} needs {} B, above {limit}", k.entry, k.dyn_smem + stat);
            k.entry.clone()
        })
        .collect()
}

#[test]
fn a_composed_layer_runs_only_when_every_one_of_its_kernels_fits() {
    // Expert width 4,768 (149 x 32: whole MXFP8 scale blocks, not whole 64-row tiles), so the layer
    // composes. Its shared down GEMV stages 9,536 bytes, more than the router's 9,440.
    let mut v = raw();
    v["text_config"]["moe_intermediate_size"] = json!(4768);
    v["text_config"]["shared_expert_intermediate_size"] = json!(4768);
    let s = spec_of(&v).unwrap();
    let (dynamic, stat) = plan::moe_router_smem(512, 2560, 10, 8);
    assert_eq!((dynamic, stat), (5120, 4320));
    let on = |limit: u32| {
        let t = sparkforge::target::Target { smem_per_block_optin: limit, ..GB10 };
        let p = plan::build(&s, &t, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None });
        let seq = moe_sequence(&p, &codegen::generate(&p));
        (p, seq)
    };
    // The router fits, the shared down GEMV doesn't: no layer, and a note names the kernel.
    let (p, seq) = on(dynamic + stat);
    assert!(p.moe_router.is_some() && p.moe_layer.is_none());
    assert_eq!(seq, vec!["moe_router".to_string(), "gemv_expert_gate_up".into(), "gemv_shared_gate_up".into(), "gemv_expert_down".into()]);
    assert!(p.notes.iter().any(|n| n.contains("the composed MoE layer needs 9536 B of shared memory per block for gemv_shared_down, above the 9440 B")), "{:?}", p.notes);
    assert!(p.notes[0].contains("the MoE router moe_router"), "{}", p.notes[0]);
    // Room for it: the whole composed sequence, every kernel within the limit.
    let (p, seq) = on(9536);
    assert_eq!(p.moe_layer.as_ref().map(|l| l.path), Some(plan::MoePath::Composed));
    assert_eq!(seq, COMPOSED_SEQUENCE.to_vec());
}

#[test]
fn the_f9_split_counts_follow_the_streaming_knee() {
    // About 20 busy warps per SM (960 on GB10): 100 routed tile pairs take 10 splits of 16 K tiles;
    // 400 routed down tiles take 3 splits of 14 (the last 12). One routed slot is past the knee's
    // reach at every split count, so it stops at 4 K tiles per split.
    let f = plan::plan_moe_mixed(10, 2560, 640, &GB10);
    assert_eq!((f.gu_splits, f.gu_kt_per_split, f.dn_splits, f.dn_kt_per_split), (10, 16, 3, 14));
    let f = plan::plan_moe_mixed(1, 2560, 640, &GB10);
    assert_eq!((f.gu_splits, f.gu_kt_per_split, f.dn_splits, f.dn_kt_per_split), (40, 4, 10, 4));
    assert_eq!((f.gu_routed_ctas, f.dn_routed_ctas), ((40 * 10_u32).div_ceil(8), (10 * 40_u32).div_ceil(8)));
    // Top-32 routing at width 2,048: 1,024 tile pairs are past the knee, so gate/up has one split
    // and no workspace; 512 down tiles take 2 splits of 64 K tiles.
    let f = plan::plan_moe_mixed(32, 1024, 2048, &GB10);
    assert_eq!((f.gu_splits, f.gu_workspace_bytes, f.gu_counter_bytes), (1, 0, 0));
    assert_eq!((f.dn_splits, f.dn_kt_per_split, f.dn_workspace_bytes), (2, 64, 32 * 2 * 1024 * 4 + 1024 * 8));
}

/// The Flash Next config with MXFP8 routed experts and every other entry removed, so no linear has
/// an NVFP4 or MXFP8 GEMV (routed experts need a grouped kernel; everything else is BF16) and only
/// the HyperConnection kernels are generated.
fn nothing_generated() -> Value {
    let mut v = mxfp8_experts();
    ql(&mut v).retain(|k, _| k.ends_with(".mlp.experts"));
    // A 64-wide indexer head is outside the indexer kernels too.
    v["text_config"]["indexer_head_dim"] = json!(64);
    // Top-33 routing is past the router kernel's 32, so the BF16 router has no kernel either.
    v["text_config"]["num_experts_per_tok"] = json!(33);
    v
}

#[test]
fn fusion_never_costs_a_member_its_kernel() {
    // All four GDN input projections NVFP4 (codex-review fp:b686b7d5b3cf): q/k/v (10,240 rows) and z
    // (6,144) tile 64 rows, the stacked 16,480 do not, so fusing would leave them without a kernel.
    let mut v = raw();
    for (k, e) in ql(&mut v).iter_mut() {
        if ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"].iter().any(|p| k.ends_with(&format!("linear_attn.{p}"))) {
            *e = json!({"quant_algo": "NVFP4", "group_size": 16});
        }
    }
    let p = plan_of(&spec_of(&v).unwrap());
    assert!(p.ops.iter().all(|o| o.name != "gdn_in_proj"), "not fused");
    let fp4 = |n: &str| p.gemv.iter().find(|g| g.linear == n).unwrap_or_else(|| panic!("missing {n}")).fp4.is_some();
    assert!(fp4("gdn_in_proj_qkv") && fp4("gdn_in_proj_z") && !fp4("gdn_in_proj_a"), "q/k/v and z keep their NVFP4 GEMVs");
    assert!(p.notes.iter().any(|n| n.contains("gdn_in_proj: its members carry per-tensor scales")), "{:#?}", p.notes);
    let g = codegen::generate(&p);
    for e in ["gemv_gdn_in_proj_qkv", "gemv_gdn_in_proj_z"] {
        assert_eq!(g.kernels.iter().find(|k| k.entry == e).unwrap().status, "generated", "{e}");
    }
    op_exists(&p, "qsa_in_proj");
}

#[test]
fn members_with_per_tensor_scales_never_fuse() {
    // All four sparse-attention input projections NVFP4 (codex-review fp:021d94e1bdc4): the stacked
    // 13,952 rows tile 64, but each member has its own global scale, which a plain stack would lose.
    let mut v = raw();
    for (k, e) in ql(&mut v).iter_mut() {
        if ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj"].iter().any(|p| k.ends_with(p)) {
            *e = json!({"quant_algo": "NVFP4", "group_size": 16});
        }
    }
    let p = plan_of(&spec_of(&v).unwrap());
    assert!(p.ops.iter().all(|o| o.name != "qsa_in_proj"), "not fused");
    for n in ["qsa_q_proj", "qsa_k_proj", "qsa_v_proj", "qsa_index_qk_proj"] {
        assert_eq!(p.ops.iter().find(|o| o.name == n).unwrap_or_else(|| panic!("missing {n}")).format, Some(WeightFormat::Nvfp4), "{n}");
    }
    assert!(p.gemv.iter().find(|g| g.linear == "qsa_q_proj").unwrap().fp4.is_some(), "q keeps its own NVFP4 GEMV and global scale");
    assert!(p.notes.iter().any(|n| n.contains("qsa_in_proj: its members carry per-tensor scales")), "{:#?}", p.notes);
    op_exists(&p, "gdn_in_proj");
}

fn op_exists(p: &plan::Plan, n: &str) {
    assert!(p.ops.iter().any(|o| o.name == n), "missing {n}");
}

#[test]
fn mxfp8_routed_experts_stay_planned_and_an_all_bf16_hybrid_generates_mixers_and_io() {
    // MXFP8 experts have no grouped GEMV, so only the mixers, the MXFP8 projections, the router and
    // the indexer are generated (no MoE layer composes without the grouped routed GEMVs), and the
    // dense linears' MXFP8 prefill GEMMs, which do not depend on the experts' format.
    let p = plan_of(&spec_of(&mxfp8_experts()).unwrap());
    let want: Vec<&str> = FLASH_NEXT_KERNELS.iter().copied().filter(|e| !e.starts_with("gemv_expert") && !MOE_LAYER_KERNELS.contains(e)).collect();
    assert!(p.moe_layer.is_none());
    let g = codegen::generate(&p);
    assert_eq!(generated(&g), (with_gdn_prefill(with_qsa_prefill(with_hc_prefill(with_input_prefill(with_mx8_gemms(with_decode_runtime(with_indexer(&want), true, true), &MX8_GEMMS)), &HC_PREFILL))),
        24 + 7 + INPUT_PREFILL.len() + HC_PREFILL.len() + QSA_PREFILL.len() + GDN_PREFILL.len()));
    // The router is generated but no layer composes, so the top-k op stays in the manifest as planned.
    assert!(g.kernels.iter().any(|k| k.entry == "moe_route_topk" && k.status == "planned"), "moe_route_topk is listed as planned");
    assert!(p.gemv.iter().filter(|g| g.linear.starts_with("expert_")).all(|g| !g.mxfp8 && g.fp4.is_none()));
    let p = plan_of(&spec_of(&nothing_generated()).unwrap());
    assert_eq!(generated(&codegen::generate(&p)), (with_hc_prefill(with_decode_runtime(HC_KERNELS.to_vec(), false, false), &[HC_PREFILL[0], HC_PREFILL[1], HC_PREFILL[2], HC_PREFILL[3], HC_PREFILL[5]]), 10 + 5));
    let note = p.notes.iter().find(|n| n.contains("planned, not generated")).unwrap();
    assert!(note.contains("the HyperConnection kernels gemv_hc_down_inject, gemv_hc_down_final, gemv_hc_up are generated"), "{note}");
}

#[test]
fn mixed_precision_needs_a_layer_map_with_known_schemes() {
    let base = |quant: Value| json!({"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000, "quantization_config": quant});
    let q = |layers: Value| json!({"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": layers});
    let err = |v: Value| format!("{:#}", spec_of(&v).unwrap_err());
    assert!(err(base(json!({"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}))).contains("quantized_layers"));
    assert!(err(base(q(json!({"model.layers.0.mlp": {"quant_algo": "FP8"}})))).contains("model.layers.0.mlp"));
    assert!(err(base(q(json!({"model.layers.0.mlp": {"quant_algo": "MXFP8", "group_size": 16}})))).contains("group_size 16"));
    // A valid map on a dense model is refused: the dense planner does not read per-module formats,
    // so planning it would report every listed module at the default format.
    assert!(err(base(q(json!({"model.layers.0.self_attn.o_proj": {"quant_algo": "MXFP8", "group_size": 32}})))).contains("only for qwen4_exp"));
    // An explicit --format replaces detection, map included.
    let over = ModelSpec::from_json(&base(q(json!({"model.layers.0.mlp": {"quant_algo": "FP8"}}))).to_string(), Some(WeightFormat::Bf16)).unwrap();
    assert!(over.formats.is_empty());
    // Other modelopt algorithms are still rejected.
    assert!(spec_of(&base(json!({"quant_method": "modelopt", "quant_algo": "FP8"}))).is_err());
}

#[test]
fn other_hybrid_layouts_and_inconsistent_schedules_are_rejected() {
    let mut v = raw();
    v["text_config"]["model_type"] = json!("qwen3_next");
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("qwen3_next"));

    let mut v = raw();
    v["text_config"]["layer_types"].as_array_mut().unwrap().pop();
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("47 entries"));

    let mut v = raw();
    v["text_config"]["layer_types"][0] = json!("full_attention");
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("full_attention_interval"));

    let mut v = raw();
    v["text_config"]["layer_types"][1] = json!("sliding_attention");
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("sliding_attention"));

    let mut v = raw();
    v["text_config"].as_object_mut().unwrap().remove("hc_count");
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("hc_count"));

    let mut v = raw();
    v["text_config"]["full_attention_interval"] = json!(0);
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("full_attention_interval"));

    for ids in [json!([]), json!([2, 5])] {
        let mut v = raw();
        v["text_config"]["ple_layer_ids"] = ids;
        assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("exactly one PLE layer"));
    }

    let mut v = raw();
    v["text_config"]["mtp_num_hidden_layers"] = json!(2);
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("disagrees"));

    let mut v = raw();
    v["text_config"]["rope_parameters"]["mrope_section"] = json!([16, 16, 16]);
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("mrope_section"));

    // A schedule of only full attention is an ordinary dense model.
    let dense = json!({"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000,
                       "layer_types": ["full_attention", "full_attention"]});
    assert!(spec_of(&dense).unwrap().hybrid.is_none());
}

#[test]
fn partial_rotary_is_rejected_on_dense_models() {
    let base = |extra: Value| {
        let mut v = json!({"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000});
        v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        v
    };
    assert!(format!("{:#}", spec_of(&base(json!({"partial_rotary_factor": 0.5}))).unwrap_err()).contains("partial_rotary_factor"));
    assert!(spec_of(&base(json!({"rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.25, "rope_theta": 1e6}}))).is_err());
    let full = spec_of(&base(json!({"rope_parameters": {"rope_type": "default", "partial_rotary_factor": 1.0, "rope_theta": 1e6}}))).unwrap();
    assert_eq!(full.rope_theta, 1e6, "rope_theta is read from rope_parameters");
}

#[test]
fn unused_format_map_entries_are_reported() {
    let mut v = raw();
    for i in 0..4 {
        v["quantization_config"]["quantized_layers"][format!("model.decoder.blocks.{i}.ffn")] = json!({"quant_algo": "MXFP8", "group_size": 32});
    }
    let p = plan_of(&spec_of(&v).unwrap());
    let note = p.notes.iter().find(|n| n.contains("not used by the plan")).expect("unused entries noted");
    for i in 0..4 {
        assert!(note.contains(&format!("model.decoder.blocks.{i}.ffn")), "every unused path is named: {note}");
    }
    // The checkpoint's own map is consumed except its second MTP expert entry: the experts are
    // listed under `mtp.layers.0` and `mtp.layers.48`, and the one MTP layer is index 0.
    assert_eq!(unused_entries(&plan_of(&spec_of(&raw()).unwrap())), vec!["mtp.layers.48.mlp.experts".to_string()]);
}

#[test]
fn the_mtp_count_can_come_from_the_nested_mtp_config() {
    let mut v = raw();
    v["text_config"].as_object_mut().unwrap().remove("mtp_num_hidden_layers");
    let s = spec_of(&v).unwrap();
    assert_eq!(s.hybrid.as_ref().unwrap().mtp_layers, 1);
    let with = plan_of(&spec_of(&raw()).unwrap()).budget.weight_gib;
    assert_eq!(plan_of(&s).budget.weight_gib, with, "draft weights stay in the resident budget");
}

#[test]
fn layers_with_different_formats_are_counted_at_their_own_size() {
    let mut v = raw();
    v["quantization_config"]["quantized_layers"].as_object_mut().unwrap().remove("model.language_model.layers.0.linear_attn.in_proj_qkv");
    let p = plan_of(&spec_of(&v).unwrap());
    let op = |n: &str| p.ops.iter().find(|o| o.name == n).unwrap_or_else(|| panic!("missing {n}"));
    assert_eq!((op("gdn_in_proj_qkv").per_token, op("gdn_in_proj_qkv").format), (35, Some(WeightFormat::Mxfp8)));
    assert_eq!((op("gdn_in_proj_qkv_bf16").per_token, op("gdn_in_proj_qkv_bf16").format), (1, Some(WeightFormat::Bf16)));
    // Layer 0's q/k/v and z now differ in format, so the GDN input projections stay unfused (each
    // MXFP8 one keeps its own MXFP8 GEMV), while the sparse-attention ones still fuse.
    assert!(p.ops.iter().all(|o| o.name != "gdn_in_proj"), "no fused GDN class");
    for n in ["gdn_in_proj_z", "gdn_in_proj_a", "gdn_in_proj_b"] {
        assert_eq!((op(n).per_token, op(n).format), (36, Some(WeightFormat::Mxfp8)), "{n}");
    }
    assert!(p.notes.iter().any(|n| n.contains("gdn_in_proj: its members differ in format")), "{:#?}", p.notes);
    op("qsa_in_proj");
    let mx8: Vec<&str> = p.gemv.iter().filter(|g| g.mxfp8).map(|g| g.linear.as_str()).collect();
    assert!(mx8.contains(&"gdn_in_proj_qkv") && !mx8.contains(&"gdn_in_proj_qkv_bf16"), "{mx8:?}");
    // One BF16 instance adds (2 - 1.03125) bytes per element of one 10240 x 2560 matrix, nothing more.
    let base = plan_of(&spec_of(&raw()).unwrap()).budget.decode_bytes_per_token_ctx_free_gb.unwrap();
    let delta = p.budget.decode_bytes_per_token_ctx_free_gb.unwrap() - base;
    assert!(close(delta, 10240.0 * 2560.0 * (2.0 - 1.03125) / 1e9, 1e-6), "{delta}");
}

#[test]
fn different_hybrid_plans_emit_to_different_directories() {
    let mut v = raw();
    v.as_object_mut().unwrap().remove("quantization_config");
    let a = codegen::generate(&plan_of(&spec_of(&raw()).unwrap()));
    let b = codegen::generate(&plan_of(&spec_of(&v).unwrap()));
    assert_ne!(a.cache_key, b.cache_key, "the same op names with different formats must not share an artifact directory");
}

#[test]
fn dense_plan_json_is_unchanged_from_the_base_revision() {
    // Golden files: `sparkforge plan <config> --json`. Update them only for an intentional change
    // to the dense plan; last regenerated by add-moe-decode (Qwen3-30B-A3B gained `norm_topk_prob`,
    // `moe_router` and `moe_layer`).
    for c in ["llama-3.1-8b", "qwen3-30b-a3b"] {
        let s = ModelSpec::from_json(&std::fs::read_to_string(format!("configs/{c}.json")).unwrap(), None).unwrap();
        // Both sides go through the same text round trip: serde_json's default float parser can
        // differ from the in-memory value by one ulp, so parse the current plan's JSON text too.
        let got: Value = serde_json::from_str(&serde_json::to_string_pretty(&plan_of(&s)).unwrap()).unwrap();
        let want: Value = serde_json::from_str(&std::fs::read_to_string(format!("tests/golden/{c}.plan.json")).unwrap()).unwrap();
        assert_eq!(got, want, "{c}: dense plan JSON changed");
    }
}

fn plan_at(s: &ModelSpec, ctx: u32) -> plan::Plan {
    plan::build(s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx, verify_rows: vec![], mtp: None })
}

fn ql(v: &mut Value) -> &mut serde_json::Map<String, Value> {
    v["quantization_config"]["quantized_layers"].as_object_mut().unwrap()
}

#[test]
fn shared_gate_and_up_in_different_formats_are_planned_separately() {
    let mut v = raw();
    for l in 0..48 {
        ql(&mut v).remove(&format!("model.language_model.layers.{l}.mlp.shared_expert.up_proj")).unwrap();
    }
    let p = plan_of(&spec_of(&v).unwrap());
    let op = |n: &str| p.ops.iter().find(|o| o.name == n);
    assert!(op("shared_gate_up").is_none(), "incompatible projections are not fused");
    assert_eq!((op("shared_gate").unwrap().per_token, op("shared_gate").unwrap().format), (48, Some(WeightFormat::Mxfp8)));
    assert_eq!((op("shared_up").unwrap().per_token, op("shared_up").unwrap().format), (48, Some(WeightFormat::Bf16)));
    // Each BF16 up projection costs (2 - 1.03125) bytes per element more: 48 x 640 x 2560 elements.
    let base = plan_of(&spec_of(&raw()).unwrap());
    let want = 48.0 * 640.0 * 2560.0 * (2.0 - 1.03125);
    assert_eq!(want, 76_185_600.0);
    let gib = (1u64 << 30) as f64;
    assert!(((p.budget.weight_gib - base.budget.weight_gib) * gib - want).abs() < 1.0, "resident grows by the up matrices");
    let free = |p: &plan::Plan| p.budget.decode_bytes_per_token_ctx_free_gb.unwrap() * 1e9;
    assert!((free(&p) - free(&base) - want).abs() < 1.0, "decode reads grow by the same amount");
}

#[test]
fn a_null_nested_quantization_config_falls_back_to_the_top_level() {
    let mut v = raw();
    v["text_config"]["quantization_config"] = Value::Null;
    assert_eq!(spec_of(&v).unwrap().formats.modules.len(), 435);
    let mut v = raw();
    v["text_config"]["quantization_config"] = json!({"quant_method": "modelopt", "quant_algo": "NVFP4"});
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("different quantization_config"));
}

#[test]
fn other_towers_never_match_text_layer_lookups() {
    let base = plan_of(&spec_of(&raw()).unwrap());
    let mut v = raw();
    ql(&mut v).insert("model.visual.layers.0.mlp.experts".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&spec_of(&v).unwrap());
    let op = |p: &plan::Plan, n: &str| p.ops.iter().find(|o| o.name == n).unwrap().clone();
    assert_eq!(op(&p, "expert_gate_up").format, Some(WeightFormat::Nvfp4), "the vision entry does not change the text experts");
    assert_eq!(p.budget.weight_gib, base.budget.weight_gib);
    assert!(p.notes.iter().any(|n| n.contains("not used by the plan") && n.contains("model.visual.layers.0.mlp.experts")), "and is not consumed");
    // Two paths for one text module that disagree are rejected at parse time.
    let mut v = raw();
    ql(&mut v).insert("layers.0.mlp.experts".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("conflicting formats"));
}

#[test]
fn unplanned_hybrid_shapes_are_rejected_instead_of_mis_budgeted() {
    let mut v = raw();
    v["text_config"]["mtp_num_hidden_layers"] = json!(2);
    v["text_config"]["mtp"]["num_hidden_layers"] = json!(2);
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("at most one MTP layer"));
    for field in ["indexer_compress_ratio", "linear_conv_kernel_dim", "heads_per_ngram", "hc_lowrank"] {
        let mut v = raw();
        v["text_config"][field] = json!(0);
        assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains(field), "{field} = 0 must be a config error");
    }
}

#[test]
fn a_qwen4_exp_variant_without_linear_attention_generates_no_gdn_gemvs() {
    let mut v = raw();
    let n = v["text_config"]["layer_types"].as_array().unwrap().len();
    v["text_config"]["layer_types"] = json!(vec!["full_attention"; n]);
    v["text_config"]["full_attention_interval"] = json!(1);
    let p = plan_of(&spec_of(&v).unwrap());
    assert!(p.model.hybrid.is_some(), "qwen4_exp keeps its HyperConnection, PLE and gated attention");
    let g = codegen::generate(&p);
    // No GDN projections; the 36 former GDN layers' attention projections have no map entry (BF16,
    // the most common format, keeps the plain name), so the 12 MXFP8 ones carry a format suffix.
    assert_eq!(generated(&g), (with_hc_prefill(with_input_prefill(with_grouped_prefill(with_mx8_gemms(with_decode_runtime(with_indexer(&["gemv_hc_down_inject", "gemv_hc_down_final", "gemv_hc_up", "gemv_qsa_in_proj_mxfp8", "gemv_qsa_o_proj_mxfp8",
        "moe_router", "gemv_expert_gate_up", "gemv_expert_down", "gemv_shared_gate_up", "gemv_shared_down", "moe_mixed_gate_up", "moe_mixed_down"]), true, true),
        &["gemm_qsa_in_proj_mxfp8", "gemm_qsa_o_proj_mxfp8", "gemm_shared_gate_up", "gemm_shared_down"]))), &HC_PREFILL),
        30 + 5 + codegen::MOE_LAYER_PREFILL_KERNELS.len() + INPUT_PREFILL.len() + HC_PREFILL.len()));
    // `gemm_qsa_in_proj_mxfp8` reads the mixer's rows in MXFP8 whatever its name ends in.
    assert!(p.hc_prefill.as_ref().unwrap().quantize, "the mixer writes MXFP8 for the suffixed projection");
    let mut v = raw();
    v["text_config"].as_object_mut().unwrap().remove("layer_types");
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("missing layer_types"));
}

#[test]
fn tied_embeddings_are_resident_once() {
    let base = plan_of(&spec_of(&raw()).unwrap());
    let mut v = raw();
    v["text_config"]["tie_word_embeddings"] = json!(true);
    v["tie_word_embeddings"] = json!(true);
    let p = plan_of(&spec_of(&v).unwrap());
    let gib = (1u64 << 30) as f64;
    let lm_head = 248_320.0 * 2560.0 * 2.0;
    assert!(((base.budget.weight_gib - p.budget.weight_gib) * gib - lm_head).abs() < 1.0, "one matrix fewer resident");
    assert_eq!(p.budget.decode_bytes_per_token_gb, base.budget.decode_bytes_per_token_gb, "lm_head is still read every token");
}

#[test]
fn resident_parameters_and_fixed_state_are_counted_separately() {
    let s = spec_of(&raw()).unwrap();
    let h = s.hybrid.as_ref().unwrap();
    let params = plan::hybrid_param_bytes(&s, h);
    let get = |n: &str| params.iter().find(|(k, _)| *k == n).unwrap().1;
    assert_eq!(get("gdn_conv_filters"), 36.0 * 10_240.0 * 4.0 * 2.0); // 2,949,120 B
    assert_eq!(get("hc_norms"), 97.0 * 10_240.0 * 4.0);
    // With no context, KV/state is exactly the fixed recurrent state: FP32 state + BF16 conv state.
    let p0 = plan_at(&s, 0);
    let fixed = 36.0 * (48.0 * 128.0 * 128.0 * 4.0 + 10_240.0 * 3.0 * 2.0);
    assert!((p0.budget.kv_gib_at_ctx * (1u64 << 30) as f64 - fixed).abs() < 1.0, "{}", p0.budget.kv_gib_at_ctx);
    // Decode traffic is unchanged by the residency accounting.
    assert!(close(p0.budget.decode_bytes_per_token_ctx_free_gb.unwrap(), 7.338, 0.01));
}

#[test]
fn formats_the_planner_cannot_honor_are_rejected() {
    let mut v = raw();
    ql(&mut v).insert("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("HyperConnection"));
    let mut v = raw();
    ql(&mut v).insert("mtp.layers.48.mlp.experts".into(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("one MTP layer"));
}

// ---- SHA-783: codex-review round 3 follow-ups on the qwen4_exp plan ----

#[test]
fn a_planned_only_model_is_refused_before_any_cuda_call() {
    // `require_generated` is host-only; `verify` calls it before creating the CUDA engine. Every
    // valid hybrid now generates its HyperConnection kernels, so the refusal is checked on a
    // manifest whose entries are all planned.
    let mut g = codegen::generate(&plan_of(&spec_of(&nothing_generated()).unwrap()));
    g.kernels.iter_mut().for_each(|k| k.status = "planned");
    let err = format!("{:#}", codegen::require_generated(&g, "Qwen4ExpForConditionalGeneration").unwrap_err());
    assert!(err.contains("Qwen4ExpForConditionalGeneration") && err.contains("no kernels are generated"), "{err}");
    let llama = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    assert!(codegen::require_generated(&codegen::generate(&plan_of(&llama)), "llama").is_ok());
    assert!(codegen::require_generated(&codegen::generate(&plan_of(&spec_of(&raw()).unwrap())), "flash next").is_ok(), "its expert and projection GEMVs are generated");
}

#[test]
fn only_the_model_level_lm_head_sets_the_head_format() {
    let base = plan_of(&spec_of(&raw()).unwrap());
    let mut v = raw();
    ql(&mut v).insert("model.language_model.layers.0.aux_lm_head".into(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    let p = plan_of(&spec_of(&v).unwrap());
    let head = p.ops.iter().find(|o| o.name == "lm_head").unwrap();
    assert_eq!(head.format, Some(WeightFormat::Bf16));
    assert_eq!((p.budget.weight_gib, p.budget.decode_bytes_per_token_gb), (base.budget.weight_gib, base.budget.decode_bytes_per_token_gb));
    assert!(p.notes.iter().any(|n| n.contains("not used by the plan") && n.contains("aux_lm_head")), "{:#?}", p.notes);
    // A real head entry is honored.
    let mut v = raw();
    ql(&mut v).insert("lm_head".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&spec_of(&v).unwrap());
    assert_eq!(p.ops.iter().find(|o| o.name == "lm_head").unwrap().format, Some(WeightFormat::Mxfp8));
}

#[test]
fn mtp_key_and_value_projections_are_priced_separately() {
    let base = plan_of(&spec_of(&raw()).unwrap());
    let mut v = raw();
    ql(&mut v).insert("mtp.layers.0.self_attn.v_proj".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&spec_of(&v).unwrap());
    // v_proj is 512 x 2560: BF16 (2 B) -> MXFP8 (1.03125 B) saves 1,269,760 B; k_proj stays BF16.
    let delta = (base.budget.weight_gib - p.budget.weight_gib) * (1u64 << 30) as f64;
    assert!((delta - 512.0 * 2560.0 * (2.0 - 1.03125)).abs() < 1.0, "{delta}");
    assert!(!unused_entries(&p).contains(&"mtp.layers.0.self_attn.v_proj".to_string()), "the v_proj entry is consumed: {:#?}", p.notes);
}

#[test]
fn the_top_level_model_type_identifies_qwen4_exp() {
    let mut v = raw();
    v["text_config"].as_object_mut().unwrap().remove("model_type");
    let p = plan_of(&spec_of(&v).unwrap());
    assert!(p.model.hybrid.is_some());
    assert_eq!(generated(&codegen::generate(&p)).0, with_gdn_prefill(with_qsa_prefill(with_hc_prefill(with_input_prefill(with_grouped_prefill(with_mx8_gemms(with_decode_runtime(with_indexer(&FLASH_NEXT_KERNELS), true, true), &MX8_GEMMS))), &HC_PREFILL))));
}

#[test]
fn moe_top_k_must_be_between_one_and_the_expert_count() {
    for k in [0, 513] {
        let mut v = raw();
        v["text_config"]["num_experts_per_tok"] = json!(k);
        assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("num_experts_per_tok"), "top-k {k}");
    }
}

#[test]
fn a_format_override_can_skip_a_malformed_layer_map() {
    let cfg = json!({"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000,
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {"layers.0.self_attn.o_proj": null}}});
    let s = ModelSpec::from_json(&cfg.to_string(), Some(WeightFormat::Bf16)).unwrap();
    assert_eq!((s.weights, s.formats.is_empty(), s.declared_mixed), (WeightFormat::Bf16, true, true));
    assert!(format!("{:#}", spec_of(&cfg).unwrap_err()).contains("layers.0.self_attn.o_proj"));
}

// ---- SHA-783 round 1 follow-ups ----

#[test]
fn a_format_override_skips_malformed_quantization_fields() {
    let cfg = json!({"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000,
        "quantization_config": {"quant_method": "awq", "bits": "4", "group_size": 128}});
    assert_eq!(ModelSpec::from_json(&cfg.to_string(), Some(WeightFormat::Bf16)).unwrap().weights, WeightFormat::Bf16);
    assert!(format!("{:#}", spec_of(&cfg).unwrap_err()).contains("quantization_config"));
    // A mixed checkpoint with a malformed field is still recognized as mixed under an override.
    let mixed = json!({"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000,
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "group_size": "x"}});
    assert!(ModelSpec::from_json(&mixed.to_string(), Some(WeightFormat::Bf16)).unwrap().declared_mixed);
}

#[test]
fn each_mtp_shared_expert_projection_is_priced_at_its_own_format() {
    let base = plan_of(&spec_of(&raw()).unwrap()).budget.weight_gib;
    let one = 640.0 * 2560.0 * (2.0 - 1.03125); // one 640 x 2560 matrix, BF16 -> MXFP8
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        let mut v = raw();
        ql(&mut v).insert(format!("mtp.layers.0.mlp.shared_expert.{proj}"), json!({"quant_algo": "MXFP8", "group_size": 32}));
        let p = plan_of(&spec_of(&v).unwrap());
        let delta = (base - p.budget.weight_gib) * (1u64 << 30) as f64;
        assert!((delta - one).abs() < 1.0, "{proj}: {delta}");
        assert!(!unused_entries(&p).contains(&format!("mtp.layers.0.mlp.shared_expert.{proj}")), "{proj} entry consumed");
    }
}

#[test]
fn auxiliary_paths_never_stand_in_for_ple_or_mtp_modules() {
    let base = plan_of(&spec_of(&raw()).unwrap());
    for aux in ["model.language_model.layers.0.aux.ple.key_proj", "mtp.layers.0.aux.self_attn.v_proj"] {
        let mut v = raw();
        ql(&mut v).insert(aux.into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
        let p = plan_of(&spec_of(&v).unwrap());
        assert_eq!((p.budget.weight_gib, p.budget.decode_bytes_per_token_gb), (base.budget.weight_gib, base.budget.decode_bytes_per_token_gb), "{aux}");
        assert!(p.notes.iter().any(|n| n.contains("not used by the plan") && n.contains(aux)), "{aux} reported unused");
    }
    // The genuine paths are honored.
    let mut v = raw();
    ql(&mut v).insert("model.language_model.layers.1.ple.key_proj".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&spec_of(&v).unwrap());
    assert_eq!(p.ops.iter().find(|o| o.name == "ple_key_proj").unwrap().format, Some(WeightFormat::Mxfp8));
}

// ---- SHA-783 round 2 follow-ups ----

#[test]
fn the_ple_table_is_recognized_at_its_model_level_path() {
    let mut v = raw();
    ql(&mut v).remove("model.language_model.layers.1.ple.ple_embedding.ngram_embedding").unwrap();
    let bf16 = plan_of(&spec_of(&v).unwrap());
    ql(&mut v).insert("model.language_model.ple_embedding.ngram_embedding".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&spec_of(&v).unwrap());
    assert!(!unused_entries(&p).contains(&"model.language_model.ple_embedding.ngram_embedding".to_string()), "the model-level table entry is consumed: {:#?}", p.notes);
    // 320,000,000 rows x 160 elements, BF16 (2 B) -> MXFP8 (1.03125 B), resident; 16 rows per token decoded.
    let gib = (1u64 << 30) as f64;
    let resident = (bf16.budget.weight_gib - p.budget.weight_gib) * gib;
    assert!((resident - 320_000_000.0 * 160.0 * (2.0 - 1.03125)).abs() < 1e3, "{resident}");
    let decode = (bf16.budget.decode_bytes_per_token_gb - p.budget.decode_bytes_per_token_gb) * 1e9;
    assert!((decode - 16.0 * 160.0 * (2.0 - 1.03125)).abs() < 1e-3, "{decode}");
}

#[test]
fn ple_entries_only_count_at_the_configured_ple_layer() {
    let base = plan_of(&spec_of(&raw()).unwrap());
    let mut v = raw();
    ql(&mut v).insert("model.language_model.layers.999.ple.key_proj".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&spec_of(&v).unwrap());
    assert_eq!((p.budget.weight_gib, p.budget.decode_bytes_per_token_gb), (base.budget.weight_gib, base.budget.decode_bytes_per_token_gb));
    assert!(p.notes.iter().any(|n| n.contains("not used by the plan") && n.contains("layers.999.ple.key_proj")));
    // The configured placement (ple_layer_ids [2]) and the layer the checkpoint files it under (1) both count.
    for l in [1, 2] {
        let mut v = raw();
        ql(&mut v).insert(format!("model.language_model.layers.{l}.ple.key_proj"), json!({"quant_algo": "MXFP8", "group_size": 32}));
        let p = plan_of(&spec_of(&v).unwrap());
        assert_eq!(p.ops.iter().find(|o| o.name == "ple_key_proj").unwrap().format, Some(WeightFormat::Mxfp8), "layer {l}");
    }
}

#[test]
fn an_absent_mtp_shared_expert_leaves_its_entries_unused() {
    let mut v = raw();
    v["text_config"]["shared_expert_intermediate_size"] = json!(0);
    for l in 0..48 {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            ql(&mut v).remove(&format!("model.language_model.layers.{l}.mlp.shared_expert.{proj}"));
        }
    }
    ql(&mut v).insert("mtp.layers.0.mlp.shared_expert.up_proj".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&spec_of(&v).unwrap());
    assert!(p.notes.iter().any(|n| n.contains("not used by the plan") && n.contains("mtp.layers.0.mlp.shared_expert.up_proj")), "{:#?}", p.notes);
}

// ---- archive review (swesty/sparkforge#12) ----

#[test]
fn moe_without_n_shared_experts_has_no_shared_expert() {
    let s = ModelSpec::from_json(&json!({"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000,
        "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 768}).to_string(), None).unwrap();
    let e = s.moe.unwrap();
    assert_eq!((e.shared_experts, e.shared_intermediate), (0, 0));
}

#[test]
fn an_override_also_skips_a_nested_quantization_conflict() {
    let mut v = json!({"text_config": {"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000,
        "quantization_config": {"quant_method": "awq", "bits": "4", "group_size": 128}},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}});
    assert_eq!(ModelSpec::from_json(&v.to_string(), Some(WeightFormat::Bf16)).unwrap().weights, WeightFormat::Bf16);
    assert!(format!("{:#}", spec_of(&v).unwrap_err()).contains("different quantization_config"));
    // A mixed-precision declaration at either level survives the override.
    v["quantization_config"] = json!({"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"});
    assert!(ModelSpec::from_json(&v.to_string(), Some(WeightFormat::Bf16)).unwrap().declared_mixed);
}

// ---- SHA-785: formats from the checkpoint's module identities ----

/// Tensor names laid out as in the Flash Next checkpoint (one `.weight` per module is enough for
/// identities; the real checkpoint adds scales beside them): every text layer by kind, all routed
/// experts, the PLE at `layers.1`, one MTP layer at index 0, and `lm_head` unless tied.
/// The tensor names of a checkpoint for `s`, laid out like the reference (see `common`).
fn checkpoint_names(s: &ModelSpec) -> Vec<String> {
    names_with_ple(s, &format!("layers.{}.ple", s.hybrid.as_ref().unwrap().ple.layer_ids[0] - 1))
}

fn names_with_ple(s: &ModelSpec, ple: &str) -> Vec<String> {
    common::hybrid_tensors(s, ple, 0).into_iter().map(|t| t.0).collect()
}

fn resolved(v: &Value) -> anyhow::Result<ModelSpec> {
    let mut s = spec_of(v)?;
    let names = checkpoint_names(&s);
    s.resolve_modules(names.iter().map(String::as_str))?;
    Ok(s)
}

#[test]
fn a_checkpoint_resolved_plan_matches_the_config_plan_for_the_real_map() {
    let by_path = plan_of(&spec_of(&raw()).unwrap());
    let exact = plan_of(&resolved(&raw()).unwrap());
    assert_eq!(exact.budget.weight_gib, by_path.budget.weight_gib);
    assert_eq!(exact.budget.decode_bytes_per_token_gb, by_path.budget.decode_bytes_per_token_gb);
    // The second MTP expert entry names index 48; the checkpoint's one MTP layer is index 0.
    assert_eq!(unused_entries(&exact), vec!["mtp.layers.48.mlp.experts".to_string()]);
}

#[test]
fn overlapping_entries_must_agree_on_every_module_they_cover() {
    // Two entries that cover the same table modules: agreeing is fine, disagreeing is an error
    // naming both entries and the module.
    let mut v = raw();
    ql(&mut v).insert("model.language_model.layers.1.ple.ple_embedding".into(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    let p = plan_of(&resolved(&v).unwrap());
    assert!(!unused_entries(&p).contains(&"model.language_model.layers.1.ple.ple_embedding".to_string()));
    ql(&mut v).insert("model.language_model.layers.1.ple.ple_embedding".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let err = format!("{:#}", resolved(&v).unwrap_err());
    assert!(err.contains("model.language_model.layers.1.ple.ple_embedding ")
        && err.contains("model.language_model.layers.1.ple.ple_embedding.ngram_embedding")
        && err.contains("conflicting formats"), "{err}");
}

#[test]
fn an_alias_that_names_no_checkpoint_module_is_unused_not_honored() {
    // codex-review fp:198fb71ba126: the bare `ple_embedding.ngram_embedding` was accepted beside
    // the real `layers.1.ple...` entry without the two being compared. In the checkpoint the
    // table lives under `layers.1.ple`, so the bare path covers nothing: it is reported, and the
    // table keeps the real entry's NVFP4 price.
    let base = plan_of(&resolved(&raw()).unwrap());
    let mut v = raw();
    ql(&mut v).insert("model.language_model.ple_embedding.ngram_embedding".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&resolved(&v).unwrap());
    assert!(unused_entries(&p).contains(&"model.language_model.ple_embedding.ngram_embedding".to_string()), "{:#?}", p.notes);
    assert_eq!(p.budget.weight_gib, base.budget.weight_gib);
    let table = |p: &plan::Plan| p.ops.iter().find(|o| o.name == "ple_ngram_gather").unwrap().format;
    assert_eq!(table(&p), table(&base));
    assert_ne!(table(&p), Some(WeightFormat::Mxfp8));
}

#[test]
fn a_stale_mtp_index_never_prices_the_draft_layer() {
    // codex-review fp:8b1d8ca98265: `mtp.layers.999.self_attn.v_proj` used to price the real draft
    // projection because any index matched. With the checkpoint, index 999 holds no module; from
    // the config alone, it is beyond the one configured MTP layer. Either way it is unused.
    let mut v = raw();
    ql(&mut v).insert("mtp.layers.999.self_attn.v_proj".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    for (label, base, p) in [
        ("checkpoint", plan_of(&resolved(&raw()).unwrap()), plan_of(&resolved(&v).unwrap())),
        ("config", plan_of(&spec_of(&raw()).unwrap()), plan_of(&spec_of(&v).unwrap())),
    ] {
        assert_eq!(p.budget.weight_gib, base.budget.weight_gib, "{label}");
        assert!(unused_entries(&p).contains(&"mtp.layers.999.self_attn.v_proj".to_string()), "{label}: {:#?}", p.notes);
    }
}

#[test]
fn a_tied_head_has_the_embedding_format_and_one_resident_copy() {
    // codex-review fp:794525984166: with tied weights, lm_head ignored a format declared under
    // embed_tokens. Tied, the head is the embedding matrix, so an MXFP8 embedding makes an MXFP8
    // head, counted once.
    let mut v = raw();
    v["tie_word_embeddings"] = json!(true);
    if let Some(t) = v.get_mut("text_config") { t["tie_word_embeddings"] = json!(true); }
    let bf16 = plan_of(&spec_of(&v).unwrap());
    ql(&mut v).insert("model.language_model.embed_tokens".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let (s_cfg, s_ck) = (spec_of(&v).unwrap(), resolved(&v).unwrap());
    assert!(s_cfg.tie_embeddings);
    let gib = (1u64 << 30) as f64;
    let once = 248_320.0 * 2560.0 * (2.0 - 1.03125);
    for (label, p) in [("config", plan_of(&s_cfg)), ("checkpoint", plan_of(&s_ck))] {
        assert_eq!(p.ops.iter().find(|o| o.name == "lm_head").unwrap().format, Some(WeightFormat::Mxfp8), "{label}");
        let saved = (bf16.budget.weight_gib - p.budget.weight_gib) * gib;
        assert!((saved - once).abs() < 1e3, "{label}: resident once, saved {saved} vs {once}");
        assert!(!unused_entries(&p).contains(&"model.language_model.embed_tokens".to_string()), "{label}");
    }
}

// ---- SHA-785: codex-review cycle 1 follow-ups ----

fn resolved_with(v: &Value, extra: &[&str]) -> anyhow::Result<ModelSpec> {
    let mut s = spec_of(v)?;
    let mut names = checkpoint_names(&s);
    names.extend(extra.iter().map(|e| e.to_string()));
    s.resolve_modules(names.iter().map(String::as_str))?;
    Ok(s)
}

#[test]
fn a_tied_head_entry_that_disagrees_with_the_embedding_is_rejected() {
    let mut v = raw();
    v["tie_word_embeddings"] = json!(true);
    if let Some(t) = v.get_mut("text_config") { t["tie_word_embeddings"] = json!(true); }
    ql(&mut v).insert("model.language_model.embed_tokens".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    ql(&mut v).insert("lm_head".into(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    let err = format!("{:#}", spec_of(&v).unwrap_err());
    assert!(err.contains("tied") && err.contains("lm_head") && err.contains("embed_tokens"), "config: {err}");
    // From a checkpoint that also holds an lm_head tensor, the same conflict is caught on resolve.
    ql(&mut v).remove("lm_head");
    let mut s = spec_of(&v).unwrap();
    let mut names = checkpoint_names(&s);
    names.push("lm_head.weight".into());
    s.formats.modules.insert("lm_head".into(), WeightFormat::Nvfp4);
    let err = format!("{:#}", s.resolve_modules(names.iter().map(String::as_str)).unwrap_err());
    assert!(err.contains("tied") && err.contains("one format"), "checkpoint: {err}");
}

#[test]
fn a_ple_table_split_across_formats_is_rejected() {
    // The planner prices the table as one format. One shard declared MXFP8 and another left at
    // the default is a table it can't price, so resolution refuses it instead of collapsing it.
    let mut v = raw();
    ql(&mut v).remove("model.language_model.layers.1.ple.ple_embedding.ngram_embedding").unwrap();
    ql(&mut v).insert("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let err = format!("{:#}", resolved_with(&v, &["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"]).unwrap_err());
    assert!(err.contains("ngram_embedding") && err.contains("mixed formats"), "{err}");
}

#[test]
fn checkpoint_mtp_layers_must_be_the_configured_ones() {
    // An extra live index (mtp.layers.48 tensors beside the one configured layer) is diagnosed
    // instead of letting its default format reprice layer 0.
    let mut v = raw();
    ql(&mut v).insert("mtp.layers.0.self_attn.v_proj".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let err = format!("{:#}", resolved_with(&v, &["mtp.layers.48.self_attn.v_proj.weight"]).unwrap_err());
    assert!(err.contains("MTP layer") && err.contains("48"), "{err}");
    assert!(resolved_with(&v, &[]).is_ok());
}

#[test]
fn an_entry_whose_modules_the_plan_never_prices_is_reported() {
    // The vision tower's experts exist in the checkpoint, so the entry covers modules, but no
    // text op uses them: it is still reported as unused, and text layer 0's experts keep NVFP4.
    let mut v = raw();
    ql(&mut v).insert("model.visual.layers.0.mlp.experts".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let base = plan_of(&resolved(&raw()).unwrap());
    let p = plan_of(&resolved_with(&v, &["model.visual.layers.0.mlp.experts.0.up_proj.weight"]).unwrap());
    assert!(unused_entries(&p).contains(&"model.visual.layers.0.mlp.experts".to_string()), "{:#?}", p.notes);
    assert_eq!(p.budget.weight_gib, base.budget.weight_gib);
}

#[test]
fn the_embedding_stays_bf16_whatever_the_general_weight_format() {
    // `--format nvfp4` sets the linears' format; the embedding table stays BF16 unless an entry
    // quantizes it, in its resident bytes and its decode gather.
    let s = ModelSpec::from_json(&raw().to_string(), Some(WeightFormat::Nvfp4)).unwrap();
    assert_eq!(s.weights, WeightFormat::Nvfp4);
    let p = plan_of(&s);
    let gather = p.ops.iter().find(|o| o.name == "embed_gather").unwrap();
    assert_eq!(gather.format, Some(WeightFormat::Bf16));
    assert!((gather.bytes_per_token - 2560.0 * 2.0).abs() < 1e-9, "{}", gather.bytes_per_token);
}

// ---- SHA-785: codex-review cycle 2 follow-ups ----

#[test]
fn a_model_level_ple_table_split_across_formats_is_rejected() {
    // The PLE at model level (`ple.`) instead of under layer 1: one shard MXFP8 and the rest at the
    // default is a table the planner can't price as one format.
    let mut v = raw();
    ql(&mut v).remove("model.language_model.layers.1.ple.ple_embedding.ngram_embedding").unwrap();
    ql(&mut v).insert("model.language_model.ple.ple_embedding.ngram_embedding.shard_0".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let mut s = spec_of(&v).unwrap();
    let names = names_with_ple(&s, "ple");
    let err = format!("{:#}", s.resolve_modules(names.iter().map(String::as_str)).unwrap_err());
    assert!(err.contains("ple.ple_embedding.ngram_embedding") && err.contains("mixed formats"), "{err}");
}

#[test]
fn more_than_one_mtp_layer_is_refused_before_formats_matter() {
    // codex-review fp:752cfe280501 (two MTP layers in different formats priced at one) can't
    // reach the planner: a config with more than one MTP layer is refused when parsed.
    let mut v = raw();
    fn set_mtp(v: &mut Value) {
        if let Some(o) = v.as_object_mut() {
            for (k, x) in o.iter_mut() {
                if k == "mtp_num_hidden_layers" { *x = json!(2); }
                if k == "mtp" { if let Some(n) = x.get_mut("num_hidden_layers") { *n = json!(2); } }
                set_mtp(x);
            }
        }
    }
    set_mtp(&mut v);
    let err = format!("{:#}", spec_of(&v).unwrap_err());
    assert!(err.contains("at most one MTP layer"), "{err}");
}

#[test]
fn mtp_layer_indices_must_be_canonical() {
    let err = format!("{:#}", resolved_with(&raw(), &["mtp.layers.00.self_attn.v_proj.weight"]).unwrap_err());
    assert!(err.contains("mtp.layers.00") && err.contains("canonical"), "{err}");
}

#[test]
fn every_spelling_of_a_tied_head_must_agree() {
    let mut v = raw();
    v["tie_word_embeddings"] = json!(true);
    if let Some(t) = v.get_mut("text_config") { t["tie_word_embeddings"] = json!(true); }
    for k in ["model.language_model.embed_tokens", "lm_head"] {
        ql(&mut v).insert(k.into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    }
    spec_of(&v).unwrap(); // agreeing spellings
    ql(&mut v).insert("model.lm_head".into(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    let err = format!("{:#}", spec_of(&v).unwrap_err());
    assert!(err.contains("model.lm_head") && (err.contains("tied") || err.contains("conflicting")), "{err}");
}

#[test]
fn tensors_kept_under_a_projection_never_reprice_it() {
    // codex-review fp:708c7a7b8993: layer 3's q_proj has no entry (BF16 default) and only an
    // observer's tensor under it is declared MXFP8. Pricing q_proj looks at q_proj itself, so the
    // projection stays BF16 and the observer entry is reported unused.
    let mut v = raw();
    ql(&mut v).remove("model.language_model.layers.3.self_attn.q_proj").unwrap();
    let base = plan_of(&resolved(&v).unwrap());
    ql(&mut v).insert("model.language_model.layers.3.self_attn.q_proj.observer".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let s = resolved_with(&v, &["model.language_model.layers.3.self_attn.q_proj.observer.weight"]).unwrap();
    assert!(s.hybrid.as_ref().unwrap().schedule[3] == LayerKind::FullAttention, "layer 3 is a sparse-attention layer");
    let p = plan_of(&s);
    assert_eq!(p.budget.weight_gib, base.budget.weight_gib);
    assert!(unused_entries(&p).contains(&"model.language_model.layers.3.self_attn.q_proj.observer".to_string()), "{:#?}", p.notes);
}

#[test]
fn agreeing_overlapping_entries_are_both_used() {
    let mut v = raw();
    ql(&mut v).insert("model.language_model.layers.1.ple.ple_embedding".into(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    let p = plan_of(&resolved(&v).unwrap());
    let unused = unused_entries(&p);
    for e in ["model.language_model.layers.1.ple.ple_embedding", "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] {
        assert!(!unused.contains(&e.to_string()), "{e}: {unused:?}");
    }
}

// ---- SHA-767: codex-review cycle 3 follow-ups on #17 ----

#[test]
fn a_checkpoint_with_the_ple_table_at_two_paths_is_refused() {
    // codex-review fp:0b213af19511: the reference NVFP4 table under `layers.1.ple` plus an MXFP8
    // table at the model-level `ple_embedding.ngram_embedding`, each of one format. The planner
    // prices one table, so the checkpoint is refused naming both locations.
    let mut v = raw();
    ql(&mut v).insert("model.language_model.ple_embedding.ngram_embedding".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let err = format!("{:#}", resolved_with(&v, &[
        "model.language_model.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.ple_embedding.ngram_embedding.shard_0.weight_scale",
    ]).unwrap_err());
    assert!(err.contains("PLE n-gram tables at layers.1.ple.ple_embedding and ple_embedding") && err.contains("one table"), "{err}");
    // A PLE under layer 2 beside the one under layer 1 (both accepted paths) is refused the same way.
    let err = format!("{:#}", resolved_with(&raw(), &["model.language_model.layers.2.ple.key_proj.weight"]).unwrap_err());
    assert!(err.contains("layers.2.ple and layers.1.ple") || err.contains("layers.1.ple and layers.2.ple"), "{err}");
}

#[test]
fn shard_entries_beside_a_table_scalar_are_used() {
    // codex-review fp:884bf7a92e48: the reference table keeps `weight_scale_2` at the table's own
    // path, so a module exists there. An agreeing entry for one shard still covers part of the
    // priced table and must not be reported as unused.
    let mut v = raw();
    ql(&mut v).insert("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0".into(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    let p = plan_of(&resolved(&v).unwrap());
    let unused = unused_entries(&p);
    for e in ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding", "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0"] {
        assert!(!unused.contains(&e.to_string()), "{e}: {unused:?}");
    }
    // With per-shard entries only (no table entry), the scalar's module is not a member with a
    // format of its own, so the table is one format and priced NVFP4.
    let mut v = raw();
    ql(&mut v).remove("model.language_model.layers.1.ple.ple_embedding.ngram_embedding").unwrap();
    for j in 0..128 {
        ql(&mut v).insert(format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{j}"), json!({"quant_algo": "NVFP4", "group_size": 16}));
    }
    let p = plan_of(&resolved(&v).unwrap());
    assert_eq!(p.ops.iter().find(|o| o.name == "ple_ngram_gather").unwrap().format, Some(WeightFormat::Nvfp4));
    assert_eq!(unused_entries(&p), vec!["mtp.layers.48.mlp.experts".to_string()]);
}

#[test]
fn a_noncanonical_mtp_index_is_unused_from_the_config_too() {
    // codex-review fp:ab21934c075a: from the config alone `mtp.layers.00` parsed as layer 0. It is
    // now reported unused with the budget unchanged, as with a checkpoint; `mtp.layers.0` applies.
    let base = plan_of(&spec_of(&raw()).unwrap());
    let mut v = raw();
    ql(&mut v).insert("mtp.layers.00.self_attn.v_proj".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&spec_of(&v).unwrap());
    assert_eq!(p.budget.weight_gib, base.budget.weight_gib);
    assert!(unused_entries(&p).contains(&"mtp.layers.00.self_attn.v_proj".to_string()), "{:#?}", p.notes);
    let mut v = raw();
    ql(&mut v).insert("mtp.layers.0.self_attn.v_proj".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_of(&spec_of(&v).unwrap());
    assert!(p.budget.weight_gib < base.budget.weight_gib);
    assert!(!unused_entries(&p).contains(&"mtp.layers.0.self_attn.v_proj".to_string()));
}

#[test]
fn a_projection_present_only_as_an_observer_subtree_is_an_error() {
    // codex-review fp:93d321fef646: layer 3's q_proj tensors are missing, and only an observer's
    // tensor under it is declared MXFP8. A projection is looked up at its exact path, so the
    // observer never prices it, and resolution fails naming the missing module.
    let mut v = raw();
    ql(&mut v).remove("model.language_model.layers.3.self_attn.q_proj").unwrap();
    ql(&mut v).insert("model.language_model.layers.3.self_attn.q_proj.observer".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let mut s = spec_of(&v).unwrap();
    let mut names: Vec<String> = checkpoint_names(&s).into_iter().filter(|n| !n.starts_with("model.language_model.layers.3.self_attn.q_proj.")).collect();
    names.push("model.language_model.layers.3.self_attn.q_proj.observer.weight".into());
    let err = format!("{:#}", s.resolve_modules(names.iter().map(String::as_str)).unwrap_err());
    assert!(err.contains("no tensors for 1 module") && err.contains("layers.3.self_attn.q_proj"), "{err}");
    assert!(s.resolved.is_none(), "a failed resolution leaves the spec unresolved");
}

#[test]
fn the_checkpoint_layout_is_checked_module_by_module_on_resolve() {
    // Any module the plan prices, missing from the checkpoint, fails resolution by name: a
    // GDN norm, an expert, a PLE table shard, an MTP mixer.
    let s = spec_of(&raw()).unwrap();
    for gone in ["model.language_model.layers.0.linear_attn.norm.weight", "model.language_model.layers.5.mlp.experts.511.down_proj.",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.", "mtp.hyper_connection_mixer.hc_norm.weight"] {
        let names: Vec<String> = checkpoint_names(&s).into_iter().filter(|n| !n.starts_with(gone)).collect();
        let mut s = s.clone();
        let err = format!("{:#}", s.resolve_modules(names.iter().map(String::as_str)).unwrap_err());
        let module = gone.trim_end_matches('.').trim_end_matches(".weight");
        assert!(err.contains(sparkforge::modules::canonical(module)), "{gone}: {err}");
    }
}

// ---- SHA-767: codex-review cycle 1 follow-ups on #18 ----

#[test]
fn an_extra_table_shard_or_expert_is_refused_on_resolve() {
    // fp:a93bb1c2cb52: a live `shard_128` beside the 128 configured shards, with an agreeing NVFP4
    // entry, would be covered (and its entry used) without being budgeted. Resolution names it;
    // an expert beyond the configured 512 is refused the same way.
    let mut v = raw();
    let shard = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_128";
    ql(&mut v).insert(shard.into(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    let err = format!("{:#}", resolved_with(&v, &[&format!("{shard}.weight")]).unwrap_err());
    assert!(err.contains("also holds layers.1.ple.ple_embedding.ngram_embedding.shard_128") && err.contains("split_ngram_parts is 128"), "{err}");
    let err = format!("{:#}", resolved_with(&raw(), &["model.language_model.layers.7.mlp.experts.512.up_proj.weight"]).unwrap_err());
    assert!(err.contains("layers.7.mlp.experts.512") && err.contains("doesn't price"), "{err}");
}

// ---- SHA-767: codex-review cycle 2 follow-ups on #18 ----

#[test]
fn a_module_kept_inside_an_expert_is_refused_on_resolve() {
    // fp:901f1e212e37: an observer inside expert 0 with an agreeing NVFP4 entry would be covered
    // by the experts group, and its entry used, though the budget prices only the three projections.
    let mut v = raw();
    let obs = "model.language_model.layers.0.mlp.experts.0.observer";
    ql(&mut v).insert(obs.into(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    let err = format!("{:#}", resolved_with(&v, &[&format!("{obs}.weight")]).unwrap_err());
    assert!(err.contains("layers.0.mlp.experts.0.observer") && err.contains("doesn't price"), "{err}");
}

#[test]
fn flash_next_expert_gemvs_get_split_k_plans() {
    let p = plan_of(&spec_of(&raw()).unwrap());
    let g = |l: &str| p.gemv.iter().find(|g| g.linear == l).and_then(|g| g.fp4.clone()).unwrap();
    let gu = g("expert_gate_up");
    assert_eq!((gu.splits, gu.grid, gu.workspace_bytes, gu.counter_bytes), (5, [3, 5, 10], 256_000, 800));
    let d = g("expert_down");
    assert_eq!((d.splits, d.grid), (3, [5, 3, 10]));
    // Only the NVFP4 experts get the FP4 GEMV; the MXFP8 and BF16 linears do not.
    assert!(p.gemv.iter().filter(|g| g.fp4.is_some()).all(|g| g.linear.starts_with("expert_")), "{:?}",
        p.gemv.iter().filter(|g| g.fp4.is_some()).map(|g| &g.linear).collect::<Vec<_>>());
}

#[test]
fn the_context_estimate_counts_only_completed_groups_and_the_positions_selected() {
    let s = spec_of(&raw()).unwrap();
    let h = s.hybrid.as_ref().unwrap();
    // Per layer: 1,024 bytes of FP8 K and V per gathered token, 256 bytes per scanned group; 12 layers.
    let want = |tokens: f64, groups: f64| (tokens * 1024.0 + groups * 256.0) * 12.0;
    // Context 3: no completed group, so no scan; the 3 trailing tokens are gathered.
    assert_eq!(plan::hybrid_ctx_bytes(&s, h, 3), want(3.0, 0.0));
    // Context 5: one completed group (not two), and its 4 tokens plus token 4.
    assert_eq!(plan::hybrid_ctx_bytes(&s, h, 5), want(5.0, 1.0));
    // Aligned above the budget: 512 groups of 4 and no trailing tokens.
    assert_eq!(plan::hybrid_ctx_bytes(&s, h, 32768), want(2048.0, 8192.0));
    // Unaligned: the 3 trailing tokens are real positions now.
    assert_eq!(plan::hybrid_ctx_bytes(&s, h, 32771), want(2051.0, 8192.0));
}

#[test]
fn the_indexer_stays_planned_when_its_select_kernel_does_not_fit_shared_memory() {
    let s = spec_of(&raw()).unwrap();
    // 4 heads x 128 x 4 B of query, 4,096 x 8 B of candidate keys, a 512-key window, the histogram,
    // info and flag: 39,956 B, under the 48 KiB static limit on GB10.
    let qi = plan_of(&s).qsa_indexer.unwrap();
    assert_eq!(qi.select_smem_bytes, 39_956);
    // A target with 16 KiB per block keeps the indexer planned, says why, and emits neither kernel.
    let mut small = GB10.clone();
    small.smem_per_block_optin = 16 * 1024;
    let p = plan::build(&s, &small, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None });
    assert!(p.qsa_indexer.is_none());
    assert!(p.notes.iter().any(|n| n.contains("qsa_index_select needs 39956 B of static shared memory, above the 16384 B")), "{:#?}", p.notes);
    let g = codegen::generate(&p);
    assert!(!generated(&g).0.iter().any(|k| INDEXER.contains(k)));
    assert!(g.kernels.iter().any(|k| k.entry == "qsa_indexer_score_topk" && k.status == "planned"));
    // 24 index heads need 50,196 B, past the 48 KiB a block can declare statically, even on GB10.
    let mut v = raw();
    v["text_config"]["indexer_n_heads"] = json!(24);
    let p = plan_of(&spec_of(&v).unwrap());
    assert!(p.qsa_indexer.is_none(), "{:?}", p.qsa_indexer);
    // 8,388,608 heads put the query term at exactly 2^32 bytes: summed in u64 it can't wrap to
    // 37,908 B (under the limit) or panic, and the note gives the true size.
    assert_eq!(plan::qsa_select_smem_bytes(8_388_608, 128, 512), (1u128 << 32) + 37_908);
    // 2^31 heads of dim 2^31 put the query term at 2^64 bytes, past u64: in u128 it neither panics
    // (debug) nor wraps to 37,908 B (release), and stays over the limit.
    let huge = plan::qsa_select_smem_bytes(1 << 31, 1 << 31, 512);
    assert_eq!(huge, (1u128 << 64) + 37_908);
    assert!(huge > u128::from(plan::STATIC_SMEM_LIMIT));
    v["text_config"]["indexer_n_heads"] = json!(8_388_608);
    let p = plan_of(&spec_of(&v).unwrap());
    assert!(p.qsa_indexer.is_none(), "{:?}", p.qsa_indexer);
    assert!(p.notes.iter().any(|n| n.contains("qsa_index_select needs 4295005204 B")), "{:#?}", p.notes);
}

/// The step pipe reads layer i's output where the next kernel wrote it. Only the layer before the PLE
/// layer has no such place, wherever the checkpoint puts the PLE module.
#[test]
fn every_layer_boundary_of_a_decode_step_is_found_in_its_launches() {
    use sparkforge::engine::{binding::Buffer, program::{DecodeProgram, Stage}, steps::{boundaries, Boundary}};
    let plan = plan_of(&spec_of(&raw()).unwrap());
    let generated = codegen::generate(&plan);
    for ple in [1, 2] {
        let program = DecodeProgram::build(&plan, ple).unwrap();
        let mut bound = program.bind(&generated).unwrap();
        let got = boundaries(&bound, 48).unwrap();
        assert_eq!(got.len(), 49);
        assert_eq!(got[0], Boundary::Stored(Buffer::Output(Stage::Embed, "wide")));
        assert_eq!(got[48], Boundary::Stored(Buffer::Output(Stage::MixFinal, "wide")));
        for layer in 1..48 {
            let want = if layer == ple {
                Boundary::Combined {
                    state: Buffer::Output(Stage::MixMoe { layer: layer - 1 }, "wide"),
                    block: Buffer::Output(Stage::Moe { layer: layer - 1 }, "block"),
                    injection: Buffer::View(Stage::MixMoe { layer: layer - 1 }, "down", 640),
                }
            } else {
                Boundary::Stored(Buffer::Output(Stage::MixAttention { layer }, "wide"))
            };
            assert_eq!(got[layer as usize], want, "PLE at layer {ple}, boundary {layer}");
        }
        // A step that never adds a layer's block has no boundary to give.
        bound.launches.retain(|l| l.stage != Stage::MixAttention { layer: 9 });
        assert!(boundaries(&bound, 48).unwrap_err().to_string().contains("layer 8's MoE block"));
    }
}

/// The host's repeat of the hyper-connection update, against the scalar reference that the mixer
/// kernels are verified with.
#[test]
fn the_combined_boundary_is_the_mixers_update() {
    use sparkforge::{engine::steps::combine, reference::{bf2f, f2bf, Rng}};
    let mut rng = Rng(1225);
    let mut row = |n: usize, scale: f32| (0..n).map(|_| f2bf(scale * rng.unif())).collect::<Vec<u16>>();
    let (state, block, injection) = (row(4 * 512, 3.0), row(512, 2.0), row(4, 9.0));
    let got = combine(&state, &block, &injection).unwrap();
    let mut off = 0;
    for (i, &v) in got.iter().enumerate() {
        let gate = 2.0 / (1.0 + (-f64::from(bf2f(injection[i / 512])) / 4.0).exp());
        let want = sparkforge::hc::f2bf(f64::from(bf2f(state[i])) + gate * f64::from(bf2f(block[i % 512])));
        // f32 and f64 can fall on two sides of a BF16 tie, one step apart.
        off += usize::from(v != want);
        assert!(v.abs_diff(want) <= 1, "value {i}: {v:#x}, {want:#x}");
    }
    assert!(off <= 2, "{off} of {} values differ", got.len());
    assert!(combine(&state[1..], &block, &injection).is_err() && combine(&state, &block, &[]).is_err() && combine(&[], &[], &[0]).is_err());
}

#[test]
fn flash_next_decode_program_orders_the_ple_boundary_and_accounts_for_each_stage() {
    use sparkforge::engine::program::{DecodeProgram, Stage};

    let plan = plan_of(&spec_of(&raw()).unwrap());
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let stages: Vec<_> = program.stages.iter().map(|stage| stage.stage).collect();
    assert_eq!(&stages[..7], &[
        Stage::Embed, Stage::MixAttention { layer: 0 }, Stage::Gdn { layer: 0 },
        Stage::MixMoe { layer: 0 }, Stage::Moe { layer: 0 }, Stage::Ple { layer: 1 },
        Stage::MixAttention { layer: 1 },
    ]);
    assert_eq!(stages.iter().filter(|s| matches!(s, Stage::Gdn { .. })).count(), 36);
    assert_eq!(stages.iter().filter(|s| matches!(s, Stage::Qsa { .. })).count(), 12);
    assert_eq!(stages.iter().filter(|s| matches!(s, Stage::Moe { .. })).count(), 48);
    assert!(stages.ends_with(&[Stage::MixFinal, Stage::Head]));
    assert!((program.context_free_bytes / 1e9 - 7.34).abs() < 0.0734);
    let total_gb = (program.context_free_bytes + program.context_read_bytes) / 1e9;
    assert!((total_gb - plan.budget.decode_bytes_per_token_gb).abs() < 1e-9);
    assert!(DecodeProgram::build(&plan, 3).is_err());

    let mut invalid = plan.clone();
    let op = invalid.ops.iter_mut().find(|op| op.name == "gdn_out_proj").unwrap();
    op.per_token -= 1;
    assert!(DecodeProgram::build(&invalid, 1).unwrap_err().to_string().contains("gdn_out_proj"));
}

#[test]
fn decode_binding_uses_manifest_abi_and_distinct_runtime_buffers() {
    use sparkforge::engine::binding::Buffer;
    use sparkforge::engine::program::{DecodeProgram, Stage};

    let plan = plan_of(&spec_of(&raw()).unwrap());
    let mut generated = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let bound = program.bind(&generated).unwrap();
    assert_eq!(bound.launches.len(), 525);
    let launches = |stage| bound.launches.iter().filter(move |launch| launch.stage == stage);
    let entries = |stage| launches(stage).map(|launch| launch.kernel.entry.as_str()).collect::<Vec<_>>();
    assert_eq!(entries(Stage::Gdn { layer: 0 }), [
        "gemv_gdn_in_proj", "gdn_recurrence", "gemv_gdn_out_proj",
    ]);
    assert_eq!(entries(Stage::Qsa { layer: 3 }), [
        "gemv_qsa_in_proj", "qsa_index_prep", "qsa_index_select",
        "qsa_qk_norm_rope_kv_append", "qsa_sparse_attention", "gemv_qsa_o_proj",
    ]);
    assert_eq!(entries(Stage::Moe { layer: 0 }), [
        "moe_router", "moe_mixed_gate_up", "moe_mixed_down",
    ]);
    let [in_proj, recurrence, _] = launches(Stage::Gdn { layer: 0 }).collect::<Vec<_>>().try_into().unwrap();
    assert_eq!(in_proj.args[3], recurrence.args[0]);
    assert_eq!(in_proj.args[5], Buffer::Layer(0, "gdn_conv"));
    assert_eq!(recurrence.args[4], Buffer::Layer(0, "gdn_state"));
    assert_eq!(launches(Stage::Gdn { layer: 1 }).nth(1).unwrap().args[4], Buffer::Layer(1, "gdn_state"));

    let after_ple = launches(Stage::MixAttention { layer: 1 }).next().unwrap();
    assert_eq!(after_ple.args[2], Buffer::Output(Stage::Ple { layer: 1 }, "wide"));
    assert_eq!(after_ple.args[3], Buffer::Null);
    let index = launches(Stage::Qsa { layer: 3 }).nth(1).unwrap();
    assert_eq!(index.args[0], Buffer::View(Stage::Qsa { layer: 3 }, "projection", 26_624));
    assert_eq!(index.args[5], Buffer::Header("position"));
    let router = launches(Stage::Moe { layer: 0 }).next().unwrap();
    assert_eq!(router.args[0].checkpoint_name().as_deref(), Some("layers.0.mlp.gate.weight"));

    assert_eq!(entries(Stage::Ple { layer: 1 }), [
        "ple_ngram_gather", "gemv_ple_key_proj", "gemv_ple_value_proj", "ple_conv_norm_apply",
    ]);
    let gather = launches(Stage::Ple { layer: 1 }).next().unwrap();
    assert_eq!(gather.args[0], Buffer::Scratch("ple_rows"));
    assert_eq!(launches(Stage::Embed).next().unwrap().args[3], Buffer::Scratch("token_history"));
    assert_eq!(bound.launches.last().unwrap().args[2], Buffer::Scratch("output_tokens"));
    bound.require_complete().unwrap();
    let sampled = program.bind_with_sampling(&generated, true).unwrap();
    sampled.require_complete().unwrap();
    assert_eq!(sampled.launches.len(), bound.launches.len() + 1);
    let [partials, advance] = &sampled.launches[sampled.launches.len() - 2..] else { unreachable!() };
    assert_eq!(partials.kernel.entry, "sample_temperature_partials");
    assert_eq!(advance.kernel.entry, "sample_temperature_advance");
    assert_eq!(partials.args[3], advance.args[3]);
    assert_eq!(partials.args[6], advance.args[0]);
    let arena = program.arena(&sampled, 4, 1).unwrap();
    let workspace = arena.range(advance.args[0]).unwrap();
    assert_eq!(workspace.end - workspace.start, 12 * u64::from(GB10.sm_count));

    generated.kernels.iter_mut().find(|k| k.entry == "qsa_index_select").unwrap().args.swap(0, 1);
    assert!(program.bind(&generated).unwrap_err().to_string().contains("qsa_index_select"));
}

#[test]
fn flash_next_arena_covers_launch_views_context_and_recurrent_snapshots() {
    use sparkforge::engine::{binding::Buffer, program::{DecodeProgram, Stage}};
    let plan = plan_of(&spec_of(&raw()).unwrap());
    let generated = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let bound = program.bind(&generated).unwrap();
    let arena = program.arena(&bound, 4096, 5).unwrap();
    let bytes = |arg| {
        let range = arena.range(arg).unwrap();
        assert!(range.end <= arena.bytes());
        assert_eq!(range.start % 16, 0);
        range.end - range.start
    };
    for launch in &bound.launches {
        for &arg in &launch.args {
            if arg.checkpoint_name().is_none() && arg != Buffer::Null {
                bytes(arg);
            }
        }
    }
    assert_eq!(bytes(Buffer::Layer(3, "qsa_k")), 4096 * 512);
    assert_eq!(bytes(Buffer::Layer(3, "qsa_compressed_keys")), 1024 * 128 * 2);
    assert_eq!(bytes(Buffer::Layer(0, "gdn_state")), 48 * 128 * 128 * 4);
    assert_eq!(bytes(Buffer::View(Stage::Qsa { layer: 3 }, "projection", 26_624)), 5 * 128 * 2);
    assert_eq!(bytes(Buffer::View(Stage::MixAttention { layer: 0 }, "down", 640)), 8);
    let a = arena.range(Buffer::Layer(0, "gdn_state")).unwrap();
    let b = arena.range(Buffer::Layer(1, "gdn_state")).unwrap();
    assert!(a.end <= b.start);
    assert!(program.arena(&bound, 0, 1).is_err());
    assert!(program.arena(&bound, 4096, 0).is_err());
}

#[test]
fn a_prompt_splits_into_full_chunks_and_an_exact_final_one() {
    use sparkforge::engine::prefill::chunks;
    assert_eq!(chunks(1, 16_384).unwrap(), [0..1]);
    assert_eq!(chunks(16_384, 16_384).unwrap(), [0..16_384]);
    assert_eq!(chunks(16_385, 16_384).unwrap(), [0..16_384, 16_384..16_385]);
    assert_eq!(chunks(40_000, 16_384).unwrap(), [0..16_384, 16_384..32_768, 32_768..40_000]);
    assert!(chunks(0, 16_384).is_err());
    assert!(chunks(5, 0).is_err());
}

#[test]
fn a_16k_chunk_reuses_stage_values_without_overlapping_live_ones() {
    use sparkforge::engine::{binding::Buffer, prefill::ChunkPlan, program::{DecodeProgram, Stage}};
    use std::collections::BTreeMap;

    let plan = plan::build(&spec_of(&raw()).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 16_384, ctx: 32768, verify_rows: vec![], mtp: None });
    let generated = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let bound = program.bind(&generated).unwrap();
    let chunk = ChunkPlan::new(&program, &bound, 20_000).unwrap();
    assert_eq!(chunk.tokens(), 16_384);
    let range = |buffer| chunk.values().range(buffer).unwrap();
    let bytes = |buffer| { let r = range(buffer); r.end - r.start };
    let (wide, narrow, down) = (16_384 * 2560 * 4 * 2, 16_384 * 2560 * 2, 16_384 * (320 + 4) * 2);
    let (attention, gdn) = (Stage::MixAttention { layer: 0 }, Stage::Gdn { layer: 0 });
    assert_eq!(bytes(Buffer::Output(Stage::Embed, "wide")), wide);
    // The attention mixer leaves MXFP8 rows, a byte a value and one a block of 32, and the MoE mixer BF16 ones.
    let (mixed, moe_mixed) = (16_384 * 2640, narrow);
    assert_eq!(bytes(Buffer::Output(attention, "mixed")), mixed);
    assert_eq!(bytes(Buffer::Output(Stage::MixMoe { layer: 0 }, "mixed")), moe_mixed);
    assert_eq!(bytes(Buffer::Output(gdn, "block")), narrow);
    assert_eq!(bytes(Buffer::Output(attention, "down")), down);
    // Every token's injection comes after every token's 320 low-rank values.
    let injection = chunk.injection(attention).unwrap();
    assert_eq!((injection.start, injection.end), (range(Buffer::Output(attention, "down")).start + 16_384 * 640, range(Buffer::Output(attention, "down")).end));
    assert!(chunk.injection(gdn).is_err());
    // The final mixer runs on one token, in the decode arena.
    assert!(chunk.values().range(Buffer::Output(Stage::MixFinal, "mixed")).is_err());

    // Replay the stages in order. A stage's outputs may not touch a value that a later or the same
    // stage still reads, so writing owners into the ranges and reading them back finds any clash.
    let mut last_read = BTreeMap::new();
    for (i, launch) in bound.launches.iter().enumerate() {
        for &arg in &launch.args {
            if let Buffer::Output(stage, name) | Buffer::View(stage, name, _) = arg {
                if stage != launch.stage && stage != Stage::MixFinal {
                    last_read.insert(Buffer::Output(stage, name), i);
                }
            }
        }
    }
    // A layer's first mixer stores no streams. Its second reads what the first read, so that lives until then.
    for layer in 0..48 {
        let launches = |stage| bound.launches.iter().enumerate().filter(move |(_, l)| l.stage == stage);
        let until = launches(Stage::MixMoe { layer }).map(|(i, _)| i).max().unwrap();
        let first = Stage::MixAttention { layer };
        assert!(last_read.remove(&Buffer::Output(first, "wide")).is_some());
        for &arg in launches(first).flat_map(|(_, l)| &l.args) {
            if let Buffer::Output(stage, name) | Buffer::View(stage, name, _) = arg {
                if stage != first {
                    last_read.insert(Buffer::Output(stage, name), until);
                }
            }
        }
    }
    let mut live: Vec<Buffer> = vec![];
    let mut peak = 0;
    for stage in &program.stages {
        let first = bound.launches.iter().position(|l| l.stage == stage.stage).unwrap();
        live.retain(|value| last_read[value] >= first);
        live.extend(last_read.keys().filter(|v| matches!(v, Buffer::Output(s, _) if *s == stage.stage)));
        for (i, &a) in live.iter().enumerate() {
            assert!(range(a).end <= chunk.values().bytes());
            for &b in &live[i + 1..] {
                assert!(range(a).end <= range(b).start || range(b).end <= range(a).start, "{a:?} and {b:?} at {:?}", stage.stage);
            }
        }
        peak = peak.max(live.iter().map(|&v| bytes(v)).sum::<u64>());
    }
    // A layer's second mixer holds the state and the two blocks and injections it reads, and the three values it writes.
    assert_eq!(peak, 2 * wide + 3 * (narrow + down));
    // Its own scratch: a factor per stream, 328 f32 partial sums per stream of each token, and its reordered down weights.
    let mixer = Stage::MixMoe { layer: 7 };
    let own = [("factors", 16_384 * 4 * 4), ("partials", 16_384 * 4 * 328 * 4), ("weights", 324 * 2560 * 4 * 2)];
    for (name, size) in own {
        assert_eq!(bytes(Buffer::Output(mixer, name)), size, "{name}");
    }
    assert!(chunk.values().range(Buffer::Output(Stage::MixFinal, "partials")).is_err());
    // A QSA stage's own: the projections' values, the index queries, the rotary table and the group lists.
    let qsa = program.stages.iter().map(|s| s.stage).find(|s| matches!(s, Stage::Qsa { .. })).unwrap();
    let qsa_own = [("projection", 16_384 * 13_952 * 2), ("attention", 16_384 * 6336),
        ("index_queries", 16_384 * 1024), ("rope", 16_384 * 128), ("list", 4096 * 2056 * 4), ("counts", 4096 * 4)];
    for (name, size) in qsa_own {
        assert_eq!(bytes(Buffer::Output(qsa, name)), size, "{name}");
    }
    // A GDN stage's own: the projections' values and the convolution state it writes beside the old one.
    let gdn_own = [("projection", 16_384 * 16_480 * 2), ("attention", 16_384 * 6336), ("conv_tail", 61_440)];
    for item in &program.stages {
        for (name, size) in gdn_own.iter().filter(|_| matches!(item.stage, Stage::Gdn { .. })) {
            assert_eq!(bytes(Buffer::Output(item.stage, name)), *size, "{:?} {name}", item.stage);
        }
    }
    let during: Vec<_> = [Buffer::Output(Stage::Embed, "wide"), Buffer::Output(attention, "down"), Buffer::Output(gdn, "block")].into_iter()
        .chain(["wide", "down", "mixed", "factors", "partials"].map(|name| Buffer::Output(Stage::MixMoe { layer: 0 }, name))).map(range).collect();
    for (i, a) in during.iter().enumerate() {
        assert!(during[i + 1..].iter().all(|b| a.end <= b.start || b.end <= a.start), "{during:?}");
    }
    // The PLE stage needs more: its four inputs and its output, the decoded rows, keys and values, and
    // the nine rows that replace its history ring.
    let ple = Stage::Ple { layer: 1 };
    let own = [("embedding", narrow), ("key", wide), ("value", narrow), ("tail", 9 * 2560 * 4 * 2)];
    for (name, size) in own {
        assert_eq!(bytes(Buffer::Output(ple, name)), size, "{name}");
    }
    let (before, moe) = (Stage::MixMoe { layer: 0 }, Stage::Moe { layer: 0 });
    let during: Vec<_> = [Buffer::Output(before, "wide"), Buffer::Output(before, "down"), Buffer::Output(moe, "block"), Buffer::Output(ple, "wide")]
        .into_iter().chain(own.map(|(name, _)| Buffer::Output(ple, name))).map(range).collect();
    for (i, a) in during.iter().enumerate() {
        assert!(during[i + 1..].iter().all(|b| a.end <= b.start || b.end <= a.start), "{during:?}");
    }
    // A QSA stage needs the mixer's row and injection, its output and its own, beside what waits for the layer's second mixer: the
    // streams, block output and injection that the first one read.
    let Stage::Qsa { layer } = qsa else { unreachable!() };
    let before = (Stage::MixAttention { layer }, Stage::MixMoe { layer: layer - 1 }, Stage::Moe { layer: layer - 1 });
    let during: Vec<_> = [Buffer::Output(before.1, "wide"), Buffer::Output(before.1, "down"), Buffer::Output(before.2, "block"), Buffer::Output(before.0, "down"), Buffer::Output(before.0, "mixed"), Buffer::Output(qsa, "block")]
        .into_iter().chain(qsa_own.map(|(name, _)| Buffer::Output(qsa, name))).map(range).collect();
    for (i, a) in during.iter().enumerate() {
        assert!(during[i + 1..].iter().all(|b| a.end <= b.start || b.end <= a.start), "{during:?}");
    }
    // So does a GDN stage.
    let during: Vec<_> = [Buffer::Output(Stage::Embed, "wide"), Buffer::Output(attention, "down"), Buffer::Output(attention, "mixed"), Buffer::Output(gdn, "block")]
        .into_iter().chain(gdn_own.map(|(name, _)| Buffer::Output(gdn, name))).map(range).collect();
    for (i, a) in during.iter().enumerate() {
        assert!(during[i + 1..].iter().all(|b| a.end <= b.start || b.end <= a.start), "{during:?}");
    }
    // The PLE stage needs the most: the layers' projections read MXFP8 rows that nothing holds in BF16 as well.
    let live = wide + down + narrow + wide + own.iter().map(|o| o.1).sum::<u64>();
    for layer in [&gdn_own[..], &qsa_own[..]] {
        assert!(wide + 2 * (down + narrow) + mixed + layer.iter().map(|o| o.1).sum::<u64>() < live);
    }
    // First-fit placement leaves less in gaps than two block outputs take.
    let peak = chunk.values().bytes();
    assert!((live..live + 2 * narrow).contains(&peak), "{peak} for {live} live");

    // The MoE scratch: the layer's planned buffers, 16,384 quantized rows of 2,560 and 163,840 of 640.
    let quant = |n: u64| sparkforge::fp4::quant_row_bytes(n as usize) as u64;
    let scratch = plan.moe_layer_prefill.as_ref().unwrap().scratch.total() + 16_384 * quant(2560) + 163_840 * quant(640);
    assert_eq!(chunk.moe_scratch(), scratch);
    // No second copy of any weight.
    assert_eq!(chunk.bytes().unwrap(), peak + scratch);
    // `generate --repeatable` also holds an F32 row per routed row, and admission counts it.
    use sparkforge::moe_prefill::Combine;
    assert_eq!(chunk.combine(), Combine::Atomic);
    let chunk = chunk.with_combine(Combine::Ordered);
    assert_eq!((chunk.combine(), chunk.moe_scratch(), chunk.bytes().unwrap()), (Combine::Ordered, scratch + 163_840 * 2560 * 4, peak + scratch + 163_840 * 2560 * 4));

    // A shorter prompt sizes the values for its own length.
    let short = ChunkPlan::new(&program, &bound, 100).unwrap();
    let held = |stage| { let r = short.values().range(Buffer::Output(stage, "wide")).unwrap(); r.end - r.start };
    // Streams that only mixers read are in whole tiles of 128 tokens.
    assert_eq!((short.tokens(), held(Stage::Embed), held(Stage::MixMoe { layer: 7 })), (100, 100 * 2560 * 4 * 2, 128 * 2560 * 4 * 2));
    assert!(ChunkPlan::new(&program, &bound, 0).is_err());
}

#[test]
fn a_chunk_plan_names_the_missing_kernels_and_the_state_they_owe_decode() {
    use sparkforge::engine::{binding::Buffer, prefill::ChunkPlan, program::DecodeProgram};
    let plan = plan_of(&spec_of(&raw()).unwrap());
    let generated = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let bound = program.bind(&generated).unwrap();
    let chunk = ChunkPlan::new(&program, &bound, 2048).unwrap();
    assert!(chunk.missing().is_empty(), "{:?}", chunk.missing());
    chunk.require_complete().unwrap();
    let owed = |chunk: &ChunkPlan| -> Vec<(&str, Vec<&str>)> { chunk.missing().iter().map(|(&kind, state)| (kind, state.iter().copied().collect())).collect() };
    // Without its plan, GDN is missing, with the state it owes, and has no buffers of its own.
    let mut bare = plan.clone();
    bare.gdn_prefill = None;
    let (g, program) = (codegen::generate(&bare), DecodeProgram::build(&bare, 1).unwrap());
    let without = ChunkPlan::new(&program, &program.bind(&g).unwrap(), 2048).unwrap();
    assert_eq!(owed(&without), [("GDN", vec!["gdn_conv", "gdn_state"])]);
    assert!(program.stages.iter().all(|item| without.values().range(Buffer::Output(item.stage, "conv_tail")).is_err()));
    let error = without.require_complete().unwrap_err().to_string();
    assert!(error.contains("GDN (writes gdn_conv, gdn_state)") && !error.contains("QSA"), "{error}");
    // Without any of their plans, the input stages, the mixers, GDN and QSA are missing, with the state they owe.
    let mut bare = plan.clone();
    (bare.input_prefill, bare.hc_prefill, bare.gdn_prefill, bare.qsa_prefill) = (None, None, None, None);
    let (g, program) = (codegen::generate(&bare), DecodeProgram::build(&bare, 1).unwrap());
    let without = ChunkPlan::new(&program, &program.bind(&g).unwrap(), 2048).unwrap();
    assert!(without.missing()["HyperConnection mixer"].is_empty());
    assert_eq!((&without.missing()["PLE"], &without.missing()["embedding"]), (&["ple_conv"].into(), &["token_history"].into()));
    assert_eq!(without.missing()["QSA"], ["qsa_compressed_keys", "qsa_k", "qsa_raw_ring", "qsa_v"].into());
    let missing = owed(&without);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    // Every per-layer state that decode keeps has a stage that owes it when no chunk kernel is planned.
    for launch in &bound.launches {
        for arg in &launch.args {
            if let Buffer::Layer(_, name) = arg {
                assert!(missing.iter().any(|(_, state)| state.contains(name)), "{name}");
            }
        }
    }

    let mut incomplete = generated.clone();
    incomplete.kernels.retain(|k| k.entry != "gdn_recurrence");
    let bound = program.bind(&incomplete).unwrap();
    assert!(ChunkPlan::new(&program, &bound, 2048).unwrap_err().to_string().contains("gdn_recurrence"));
}

/// A head_dim that is a multiple of 32 but not a power of two (96, half of it rotary) keeps the
/// gated QSA attention kernels: `qsa_sparse_attention` takes its byte path there (codex-review
/// fp:c030322eb08d).
fn head_dim_96() -> Value {
    let mut v = raw();
    let t = &mut v["text_config"];
    t["head_dim"] = json!(96);
    t["partial_rotary_factor"] = json!(0.5);
    t["rope_parameters"]["partial_rotary_factor"] = json!(0.5);
    t["rope_parameters"]["mrope_section"] = json!([8, 8, 8]);
    v
}

#[test]
fn qsa_attention_is_generated_and_dispatched_for_a_head_dim_of_96() {
    use sparkforge::engine::program::{DecodeProgram, Stage};

    let spec = spec_of(&head_dim_96()).unwrap();
    assert_eq!(spec.head_dim, 96);
    let plan = plan_of(&spec);
    let g = codegen::generate(&plan);
    let (entries, _) = generated(&g);
    for n in ["qsa_qk_norm_rope_kv_append", "qsa_sparse_attention"] {
        assert!(entries.contains(&n), "{n} is not generated at head_dim 96");
    }
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let bound = program.bind(&g).unwrap();
    let attention: Vec<_> = bound.launches.iter()
        .filter(|l| matches!(l.stage, Stage::Qsa { .. }) && l.kernel.entry == "qsa_sparse_attention").collect();
    assert_eq!(attention.len(), 12, "one gated QSA attention launch per QSA layer");
}

#[cfg(feature = "cuda")]
#[test]
fn flash_next_attention_reads_selected_fp8_rows_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_FLASH_NEXT_GENERATE").is_none() {
        return;
    }
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    use sparkforge::runtime::Engine;

    let spec = spec_of(&raw()).unwrap();
    let plan = plan_of(&spec);
    let generated = codegen::generate(&plan);
    let engine = Engine::load(&generated, "/usr/local/cuda/include").unwrap();
    let stream = engine.ctx().new_stream().unwrap();
    let launch = |name| {
        let k = generated.kernels.iter().find(|k| k.entry == name).unwrap();
        (engine.func(name).unwrap(), LaunchConfig {
            grid_dim: (k.grid[0], k.grid[1], k.grid[2]),
            block_dim: (k.block, 1, 1),
            shared_mem_bytes: k.dyn_smem,
        })
    };
    let (q_heads, kv_heads, d) = (spec.heads as usize, spec.kv_heads as usize, spec.head_dim as usize);
    let mut projection = vec![0u16; (2 * q_heads + 2 * kv_heads) * d];
    for head in 0..q_heads {
        projection[2 * head * d + d - 1] = 0x3f80; // Query on an unrotated coordinate.
    }
    let norm = stream.alloc_zeros::<u16>(d).unwrap();
    let mut queries = stream.alloc_zeros::<u16>(q_heads * d).unwrap();
    let mut keys = stream.alloc_zeros::<u8>(3 * kv_heads * d).unwrap();
    let mut values = stream.alloc_zeros::<u8>(3 * kv_heads * d).unwrap();
    let mut proj = stream.alloc_zeros::<u16>(projection.len()).unwrap();
    let mut position = stream.alloc_zeros::<i32>(1).unwrap();
    let (append, append_cfg) = launch("qsa_qk_norm_rope_kv_append");
    for (pos, v) in [[0x4000, 0x4080], [0x4200, 0x4200], [0x40c0, 0x4100]].into_iter().enumerate() {
        for (kv, value) in v.into_iter().enumerate() {
            // Give the excluded middle row a nonzero key and larger values.
            projection[(2 * q_heads + kv + 1) * d - 1] = if pos == 1 { 0x3f80 } else { 0 };
            projection[(2 * q_heads + kv_heads + kv) * d] = value;
        }
        stream.memcpy_htod(&projection, &mut proj).unwrap();
        stream.memcpy_htod(&[pos as i32], &mut position).unwrap();
        unsafe {
            stream.launch_builder(append).arg(&proj).arg(&norm).arg(&norm).arg(&position)
                .arg(&mut queries).arg(&mut keys).arg(&mut values).launch(append_cfg)
        }.unwrap();
    }
    let q = stream.memcpy_dtov(&queries).unwrap();
    assert_eq!(q[d - 1], 0x4180); // RMS normalization of a single 1 across 256 columns.
    let stored = stream.memcpy_dtov(&keys).unwrap();
    assert_eq!(stored[(kv_heads + 1) * d - 1], 0x58); // E4M3 +16 at position 1.

    let mut selected = vec![-1i32; plan.qsa_indexer.as_ref().unwrap().width as usize];
    selected[..3].copy_from_slice(&[0, 3, 2]); // 3 is past the current causal position.
    let selected = stream.memcpy_stod(&selected).unwrap();
    let mut attention = stream.alloc_zeros::<u16>(q_heads * d).unwrap();
    let (attend, attend_cfg) = launch("qsa_sparse_attention");
    // The tensor-core form (SHA-1315) also takes its split partials and counters.
    let entry = generated.kernels.iter().find(|k| k.entry == "qsa_sparse_attention").unwrap();
    let width = plan.qsa_indexer.as_ref().unwrap().width;
    let part_bytes = codegen::qsa_tc_partial_bytes(1, spec.kv_heads, spec.heads, spec.head_dim, width) as usize;
    let (mut partials, mut counter) = (stream.alloc_zeros::<u8>(part_bytes).unwrap(), stream.alloc_zeros::<u32>(kv_heads).unwrap());
    let mut b = stream.launch_builder(attend);
    b.arg(&queries).arg(&proj).arg(&selected).arg(&position).arg(&keys).arg(&values).arg(&mut attention);
    if entry.args == codegen::QSA_TC_ARGS {
        b.arg(&mut partials).arg(&mut counter);
    }
    unsafe { b.launch(attend_cfg) }.unwrap();
    let got = stream.memcpy_dtov(&attention).unwrap();
    for (head, row) in got.chunks_exact(d).enumerate() {
        // Equal selected scores give a mean of 4 or 6 by KV head. The zero gate halves it.
        assert_eq!(row[0], if head < q_heads / kv_heads { 0x4000 } else { 0x4040 });
        assert!(row[1..].iter().all(|&x| x == 0));
    }
}

#[test]
fn the_tensor_core_attention_has_no_row_layout_without_an_output_gate() {
    let mut plan = plan_of(&spec_of(&raw()).unwrap());
    assert!(codegen::qsa_tc_row_strides(&plan).is_some());
    plan.model.hybrid.as_mut().unwrap().qsa.output_gate = false;
    assert_eq!(codegen::qsa_tc_row_strides(&plan), None, "the kernel reads a gate beside every query head");
}

/// The largest error of BF16 outputs `got` against `want`, scaled by the largest reference value as
/// `verify` does. A non-finite output or reference value is an infinite error: `f64::max` would drop a NaN
/// and let an all-NaN output pass (codex-review fp:32182aea8d51).
fn scaled_error(got: &[u16], want: &[f64]) -> f64 {
    let got: Vec<f64> = got.iter().map(|&g| f64::from(f32::from_bits(u32::from(g) << 16))).collect();
    if got.len() != want.len() || !got.iter().chain(want).all(|x| x.is_finite()) {
        return f64::INFINITY;
    }
    let amax = want.iter().fold(1e-30f64, |a, &w| a.max(w.abs()));
    got.iter().zip(want).map(|(g, w)| (g - w).abs() / amax).fold(0.0, f64::max)
}

#[test]
fn a_non_finite_attention_output_is_an_infinite_error() {
    assert_eq!(scaled_error(&[0x3f80, 0x4000], &[1.0, 2.0]), 0.0);
    assert_eq!(scaled_error(&[0x7fc0, 0x4000], &[1.0, 2.0]), f64::INFINITY); // BF16 NaN, the other output exact
    assert_eq!(scaled_error(&[0x7f80, 0x4000], &[1.0, 2.0]), f64::INFINITY); // BF16 +inf
    assert_eq!(scaled_error(&[0x3f80, 0x4000], &[f64::NAN, 2.0]), f64::INFINITY);
}

/// Flash Next with `heads` query heads over 2 KV heads (head_dim 256).
#[cfg(feature = "cuda")]
fn with_heads(heads: u32) -> Value {
    let mut v = raw();
    v["text_config"]["num_attention_heads"] = json!(heads);
    v
}

/// `qsa_sparse_attention` on GB10 against `qsa::sparse_attention` (f64), scaled by the largest
/// reference value as `verify` does, and the bytes past its split partials untouched.
#[cfg(feature = "cuda")]
fn tc_attention_error(spec: &ModelSpec, q: &[u16], projection: &[u16], selected: &[i32], pos: usize, keys: &[u8], values: &[u8]) -> f64 {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    use sparkforge::runtime::Engine;

    let plan = plan_of(spec);
    let generated = codegen::generate(&plan);
    let k = generated.kernels.iter().find(|k| k.entry == "qsa_sparse_attention").unwrap();
    assert_eq!(k.args, codegen::QSA_TC_ARGS, "{} heads over {}: not the tensor-core form", spec.heads, spec.kv_heads);
    let engine = Engine::load(&generated, "/usr/local/cuda/include").unwrap();
    let stream = engine.ctx().new_stream().unwrap();
    let (h, kv, d) = (spec.heads as usize, spec.kv_heads as usize, spec.head_dim as usize);
    let width = plan.qsa_indexer.as_ref().unwrap().width;
    let part = codegen::qsa_tc_partial_bytes(1, spec.kv_heads, spec.heads, spec.head_dim, width) as usize;
    const GUARD: usize = 1 << 16;
    let mut partials = stream.memcpy_stod(&vec![0xa5u8; part + GUARD]).unwrap();
    let mut counter = stream.alloc_zeros::<u32>(kv).unwrap();
    let mut sel = selected.to_vec();
    sel.resize(width as usize, -1);
    let (dq, dp, ds) = (stream.memcpy_stod(q).unwrap(), stream.memcpy_stod(projection).unwrap(), stream.memcpy_stod(&sel).unwrap());
    let (dpos, dk, dv) = (stream.memcpy_stod(&[pos as i32]).unwrap(), stream.memcpy_stod(keys).unwrap(), stream.memcpy_stod(values).unwrap());
    let mut out = stream.alloc_zeros::<u16>(h * d).unwrap();
    let cfg = LaunchConfig { grid_dim: (k.grid[0], k.grid[1], k.grid[2]), block_dim: (k.block, 1, 1), shared_mem_bytes: k.dyn_smem };
    let mut b = stream.launch_builder(engine.func("qsa_sparse_attention").unwrap());
    b.arg(&dq).arg(&dp).arg(&ds).arg(&dpos).arg(&dk).arg(&dv).arg(&mut out).arg(&mut partials).arg(&mut counter);
    unsafe { b.launch(cfg) }.unwrap();
    let after = stream.memcpy_dtov(&partials).unwrap();
    assert!(after[part..].iter().all(|&x| x == 0xa5), "{} heads over {}: a store past the split partials", spec.heads, spec.kv_heads);
    let got = stream.memcpy_dtov(&out).unwrap();
    let want = sparkforge::qsa::sparse_attention(q, projection, &sel, pos, keys, values, h, kv, d);
    let e = scaled_error(&got, &want);
    eprintln!("tensor-core attention, {h} heads over {kv}: scaled error {e:.3e}");
    e
}

#[cfg(feature = "cuda")]
#[test]
fn tensor_core_attention_matches_the_reference_for_every_group_size_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_FLASH_NEXT_GENERATE").is_none() {
        return;
    }
    // Groups of 1, 4, 7 and 12 query heads per KV head: under 8 a group leaves m16 rows unused,
    // and its partial stores must stop at the group (codex-review fp:a7b1f9d0e176).
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
    for heads in [2u32, 8, 14, 24] {
        let spec = spec_of(&with_heads(heads)).unwrap();
        let (h, kv, d) = (spec.heads as usize, spec.kv_heads as usize, spec.head_dim as usize);
        let width = plan_of(&spec).qsa_indexer.as_ref().unwrap().width as usize;
        let positions = width + 64;
        let mut small = |n: usize| -> Vec<u8> {
            (0..n).map(|_| loop { let b = next() as u8; if sparkforge::fp4::e4m3(b).abs() <= 2.0 { break b; } }).collect()
        };
        let (keys, values) = (small(positions * kv * d), small(positions * kv * d));
        let mut bf16 = |n: usize| -> Vec<u16> { (0..n).map(|_| ((((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).to_bits() >> 16) as u16).collect() };
        let (q, projection) = (bf16(h * d), bf16((2 * h + 2 * kv) * d));
        let mut order: Vec<i32> = (0..positions as i32).collect();
        for i in (1..order.len()).rev() { order.swap(i, (next() % (i as u64 + 1)) as usize); }
        let e = tc_attention_error(&spec, &q, &projection, &order[..width], positions - 1, &keys, &values);
        assert!(e <= 1.0 / 64.0, "{heads} heads over {kv}: error {e:.2e}");
    }
}

#[cfg(feature = "cuda")]
#[test]
fn tensor_core_attention_keeps_near_equal_weights_apart_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_FLASH_NEXT_GENERATE").is_none() {
        return;
    }
    // Two live keys whose scores differ by 3/16384: their weights differ by 1.8e-4, which one FP16
    // rounding of P erases (both 1), cancelling values of +256 and -256 to 0 where the reference
    // is 0.023 after the gate (codex-review fp:6cbc381fe6e3).
    let spec = spec_of(&raw()).unwrap();
    let (h, kv, d) = (spec.heads as usize, spec.kv_heads as usize, spec.head_dim as usize);
    let mut q = vec![0u16; h * d];
    q[0] = 0x3e40; // 0.1875, head 0, dimension 0
    let projection = vec![0x4080u16; (2 * h + 2 * kv) * d]; // every gate 4
    let (mut keys, mut values) = (vec![0u8; 2 * kv * d], vec![0u8; 2 * kv * d]);
    keys[0] = 0x08; // E4M3 2^-6 at position 0, KV head 0, dimension 0
    assert_eq!(sparkforge::fp4::e4m3(0x08), 0.015625);
    assert_eq!((sparkforge::fp4::e4m3(0x78), sparkforge::fp4::e4m3(0xf8)), (256.0, -256.0));
    values[..d].fill(0x78);
    values[kv * d..kv * d + d].fill(0xf8);
    let e = tc_attention_error(&spec, &q, &projection, &[0, 1], 1, &keys, &values);
    assert!(e <= 1.0 / 64.0, "error {e:.2e}");
}

#[cfg(feature = "cuda")]
#[test]
fn tensor_core_attention_keeps_close_scores_apart_at_an_offset_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_FLASH_NEXT_GENERATE").is_none() {
        return;
    }
    // Scaled scores 16 + 2^-19 and 16 for head 0: scaling each by log2(e) before subtracting rounds
    // their difference to one FP32 spacing near 23 instead of 1.44 of them. Values +256 and -256
    // cancel to about 1.22e-4 after the gate (codex-review fp:60e653854f41).
    let spec = spec_of(&raw()).unwrap();
    let (h, kv, d) = (spec.heads as usize, spec.kv_heads as usize, spec.head_dim as usize);
    let mut q = vec![0u16; h * d];
    q[0] = 0x3f80; // 1
    q[1] = 0x3b00; // 2^-9
    let projection = vec![0u16; (2 * h + 2 * kv) * d]; // every gate 0
    let (mut keys, mut values) = (vec![0u8; 2 * kv * d], vec![0u8; 2 * kv * d]);
    keys[0] = 0x78; // 256 at position 0, dimension 0
    keys[1] = 0x08; // 2^-6 at position 0, dimension 1
    keys[kv * d] = 0x78; // 256 at position 1, dimension 0
    values[..d].fill(0x78);
    values[kv * d..kv * d + d].fill(0xf8);
    let e = tc_attention_error(&spec, &q, &projection, &[0, 1], 1, &keys, &values);
    assert!(e <= 1.0 / 64.0, "error {e:.2e}");
}

#[cfg(feature = "cuda")]
#[test]
fn tensor_core_attention_keeps_a_weight_below_the_fp16_subnormals_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_FLASH_NEXT_GENERATE").is_none() {
        return;
    }
    // Scaled scores 18 and 0: the smaller weight, e^-18 = 1.5e-8, is under half FP16's smallest
    // subnormal and rounds to zero in both parts of P, though it carries the only nonzero value (256).
    // The reference is about 1.95e-6 after the gate (codex-review fp:22ce3fcdc334).
    let spec = spec_of(&raw()).unwrap();
    let (h, kv, d) = (spec.heads as usize, spec.kv_heads as usize, spec.head_dim as usize);
    let q = vec![0x3f80u16; h * d]; // every query component 1
    let projection = vec![0u16; (2 * h + 2 * kv) * d]; // every gate 0
    assert_eq!(sparkforge::fp4::e4m3(0x39), 1.125);
    let (mut keys, mut values) = (vec![0u8; 2 * kv * d], vec![0u8; 2 * kv * d]);
    keys[..kv * d].fill(0x39); // position 0: every key component 1.125, value 0
    values[kv * d..].fill(0x78); // position 1: key 0, every value 256
    let e = tc_attention_error(&spec, &q, &projection, &[0, 1], 1, &keys, &values);
    assert!(e <= 1.0 / 64.0, "error {e:.2e}");
}

/// Kernels that load or prefetch weights before their wait, so the loads overlap the previous
/// kernel. Before the wait they may name only their weight parameters (`WEIGHTS`); every other
/// kernel's body must start with the wait.
const PDL_PREFETCH: &[&str] = &[
    "gemv_hc_down_inject", "gemv_hc_down_final", "gemv_hc_up",
    "gemv_gdn_in_proj", "gemv_gdn_out_proj", "gemv_qsa_in_proj", "gemv_qsa_o_proj",
    "gemv_lm_head", "gemv_ple_key_proj", "gemv_ple_value_proj",
    "moe_mixed_gate_up", "moe_mixed_down",
];
const WEIGHTS: &[&str] = &["W", "Wd", "Wi", "SF", "Ws", "Ss"];
/// Step outputs a prefetch kernel may read before its wait, only through `__ldcg` (L2, so never a
/// line an earlier layer left in L1) and only as a prefetch hint: `moe_mixed_down` reads the router's
/// `ids`, which `moe_mixed_gate_up` releases before launching it.
const HINTS: &[(&str, &str)] = &[("moe_mixed_down", "ids")];

/// The parameter names of the generated kernel `entry`, read from its signature.
fn kernel_params(src: &str, entry: &str) -> Vec<String> {
    let body = codegen::kernel_body(src, entry).unwrap();
    let start = body.as_ptr() as usize - src.as_ptr() as usize;
    let signature = &src[..start];
    let open = signature.rfind(&format!("\n{entry}(")).unwrap() + entry.len() + 2;
    let close = signature.rfind(')').unwrap();
    signature[open..close].split(',').map(|param| {
        param.trim().rsplit(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap().to_string()
    }).collect()
}

/// Checks that `entry` executes a wait and that only weights come before it: a prefetch kernel names
/// no parameter but its weights before the wait, and every other kernel has no code before it.
/// Comments don't count, as code or as a wait.
fn wait_order(src: &str, entry: &str) -> Result<(), String> {
    let body = codegen::kernel_body(src, entry).ok_or_else(|| format!("no body for {entry}"))?;
    let wait = codegen::first_wait(body).ok_or_else(|| format!("{entry} never waits"))?;
    let code = codegen::strip_comments(&body[1..wait]);
    if !PDL_PREFETCH.contains(&entry) {
        return match code.trim() {
            "" => Ok(()),
            before => Err(format!("{entry} runs code before its wait: {before}")),
        };
    }
    // Identifiers, except members such as blockIdx.y.
    let mut words = std::collections::BTreeSet::new();
    let mut rest = code.as_str();
    while let Some(start) = rest.find(|c: char| c.is_alphabetic() || c == '_') {
        let len = rest[start..].find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(rest.len() - start);
        if !rest[..start].ends_with('.') {
            words.insert(&rest[start..start + len]);
        }
        rest = &rest[start + len..];
    }
    let hint = |p: &str| HINTS.contains(&(entry, p));
    if let Some(param) = kernel_params(src, entry).into_iter().find(|p| !WEIGHTS.contains(&p.as_str()) && !hint(p) && words.contains(p.as_str())) {
        return Err(format!("{entry} touches {param} before its wait"));
    }
    for &(_, param) in HINTS.iter().filter(|(e, _)| *e == entry) {
        // Every use of the name as a word must be the first argument of an `__ldcg`.
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        let uses: Vec<usize> = code.match_indices(param).map(|(i, _)| i)
            .filter(|&i| !code[..i].ends_with(is_word) && !code[i + param.len()..].starts_with(is_word)).collect();
        if uses.is_empty() || uses.iter().any(|&i| !code[..i].trim_end().ends_with("__ldcg(")) {
            return Err(format!("{entry} reads {param} before its wait other than through __ldcg"));
        }
    }
    Ok(())
}

#[test]
fn moe_gate_up_releases_the_routing_before_down_launches() {
    // `moe_mixed_down` reads `ids` before its wait, so its predecessor must trigger only after its own
    // wait and a device-scope fence (CUDA Programming Guide, "Fine-Grained Synchronization").
    let plan = plan_of(&spec_of(&raw()).unwrap());
    let generated = codegen::generate(&plan);
    let src = &generated.files.iter().find(|(name, _)| name == "model.cu").unwrap().1;
    let body = codegen::strip_comments(codegen::kernel_body(src, "moe_mixed_gate_up").unwrap());
    assert!(!body.contains("pdl_entry()"), "moe_mixed_gate_up triggers before it waits");
    let (wait, fence, trigger) = (body.find("pdl_wait();").unwrap(), body.find("__threadfence();").unwrap(), body.find("pdl_launch_dependents();").unwrap());
    assert!(wait < fence && fence < trigger, "moe_mixed_gate_up must wait, fence, then launch its dependents");
}

#[test]
fn moe_down_prefetches_routed_tiles_only_when_a_cta_covers_whole_tiles() {
    // 768 / 64 = 12 output tiles, not a multiple of the 8 warps per CTA: the F9 kernels still generate,
    // and down skips its routed prefetch (it would span two slots or splits) instead of failing to build.
    // 2560 / 64 = 40 tiles, a multiple of 8: the routed prefetch is on. 768 / 64 = 12: it is off.
    for (hidden, prefetch) in [(2560, true), (768, false)] {
        let mut v = raw();
        match v.get_mut("text_config") {
            Some(text) if text.is_object() => text["hidden_size"] = json!(hidden),
            _ => v["hidden_size"] = json!(hidden),
        }
        let plan = plan_of(&spec_of(&v).unwrap());
        let generated = codegen::generate(&plan);
        for entry in ["moe_mixed_gate_up", "moe_mixed_down"] {
            assert!(generated.kernels.iter().any(|k| k.entry == entry && k.status == "generated"), "H = {hidden}: {entry} is not generated");
        }
        let src = &generated.files.iter().find(|(name, _)| name == "model.cu").unwrap().1;
        assert!(src.contains(&format!("H = {hidden},")), "H = {hidden} is not the MoE width");
        assert!(!src.contains("static_assert(H_TILES % WARPS"), "the prefetch layout must not stop other widths building");
        let body = codegen::strip_comments(codegen::kernel_body(src, "moe_mixed_down").unwrap());
        assert!(body.contains("DN_RUN_PREFETCH && blockIdx.x * WARPS < DN_UNITS"), "down's routed prefetch is not guarded");
        // The guard's value, not just its name: evaluate the emitted condition from the emitted constants.
        let ns_start = src.find("namespace moe_mixed_ns {").expect("F9 namespace");
        let ns = codegen::strip_comments(&src[ns_start..]);
        let constant = |name: &str| -> usize {
            let at = ns.find(&format!(" {name} = ")).unwrap_or_else(|| panic!("F9 constant {name} is not emitted"));
            let rest = &ns[at + name.len() + 4..];
            rest[..rest.find([',', ';']).unwrap()].trim().parse().unwrap_or_else(|_| panic!("F9 constant {name} is not a literal"))
        };
        assert!(ns.contains("H_TILES = H / 64,"), "H_TILES is not H / 64");
        assert!(ns.contains("constexpr bool DN_RUN_PREFETCH = H_TILES % WARPS == 0;"), "the routed-prefetch condition changed");
        let (h, warps) = (constant("H"), constant("WARPS"));
        assert_eq!(h, hidden);
        assert_eq!((h / 64) % warps == 0, prefetch, "H = {hidden}: DN_RUN_PREFETCH is {} with WARPS = {warps}", !prefetch);
    }
}

#[test]
fn every_flash_next_decode_launch_waits_for_its_predecessor_first() {
    use sparkforge::engine::program::DecodeProgram;
    let plan = plan_of(&spec_of(&raw()).unwrap());
    let generated = codegen::generate(&plan);
    let src = &generated.files.iter().find(|(name, _)| name == "model.cu").unwrap().1;
    let program = DecodeProgram::build(&plan, 1).unwrap();
    // The sampled schedule adds the two temperature kernels to the greedy one.
    let bound = program.bind_with_sampling(&generated, true).unwrap();
    let mut prefetching = std::collections::BTreeSet::new();
    for launch in bound.launches.iter().chain(&program.bind(&generated).unwrap().launches) {
        let entry = launch.kernel.entry.as_str();
        assert!(launch.pdl, "{entry} is captured without a programmatic edge");
        if let Err(e) = wait_order(src, entry) {
            panic!("{e}");
        }
        if PDL_PREFETCH.contains(&entry) {
            prefetching.insert(entry);
        }
    }
    assert_eq!(prefetching.len(), PDL_PREFETCH.len(), "a listed prefetch kernel is not in the decode step");
    assert!(generated.pdl.iter().all(|entry| generated.kernels.iter().any(|k| &k.entry == entry && k.status == "generated")));
}

#[test]
fn a_commented_out_wait_gets_no_programmatic_edge() {
    let plan = plan_of(&spec_of(&raw()).unwrap());
    let generated = codegen::generate(&plan);
    let src = &generated.files.iter().find(|(name, _)| name == "model.cu").unwrap().1;
    let entry = "gemv_gdn_out_proj";
    assert!(generated.pdl.iter().any(|e| e == entry));
    let body = codegen::kernel_body(src, entry).unwrap();
    let at = body.as_ptr() as usize - src.as_ptr() as usize;
    let wait = at + codegen::first_wait(body).unwrap();
    assert!(codegen::first_wait(&body[codegen::first_wait(body).unwrap() + 1..]).is_none(), "{entry} has a second wait");
    for disabled in ["// pdl_entry();", "/* pdl_entry(); */"] {
        let edited = format!("{}{disabled}{}", &src[..wait], &src[wait + "pdl_entry();".len()..]);
        assert!(!codegen::pdl_kernels(&edited, &generated.kernels).iter().any(|e| e == entry), "{disabled} still listed");
        assert_eq!(wait_order(&edited, entry), Err(format!("{entry} never waits")), "{disabled}");
    }
}

#[test]
fn a_wait_some_threads_skip_gets_no_programmatic_edge() {
    let plan = plan_of(&spec_of(&raw()).unwrap());
    let generated = codegen::generate(&plan);
    let src = &generated.files.iter().find(|(name, _)| name == "model.cu").unwrap().1;
    let entry = "gemv_gdn_out_proj";
    let body = codegen::kernel_body(src, entry).unwrap();
    let wait = body.as_ptr() as usize - src.as_ptr() as usize + codegen::first_wait(body).unwrap();
    let call = "pdl_entry();";
    for skipped in ["if (threadIdx.x == 0) { pdl_entry(); }", "if (threadIdx.x == 0) pdl_entry();", "if (blockIdx.x > 9999) return; pdl_entry();"] {
        let edited = format!("{}{skipped}{}", &src[..wait], &src[wait + call.len()..]);
        assert!(!codegen::pdl_kernels(&edited, &generated.kernels).iter().any(|e| e == entry), "{skipped} still listed");
        assert_eq!(wait_order(&edited, entry), Err(format!("{entry} never waits")), "{skipped}");
    }
}

#[test]
fn a_commented_out_definition_does_not_stand_for_the_live_kernel() {
    let live = "extern \"C\" __global__ void\nk(const bf16* W, bf16* y) {\n  y[0] = W[0];\n}\n";
    let src = format!("/*\nextern \"C\" __global__ void\nk(const bf16* W, bf16* y) {{\n  pdl_entry();\n}}\n*/\n{live}");
    assert_eq!(codegen::kernel_body(&src, "k"), Some("{\n  y[0] = W[0];\n}"));
    let kernels = vec![codegen::KernelEntry { entry: "k".into(), file: "model.cu".into(), grid: [1, 1, 1], block: 32, dyn_smem: 0, status: "generated", args: vec!["W", "y"] }];
    assert!(codegen::pdl_kernels(&src, &kernels).is_empty());
}

#[test]
fn strip_comments_blanks_comments_and_keeps_offsets() {
    let code = "a(); // b();\nc(); /* d();\n e(); */ f();";
    let stripped = codegen::strip_comments(code);
    assert_eq!(stripped.len(), code.len());
    assert_eq!(stripped, "a();        \nc();        \n         f();");
}

#[test]
fn kernel_body_spans_the_braces_of_the_named_kernel_only() {
    let src = "x\nextern \"C\" __global__ void\nk(int* p) {\n  if (p) { *p = 1; }\n}\n__device__ int k2(int a) { return a; }\nextern \"C\" __global__ void\nk2(int* p) {\n  pdl_wait();\n}\n";
    assert_eq!(codegen::kernel_body(src, "k"), Some("{\n  if (p) { *p = 1; }\n}"));
    // The device function k2 is not a kernel; the kernel after it is.
    assert_eq!(codegen::kernel_body(src, "k2"), Some("{\n  pdl_wait();\n}"));
    assert_eq!(codegen::kernel_body(src, "missing"), None);
}

/// A BF16 shared expert (design D10, the MTP layer's format) binds F9 without `Ss`: the manifest
/// drops it, and the binding drops it to match, at every MoE layer.
#[test]
fn f9_with_a_bf16_shared_expert_binds_without_shared_scales() {
    use sparkforge::engine::program::{DecodeProgram, Stage};
    let mut plan = plan_of(&spec_of(&raw()).unwrap());
    plan.moe_layer.as_mut().unwrap().shared_bf16 = true;
    let generated = codegen::generate(&plan);
    let gu = generated.kernels.iter().find(|k| k.entry == "moe_mixed_gate_up").unwrap();
    assert_eq!(gu.args, codegen::MOE_MIXED_BF16_GATE_UP_ARGS);
    let bound = DecodeProgram::build(&plan, 1).unwrap().bind(&generated).unwrap();
    bound.require_complete().unwrap();
    let moe: Vec<_> = bound.launches.iter().filter(|l| l.stage == Stage::Moe { layer: 0 }).collect();
    assert_eq!((moe[1].kernel.entry.as_str(), moe[1].args.len(), moe[2].kernel.entry.as_str(), moe[2].args.len()),
        ("moe_mixed_gate_up", 11, "moe_mixed_down", 11));
    assert!(moe[1..].iter().flat_map(|l| &l.args).all(|a| !a.checkpoint_name().is_some_and(|n| n.contains("weight_scale") && n.contains("shared"))),
        "no shared-expert scale is bound");
}

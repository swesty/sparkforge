use sparkforge::{codegen, config::ModelSpec, plan, target::GB10};

fn load(p: &str) -> plan::Plan {
    let s = ModelSpec::from_json(&std::fs::read_to_string(p).unwrap(), None).unwrap();
    plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None })
}

#[test]
fn llama_shapes_are_derived_from_config() {
    let p = load("configs/llama-3.1-8b.json");
    let n = |name: &str| p.linears.iter().find(|l| l.name == name).unwrap().n;
    assert_eq!(n("qkv_proj"), 32 * 128 + 2 * 8 * 128);
    assert_eq!(n("gate_up_proj"), 2 * 14336);
    assert_eq!(p.attn.group, 4);
    assert!(p.budget.fits);
}

#[test]
fn every_kernel_respects_gb10_limits() {
    for cfg in ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json"] {
        let p = load(cfg);
        for t in &p.gemm { assert!(t.smem_bytes <= GB10.smem_per_block_optin, "{t:?}"); }
        assert!(p.attn.smem_bytes <= GB10.smem_per_block_optin);
        assert!(p.attn.grid[0] * p.attn.grid[1] >= GB10.sm_count, "attention must fill all 48 SMs");
        for k in codegen::generate(&p).kernels { assert!(k.block <= 1024 && k.block % 32 == 0, "{k:?}"); }
    }
}

#[test]
fn moe_is_detected_and_planned() {
    let p = load("configs/qwen3-30b-a3b.json");
    let e = p.model.moe.as_ref().unwrap();
    assert_eq!((e.num_experts, e.experts_per_tok, e.expert_intermediate), (128, 8, 768));
    assert!(p.gemm.iter().any(|t| t.linear == "expert_gate_up" && t.m == 128));
}

#[test]
fn different_models_get_different_kernels() {
    let a = codegen::generate(&load("configs/llama-3.1-8b.json"));
    let b = codegen::generate(&load("configs/qwen3-30b-a3b.json"));
    assert_ne!(a.cache_key, b.cache_key);
}

fn spec(json: &str) -> anyhow::Result<ModelSpec> {
    ModelSpec::from_json(json, None)
}

const LLAMA31_ROPE: &str = r#"{"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32,
  "num_key_value_heads": 8, "vocab_size": 128256, "rope_theta": 500000.0,
  "rope_scaling": {"factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                   "original_max_position_embeddings": 8192, "rope_type": "llama3"}}"#;

#[test]
fn llama3_rope_scaling_keeps_high_freqs_and_divides_low_freqs() {
    let scaled = codegen::rope_inv_freq(&spec(LLAMA31_ROPE).unwrap());
    let plain = codegen::rope_inv_freq(&spec(&LLAMA31_ROPE.replace("llama3", "default")).unwrap());
    assert_eq!(scaled.len(), 64);
    // wavelength 2*pi/f below 8192/4 = 2048 tokens: untouched
    assert_eq!(scaled[0], plain[0]);
    assert_eq!(scaled[0], 1.0);
    // wavelength above 8192 tokens: divided by the factor
    assert_eq!(scaled[63], plain[63] / 8.0);
    // in between: strictly between the two
    let mid = (0..64).find(|&i| { let w = 2.0 * std::f32::consts::PI / plain[i]; w > 2048.0 && w < 8192.0 }).unwrap();
    assert!(scaled[mid] < plain[mid] && scaled[mid] > plain[mid] / 8.0);
}

#[test]
fn unsupported_configs_fail_loudly_instead_of_planning_wrong_math() {
    let base = r#"{"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000 EXTRA}"#;
    let with = |extra: &str| spec(&base.replace(" EXTRA", extra));
    assert!(with(r#", "rope_scaling": {"rope_type": "yarn", "factor": 4.0}"#).is_err());
    assert!(with(r#", "kv_lora_rank": 512"#).is_err());
    assert!(with(r#", "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": -1}"#).is_err());
    assert!(with(r#", "quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}"#).is_err());
    assert!(with(r#", "quantization_config": {"quant_method": "compressed-tensors"}"#).is_err());
    // an explicit --format overrides an unrecognized quantization_config
    let fp8 = base.replace(" EXTRA", r#", "quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}"#);
    assert!(ModelSpec::from_json(&fp8, Some(sparkforge::config::WeightFormat::Bf16)).is_ok());
    // supported paths still parse
    assert!(matches!(with(r#", "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}"#).unwrap().weights, sparkforge::config::WeightFormat::Nvfp4));
    assert!(matches!(with(r#", "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}"#).unwrap().weights, sparkforge::config::WeightFormat::W4A16 { group: 128 }));
    assert!(with(r#", "rope_scaling": null"#).unwrap().rope_scaling.is_none());
}

#[test]
fn gptq_and_awq_at_unsupported_bit_widths_are_rejected_unless_overridden() {
    let base = r#"{"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "vocab_size": 1000,
                   "quantization_config": QUANT}"#;
    let cfg = |q: &str| base.replace("QUANT", q);
    let gptq8 = cfg(r#"{"quant_method": "gptq", "bits": 8, "group_size": 128}"#);
    let awq8 = cfg(r#"{"quant_method": "awq", "bits": 8, "group_size": 128}"#);
    // No override: only 4-bit maps to W4A16, so 8 bits must not be read as 4-bit weights.
    let msg = format!("{:#}", spec(&gptq8).unwrap_err());
    assert!(msg.contains("bits Some(8)") && msg.contains("--format"), "{msg}");
    assert!(spec(&awq8).is_err());
    assert!(spec(&cfg(r#"{"quant_method": "gptq", "bits": 3, "group_size": 128}"#)).is_err());
    assert!(spec(&cfg(r#"{"quant_method": "awq", "group_size": 128}"#)).is_err(), "missing bits");
    // An explicit --format still replaces detection.
    let s = ModelSpec::from_json(&awq8, Some(sparkforge::config::WeightFormat::Bf16)).unwrap();
    assert!(matches!(s.weights, sparkforge::config::WeightFormat::Bf16));
    let s = ModelSpec::from_json(&gptq8, Some(sparkforge::config::WeightFormat::Bf16)).unwrap();
    assert!(matches!(s.weights, sparkforge::config::WeightFormat::Bf16));
}

#[test]
fn unimplemented_attention_features_are_flagged_in_the_plan() {
    let p = load("configs/qwen3-30b-a3b.json");
    assert!(p.model.qk_norm);
    assert!(p.notes.iter().any(|n| n.contains("q_norm")));
    assert!(!load("configs/llama-3.1-8b.json").notes.iter().any(|n| n.contains("q_norm") || n.contains("bias")));
}

#[test]
fn attention_splits_stay_valid_below_at_and_above_256_tokens() {
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let splits = |ctx| plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx, verify_rows: vec![], mtp: None }).attn.splits;
    assert_eq!((splits(128), splits(255), splits(256), splits(512), splits(32768)), (1, 1, 1, 2, 12));
}

#[test]
fn gemv_whose_staged_activations_exceed_smem_is_planned_not_generated() {
    // down_proj K = 4 * 16384 = 65536 -> 131072 B of staged activations, above 101376 B.
    let wide = r#"{"hidden_size": 16384, "num_hidden_layers": 1, "num_attention_heads": 128,
                   "num_key_value_heads": 8, "vocab_size": 4096}"#;
    let p = plan::build(&spec(wide).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    let g = codegen::generate(&p);
    let down = g.kernels.iter().find(|k| k.entry == "gemv_down_proj").unwrap();
    assert_eq!(down.status, "planned");
    assert!(p.notes.iter().any(|n| n.contains("gemv down_proj")));
    assert!(!g.files[0].1.contains("gemv_down_proj("));
    for k in g.kernels.iter().filter(|k| k.status == "generated") {
        assert!(k.dyn_smem <= GB10.smem_per_block_optin, "{k:?}");
    }
    // At width 2 (262,144 B staged) the variant of the planned M = 1 kernel is listed as planned,
    // with the M = 1 kernel's arguments and no source, not dropped.
    let p = plan::build(&spec(wide).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![2], mtp: None });
    let g = codegen::generate(&p);
    let m1 = g.kernels.iter().find(|k| k.entry == "gemv_down_proj").unwrap();
    let m2 = g.kernels.iter().find(|k| k.entry == "gemv_down_proj_m2").expect("the width-2 variant is in the manifest");
    assert_eq!((m2.status, m2.dyn_smem), ("planned", 262_144));
    assert_eq!(m2.args, m1.args);
    assert!(!g.files[0].1.contains("gemv_down_proj_m2("));
    assert!(p.notes.iter().any(|n| n.starts_with("gemv_down_proj_m2 stages 262144 B")), "{:#?}", p.notes);
}

#[test]
fn nvfp4_gemvs_are_generated_without_shared_memory() {
    let p = qwen3_nvfp4();
    let g = codegen::generate(&p);
    let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    for e in ["gemv_qkv_proj", "gemv_o_proj", "gemv_expert_gate_up", "gemv_expert_down"] {
        let k = g.kernels.iter().find(|k| k.entry == e).unwrap();
        assert_eq!((k.status, k.dyn_smem, k.block), ("generated", 0, 256), "{e}");
        assert_eq!(k.args, codegen::FP4_ARGS.to_vec(), "{e}");
        assert_eq!(k.grid, p.gemv.iter().find(|g| format!("gemv_{}", g.linear) == e).unwrap().fp4.as_ref().unwrap().grid, "{e}");
        assert!(src.contains(&format!("{e}(")), "{e} has source");
    }
    assert_eq!(src.matches("cvt.rn.f16x2.e2m1x2 %0").count(), 1, "the FP4 helpers are emitted once");
    // Grouped GEMVs read expert ids; the dense ones do not.
    assert!(src.contains("namespace gemv_expert_down_ns {\nconstexpr int N = 2048, K = 768, SPLITS = 4, KT_PER_SPLIT = 12;"), "{src}");
    assert!(src.contains("constexpr bool GROUPED = true") && src.contains("constexpr bool GROUPED = false"));
    // qkv: q rows, then k, then v, each with its own global scale.
    assert!(src.contains("seg_col(int row) { return row < 4096 ? 0 : row < 4608 ? 1 : 2; }"));
    let status = |e: &str| g.kernels.iter().find(|k| k.entry == e).unwrap().status;
    assert_eq!(status("gemv_lm_head"), "generated");
    assert_eq!(status("gemv_router"), "generated");
    for k in &g.kernels {
        assert!(k.block % 32 == 0 && k.block <= 1024, "{k:?}");
    }
}

#[test]
fn nvfp4_gemvs_that_do_not_tile_stay_planned() {
    // hidden 2016: o_proj and down_proj have N = 2016, not a multiple of 64.
    let s = spec(r#"{"hidden_size": 2016, "head_dim": 128, "intermediate_size": 4096, "num_hidden_layers": 2, "num_attention_heads": 16,
                     "num_key_value_heads": 4, "vocab_size": 4096, "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}"#).unwrap();
    let g = codegen::generate(&plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None }));
    let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    let status = |e: &str| g.kernels.iter().find(|k| k.entry == e).unwrap().status;
    for e in ["gemv_o_proj", "gemv_down_proj"] {
        assert_eq!(status(e), "planned", "{e}");
        assert!(!src.contains(&format!("{e}(")), "{e} has no source");
    }
    assert_eq!(status("gemv_qkv_proj"), "generated");
    assert_eq!(status("gemv_lm_head"), "generated");
    assert!(src.contains("gemv_lm_head("));
}

#[test]
fn a_wide_nvfp4_gemv_needs_no_shared_memory() {
    // down_proj K = 65536: the BF16 GEMV could not stage it, the NVFP4 one stages nothing.
    let s = spec(r#"{"hidden_size": 16384, "num_hidden_layers": 1, "num_attention_heads": 128, "num_key_value_heads": 8,
                     "vocab_size": 4096, "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}"#).unwrap();
    let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    let g = codegen::generate(&p);
    let down = g.kernels.iter().find(|k| k.entry == "gemv_down_proj").unwrap();
    assert_eq!((down.status, down.dyn_smem), ("generated", 0));
    assert!(!p.notes.iter().any(|n| n.contains("gemv down_proj")), "no staging note for an NVFP4 GEMV");
}

#[test]
fn tile_choice_weighs_wave_efficiency_not_just_intensity() {
    // 128x128 has the higher (capped) intensity, but for M=128, N=2048 it makes only 16 tiles for
    // 48 SMs; the scored search must prefer the 64x64 tile that keeps more SMs busy.
    let p = load("configs/qwen3-30b-a3b.json");
    let t = p.gemm.iter().find(|t| t.linear == "expert_down").unwrap();
    assert_eq!((t.m, t.n, t.bm, t.bn), (128, 2048, 64, 64), "{t:?}");
    assert!(t.wave_efficiency > 16.0 / 48.0, "{t:?}");
}

#[test]
fn a_tied_dense_head_takes_the_resolved_embedding_format() {
    // codex-review fp:509d200bd957: a dense spec resolved with an MXFP8 entry for its tied
    // embedding priced the head BF16 and the embedding at 2 bytes per element. A tied head is the
    // embedding matrix, so both take the resolved format, counted once.
    let mut s = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    s.tie_embeddings = true;
    let opts = plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None };
    let bf16 = plan::build(&s, &GB10, &opts);
    s.formats.modules.insert("model.embed_tokens".into(), sparkforge::config::WeightFormat::Mxfp8);
    s.resolve_modules(["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"]).unwrap();
    let p = plan::build(&s, &GB10, &opts);
    let saved = (bf16.budget.weight_gib - p.budget.weight_gib) * (1u64 << 30) as f64;
    let once = 128_256.0 * 4096.0 * (2.0 - 1.03125);
    assert!((saved - once).abs() < 1e3, "resident once at MXFP8: saved {saved} vs {once}");
    let head = |p: &plan::Plan| p.gemv.iter().find(|g| g.linear == "lm_head").unwrap().est_us;
    assert!((head(&p) / head(&bf16) - 1.03125 / 2.0).abs() < 1e-9, "the head GEMV reads MXFP8 bytes");
    // And it is generated with the MXFP8 GEMV, never the BF16 one, which would read MXFP8 bytes as
    // BF16 (the MXFP8 case of SHA-805).
    let g = codegen::generate(&p);
    let k = g.kernels.iter().find(|k| k.entry == "gemv_lm_head").unwrap();
    assert_eq!((k.status, k.args.clone(), k.grid, k.dyn_smem), ("generated", vec!["W", "S", "x", "y"], [128_256 / 8, 1, 1], 8192));
    let src = &g.files[0].1;
    let (ns, at) = (src.find("namespace gemv_lm_head_ns").expect("the head's namespace"), src.find("gemv_lm_head(").expect("source for the head"));
    assert!(src[ns..at].contains("MXFP8 decode GEMV"), "the head uses the MXFP8 template");
    assert!(src.contains("namespace gemv_lm_head_ns {\nconstexpr int N = 128256, K = 4096, WARPS = 8;"), "{src}");
}

#[test]
fn an_mxfp8_head_with_no_mxfp8_plan_stays_planned() {
    // codex-review fp:f67e8b1dae7c: hidden 4104 is not whole 32-element scale blocks, so the tied
    // MXFP8 head has no MXFP8 plan; it must not fall through to the BF16 GEMV, which would read
    // MXFP8 bytes as BF16.
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap()).unwrap();
    v["hidden_size"] = 4104.into();
    v["num_attention_heads"] = 27.into();
    v["num_key_value_heads"] = 9.into();
    let mut s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    s.tie_embeddings = true;
    s.formats.modules.insert("model.embed_tokens".into(), sparkforge::config::WeightFormat::Mxfp8);
    s.resolve_modules(["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"]).unwrap();
    let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    let head = p.gemv.iter().find(|g| g.linear == "lm_head").unwrap();
    assert!(!head.mxfp8 && head.smem_bytes == 8208, "{head:?}");
    let g = codegen::generate(&p);
    assert_eq!(g.kernels.iter().find(|k| k.entry == "gemv_lm_head").unwrap().status, "planned");
    assert!(!g.files[0].1.contains("gemv_lm_head("), "no source for the head");
}

#[test]
fn a_tile_reads_one_global_scale_only_when_segments_end_on_tile_boundaries() {
    // A kernel's namespace text, from `namespace <entry>_ns {` to its closing brace.
    let ns = |src: &str, e: &str| {
        let at = src.find(&format!("namespace {e}_ns {{")).unwrap();
        src[at..at + src[at..].find("\n}").unwrap()].to_string()
    };
    let src = |p: &plan::Plan| codegen::generate(p).files.into_iter().find(|(n, _)| n == "model.cu").unwrap().1;
    // Qwen3-30B-A3B: q/k/v end at 4096 and 4608, gate/up at 768, all multiples of 64.
    let q = src(&qwen3_nvfp4());
    for e in ["gemv_qkv_proj", "gemv_o_proj", "gemv_expert_gate_up", "gemv_expert_down"] {
        assert!(ns(&q, e).contains("constexpr bool TILE_SEGMENTS = true;"), "{e}");
    }
    // Expert width 800: gate/up N = 1600 tiles, but its gate rows end at 800, inside tile 12, so
    // each row slot reads its own global scale.
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("configs/qwen3-30b-a3b.json").unwrap()).unwrap();
    v["moe_intermediate_size"] = 800.into();
    let s = ModelSpec::from_json(&v.to_string(), Some(sparkforge::config::WeightFormat::Nvfp4)).unwrap();
    let w = src(&plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None }));
    assert!(ns(&w, "gemv_expert_gate_up").contains("constexpr bool TILE_SEGMENTS = false;"));
    assert!(ns(&w, "gemv_expert_down").contains("constexpr bool TILE_SEGMENTS = true;"));
}

fn qwen3_nvfp4() -> plan::Plan {
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3-30b-a3b.json").unwrap(),
        Some(sparkforge::config::WeightFormat::Nvfp4)).unwrap();
    plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None })
}

fn fp4_of<'a>(p: &'a plan::Plan, linear: &str) -> &'a plan::Fp4Gemv {
    p.gemv.iter().find(|g| g.linear == linear).and_then(|g| g.fp4.as_ref()).unwrap_or_else(|| panic!("{linear} has no NVFP4 plan"))
}

#[test]
fn nvfp4_gemvs_split_k_to_about_20_warps_per_sm() {
    let p = qwen3_nvfp4();
    let f = |l| { let g = fp4_of(&p, l); (g.splits, g.grid) };
    assert_eq!(f("qkv_proj"), (12, [10, 12, 1]));
    assert_eq!(f("o_proj").0, 29);
    assert_eq!(f("expert_gate_up"), (5, [3, 5, 8]));
    assert_eq!(f("expert_down"), (4, [4, 4, 8]));
    for g in p.gemv.iter().filter(|g| g.fp4.is_some()) {
        assert_eq!((g.smem_bytes, g.warps_per_block), (0, 8), "{}: nothing staged, 8 warps", g.linear);
        let f = g.fp4.as_ref().unwrap();
        let k_tiles = g.k / 16;
        assert!(f.splits * f.kt_per_split >= k_tiles && (f.splits - 1) * f.kt_per_split < k_tiles, "{}: no empty split", g.linear);
    }
    // BF16 linears of the same plan keep the staged GEMV.
    assert!(p.gemv.iter().find(|g| g.linear == "lm_head").unwrap().fp4.is_none());
    assert!(p.gemv.iter().find(|g| g.linear == "router").unwrap().fp4.is_none());
}

#[test]
fn nvfp4_segments_follow_the_stacked_tensors() {
    use plan::Segment;
    let p = qwen3_nvfp4();
    // q is 32 x 128 = 4096 rows, k and v 4 x 128 = 512 each.
    assert_eq!(fp4_of(&p, "qkv_proj").segments, vec![Segment { end: 4096, col: 0 }, Segment { end: 4608, col: 1 }, Segment { end: 5120, col: 2 }]);
    let gu = fp4_of(&p, "expert_gate_up");
    assert_eq!((gu.segments.clone(), gu.gscale_stride, gu.x_stride, gu.experts), (vec![Segment { end: 768, col: 0 }, Segment { end: 1536, col: 1 }], 3, 0, 128));
    let d = fp4_of(&p, "expert_down");
    assert_eq!((d.segments.clone(), d.gscale_stride, d.x_stride), (vec![Segment { end: 2048, col: 2 }], 3, 768));
    let o = fp4_of(&p, "o_proj");
    assert_eq!((o.segments.clone(), o.gscale_stride, o.experts), (vec![Segment { end: 2048, col: 0 }], 0, 0));
}

#[test]
fn the_token_estimate_counts_a_grouped_expert_gemv_once_per_layer() {
    use sparkforge::estimate::{token_estimate_us, Row};
    let us = [("rmsnorm", 1.0), ("gemv_qkv_proj", 10.0), ("rope_kv_append", 2.0), ("attn_decode (split+combine)", 20.0),
        ("gemv_o_proj", 8.0), ("gemv_router", 3.0), ("gemv_expert_gate_up", 30.0), ("silu_mul", 0.5), ("gemv_expert_down", 15.0),
        ("gemv_lm_head", 600.0)];
    let rows: Vec<Row> = us.iter().map(|&(k, t)| Row { kernel: k.into(), case: String::new(), err: 0.0, us: Some(t), gbs: None, covers: vec![], skipped: false }).collect();
    // NVFP4: the expert GEMVs are grouped (8 slots in one launch): once per layer; SiLU 8 times.
    let layer = 2.0 + 10.0 + 2.0 + 20.0 + 8.0 + 3.0 + 30.0 + 8.0 * 0.5 + 15.0;
    assert_eq!(token_estimate_us(&qwen3_nvfp4(), &rows), Some(48.0 * layer + 1.0 + 600.0));
    // BF16: one launch per active expert.
    let layer = 2.0 + 10.0 + 2.0 + 20.0 + 8.0 + 3.0 + 8.0 * (30.0 + 0.5 + 15.0);
    assert_eq!(token_estimate_us(&load("configs/qwen3-30b-a3b.json"), &rows), Some(48.0 * layer + 1.0 + 600.0));
    // Missing a kernel the token needs: no estimate.
    assert_eq!(token_estimate_us(&qwen3_nvfp4(), &rows[1..]), None);
}

#[test]
fn the_token_estimate_counts_the_shared_expert_activation() {
    use sparkforge::estimate::{token_estimate_us, Row};
    let with_shared = |width: u32| {
        let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("configs/qwen3-30b-a3b.json").unwrap()).unwrap();
        v["shared_expert_intermediate_size"] = width.into();
        plan::build(&spec(&v.to_string()).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None })
    };
    // A shared expert at the routed width (768), so the generated `silu_mul` fits it.
    let p = with_shared(768);
    assert!(p.model.moe.as_ref().unwrap().shared_experts > 0);
    let us = [("rmsnorm", 1.0), ("gemv_qkv_proj", 10.0), ("rope_kv_append", 2.0), ("attn_decode (split+combine)", 20.0),
        ("gemv_o_proj", 8.0), ("gemv_router", 3.0), ("gemv_expert_gate_up", 30.0), ("silu_mul", 0.5), ("gemv_expert_down", 15.0),
        ("gemv_shared_gate_up", 40.0), ("gemv_shared_down", 20.0), ("gemv_lm_head", 600.0)];
    let rows = |skip: &str| us.iter().filter(|(k, _)| *k != skip).map(|&(k, t)| Row { kernel: k.into(), case: String::new(), err: 0.0, us: Some(t), gbs: None, covers: vec![], skipped: false }).collect::<Vec<_>>();
    // BF16 experts: 8 launches each, routed SiLU 8 times, plus the shared GEMVs and their SiLU.
    let layer = 2.0 + 10.0 + 2.0 + 20.0 + 8.0 + 3.0 + 8.0 * (30.0 + 0.5 + 15.0) + 40.0 + 0.5 + 20.0;
    assert_eq!(token_estimate_us(&p, &rows("")), Some(48.0 * layer + 1.0 + 600.0));
    // Without a shared GEMV's timing, no estimate.
    assert_eq!(token_estimate_us(&p, &rows("gemv_shared_down")), None);
    // At 4096 wide no SiLU kernel fits the shared expert, so no estimate even with every timing.
    assert_eq!(token_estimate_us(&with_shared(4096), &rows("")), None);
}

#[test]
fn prefill_plans_no_lm_head_gemm() {
    // Prefill needs the last position's logits only, which the decode GEMV computes.
    for c in ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json"] {
        let p = load(c);
        assert!(!p.gemm.iter().any(|t| t.linear == "lm_head"), "{c}");
        assert!(p.notes.iter().any(|n| n.contains("lm_head runs once")), "{c}");
    }
}

#[test]
fn prefill_tiles_price_the_row_pad_and_fit_shared_memory() {
    for c in ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json"] {
        for t in &load(c).gemm {
            assert_eq!(t.smem_bytes, t.stages * (t.bm + t.bn) * (t.bk + plan::GEMM_ROW_PAD) * 2, "{t:?}");
            assert!(t.smem_bytes <= GB10.smem_per_block_optin, "{t:?}");
            assert_eq!(t.warps, (t.bm / 64) * (t.bn / t.warp_n), "{t:?}");
            assert_eq!(t.warp_n, if t.bn >= 256 { 64 } else { 32 }, "{t:?}");
        }
    }
}

#[test]
fn prefill_tiles_walk_m_when_the_activations_fit_in_l2() {
    // Llama's A is 2048 x 4096 x 2 = 16 MiB for every GEMM but down_proj (2048 x 14336, 56 MiB).
    let p = load("configs/llama-3.1-8b.json");
    for t in &p.gemm {
        let fits = (t.m as u64 * t.k as u64 * 2) as f64 <= GB10.l2_bytes as f64 * 0.75;
        assert_eq!(t.group_n == 1, fits, "{t:?}");
        assert!(t.group_n >= 1 && t.group_n <= t.n / t.bn, "{t:?}");
    }
    let down = p.gemm.iter().find(|t| t.linear == "down_proj").unwrap();
    assert!(down.group_n > 1, "{down:?}");
    // The large shapes take 128x256 tiles of 64x64 warps.
    let qkv = p.gemm.iter().find(|t| t.linear == "qkv_proj").unwrap();
    assert_eq!((qkv.bm, qkv.bn, qkv.bk, qkv.stages, qkv.warp_n), (128, 256, 32, 3, 64), "{qkv:?}");
}

#[test]
fn bf16_prefill_gemms_are_generated_and_quantized_ones_planned() {
    let g = codegen::generate(&load("configs/llama-3.1-8b.json"));
    for l in ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"] {
        let k = g.kernels.iter().find(|k| k.entry == format!("gemm_{l}")).unwrap();
        assert_eq!((k.status, k.file.as_str()), ("generated", "model.cu"), "{k:?}");
        assert!(g.files[0].1.contains(&format!("gemm_{l}(")), "{l}");
        assert_eq!(k.args, vec!["A", "W", "C", "M"]);
    }
    // NVFP4 linears keep planned GEMM entries with no CUDA source.
    let p = qwen3_nvfp4();
    let g = codegen::generate(&p);
    for t in &p.gemm {
        let fmt = p.linears.iter().find(|l| l.name == t.linear).unwrap().format;
        let k = g.kernels.iter().find(|k| k.entry == format!("gemm_{}", t.linear)).unwrap();
        let bf16 = matches!(fmt, sparkforge::config::WeightFormat::Bf16);
        assert_eq!(k.status == "generated", bf16, "{k:?}");
        assert_eq!(g.files[0].1.contains(&format!("gemm_{}(", t.linear)), bf16, "{k:?}");
    }
}

#[test]
fn the_prefill_estimate_sums_layers_of_gemms_and_attention_and_one_lm_head() {
    use sparkforge::estimate::{prefill_estimate_us, Row};
    let p = load("configs/llama-3.1-8b.json");
    let us = [("gemm_qkv_proj", 1500.0), ("gemm_o_proj", 1000.0), ("gemm_gate_up_proj", 6700.0), ("gemm_down_proj", 3700.0), ("gemv_lm_head", 4400.0)];
    let row = |k: &str, case: &str, t: Option<f64>| Row { kernel: k.into(), case: case.into(), err: 0.0, us: t, gbs: None, covers: vec![], skipped: false };
    // attn_prefill rows at several lengths: only the planned one (2048 from position 0) counts.
    let attn = || vec![row("attn_prefill", "128 rows from position 0, 128 sampled", None), row("attn_prefill", "2048 rows from position 0, 59 sampled, 50.0 TFLOP/s", Some(900.0)),
        row("attn_prefill", "8192 rows from position 0, 59 sampled, 60.0 TFLOP/s", Some(12000.0))];
    let rows = |skip: &str| us.iter().filter(|(k, _)| *k != skip).map(|&(k, t)| row(k, "", Some(t))).chain(attn()).collect::<Vec<_>>();
    let (t, tokens) = prefill_estimate_us(&p, &rows("")).unwrap();
    assert_eq!(tokens, 2048);
    assert!((t - (32.0 * 13800.0 + 4400.0)).abs() < 1e-6, "{t}");
    let e = prefill_estimate_us(&p, &rows("gemm_down_proj")).unwrap_err();
    assert!(e.contains("gemm_down_proj"), "an untimed GEMM gives no estimate and names it: {e}");
    let no_attn: Vec<Row> = rows("").into_iter().filter(|r| !r.case.starts_with("2048 ")).collect();
    let e = prefill_estimate_us(&p, &no_attn).unwrap_err();
    assert!(e.contains("attn_prefill at 2048"), "attention at another length is not the planned prompt's: {e}");
}

#[test]
fn a_bf16_shape_gets_a_tile_that_divides_it_when_one_exists() {
    // N = 2 x 14400 = 28800: 128 divides it, 256 doesn't. The 128x256 tile scores higher, but only a
    // dividing tile has a generated kernel.
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap()).unwrap();
    v["intermediate_size"] = 14400.into();
    let p = plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    let t = p.gemm.iter().find(|t| t.linear == "gate_up_proj").unwrap();
    assert_eq!(t.n, 28800);
    assert_eq!(t.n % t.bn, 0, "{t:?}");
    let g = codegen::generate(&p);
    assert_eq!(g.kernels.iter().find(|k| k.entry == "gemm_gate_up_proj").unwrap().status, "generated");
}

#[test]
fn the_prefill_estimate_counts_a_shared_experts_gemms() {
    use sparkforge::estimate::{prefill_estimate_us, Row};
    let mut p = load("configs/qwen3-30b-a3b.json");
    p.model.moe.as_mut().unwrap().shared_experts = 1;
    let experts = p.model.moe.as_ref().unwrap().num_experts as f64;
    let mut us = vec![("gemm_qkv_proj", 600.0), ("gemm_o_proj", 500.0), ("gemm_router", 40.0), ("gemm_expert_gate_up", 25.0), ("gemm_expert_down", 16.0), ("gemv_lm_head", 4000.0), ("attn_prefill", 700.0)];
    let row = |&(k, t): &(&str, f64)| Row { kernel: k.into(), case: if k == "attn_prefill" { "2048 rows from position 0, 59 sampled".into() } else { String::new() }, err: 0.0, us: Some(t), gbs: None, covers: vec![], skipped: false };
    let e = prefill_estimate_us(&p, &us.iter().map(row).collect::<Vec<_>>()).unwrap_err();
    assert!(e.contains("gemm_shared_gate_up"), "{e}");
    us.extend([("gemm_shared_gate_up", 30.0), ("gemm_shared_down", 20.0)]);
    let (t, _) = prefill_estimate_us(&p, &us.iter().map(row).collect::<Vec<_>>()).unwrap();
    let layer = 600.0 + 700.0 + 500.0 + 40.0 + experts * (25.0 + 16.0) + 30.0 + 20.0;
    assert!((t - (p.model.layers as f64 * layer + 4000.0)).abs() < 1e-6, "{t}");
}

#[test]
fn dense_plans_tile_prefill_attention_within_gb10_limits() {
    for c in ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json"] {
        let p = load(c);
        let a = p.prefill_attn.as_ref().unwrap();
        assert_eq!(a.head_dim, p.model.head_dim, "{c}");
        assert!(a.smem_bytes <= GB10.smem_per_block_optin, "{c}: {a:?}");
        assert_eq!(a.warps * 16, a.block_m, "{c}: one warp per 16 query rows");
        assert_eq!(a.grid, [p.model.heads, 2048u32.div_ceil(a.block_m)], "{c}");
        // The K/V stages reuse the Q tile's shared memory, rows padded by 16 bytes, then one int per
        // head dimension for the guard against values that aren't finite.
        let lds = p.model.head_dim + 8;
        assert_eq!(a.smem_bytes, (a.block_m * lds).max(2 * a.stages * a.block_n * lds) * 2 + p.model.head_dim * 4, "{c}");
        assert!(plan::prefill_attn_regs(a.head_dim, a.block_n) * a.warps * 32 * a.ctas_per_sm <= GB10.regs_per_sm, "{c}");
        let g = sparkforge::codegen::generate(&p);
        let k = g.kernels.iter().find(|k| k.entry == "attn_prefill").unwrap();
        assert_eq!((k.status, k.block, k.dyn_smem), ("generated", a.warps * 32, a.smem_bytes), "{c}");
        assert!(g.files[0].1.contains("attn_prefill("), "{c}");
    }
}

#[test]
fn hybrid_plans_have_no_dense_prefill_attention() {
    let p = load("configs/qwen3.8-flash-next-nvfp4.json");
    assert!(p.prefill_attn.is_none());
    assert!(!sparkforge::codegen::generate(&p).kernels.iter().any(|k| k.entry == "attn_prefill"));
}

#[test]
fn a_k_no_tile_divides_leaves_that_prefill_gemm_unplanned_and_says_why() {
    // K = 1000 is not a multiple of BK 32 or 64. Planning used to panic; now the rest of the plan,
    // decode included, stays planned and a note names the linear and its K.
    let qwen3 = |inter: u32| {
        let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("configs/qwen3-30b-a3b.json").unwrap()).unwrap();
        v["moe_intermediate_size"] = inter.into();
        plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None })
    };
    let p = qwen3(1000);
    assert!(!p.gemm.iter().any(|t| t.linear == "expert_down"), "{:?}", p.gemm);
    assert!(p.gemm.iter().any(|t| t.linear == "expert_gate_up"), "a K that divides still gets its tile");
    assert!(p.gemv.iter().any(|g| g.linear == "expert_down" && g.k == 1000), "decode is still planned");
    let note = p.notes.iter().find(|n| n.contains("expert_down")).expect("a note names the unplanned GEMM");
    assert!(note.contains("K=1000") && note.contains("32"), "{note}");
    assert!(!codegen::generate(&p).kernels.iter().any(|k| k.entry == "gemm_expert_down"));
    let moe = p.notes.iter().find(|n| n.starts_with("MoE prefill")).unwrap();
    assert!(moe.contains("1 of 2 grouped GEMMs"), "{moe}");

    // 1056 is a multiple of 32 but not 64: BK 32 is the only legal depth.
    let t = qwen3(1056).gemm.into_iter().find(|t| t.linear == "expert_down").expect("1056 tiles");
    assert_eq!((t.k, t.bk), (1056, 32), "{t:?}");
}

#[test]
fn a_tile_search_emptied_by_target_limits_is_not_blamed_on_k() {
    // BK 32 divides K = 1056, so when no tile fits a 16 KiB block (the smallest candidate, 64x64x32
    // in 2 stages with row pads, is 20,480 B) the note blames the target's limits, not K.
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("configs/qwen3-30b-a3b.json").unwrap()).unwrap();
    v["moe_intermediate_size"] = 1056.into();
    let small = sparkforge::target::Target { smem_per_block_optin: 16 * 1024, ..GB10 };
    let p = plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &small, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    let note = p.notes.iter().find(|n| n.contains("prefill GEMM for expert_down")).expect("a note names the unplanned GEMM");
    assert!(note.contains("K=1056") && note.contains("limits") && !note.contains("K-tail"), "{note}");
    // The MoE summary counts the grouped tiles it chose rather than claiming it chose them.
    let moe = p.notes.iter().find(|n| n.starts_with("MoE prefill")).unwrap();
    assert!(moe.contains("0 of 2 grouped GEMMs") && !moe.contains("tiles chosen"), "{moe}");
}

#[test]
fn a_short_moe_prompt_charges_only_the_experts_it_can_reach() {
    use sparkforge::estimate::{prefill_estimate_us, Row};
    let spec = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3-30b-a3b.json").unwrap(), None).unwrap();
    let e = spec.moe.clone().unwrap();
    let us = [("gemm_qkv_proj", 6.0), ("gemm_o_proj", 5.0), ("gemm_router", 4.0), ("gemm_expert_gate_up", 3.0), ("gemm_expert_down", 2.0), ("gemv_lm_head", 400.0)];
    let est = |tokens: u32| {
        let p = plan::build(&spec, &GB10, &plan::PlanOpts { prefill_tokens: tokens, ctx: 4096, verify_rows: vec![], mtp: None });
        let attn = Row { kernel: "attn_prefill".into(), case: format!("{tokens} rows from position 0, {tokens} sampled"), err: 0.0, us: Some(1.0), gbs: None, covers: vec![], skipped: false };
        let rows: Vec<Row> = us.iter().map(|&(k, t)| Row { kernel: k.into(), case: String::new(), err: 0.0, us: Some(t), gbs: None, covers: vec![], skipped: false }).chain([attn]).collect();
        prefill_estimate_us(&p, &rows).unwrap()
    };
    let layer = |experts: f64| 6.0 + 1.0 + 5.0 + 4.0 + experts * (3.0 + 2.0);
    // One token reaches experts_per_tok experts (8 of 128): 16 times fewer than every expert.
    let (t, tokens) = est(1);
    assert_eq!(tokens, 1);
    assert_eq!(e.num_experts / e.experts_per_tok, 16);
    assert!((t - (spec.layers as f64 * layer(e.experts_per_tok as f64) + 400.0)).abs() < 1e-6, "{t}");
    // 2048 tokens can reach every expert, and no more.
    let (t, _) = est(2048);
    assert!((t - (spec.layers as f64 * layer(e.num_experts as f64) + 400.0)).abs() < 1e-6, "{t}");
}

#[test]
fn the_decode_ceiling_over_a_span_is_the_harmonic_mean_of_its_steps() {
    let spec = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let at = |ctx: u32| plan::build(&spec, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx, verify_rows: vec![], mtp: None }).budget.decode_tok_s_ceiling;
    // `generate --bench-ctx 1` times the steps at positions 3..35, which read 4 to 35 positions.
    let span = plan::decode_ceiling_over(&spec, &GB10, 2048, 3, 35);
    let want = 32.0 / (4..=35).map(|c| 1.0 / at(c)).sum::<f64>();
    assert!((span - want).abs() < 1e-9 * want, "{span} vs {want}");
    assert!(at(35) < span && span < at(4) && span < at(1), "{} {span} {}", at(35), at(4));
    assert_eq!(plan::decode_ceiling_over(&spec, &GB10, 2048, 99, 100), at(100));
}

/// A stand-in for a function the engine loaded: the kernel entry it was built for.
struct FakeFn(&'static str);
static FAKE_FNS: [FakeFn; 4] = [FakeFn("attn_decode_split"), FakeFn("attn_decode_combine"), FakeFn("rmsnorm"), FakeFn("silu_mul")];

/// A fake engine's lookup: the function built for `entry`, if any.
fn fake(entry: &str) -> Option<&'static FakeFn> {
    FAKE_FNS.iter().find(|f| f.0 == entry)
}

/// Launches `entry`'s fake function through `rows` with result `r`, checking that the launch gets
/// that entry's own function.
fn rec<E>(rows: &sparkforge::estimate::Rows, entry: &str, r: Result<(), E>) -> Result<(), E> {
    let k = sparkforge::estimate::Bound::find(entry, fake).expect("a fake function for the entry");
    rows.launch(&k, |f| {
        assert_eq!(f.0, entry, "a launch gets the function bound to its entry");
        r
    })
}

#[test]
#[should_panic(expected = "cases do not nest")]
fn shared_row_cases_do_not_nest() {
    let rows = sparkforge::estimate::Rows::default();
    let _outer = rows.case(&["attn_decode_split"], "attn_decode (split+combine)", "outer");
    let _inner = rows.case(&["attn_decode_split"], "attn_decode (split+combine)", "inner");
}

/// A case passed to `std::mem::forget` never runs its drop, so its failing rows are never queued
/// (codex-review fp:4155846ae2da). Seq 1 covers both attention kernels, seq 1000 launches only the
/// split and is forgotten: finishing refuses instead of returning a table where seq 1's row hides it.
#[test]
#[should_panic(expected = "verify finished with a shared-row case still open")]
fn a_forgotten_case_fails_at_finish() {
    use sparkforge::estimate::Rows;
    let g = codegen::generate(&load("configs/llama-3.1-8b.json"));
    let both = ["attn_decode_split", "attn_decode_combine"];
    let attn = "attn_decode (split+combine)";
    let rows = Rows::default();
    let seq1 = rows.case(&both, attn, "seq 1");
    for e in both {
        rec(&rows, e, Ok::<(), ()>(())).unwrap();
    }
    assert!(seq1.push("seq 1".into(), 0.0, None, None));
    let seq1000 = rows.case(&both, attn, "seq 1000");
    rec(&rows, "attn_decode_split", Ok::<(), ()>(())).unwrap();
    std::mem::forget(seq1000);
    rows.finish(&g, |_| true);
}

/// A launch counts only for the case that was open when it started and is still open when it
/// returns (codex-review fp:94045a094931): a launch outside any case counts for none, and so does
/// one whose closure opens a case, or ends one and opens another, before returning.
#[test]
fn a_launch_counts_only_for_the_case_it_started_in() {
    use sparkforge::estimate::{Bound, Rows};
    let g = codegen::generate(&load("configs/llama-3.1-8b.json"));
    let both = ["attn_decode_split", "attn_decode_combine"];
    let attn = "attn_decode (split+combine)";
    let (split, combine) = (Bound::find(both[0], fake).unwrap(), Bound::find(both[1], fake).unwrap());
    let attention_failures = |rows: Rows| -> Vec<(String, String)> {
        rows.finish(&g, |_| true).into_iter().filter(|r| r.err.is_infinite() && r.kernel.starts_with("attn_decode_")).map(|r| (r.kernel, r.case)).collect()
    };
    let rejected = |case: &str| vec![
        ("attn_decode_split".to_string(), format!("no recorded launch for the attn_decode (split+combine) row ({case})")),
        ("attn_decode_combine".to_string(), format!("the attn_decode (split+combine) row ({case}) was not pushed: no recorded launch of attn_decode_split")),
    ];
    // Outside any case: the split's launch counts for no case, so the next case lacks it.
    let rows = Rows::default();
    rows.launch(&split, |_| Ok::<(), ()>(())).unwrap();
    let case = rows.case(&both, attn, "seq 1");
    rows.launch(&combine, |_| Ok::<(), ()>(())).unwrap();
    assert!(!case.push("seq 1".into(), 0.0, None, None));
    assert_eq!(attention_failures(rows), rejected("seq 1"));
    // The split's closure opens the case it returns: the launch started outside it.
    let rows = Rows::default();
    let case = rows.launch(&split, |_| Ok::<_, ()>(rows.case(&both, attn, "seq 37"))).unwrap();
    rows.launch(&combine, |_| Ok::<(), ()>(())).unwrap();
    assert!(!case.push("seq 37".into(), 0.0, None, None));
    assert_eq!(attention_failures(rows), rejected("seq 37"));
    // The split's closure ends seq 1000 and opens ctx: the launch belongs to neither. Seq 1000 ended
    // without its row, and ctx lacks the split.
    let rows = Rows::default();
    let seq1000 = rows.case(&both, attn, "seq 1000");
    let ctx = rows.launch(&split, |_| {
        drop(seq1000);
        Ok::<_, ()>(rows.case(&both, attn, "ctx"))
    }).unwrap();
    rows.launch(&combine, |_| Ok::<(), ()>(())).unwrap();
    assert!(!ctx.push("ctx".into(), 0.0, None, None));
    let mut want = rejected("ctx");
    want.extend(both.iter().map(|k| (k.to_string(), "the attn_decode (split+combine) case (seq 1000) ended without its row".to_string())));
    assert_eq!(attention_failures(rows), want);
    // Known limit, pinned so a fix updates it: the closure is trusted to launch the function it is
    // given, so one that returns Ok without launching is still recorded (codex-review
    // fp:666e67d85bc1). `verify`'s closures each build their launch from that function.
    let rows = Rows::default();
    let case = rows.case(&both, attn, "trusted");
    rows.launch(&split, |_| Ok::<(), ()>(())).unwrap();
    rows.launch(&combine, |_| Ok::<(), ()>(())).unwrap();
    assert!(case.push("trusted".into(), 0.0, None, None));
}

/// A launch is recorded under the entry whose function ran (codex-review fp:3feedfe65ec6,
/// fp:ffc8b30b79e2): `Bound::find` pairs an entry with the function the engine has for it,
/// `Rows::launch` hands the closure exactly that function, and records exactly that entry. No
/// caller passes a name, so the split's launch cannot be recorded as the combine's.
#[test]
fn a_launch_is_recorded_under_the_function_that_ran() {
    use sparkforge::estimate::{Bound, Rows};
    let g = codegen::generate(&load("configs/llama-3.1-8b.json"));
    let both = ["attn_decode_split", "attn_decode_combine"];
    let attn = "attn_decode (split+combine)";
    let (split, combine) = (Bound::find(both[0], fake).unwrap(), Bound::find(both[1], fake).unwrap());
    assert_eq!((split.entry(), combine.entry()), (both[0], both[1]));
    assert!(Bound::find("gemv_qkv_proj", fake).is_none(), "an entry the engine has no function for is not bound");
    let rows = Rows::default();
    let ran = std::cell::RefCell::new(Vec::new());
    let run = |f: &FakeFn| -> Result<(), &str> {
        ran.borrow_mut().push(f.0);
        Ok(())
    };
    // Seq 1: both launches run and are recorded, so the row is pushed.
    let case = rows.case(&both, attn, "seq 1");
    rows.launch(&split, run).unwrap();
    rows.launch(&combine, run).unwrap();
    assert!(case.push("seq 1".into(), 0.0, None, None));
    // Seq 1000: the split runs; the combine's launch fails, handing back the function it was given,
    // and is not recorded. The row is dropped and both kernels fail for seq 1000.
    let case = rows.case(&both, attn, "seq 1000");
    rows.launch(&split, run).unwrap();
    assert_eq!(rows.launch(&combine, |f: &FakeFn| Err::<(), _>(f.0)), Err("attn_decode_combine"));
    assert!(!case.push("seq 1000".into(), 0.0, None, None));
    // Every function that ran was the one bound to the entry recorded for it.
    assert_eq!(*ran.borrow(), vec!["attn_decode_split", "attn_decode_combine", "attn_decode_split"]);
    let out = rows.finish(&g, |_| true);
    let failing: Vec<(&str, &str)> = out.iter().filter(|r| r.err.is_infinite() && r.kernel.starts_with("attn_decode_")).map(|r| (r.kernel.as_str(), r.case.as_str())).collect();
    assert_eq!(failing, vec![
        ("attn_decode_split", "the attn_decode (split+combine) row (seq 1000) was not pushed: no recorded launch of attn_decode_combine"),
        ("attn_decode_combine", "no recorded launch for the attn_decode (split+combine) row (seq 1000)"),
    ]);
    assert!(out.iter().any(|r| r.kernel == attn && r.case == "seq 1"));
}

#[test]
fn a_generated_kernel_with_no_verify_row_is_named() {
    use std::collections::BTreeSet;
    let nvfp4 = |p: &str| {
        let s = ModelSpec::from_json(&std::fs::read_to_string(p).unwrap(), Some(sparkforge::config::WeightFormat::Nvfp4)).unwrap();
        plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None })
    };
    let plans = [load("configs/llama-3.1-8b.json"), load("configs/qwen3-30b-a3b.json"), nvfp4("configs/qwen3-30b-a3b.json"), load("configs/qwen3.8-flash-next-nvfp4.json")];
    for p in &plans {
        let g = codegen::generate(p);
        let generated: Vec<&str> = g.kernels.iter().filter(|k| k.status == "generated").map(|k| k.entry.as_str()).collect();
        assert!(!generated.is_empty());
        // A row for every generated kernel: nothing unchecked, and planned kernels never count.
        let all: BTreeSet<String> = generated.iter().map(|e| e.to_string()).collect();
        assert!(codegen::unchecked_kernels(&g, &all).is_empty(), "{}", p.model.arch);
        // Each kernel whose check dropped its row is named, in manifest order.
        for drop in [generated[0], generated[generated.len() / 2], generated[generated.len() - 1]] {
            let mut cut = all.clone();
            cut.remove(drop);
            assert_eq!(codegen::unchecked_kernels(&g, &cut), vec![drop], "{}", p.model.arch);
        }
        let none = BTreeSet::new();
        assert_eq!(codegen::unchecked_kernels(&g, &none), generated, "{}", p.model.arch);
    }
    // A row named for two kernels covers neither by its name: decode attention's checker marks
    // both entries itself, so the row name alone leaves them unchecked.
    let g = codegen::generate(&plans[0]);
    let mut rows: BTreeSet<String> = g.kernels.iter().filter(|k| k.status == "generated" && !k.entry.starts_with("attn_decode_")).map(|k| k.entry.clone()).collect();
    rows.insert("attn_decode (split+combine)".into());
    assert_eq!(codegen::unchecked_kernels(&g, &rows), vec!["attn_decode_split", "attn_decode_combine"]);
    // Through `estimate::Rows`, the path `verify::run` records rows and coverage with. A synthetic
    // Llama run whose `silu_mul` check pushed no row, whose `rmsnorm` function was never loaded, and
    // whose decode attention pushed no split+combine row (codex-review fp:e4a0ebea05f1) gets one
    // failing row for each of those four kernels, in manifest order.
    let row = |kernel: &str| sparkforge::estimate::Row { kernel: kernel.into(), case: "ok".into(), err: 0.0, us: None, gbs: None, covers: vec![], skipped: false };
    let skip = ["silu_mul", "rmsnorm", "attn_decode_split", "attn_decode_combine"];
    // The fixture needs all four in the manifest, generated: a renamed entry would otherwise drop
    // its expected row along with its name (codex-review fp:6e2ad19ed5fe).
    for e in skip {
        assert!(g.kernels.iter().any(|k| k.entry == e && k.status == "generated"), "the Llama plan no longer generates {e}");
    }
    // Shared rows go only through a case (`Rows::case`), whose recorded launches are the
    // evidence; `fresh` is a run with a row for every generated kernel but decode attention's two.
    use sparkforge::estimate::Rows;
    let both = ["attn_decode_split", "attn_decode_combine"];
    let attn = "attn_decode (split+combine)";
    let fresh = || {
        let rows = Rows::default();
        for k in g.kernels.iter().filter(|k| k.status == "generated" && !k.entry.starts_with("attn_decode_")) {
            rows.push(row(&k.entry));
        }
        rows
    };
    let ok = || Ok::<(), ()>(());
    let failing = |rows: Rows| -> Vec<(String, String)> {
        let out = rows.finish(&g, |_| true);
        assert!(out.iter().filter(|r| r.case != "ok" && r.err.is_infinite()).all(|r| r.us.is_none()));
        out.into_iter().filter(|r| r.err.is_infinite()).map(|r| (r.kernel, r.case)).collect()
    };
    let named = |v: &[(&str, &str)]| v.iter().map(|(k, c)| (k.to_string(), c.to_string())).collect::<Vec<_>>();
    let run = |attention_row: bool| {
        let rows = Rows::default();
        for k in g.kernels.iter().filter(|k| k.status == "generated" && !skip.contains(&k.entry.as_str())) {
            rows.push(row(&k.entry));
        }
        if attention_row {
            let case = rows.case(&both, attn, "ok");
            for e in both {
                rec(&rows, e, ok()).unwrap();
            }
            assert!(case.push("ok".into(), 0.0, None, None));
        }
        rows.finish(&g, |name| name != "rmsnorm")
    };
    let why = |e: &str| if e == "rmsnorm" { "generated, but not loaded" } else { "generated, but no check ran" };
    for attention_row in [false, true] {
        let all = run(attention_row);
        let added: Vec<(&str, &str)> = all.iter().filter(|r| r.case != "ok").map(|r| (r.kernel.as_str(), r.case.as_str())).collect();
        let want: Vec<(&str, &str)> = g.kernels.iter().map(|k| k.entry.as_str())
            .filter(|e| skip.contains(e) && (!attention_row || !e.starts_with("attn_decode_"))).map(|e| (e, why(e))).collect();
        assert_eq!(added, want, "attention row pushed: {attention_row}");
        assert_eq!(added.len(), if attention_row { 2 } else { 4 });
        assert!(added.contains(&("rmsnorm", "generated, but not loaded")) && added.contains(&("silu_mul", "generated, but no check ran")));
        // Infinite error fails any tolerance, so `verify` counts each and exits non-zero.
        assert!(all.iter().filter(|r| r.case != "ok").all(|r| r.err.is_infinite() && r.us.is_none()));
    }
    // A shared row needs every kernel it names launched (codex-review fp:5961adc4f2d6,
    // fp:4937115d9d90): with only the split launched, the row is dropped and both kernels fail for
    // the case (codex-review fp:32895ce8bd99): the combine for its missing launch, the split for
    // the row that was not pushed, so `verify` exits non-zero.
    let partial = fresh();
    let case = partial.case(&both, attn, "ok");
    rec(&partial, "attn_decode_split", ok()).unwrap();
    assert!(!case.push("ok".into(), 0.0, None, None));
    assert_eq!(failing(partial), named(&[
        ("attn_decode_split", "the attn_decode (split+combine) row (ok) was not pushed: no recorded launch of attn_decode_combine"),
        ("attn_decode_combine", "no recorded launch for the attn_decode (split+combine) row (ok)"),
    ]));
    // Launches are the evidence, not lookups (codex-review fp:b14f1aba3bdc, fp:a9ceec961f9a): both
    // attention kernels are found, but only the split's launch is recorded (the combine's launch
    // failed), so the shared row is dropped and both fail. With both recorded, nothing fails.
    let attention = |combine: Result<(), &str>| {
        let rows = fresh();
        let case = rows.case(&both, attn, "ok");
        assert_eq!(rec(&rows, "attn_decode_split", Ok::<(), &str>(())), Ok(()));
        assert_eq!(rec(&rows, "attn_decode_combine", combine), combine, "record returns the launch result unchanged");
        let pushed = case.push("ok".into(), 0.0, None, None);
        let out = rows.finish(&g, |_| true);
        assert_eq!(pushed, out.iter().any(|r| r.kernel == attn));
        let failing: Vec<String> = out.into_iter().filter(|r| r.case != "ok").map(|r| r.kernel).collect();
        (pushed, failing)
    };
    let (pushed, failing_kernels) = attention(Err("launch failed"));
    assert!(!pushed, "a found kernel whose launch failed is not covered");
    assert_eq!(failing_kernels, vec!["attn_decode_split".to_string(), "attn_decode_combine".to_string()]);
    let (pushed, failing_kernels) = attention(Ok(()));
    assert!(pushed && failing_kernels.is_empty(), "both launches recorded: {failing_kernels:?}");
    // Each case needs launches of its own: one that records none is dropped, and launches recorded
    // before a case opens do not count for it.
    let again = fresh();
    for e in both {
        rec(&again, e, ok()).unwrap();
    }
    let case = again.case(&both, attn, "ok");
    assert!(!case.push("ok".into(), 0.0, None, None));
    let case = again.case(&both, attn, "late");
    rec(&again, "attn_decode_split", ok()).unwrap();
    assert!(!case.push("late".into(), 0.0, None, None));
    assert_eq!(failing(again), named(&[
        ("attn_decode_split", "no recorded launch for the attn_decode (split+combine) row (ok)"),
        ("attn_decode_combine", "no recorded launch for the attn_decode (split+combine) row (ok)"),
        ("attn_decode_split", "the attn_decode (split+combine) row (late) was not pushed: no recorded launch of attn_decode_combine"),
        ("attn_decode_combine", "no recorded launch for the attn_decode (split+combine) row (late)"),
    ]));
    // A passing case does not hide a later one (codex-review fp:a913ca455825): seq 1 records both
    // launches and pushes its row, seq 1000 records only the split, and both kernels still get a
    // failing row for seq 1000 although seq 1's row covered them.
    let cases = fresh();
    let case = cases.case(&both, attn, "seq 1");
    for e in both {
        rec(&cases, e, ok()).unwrap();
    }
    assert!(case.push("seq 1".into(), 0.0, None, None));
    let case = cases.case(&both, attn, "seq 1000");
    rec(&cases, "attn_decode_split", ok()).unwrap();
    assert!(!case.push("seq 1000".into(), 0.0, None, None));
    assert_eq!(failing(cases), named(&[
        ("attn_decode_split", "the attn_decode (split+combine) row (seq 1000) was not pushed: no recorded launch of attn_decode_combine"),
        ("attn_decode_combine", "no recorded launch for the attn_decode (split+combine) row (seq 1000)"),
    ]));
    // A case that ends without its row fails every kernel it names, even after an earlier case's
    // row covered them (codex-review fp:b8f69a7d30d9): seq 1 pushes its row, seq 1000 launches only
    // the split and ends (a `continue`, say) before pushing, and both kernels fail for seq 1000.
    // Its launches do not carry over: the next case records only the split and is dropped.
    let abandoned = fresh();
    let case = abandoned.case(&both, attn, "seq 1");
    for e in both {
        rec(&abandoned, e, ok()).unwrap();
    }
    assert!(case.push("seq 1".into(), 0.0, None, None));
    {
        let _case = abandoned.case(&both, attn, "seq 1000");
        for e in both {
            rec(&abandoned, e, ok()).unwrap();
        }
    }
    let case = abandoned.case(&both, attn, "ctx");
    rec(&abandoned, "attn_decode_split", ok()).unwrap();
    assert!(!case.push("ctx".into(), 0.0, None, None), "an abandoned case's launches are discarded when it ends");
    {
        let _case = abandoned.case(&both, attn, "seq 37");
        rec(&abandoned, "attn_decode_split", ok()).unwrap();
    }
    assert_eq!(failing(abandoned), named(&[
        ("attn_decode_split", "the attn_decode (split+combine) row (ctx) was not pushed: no recorded launch of attn_decode_combine"),
        ("attn_decode_combine", "no recorded launch for the attn_decode (split+combine) row (ctx)"),
        ("attn_decode_split", "the attn_decode (split+combine) case (seq 1000) ended without its row"),
        ("attn_decode_combine", "the attn_decode (split+combine) case (seq 1000) ended without its row"),
        ("attn_decode_split", "the attn_decode (split+combine) case (seq 37) ended without its row"),
        ("attn_decode_combine", "the attn_decode (split+combine) case (seq 37) ended without its row"),
    ]));
    // Cases, launches and rows are one accumulator, so `finish` drains the cases that `abandoned`
    // opened: no second launch log exists to drain instead (codex-review fp:7661b6388c57,
    // fp:7763190038da). A fresh accumulator has no abandoned rows, only the two unchecked kernels.
    assert_eq!(failing(fresh()).iter().map(|(k, c)| (k.as_str(), c.as_str())).collect::<Vec<_>>(),
        vec![("attn_decode_split", "generated, but no check ran"), ("attn_decode_combine", "generated, but no check ran")]);
    // A shared row's label covers nothing (codex-review fp:7977f92606bf): labelled with a kernel's
    // name, its case naming two others, it leaves the labelled kernel failing.
    let labelled = Rows::default();
    for k in g.kernels.iter().filter(|k| k.status == "generated" && !["rmsnorm", "attn_decode_split", "attn_decode_combine"].contains(&k.entry.as_str())) {
        labelled.push(row(&k.entry));
    }
    let case = labelled.case(&["rmsnorm", "attn_decode_split"], "attn_decode_combine", "ok");
    for e in ["rmsnorm", "attn_decode_split"] {
        rec(&labelled, e, ok()).unwrap();
    }
    assert!(case.push("ok".into(), 0.0, None, None));
    assert_eq!(failing(labelled), named(&[("attn_decode_combine", "generated, but no check ran")]));
    // A row for every generated kernel adds nothing.
    let full = sparkforge::estimate::Rows::default();
    for k in g.kernels.iter().filter(|k| k.status == "generated") {
        full.push(row(&k.entry));
    }
    assert!(full.finish(&g, |_| true).iter().all(|r| r.case == "ok"));
    // The Qwen3-30B-A3B NVFP4 plan's planned prefill GEMMs need no row.
    let q = codegen::generate(&plans[2]);
    assert!(q.kernels.iter().any(|k| k.entry == "gemm_qkv_proj" && k.status == "planned"));
    assert!(!codegen::unchecked_kernels(&q, &BTreeSet::new()).contains(&"gemm_qkv_proj"));
}

#[test]
fn a_planned_prefill_kernel_missing_from_the_manifest_is_named() {
    let p = load("configs/llama-3.1-8b.json");
    let g = codegen::generate(&p);
    assert!(codegen::missing_prefill_kernels(&p, &g).is_empty());
    let mut cut = codegen::generate(&p);
    cut.kernels.retain(|k| k.entry != "attn_prefill" && k.entry != "gemm_o_proj");
    assert_eq!(codegen::missing_prefill_kernels(&p, &cut), vec!["gemm_o_proj".to_string(), "attn_prefill".to_string()]);
    cut.kernels.retain(|k| k.entry != "v_nonfinite");
    assert!(codegen::missing_prefill_kernels(&p, &cut).contains(&"v_nonfinite".to_string()));
    // A planned-but-not-generated entry (here a W4A16 GEMM) is not a gap.
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), Some(sparkforge::config::WeightFormat::W4A16 { group: 128 })).unwrap();
    let q = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    let gq = codegen::generate(&q);
    assert!(gq.kernels.iter().any(|k| k.entry == "gemm_qkv_proj" && k.status != "generated"));
    assert!(codegen::missing_prefill_kernels(&q, &gq).is_empty());
    // A hybrid plan schedules its MXFP8 GEMMs.
    let h = load("configs/qwen3.8-flash-next-nvfp4.json");
    let mut gh = codegen::generate(&h);
    assert!(codegen::missing_prefill_kernels(&h, &gh).is_empty());
    gh.kernels.retain(|k| k.entry != "gemm_gdn_in_proj");
    assert_eq!(codegen::missing_prefill_kernels(&h, &gh), vec!["gemm_gdn_in_proj".to_string()]);
    // The quantizer every MXFP8 GEMM needs is required too, on its own.
    let mut gh = codegen::generate(&h);
    gh.kernels.retain(|k| k.entry != "quant_mx8_rows");
    assert_eq!(codegen::missing_prefill_kernels(&h, &gh), vec!["quant_mx8_rows".to_string()]);
}

#[test]
fn kernels_are_bound_to_the_plan_they_were_generated_for() {
    let p = load("configs/llama-3.1-8b.json");
    let g = codegen::generate(&p);
    codegen::require_generated_for(&p, &g).unwrap();
    // Half the heads at twice the head dimension: the same projection widths, other kernels.
    let mut s = p.model.clone();
    (s.heads, s.kv_heads, s.head_dim) = (16, 4, 256);
    let q = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None });
    assert_eq!((q.model.q_dim(), q.model.kv_dim()), (p.model.q_dim(), p.model.kv_dim()));
    let gq = codegen::generate(&q);
    let e = codegen::require_generated_for(&p, &gq).unwrap_err().to_string();
    assert!(e.contains("another plan"), "{e}");
    assert!(codegen::require_generated_for(&q, &g).is_err());
    // An edited manifest entry (a wider grid) or edited source under the right cache key is refused.
    let mut wide = codegen::generate(&p);
    wide.kernels.iter_mut().find(|k| k.entry == "gemm_gate_up_proj").unwrap().grid[0] *= 2;
    assert!(codegen::require_generated_for(&p, &wide).unwrap_err().to_string().contains("manifest"));
    let mut edited = codegen::generate(&p);
    edited.files[0].1.push_str("// edited\n");
    assert!(codegen::require_generated_for(&p, &edited).unwrap_err().to_string().contains("source"));
    // The digest an engine compares is that of `model.cu`.
    assert_eq!(codegen::require_generated_for(&p, &g).unwrap(), codegen::source_digest(&g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1));
}

#[test]
fn a_timed_moe_layer_replaces_the_per_expert_kernels_in_the_token_estimate() {
    use sparkforge::estimate::{token_estimate_us, Row};
    let p = load("configs/qwen3-30b-a3b.json");
    let row = |k: &str, t: f64| Row { kernel: k.into(), case: String::new(), err: 0.0, us: Some(t), gbs: None, covers: vec![], skipped: false };
    let base = vec![row("rmsnorm", 1.0), row("gemv_qkv_proj", 10.0), row("rope_kv_append", 1.0), row("attn_decode (split+combine)", 20.0), row("gemv_o_proj", 8.0),
        row("gemv_router", 5.0), row("gemv_expert_gate_up", 27.0), row("silu_mul", 2.0), row("gemv_expert_down", 14.0), row("gemv_lm_head", 600.0)];
    let attn = 2.0 + 10.0 + 1.0 + 20.0 + 8.0;
    let before = token_estimate_us(&p, &base).unwrap();
    assert!((before - (48.0 * (attn + 5.0 + 8.0 * (27.0 + 2.0 + 14.0)) + 1.0 + 600.0)).abs() < 1e-6, "{before}");
    let mut fused = base.clone();
    fused.push(row("moe layer", 300.0));
    let after = token_estimate_us(&p, &fused).unwrap();
    assert!((after - (48.0 * (attn + 300.0) + 1.0 + 600.0)).abs() < 1e-6, "{after}");
}

#[test]
fn a_bf16_fused_layer_whose_down_staging_passes_u32_is_rejected() {
    // moe_down stages every slot's activation, 2 x top-k x width bytes: top-k 32 and width 2^26
    // make exactly 2^32, which a u32 product wraps to 0.
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("configs/qwen3-30b-a3b.json").unwrap()).unwrap();
    v["moe_intermediate_size"] = (1u64 << 26).into();
    v["num_experts_per_tok"] = 32.into();
    let s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None });
    assert!(p.moe_router.is_some(), "the router still fits");
    assert!(p.moe_layer.is_none(), "no layer whose moe_down cannot launch");
    assert!(p.notes.iter().any(|n| n.contains("BF16 fused MoE layer needs 4294967296 B") && n.contains("moe_down")), "{:?}", p.notes);
    assert!(!codegen::generate(&p).kernels.iter().any(|k| k.entry == "moe_down"));
}

#[test]
fn a_bf16_fused_layer_is_planned_only_while_moe_down_fits_a_block() {
    // moe_down stages top-k x width bf16 activations: 2 x 8 x 768 = 12,288 B for Qwen3-30B-A3B
    // (moe_gate_up stages 4,096 B of x, and the router 5,256 B).
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3-30b-a3b.json").unwrap(), None).unwrap();
    let at = |limit: u32| plan::build(&s, &sparkforge::target::Target { smem_per_block_optin: limit, ..GB10 }, &plan::PlanOpts { prefill_tokens: 2048, ctx: 32768, verify_rows: vec![], mtp: None });
    let p = at(12288);
    assert_eq!(p.moe_layer.as_ref().map(|l| l.path), Some(plan::MoePath::Bf16Fused));
    assert!(codegen::generate(&p).kernels.iter().any(|k| k.entry == "moe_down" && k.dyn_smem == 12288));
    let p = at(12287);
    assert!(p.moe_router.is_some() && p.moe_layer.is_none());
    assert!(p.notes.iter().any(|n| n.contains("BF16 fused MoE layer needs 12288 B of shared memory per block for moe_down, above the 12287 B")), "{:?}", p.notes);
    assert!(!codegen::generate(&p).kernels.iter().any(|k| k.entry == "moe_down"));
}

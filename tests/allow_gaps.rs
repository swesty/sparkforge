//! `verify <config> --allow-gaps` (spec `gpu-verification`, "Verify can check the plannable part
//! of a config with gaps"): which gaps are planned around, what the plan keeps, and the partial
//! result. The kernel checks themselves need a GB10 (the ignored test at the end).
use serde_json::{json, Value};
use sparkforge::config::{ModelSpec, RopeScaling, WeightFormat};
use sparkforge::estimate::Row;
use sparkforge::gaps::{allow_gaps, facets, GapKind, PlainForm, StandIns, PLAIN_FORMS};
use sparkforge::results::{partial_summary, verify_report, Env, SkippedGap};
use sparkforge::{codegen, plan, target::GB10};

const LLAMA: &str = "configs/llama-3.1-8b.json";

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap()
}

fn llama() -> Value {
    serde_json::from_str(&read(LLAMA)).unwrap()
}

/// Llama 3.1 8B with `kv_lora_rank` added: the scenario's config, whose `rope_scaling` (llama3)
/// the parser supports and whose MLA attention it doesn't.
fn llama_with_mla() -> Value {
    let mut c = llama();
    c["kv_lora_rank"] = json!(512);
    c
}

/// Llama 3.1 8B with its llama3 `rope_scaling` changed to yarn, which the parser doesn't support.
fn llama_with_yarn() -> Value {
    let mut c = llama();
    c["rope_scaling"] = json!({"rope_type": "yarn", "factor": 8.0, "original_max_position_embeddings": 8192});
    c
}

/// A verify row labelled `kernel` that checks `covers`.
fn row(kernel: &str, covers: &[&str], err: f64) -> Row {
    Row { kernel: kernel.into(), case: "c".into(), err, us: None, gbs: None, covers: covers.iter().map(|c| c.to_string()).collect(), skipped: false }
}

/// The rows `verify` labels for `g`'s kernels: one per kernel, the decode attention pair as its one
/// shared row, and the two whole-step checks. Each passes.
fn rows_like_verify(g: &codegen::Generated) -> Vec<Row> {
    let mut rows: Vec<Row> = g.kernels.iter().filter(|k| k.status == "generated" && !k.entry.starts_with("attn_decode_"))
        .map(|k| row(&k.entry, &[&k.entry], 1e-3)).collect();
    rows.push(row("attn_decode (split+combine)", &["attn_decode_split", "attn_decode_combine"], 1e-3));
    rows.extend(sparkforge::estimate::STEP_CHECKS.map(|s| row(s, &[s], 1e-3)));
    rows
}

fn plan_of(spec: &ModelSpec) -> plan::Plan {
    plan::build(spec, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None })
}

fn entries(spec: &ModelSpec) -> Vec<String> {
    codegen::generate(&plan_of(spec)).kernels.iter().map(|k| k.entry.clone()).collect()
}

fn skipped(a: &sparkforge::gaps::AllowGaps) -> Vec<(GapKind, &str)> {
    a.skipped.iter().map(|g| (g.kind, g.path.as_str())).collect()
}

#[test]
fn one_gap_left_plans_the_rope_kernels_and_lists_kv_lora_rank() {
    let text = llama_with_mla().to_string();
    // Plain verify parses with `ModelSpec::from_json`, which still stops at the MLA gap.
    let err = format!("{:#}", ModelSpec::from_json(&text, None).unwrap_err());
    assert!(err.contains("kv_lora_rank"), "{err}");

    let a = allow_gaps(&text).unwrap();
    assert_eq!(skipped(&a), [(GapKind::Rejected, "kv_lora_rank")]);
    assert!(a.partial() && a.skipped.iter().all(|g| g.blocking));
    let spec = ModelSpec::from_json(&a.config, None).unwrap();
    // The supported rope_scaling is planned as it is, so its kernels are among those verify checks.
    let full = ModelSpec::from_json(&read(LLAMA), None).unwrap();
    assert!(matches!(spec.rope_scaling, Some(RopeScaling::Llama3 { .. })));
    assert_eq!(format!("{:?}", spec.rope_scaling), format!("{:?}", full.rope_scaling));
    let kernels = entries(&spec);
    assert!(kernels.iter().any(|k| k == "rope_kv_append"), "{kernels:?}");
    // Without the MLA key the rest of the config is Llama 3.1 8B, kernel for kernel.
    assert_eq!(kernels, entries(&full));
}

#[test]
fn an_unsupported_rope_type_is_planned_unscaled_and_keeps_its_theta() {
    let mut c = llama_with_mla();
    c["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8192});
    let a = allow_gaps(&c.to_string()).unwrap();
    assert_eq!(skipped(&a), [(GapKind::Rejected, "kv_lora_rank"), (GapKind::Rejected, "rope_scaling")]);
    let spec = ModelSpec::from_json(&a.config, None).unwrap();
    assert!(spec.rope_scaling.is_none());
    assert_eq!(spec.rope_theta, llama()["rope_theta"].as_f64().unwrap());

    // The same in rope_parameters: its type goes, its rope_theta stays.
    let mut c = llama();
    c.as_object_mut().unwrap().remove("rope_scaling");
    c.as_object_mut().unwrap().remove("rope_theta");
    c["rope_parameters"] = json!({"rope_type": "yarn", "factor": 4.0, "rope_theta": 250000.0});
    let a = allow_gaps(&c.to_string()).unwrap();
    assert_eq!(skipped(&a), [(GapKind::Rejected, "rope_parameters")]);
    let spec = ModelSpec::from_json(&a.config, None).unwrap();
    assert!(spec.rope_scaling.is_none());
    assert_eq!(spec.rope_theta, 250000.0);
}

#[test]
fn each_dense_rejection_with_a_plain_form_is_planned_without_it() {
    let cases: [(&str, Value); 4] = [
        ("partial_rotary_factor", json!(0.5)),
        ("quantization_config", json!({"quant_method": "gptq", "bits": 3, "group_size": 128})),
        ("layer_types", json!(vec!["linear_attention"; 32])),
        ("layer_types[0]", json!(["sliding_attention"])),
    ];
    for (path, v) in cases {
        let mut c = llama();
        let key = path.split('[').next().unwrap();
        c[key] = v;
        if path == "layer_types[0]" {
            c[key] = json!(std::iter::once("sliding_attention").chain(std::iter::repeat_n("full_attention", 31)).collect::<Vec<_>>());
        }
        let text = c.to_string();
        assert!(ModelSpec::from_json(&text, None).is_err(), "{path} is a gap today");
        let a = allow_gaps(&text).unwrap();
        assert!(a.skipped.iter().any(|g| g.kind == GapKind::Rejected && g.path == path), "{path}: {:?}", skipped(&a));
        let spec = ModelSpec::from_json(&a.config, None).unwrap_or_else(|e| panic!("{path}: {e:#}"));
        assert_eq!(spec.weights, WeightFormat::Bf16, "{path}");
        assert_eq!(entries(&spec), entries(&ModelSpec::from_json(&read(LLAMA), None).unwrap()), "{path}");
    }
}

#[test]
fn a_gap_nested_in_text_config_is_removed_there() {
    let c = json!({"architectures": ["LlamaForCausalLM"], "model_type": "llava", "text_config": llama_with_mla(),
        "vision_config": {"hidden_size": 8}});
    let a = allow_gaps(&c.to_string()).unwrap();
    let paths: Vec<&str> = a.skipped.iter().map(|g| g.path.as_str()).collect();
    assert!(paths.contains(&"text_config.kv_lora_rank"), "{paths:?}");
    // The out-of-scope vision tower is informational, so it isn't listed as skipped.
    assert!(!paths.contains(&"vision_config"), "{paths:?}");
    let left: Value = serde_json::from_str(&a.config).unwrap();
    assert!(left["text_config"].get("kv_lora_rank").is_none());
    ModelSpec::from_json(&a.config, None).unwrap();
}

#[test]
fn unread_keys_and_an_unknown_family_are_skipped_without_changing_the_config() {
    // Inkling 2 Mini parses today, but the plan ignores its 27 unread keys and its family is unchecked.
    let text = read("configs/inkling-2-mini.json");
    let report = sparkforge::gaps::report(&text).unwrap();
    let a = allow_gaps(&text).unwrap();
    assert_eq!(a.config, text, "no rejection, so nothing to remove");
    assert_eq!(a.skipped.len(), report.gaps.iter().filter(|g| g.blocking).count());
    assert!(a.skipped.iter().any(|g| g.path == "text_config.final_logit_softcapping"));
    assert!(a.skipped.iter().any(|g| g.kind == GapKind::UnknownFamily));
    assert!(a.partial());
}

#[test]
fn a_config_without_blocking_gaps_is_not_partial() {
    for path in [LLAMA, "configs/qwen3-30b-a3b.json"] {
        let text = read(path);
        let a = allow_gaps(&text).unwrap();
        // Qwen3's flagged qk_norm is informational, so it is not a skipped gap.
        assert!(!a.partial(), "{path}: {:?}", skipped(&a));
        assert_eq!(a.config, text, "{path}");
    }
}

#[test]
fn a_gap_with_no_plain_form_still_stops_planning() {
    let mut c = llama_with_mla();
    c["num_key_value_heads"] = json!(0);
    let a = allow_gaps(&c.to_string()).unwrap();
    assert!(a.skipped.iter().any(|g| g.path == "num_key_value_heads"), "{:?}", skipped(&a));
    let err = format!("{:#}", ModelSpec::from_json(&a.config, None).unwrap_err());
    assert!(err.contains("kv_heads (0)"), "{err}");
}

#[test]
fn the_verify_record_says_partial_and_lists_the_skipped_gaps() {
    let a = allow_gaps(&llama_with_mla().to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let rows = [row("rope_kv_append", &["rope_kv_append"], 1e-4)];
    let j = serde_json::to_value(verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &a.stand_ins(&g))).unwrap();
    assert_eq!((j["passed"].clone(), j["partial"].clone()), (json!(true), json!(true)));
    assert_eq!(j["skipped"], json!([{"kind": "rejected", "path": "kv_lora_rank",
        "reason": "MLA attention (kv_lora_rank, DeepSeek V2/V3 style) is not supported",
        "replaced_by": PlainForm::GroupedQueryAttention.replaced_by(),
        "stand_in_kernels": ["rope_kv_append", "attn_decode_split", "attn_decode_combine", "attn_prefill", "v_nonfinite", "gemv_qkv_proj", "gemv_o_proj",
            "gemm_qkv_proj", "gemm_o_proj"]}]));
    // Plain verify: not partial, nothing skipped.
    let j = serde_json::to_value(verify_report(&rows, 1.0 / 64.0, Env::default(), vec![], &StandIns::default())).unwrap();
    assert_eq!((j["partial"].clone(), j["skipped"].clone()), (json!(false), json!([])));
}

#[test]
fn the_verify_record_names_an_unread_key_without_copying_its_value() {
    // codex-review fp:e9c7db826fcf: the verify result travels further than the config, so a value
    // an unread key holds (here a token) must not reach it; the key's path still does.
    let token = "hf_sha968TestTokenNotARealOne";
    let mut c = llama_with_mla();
    c["hf_token"] = json!(token);
    let a = allow_gaps(&c.to_string()).unwrap();
    assert!(a.skipped.iter().any(|g| g.kind == GapKind::Unread && g.path == "hf_token" && g.value == json!(token)));
    let skipped: Vec<SkippedGap> = a.skipped.iter().map(Into::into).collect();
    let out = serde_json::to_string(&verify_report(&[], 1.0 / 64.0, Env::default(), skipped, &StandIns::default())).unwrap();
    assert!(out.contains("\"hf_token\""), "{out}");
    assert!(!out.contains(token), "{out}");
}

#[test]
fn a_gap_with_no_plain_form_says_how_many_gaps_were_set_aside() {
    let mut c = llama_with_mla();
    c["num_key_value_heads"] = json!(0);
    let err = format!("{:#}", sparkforge::gaps::spec_allowing_gaps(&c.to_string(), None).unwrap_err());
    assert!(err.contains("1 gap(s) have no plain form to plan without and stay in the config (num_key_value_heads), besides 1 set aside")
        && err.contains("kv_heads (0)"), "{err}");
    let (spec, a) = sparkforge::gaps::spec_allowing_gaps(&llama_with_mla().to_string(), None).unwrap();
    assert!(a.partial() && spec.rope_scaling.is_some());
}

#[test]
fn every_skipped_gap_is_listed_with_the_ones_that_still_stop_planning_marked() {
    // codex-review fp:e73caa2afa78: `verify --allow-gaps` prints these lines before planning, so a
    // gap with no plain form doesn't hide the others, and the two kinds read differently.
    let mut c = llama_with_mla();
    c["num_key_value_heads"] = json!(0);
    let a = allow_gaps(&c.to_string()).unwrap();
    assert_eq!(a.kept.iter().map(|g| g.path.as_str()).collect::<Vec<_>>(), ["num_key_value_heads"]);
    let lines = a.lines();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines.iter().any(|l| l.starts_with("  skipped rejected       kv_lora_rank: MLA attention")), "{lines:?}");
    assert!(lines.iter().any(|l| l.starts_with("  blocks  rejected       num_key_value_heads: ") && l.ends_with("so it stays in the config)")), "{lines:?}");
    // Two records for one array remove it once; neither is kept.
    let mut c = llama();
    c["layer_types"] = json!(std::iter::repeat_n("sliding_attention", 2).chain(std::iter::repeat_n("full_attention", 30)).collect::<Vec<_>>());
    let a = allow_gaps(&c.to_string()).unwrap();
    assert_eq!(a.skipped.iter().filter(|g| g.path.starts_with("layer_types[")).count(), 2);
    assert!(a.kept.is_empty() && a.lines().iter().all(|l| l.starts_with("  skipped ")), "{:?}", a.lines());
}

#[test]
fn a_key_with_control_characters_stays_on_one_line() {
    // codex-review fp:f25fdfa6c898: an unread key's path is the key itself.
    let mut c = llama_with_mla();
    c["evil\nskipped rejected       fake\rkey\u{1b}X"] = json!(1);
    let a = allow_gaps(&c.to_string()).unwrap();
    let lines = a.lines();
    assert_eq!(lines.len(), a.skipped.len());
    assert!(lines.iter().all(|l| !l.chars().any(char::is_control)), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("  skipped unread         evil\\nskipped rejected       fake\\rkey\\u{1b}X: ")), "{lines:?}");
    assert_eq!(sparkforge::gaps::escape_control("a\tb\u{7f}c"), "a\\tb\\u{7f}c");
}

/// The scenario on a GB10 with the real verifier: every kernel of the partial plan, rope included,
/// is checked and passes, and the coverage guard leaves no kernel unchecked.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GB10: cargo test --release --features cuda --test allow_gaps -- --ignored"]
fn one_gap_left_passes_the_real_verifier_on_gb10() {
    use sparkforge::verify;
    let a = allow_gaps(&llama_with_mla().to_string()).unwrap();
    let p = plan_of(&ModelSpec::from_json(&a.config, None).unwrap());
    let g = codegen::generate(&p);
    let e = sparkforge::runtime::Engine::load(&g, "/usr/local/cuda/include").unwrap();
    let rows = verify::run(&p, &g, &e, &verify::Opts { bench: false, seed: 0x5eed, cuda_include: "/usr/local/cuda/include".into(), width_staging: false, moe_routes: None }).unwrap();
    let failed: Vec<_> = rows.iter().filter(|r| r.err.is_nan() || r.err >= verify::TOL).map(|r| format!("{} {} {}", r.kernel, r.case, r.err)).collect();
    assert!(failed.is_empty(), "{failed:?}");
    assert!(rows.iter().any(|r| r.kernel.starts_with("rope")), "{:?}", rows.iter().map(|r| &r.kernel).collect::<Vec<_>>());
    let stand_ins = a.stand_ins(&g);
    let j = serde_json::to_value(verify_report(&rows, verify::TOL, Env::default(), a.records(&g), &stand_ins)).unwrap();
    assert_eq!((j["passed"].clone(), j["partial"].clone()), (json!(true), json!(true)));
    // The real verifier's rows: MLA's attention block and the step checks are stand-ins; the norm,
    // the MLP and lm_head are verified.
    let marked = |kernel: &str| rows.iter().filter(|r| r.kernel == kernel).map(|r| stand_ins.row(r)).collect::<Vec<_>>();
    for k in ["rope_kv_append", "attn_decode (split+combine)", "attn_prefill", "gemv_qkv_proj", "gemv_o_proj", "gemm_qkv_proj", "gemm_o_proj", "decode step", "prefill step"] {
        assert!(!marked(k).is_empty() && marked(k).iter().all(|&s| s), "{k}: {:?}", marked(k));
    }
    for k in ["rmsnorm", "silu_mul", "gemv_gate_up_proj", "gemv_down_proj", "gemv_lm_head"] {
        assert!(!marked(k).is_empty() && marked(k).iter().all(|&s| !s), "{k}: {:?}", marked(k));
    }
}

/// Llama 3.1 8B with yarn RoPE on a GB10: `rope_kv_append` is a stand-in, not verified.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GB10: cargo test --release --features cuda --test allow_gaps -- --ignored"]
fn a_yarn_rope_is_a_stand_in_on_gb10() {
    use sparkforge::verify;
    let a = allow_gaps(&llama_with_yarn().to_string()).unwrap();
    let p = plan_of(&ModelSpec::from_json(&a.config, None).unwrap());
    let g = codegen::generate(&p);
    let e = sparkforge::runtime::Engine::load(&g, "/usr/local/cuda/include").unwrap();
    let rows = verify::run(&p, &g, &e, &verify::Opts { bench: false, seed: 0x5eed, cuda_include: "/usr/local/cuda/include".into(), width_staging: false, moe_routes: None }).unwrap();
    let stand_ins = a.stand_ins(&g);
    let rope: Vec<&Row> = rows.iter().filter(|r| r.kernel == "rope_kv_append").collect();
    assert!(!rope.is_empty() && rope.iter().all(|r| stand_ins.row(r)));
    let report = verify_report(&rows, verify::TOL, Env::default(), a.records(&g), &stand_ins);
    assert!(report.passed && report.stand_ins >= rope.len() && report.verified + report.stand_ins == rows.len());
}

/// A config that triggers `form`'s removal rule. The match is exhaustive, so a new plain form
/// needs a case here.
fn triggers(form: PlainForm) -> Vec<Value> {
    let flash_next = || -> Value { serde_json::from_str(&read("configs/qwen3.8-flash-next-nvfp4.json")).unwrap() };
    match form {
        PlainForm::GroupedQueryAttention => {
            let mut f = flash_next();
            f["text_config"]["kv_lora_rank"] = json!(512);
            vec![llama_with_mla(), f]
        }
        PlainForm::UnscaledRope => {
            let mut f = flash_next();
            f["text_config"]["rope_parameters"]["rope_type"] = json!("yarn");
            vec![llama_with_yarn(), f]
        }
        PlainForm::FullRotary => {
            let mut c = llama();
            c["partial_rotary_factor"] = json!(0.5);
            vec![c]
        }
        PlainForm::Bf16Weights => {
            let awq = json!({"quant_method": "awq", "bits": 3, "group_size": 128});
            let (mut c, mut q): (Value, Value) = (llama(), serde_json::from_str(&read("configs/qwen3-30b-a3b.json")).unwrap());
            c["quantization_config"] = awq.clone();
            q["quantization_config"] = awq;
            vec![c, q]
        }
        PlainForm::Bf16WeightsAndFilters => {
            // GPTQ at a width the planner doesn't take. Its Flash Next case, the one with a short
            // convolution, is `a_gptq_quantization_marks_a_passing_short_convolution_row_as_a_stand_in_and_keeps_the_norms_verified`.
            let gptq = json!({"quant_method": "gptq", "bits": 3, "group_size": 128});
            let (mut c, mut q): (Value, Value) = (llama(), serde_json::from_str(&read("configs/qwen3-30b-a3b.json")).unwrap());
            c["quantization_config"] = gptq.clone();
            q["quantization_config"] = gptq;
            vec![c, q]
        }
        PlainForm::Bf16WeightsAndVectors => {
            let (mut c, mut q): (Value, Value) = (llama(), serde_json::from_str(&read("configs/qwen3-30b-a3b.json")).unwrap());
            c["quantization_config"] = quantization_targeting_norms("LlamaRMSNorm");
            q["quantization_config"] = quantization_targeting_norms("Qwen3MoeRMSNorm");
            vec![c, q]
        }
        PlainForm::FullAttention => {
            let mut c = llama();
            c["layer_types"] = json!(vec!["linear_attention"; 32]);
            vec![c]
        }
    }
}

/// A compressed-tensors INT8 scheme whose targets include the model's RMSNorm class as well as its
/// linear layers, so the checkpoint stores the norm weights quantized.
fn quantization_targeting_norms(norm_class: &str) -> Value {
    json!({"quant_method": "compressed-tensors", "format": "int-quantized", "config_groups": {"group_0": {
        "targets": ["Linear", norm_class], "weights": {"num_bits": 8, "type": "int", "symmetric": true, "strategy": "channel"}}}})
}

#[test]
fn every_removal_rule_names_kernels_its_trigger_generates() {
    for form in PLAIN_FORMS {
        let mut seen: Vec<String> = vec![];
        for c in triggers(form) {
            let a = allow_gaps(&c.to_string()).unwrap();
            let gaps: Vec<_> = a.skipped.iter().filter(|g| a.plain_form(g) == Some(form)).collect();
            assert!(!gaps.is_empty(), "{form:?}: {:?}", skipped(&a));
            let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap_or_else(|e| panic!("{form:?}: {e:#}"))));
            for gap in gaps {
                let kernels = a.stand_in_kernels(gap, &g);
                assert!(!kernels.is_empty(), "{form:?} at {} replaces no generated kernel", gap.path);
                seen.extend(kernels);
            }
        }
        // On Llama 3.1 8B (the first trigger) each rule replaces exactly these kernels.
        let a = allow_gaps(&triggers(form)[0].to_string()).unwrap();
        let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
        let llama: Vec<String> = a.skipped.iter().filter(|g| a.plain_form(g) == Some(form)).flat_map(|gap| a.stand_in_kernels(gap, &g)).collect();
        let expected: &[&str] = match form {
            PlainForm::GroupedQueryAttention | PlainForm::FullAttention => &["rope_kv_append", "attn_decode_split", "attn_decode_combine", "attn_prefill", "v_nonfinite",
                "gemv_qkv_proj", "gemv_o_proj", "gemm_qkv_proj", "gemm_o_proj"],
            PlainForm::UnscaledRope | PlainForm::FullRotary => &["rope_kv_append"],
            PlainForm::Bf16Weights | PlainForm::Bf16WeightsAndFilters => &["embed_gather", "gemv_qkv_proj", "gemv_o_proj", "gemv_gate_up_proj", "gemv_down_proj", "gemv_lm_head",
                "gemm_qkv_proj", "gemm_o_proj", "gemm_gate_up_proj", "gemm_down_proj"],
            PlainForm::Bf16WeightsAndVectors => &["rmsnorm", "embed_gather", "gemv_qkv_proj", "gemv_o_proj", "gemv_gate_up_proj", "gemv_down_proj", "gemv_lm_head",
                "gemm_qkv_proj", "gemm_o_proj", "gemm_gate_up_proj", "gemm_down_proj"],
        };
        assert_eq!(llama, expected, "{form:?}");
    }
}

/// Every config `verify --allow-gaps` can plan here: the shipped ones in each weight format, and
/// each rule's triggers with their features removed.
fn every_plannable_spec() -> Vec<(String, ModelSpec)> {
    let mut specs = vec![];
    for path in ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json", "configs/qwen3.8-flash-next-nvfp4.json", "configs/inkling-2-mini.json"] {
        let text = read(path);
        for f in [None, Some(WeightFormat::Bf16), Some(WeightFormat::W4A16 { group: 128 }), Some(WeightFormat::Nvfp4)] {
            if let Ok(spec) = ModelSpec::from_json(&text, f) { specs.push((format!("{path} {f:?}"), spec)); }
        }
    }
    for form in PLAIN_FORMS {
        for (i, c) in triggers(form).into_iter().enumerate() {
            let a = allow_gaps(&c.to_string()).unwrap();
            specs.push((format!("{form:?} trigger {i}"), ModelSpec::from_json(&a.config, None).unwrap()));
        }
    }
    specs
}

#[test]
fn every_kernel_the_generator_names_is_classified() {
    // An unclassified kernel is a stand-in under every rule, so this fails when the generator gains
    // a kernel `gaps::facets` doesn't know, instead of a rule silently missing it.
    assert!(facets("gemv_mla_kv_a_proj").is_none() && PLAIN_FORMS.iter().all(|f| f.replaces("gemv_mla_kv_a_proj")));
    for (label, spec) in every_plannable_spec() {
        for k in codegen::generate(&plan_of(&spec)).kernels {
            assert!(facets(&k.entry).is_some(), "{label}: {} ({}) is not classified in gaps::facets", k.entry, k.status);
        }
    }
}

/// The identifiers in `text`.
fn idents(text: &str) -> std::collections::BTreeSet<&str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).filter(|t| t.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')).collect()
}

/// The text from `at` through the brace that closes the first `{` after it.
fn braced(src: &str, at: usize) -> &str {
    let mut depth = 0;
    for (i, c) in src[at..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 1 => return &src[at..=at + i],
            '}' => depth -= 1,
            _ => {}
        }
    }
    &src[at..]
}

/// What a kernel computes with, as text: its launch shape and arguments, its body, every
/// `__device__` function it calls (transitively), and each line of a namespace it uses that names
/// an identifier that text uses (a constant, a table such as the RoPE frequencies). A namespace is
/// used through `using namespace ns;` or a qualified name (`rope_ns::HD`); the generator writes
/// both. A kernel that merely shares a namespace with a constant it never reads doesn't change with
/// that constant.
fn kernel_text(g: &codegen::Generated, k: &codegen::KernelEntry) -> String {
    kernel_text_in(&g.files.iter().map(|f| f.1.as_str()).collect::<String>(), k)
}

/// [`kernel_text`] of `k` in the source `src`.
fn kernel_text_in(src: &str, k: &codegen::KernelEntry) -> String {
    let mut text = codegen::kernel_body(src, &k.entry).unwrap_or("").to_string();
    let device: Vec<(&str, &str)> = src.match_indices("__device__").filter_map(|(at, _)| {
        let line = &src[at..at + src[at..].find('\n')?];
        let name = line[..line.find('(')?].split_whitespace().last()?;
        // A definition: its `{` comes before any `;` (a declaration or a comment has none).
        let rest = &src[at..];
        (rest.find('{')? < rest.find(';').unwrap_or(usize::MAX)).then(|| (name, braced(src, at)))
    }).collect();
    loop {
        let used = idents(&text);
        let add: Vec<&str> = device.iter().filter(|(n, body)| used.contains(n) && !text.contains(*body)).map(|(_, b)| *b).collect();
        if add.is_empty() { break; }
        for b in add { text += b; }
    }
    // Namespace declarations, followed until no new one is used: a constant read by the kernel may
    // be defined from another (`DPL = HD / 32`), and changing that one changes the kernel too.
    let mut kept: std::collections::BTreeSet<String> = Default::default();
    loop {
        let used: std::collections::BTreeSet<String> = idents(&text).into_iter().map(String::from).collect();
        let mut namespaces: std::collections::BTreeSet<String> =
            text.split("using namespace ").skip(1).filter_map(|r| r.split(';').next()).map(|n| n.trim().to_string()).collect();
        // The namespace of each qualified name: the identifier just before a `::`.
        namespaces.extend(text.match_indices("::").filter_map(|(i, _)| {
            let ns = text[..i].rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next()?;
            (!ns.is_empty()).then(|| ns.to_string())
        }));
        let mut add = vec![];
        for ns in namespaces {
            for (at, _) in src.match_indices(&format!("namespace {ns} {{")) {
                // Each declaration statement, kept when a name it declares (followed by `=` or `[`) is used.
                let block = braced(src, at);
                // Line comments go first, so a comment can't seem to declare a name (`// SCALE = ...`).
                let inner: String = block[block.find('{').map_or(0, |i| i + 1)..].lines()
                    .map(|l| l.find("//").map_or(l, |i| &l[..i])).collect::<Vec<_>>().join("\n");
                for stmt in inner.split(';').filter(|st| !st.contains("__device__")) {
                    let declared = stmt.match_indices(['=', '[']).filter_map(|(i, _)| {
                        stmt[..i].trim_end().rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next().filter(|n| !n.is_empty())
                    });
                    if declared.into_iter().any(|n| used.contains(n)) && !kept.contains(stmt) && !add.contains(&stmt.to_string()) {
                        add.push(stmt.to_string());
                    }
                }
            }
        }
        if add.is_empty() { break; }
        for stmt in add {
            text += &stmt;
            text += ";\n";
            kept.insert(stmt);
        }
    }
    format!("{:?} {} {} {:?}\n{text}", k.grid, k.block, k.dyn_smem, k.args)
}

#[test]
fn a_namespace_constant_changes_the_kernels_that_read_it_qualified_or_through_using() {
    // `scale` is defined from `base`; each pair changes one of them, `base` reaching the kernels only
    // through `scale`.
    let src = |base: &str, factor: &str| format!("namespace params {{\nconstexpr float base = {base};\n\
        constexpr float scale = base * {factor};\nconstexpr float other = 1.0f;\n}}\n\
        __global__ void\nrmsnorm(float* x) {{\n    x[0] *= params::scale;\n}}\n\
        __global__ void\nrope_kv_append(float* x) {{\n    using namespace params;\n    x[0] *= scale;\n}}\n\
        __global__ void\nsilu_mul(float* x) {{\n    x[0] *= 2.0f;\n}}\n");
    let entry = |e: &str| codegen::KernelEntry { entry: e.into(), file: "model.cu".into(), grid: [1, 1, 1], block: 32, dyn_smem: 0, status: "generated", args: vec![] };
    let a = src("1.0f", "2.0f");
    for (what, b) in [("scale", src("1.0f", "3.0f")), ("base, through scale", src("4.0f", "2.0f"))] {
        for k in ["rmsnorm", "rope_kv_append"] {
            let (ta, tb) = (kernel_text_in(&a, &entry(k)), kernel_text_in(&b, &entry(k)));
            assert!(ta.contains("x[0] *="), "{k}: body not found: {ta}");
            assert_ne!(ta, tb, "{k}: the change to {what} was missed");
        }
        // A kernel that reads no constant of the namespace doesn't change with it.
        assert_eq!(kernel_text_in(&a, &entry("silu_mul")), kernel_text_in(&b, &entry("silu_mul")), "{what}");
    }
}

#[test]
fn every_kernel_a_removed_feature_changes_is_a_stand_in() {
    // Independent of the classification: perturb the plain spec in what the removed feature governs,
    // regenerate, and every generated kernel whose launch or source changes must be one the rule
    // replaces. For MLA and layer_types that is the attention head width, for a rope rule the
    // frequencies, for a quantization rule the weight format. The generator has no quantized vector
    // weight or filter to switch to, so this checks only the matrix and table side of a quantization
    // rule; `every_kernel_with_a_vector_weight_argument_is_a_stand_in_when_vectors_may_be_quantized`
    // checks the vector and filter side from the kernels' arguments.
    for form in PLAIN_FORMS {
        for (i, c) in triggers(form).into_iter().enumerate() {
            let a = allow_gaps(&c.to_string()).unwrap();
            let spec = ModelSpec::from_json(&a.config, None).unwrap();
            let mut moved = spec.clone();
            match form {
                PlainForm::GroupedQueryAttention | PlainForm::FullAttention => moved.head_dim /= 2,
                PlainForm::UnscaledRope | PlainForm::FullRotary => moved.rope_theta *= 4.0,
                PlainForm::Bf16Weights | PlainForm::Bf16WeightsAndFilters | PlainForm::Bf16WeightsAndVectors =>
                    moved.weights = if spec.weights == WeightFormat::Bf16 { WeightFormat::Nvfp4 } else { WeightFormat::Bf16 },
            }
            let (g, h) = (codegen::generate(&plan_of(&spec)), codegen::generate(&plan_of(&moved)));
            let changed: Vec<&str> = g.kernels.iter().filter(|k| k.status == "generated")
                .filter(|k| h.kernels.iter().find(|x| x.entry == k.entry).is_none_or(|x| kernel_text(&g, k) != kernel_text(&h, x)))
                .map(|k| k.entry.as_str()).collect();
            assert!(!changed.is_empty(), "{form:?} trigger {i}: the perturbation changed nothing");
            let missed: Vec<&&str> = changed.iter().filter(|e| !form.replaces(e)).collect();
            assert!(missed.is_empty(), "{form:?} trigger {i}: {missed:?} change with the feature but aren't stand-ins (changed: {changed:?})");
        }
    }
}

#[test]
fn a_quantization_that_targets_norms_marks_a_passing_rmsnorm_row_as_a_stand_in() {
    let mut c = llama();
    c["quantization_config"] = quantization_targeting_norms("LlamaRMSNorm");
    let a = allow_gaps(&c.to_string()).unwrap();
    assert_eq!(skipped(&a), [(GapKind::Rejected, "quantization_config")]);
    assert_eq!(a.plain_form(&a.skipped[0]), Some(PlainForm::Bf16WeightsAndVectors));
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    let rmsnorm = rows.iter().find(|r| r.kernel == "rmsnorm").unwrap();
    assert!(rmsnorm.err < 1.0 / 64.0 && stand_ins.row(rmsnorm) && !stand_ins.unknown(rmsnorm));
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    let j = serde_json::to_value(&report).unwrap();
    let row = j["rows"].as_array().unwrap().iter().find(|r| r["kernel"] == "rmsnorm").unwrap();
    assert_eq!((row["passed"].clone(), row["stand_in"].clone()), (json!(true), json!(true)));
    assert_eq!(report.verified, rows.iter().filter(|r| !stand_ins.row(r)).count());
    let record = &j["skipped"][0];
    assert!(record["stand_in_kernels"].as_array().unwrap().contains(&json!("rmsnorm")));
    assert_eq!(record["replaced_by"], json!(PlainForm::Bf16WeightsAndVectors.replaced_by()));
    assert!(a.work_lines(&g)[0].contains("norm and other vector weights included; stand-in kernels: rmsnorm, embed_gather, "), "{:?}", a.work_lines(&g));

    // A format that quantizes no norm weight leaves the BF16 norm check verified.
    for (q, form) in [(json!({"quant_method": "awq", "bits": 8, "group_size": 128}), PlainForm::Bf16Weights),
        (json!({"quant_method": "gptq", "bits": 8, "group_size": 128}), PlainForm::Bf16WeightsAndFilters)] {
        let mut c = llama();
        c["quantization_config"] = q;
        let a = allow_gaps(&c.to_string()).unwrap();
        assert_eq!(a.plain_form(&a.skipped[0]), Some(form));
        let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
        assert!(!a.stand_in_kernels(&a.skipped[0], &g).contains(&"rmsnorm".to_string()), "{form:?}");
    }
}

#[test]
fn a_gptq_quantization_marks_a_passing_short_convolution_row_as_a_stand_in_and_keeps_the_norms_verified() {
    // GPTQ may quantize a convolution (GPTQModel selects `nn.Conv1d` and `nn.Conv2d`) but no norm:
    // on Flash Next, planned as `verify` would, the PLE short-convolution row is a stand-in and out
    // of `verified`, while the QSA q/k norm rows are not stand-ins of this rule.
    let mut f: Value = serde_json::from_str(&read("configs/qwen3.8-flash-next-nvfp4.json")).unwrap();
    f["quantization_config"] = json!({"quant_method": "gptq", "bits": 3, "group_size": 128});
    let (spec, a) = sparkforge::gaps::spec_allowing_gaps(&f.to_string(), Some(WeightFormat::Nvfp4)).unwrap();
    let quant = a.skipped.iter().find(|g| g.path == "quantization_config").unwrap();
    assert_eq!(a.plain_form(quant), Some(PlainForm::Bf16WeightsAndFilters));
    let g = codegen::generate(&plan_of(&spec));
    let kernels = a.stand_in_kernels(quant, &g);
    assert!(kernels.contains(&"ple_conv_norm_apply".to_string()), "{kernels:?}");
    for k in ["qsa_qk_norm_rope_kv_append", "qsa_index_prep"] {
        assert!(g.kernels.iter().any(|x| x.entry == k && x.status == "generated") && !kernels.contains(&k.to_string()), "{k}: {kernels:?}");
    }
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    let conv = rows.iter().find(|r| r.kernel == "ple_conv_norm_apply").unwrap();
    assert!(conv.err < 1.0 / 64.0 && stand_ins.row(conv) && !stand_ins.unknown(conv));
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    let j = serde_json::to_value(&report).unwrap();
    let row = j["rows"].as_array().unwrap().iter().find(|r| r["kernel"] == "ple_conv_norm_apply").unwrap();
    assert_eq!((row["passed"].clone(), row["stand_in"].clone()), (json!(true), json!(true)));
    assert_eq!(report.verified, rows.iter().filter(|r| !stand_ins.row(r) && !stand_ins.unknown(r)).count());
    for k in ["gdn_conv1d", "ple_conv_norm_apply"] {
        assert!(PlainForm::Bf16WeightsAndFilters.replaces(k) && !PlainForm::Bf16Weights.replaces(k), "{k}");
    }
    for k in ["rmsnorm", "qsa_qk_norm_rope_kv_append", "qsa_index_prep", "gdn_recurrence", "gdn_gated_norm"] {
        assert!(!PlainForm::Bf16WeightsAndFilters.replaces(k) && PlainForm::Bf16WeightsAndVectors.replaces(k), "{k}");
    }
}

#[test]
fn a_quantization_with_unknown_vector_coverage_marks_the_short_convolution_and_norm_rows_of_flash_next_as_stand_ins() {
    // Flash Next under an unknown method, planned with `--format nvfp4` as `verify` would be: the
    // generated kernels that read a vector weight are the PLE short convolution and norm, and the
    // QSA q/k norms. Each must be a stand-in, not merely left out of `verified` by the unread keys.
    let mut f: Value = serde_json::from_str(&read("configs/qwen3.8-flash-next-nvfp4.json")).unwrap();
    f["quantization_config"] = json!({"quant_method": "hqq", "nbits": 4});
    let (spec, a) = sparkforge::gaps::spec_allowing_gaps(&f.to_string(), Some(WeightFormat::Nvfp4)).unwrap();
    let quant = a.skipped.iter().find(|g| g.path == "quantization_config").unwrap();
    assert_eq!(a.plain_form(quant), Some(PlainForm::Bf16WeightsAndVectors));
    let g = codegen::generate(&plan_of(&spec));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    use sparkforge::gaps::Weights;
    let vector_rows: Vec<&Row> = rows.iter().filter(|r| facets(&r.kernel).is_some_and(|f| matches!(f.weights, Weights::Vector | Weights::Filter))).collect();
    let names: Vec<&str> = vector_rows.iter().map(|r| r.kernel.as_str()).collect();
    assert_eq!(names, ["qsa_qk_norm_rope_kv_append", "ple_conv_norm_apply", "qsa_index_prep"]);
    assert!(vector_rows.iter().all(|r| stand_ins.row(r) && !stand_ins.unknown(r)), "{names:?}");
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    let j = serde_json::to_value(&report).unwrap();
    for k in names {
        assert!(j["rows"].as_array().unwrap().iter().any(|r| r["kernel"] == k && r["stand_in"] == json!(true) && r["passed"] == json!(true)), "{k}");
    }
    // Only kernels that read no weight count as verified: the quantization's stand-ins cover every
    // other row. (Before SHA-946, Flash Next's unread keys kept these out of `verified` too.)
    let verified: Vec<&str> = rows.iter().filter(|r| !stand_ins.row(r)).map(|r| r.kernel.as_str()).collect();
    assert!(verified.iter().all(|k| facets(k).is_none_or(|f| matches!(f.weights, Weights::None))), "{verified:?}");
    assert_eq!(report.verified, verified.len());
    assert_eq!(verified, ["argmax_advance", "sample_temperature_partials", "sample_temperature_advance", "qsa_sparse_attention",
        "qsa_index_select", "moe_prefill_combine", "attn_decode (split+combine)"]);

    // The GDN gate, short-convolution and gated-norm kernels are only planned here (the plan has no
    // GDN layout without the checkpoint's mixed-precision map), so they have no row; the rule still
    // replaces every vector kernel, and only the vector variant does.
    for k in ["rmsnorm", "qsa_qk_norm_rope_kv_append", "qsa_index_prep", "gdn_recurrence", "gdn_conv1d", "gdn_gated_norm", "ple_conv_norm_apply"] {
        assert!(PlainForm::Bf16WeightsAndVectors.replaces(k) && !PlainForm::Bf16Weights.replaces(k), "{k}");
    }
}

/// Every argument name the generated kernels take, by what it carries, read from their signatures
/// in `src/codegen.rs`: a vector weight (a norm weight, a GDN gate parameter), a short-convolution
/// filter, a matrix or table weight with its scales (`g` is the shared expert's 1-by-hidden gate),
/// or no weight at all.
const VECTOR_WEIGHT_ARGS: [&str; 16] =
    ["w", "qw", "kw", "q_w", "k_w", "norm_w", "norm_weight", "A_log", "dt_bias", "query_norm", "key_norm", "conv_norm",
     "q_norm", "k_norm", "index_q_norm", "index_k_norm"];
const FILTER_WEIGHT_ARGS: [&str; 2] = ["filter", "conv_w"];
const MATRIX_WEIGHT_ARGS: [&str; 19] = ["W", "SF", "gscale", "S", "W_down", "W_inject", "W_up", "Wd", "Wgu", "Ws", "Ss", "g", "table", "rows", "global_scale",
    "ws2", "input_scale", "SW", "mapW"];
const NO_WEIGHT_ARGS: [&str; 109] = [
    "A", "C", "M", "v", "partials", "n", "flag", "gate_up", "seed", "rng_offset", "x", "y", "out", "logits", "token",
    "pos", "history", "wide", "part_ml", "part_acc", "q", "k_cache", "v_cache", "pos_p", "scale", "qkv", "start",
    "scale_log2", "v_bad", "experts", "partial", "count", "in", "state_in", "state_out", "conv_in", "conv_out",
    "state", "block_output", "injection", "normalized", "down", "ids", "weights", "act", "sg", "counter", "block",
    "key", "value", "position", "embedding", "idx_qk", "raw_ring", "comp", "q_out", "scores", "selected", "projection",
    "keys", "values", "h", "d", "eps", "temperature", "sample_start", "row_token", "row_weight", "tiles", "tile_count", "inter",
    "group", "tokens", "slot_row", "acc", "down_rows", "counts", "shared_out", "k",
    "K", "s", "SA", "mapA", "token_ids", "tail", "injection_stride", "factors", "activated", "pending_injection", "held_block", "held_injection", "compressed", "index_queries", "rope", "list", "gates",
    "q4", "out_q", "out_s", "y_q", "y_s",
    // `ple_prefill_rows`'s tables, which the chunk runner writes: the n-gram hash's multipliers, each
    // head's rows and first row, and the resident PLE shards' device addresses (SHA-1458).
    "multipliers", "sizes", "offsets", "shard_weights", "shard_scales",
    // Flags: how a mixer's streams, and the weights that it rebuilds, are laid out.
    "state_tiled", "out_tiled", "stepped",
];

#[test]
fn every_kernel_with_a_vector_weight_argument_is_a_stand_in_when_vectors_may_be_quantized() {
    // Independent of `gaps::facets`: a kernel that takes a vector weight runs a different input
    // when a format quantizes vectors, so the vector variant must replace it; one that takes a
    // short-convolution filter, when a format quantizes convolutions, so the filter variant must too.
    // An argument this test doesn't know fails it until someone says what the argument carries.
    let mut with_vectors = std::collections::BTreeSet::new();
    let mut with_filters = std::collections::BTreeSet::new();
    let mut unsorted = std::collections::BTreeSet::new();
    for (label, spec) in every_plannable_spec() {
        for k in codegen::generate(&plan_of(&spec)).kernels.into_iter().filter(|k| k.status == "generated") {
            for a in &k.args {
                if !(VECTOR_WEIGHT_ARGS.contains(a) || FILTER_WEIGHT_ARGS.contains(a) || MATRIX_WEIGHT_ARGS.contains(a) || NO_WEIGHT_ARGS.contains(a)) {
                    unsorted.insert(format!("{} takes {a}", k.entry));
                }
            }
            if k.args.iter().any(|a| VECTOR_WEIGHT_ARGS.contains(a)) {
                assert!(PlainForm::Bf16WeightsAndVectors.replaces(&k.entry), "{label}: {} reads a vector weight but is not a stand-in", k.entry);
                with_vectors.insert(k.entry.clone());
            }
            if k.args.iter().any(|a| FILTER_WEIGHT_ARGS.contains(a)) {
                for form in [PlainForm::Bf16WeightsAndFilters, PlainForm::Bf16WeightsAndVectors] {
                    assert!(form.replaces(&k.entry), "{label}: {} reads a short-convolution filter but is not a stand-in under {form:?}", k.entry);
                }
                with_filters.insert(k.entry);
            }
        }
    }
    assert!(unsorted.is_empty(), "arguments this test doesn't sort into a vector weight, a filter, a matrix weight or no weight: {unsorted:?}");
    // The generated kernels that read a vector weight or a filter today, so the checks above are
    // not vacuous.
    for k in ["rmsnorm", "qsa_qk_norm_rope_kv_append", "qsa_index_prep", "qsa_prefill_prep", "qsa_prefill_attention", "qsa_prefill_attention_mx8", "ple_conv_norm_apply", "ple_prefill_apply", "gdn_recurrence", "gdn_prefill_mx8", "gemv_hc_down_inject", "hc_prefill_combine_down", "hc_prefill_combine_down_skip", "hc_prefill_combine_down_two", "hc_prefill_up", "hc_prefill_up_mx8"] {
        assert!(with_vectors.contains(k), "{k}: {with_vectors:?}");
    }
    for k in ["ple_conv_norm_apply", "ple_prefill_apply", "gemv_gdn_in_proj"] {
        assert!(with_filters.contains(k), "{k}: {with_filters:?}");
    }
}

#[test]
fn only_a_format_known_to_quantize_linear_layers_alone_keeps_vector_weights_verified() {
    use sparkforge::gaps::{quantization_keeps_filters as keeps_filters, quantization_keeps_vectors as keeps};
    for method in ["awq", "bitsandbytes", "bitsandbytes_4bit", "bitsandbytes_8bit", "fp8", "mxfp8", "nvfp4", "mxfp4"] {
        assert!(keeps(&json!({"quant_method": method, "bits": 8})) && keeps_filters(&json!({"quant_method": method, "bits": 8})), "{method}");
    }
    // These may quantize a convolution but no norm.
    for method in ["gptq", "modelopt"] {
        assert!(keeps(&json!({"quant_method": method, "bits": 8})) && !keeps_filters(&json!({"quant_method": method, "bits": 8})), "{method}");
    }
    let ct = |targets: Value| json!({"quant_method": "compressed-tensors", "config_groups": {"group_0": {"targets": targets}}});
    assert!(keeps(&ct(json!(["Linear"]))) && keeps_filters(&ct(json!(["Linear"]))));
    // compressed-tensors applies each scheme to its targets: module classes or `re:` patterns.
    for targets in [json!(["Linear", "LlamaRMSNorm"]), json!(["re:.*norm.*"]), json!(["re:.*proj"]), json!([]), json!("Linear")] {
        assert!(!keeps(&ct(targets.clone())), "{targets}");
    }
    let two = json!({"quant_method": "compressed-tensors", "config_groups": {"a": {"targets": ["Linear"]}, "b": {"targets": ["LlamaRMSNorm"]}}});
    assert!(!keeps(&two));
    assert!(!keeps(&json!({"quant_method": "compressed-tensors"})));
    assert!(!keeps(&json!({"quant_method": "compressed-tensors", "config_groups": {}})));
    // Nothing establishes what these leave alone, so their vector kernels are stand-ins.
    for q in [json!({"quant_method": "hqq"}), json!({"quant_method": "gguf"}), json!({"bits": 4}), json!("gptq"), json!(null)] {
        assert!(!keeps(&q) && !keeps_filters(&q), "{q}");
    }
}

#[test]
fn mla_marks_the_attention_block_and_the_step_checks_as_stand_ins() {
    let a = allow_gaps(&llama_with_mla().to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    let (stand, verified): (Vec<&Row>, Vec<&Row>) = rows.iter().partition(|r| stand_ins.row(r));
    let names = |v: &[&Row]| v.iter().map(|r| r.kernel.clone()).collect::<Vec<_>>();
    assert_eq!(names(&stand), ["rope_kv_append", "attn_prefill", "v_nonfinite", "gemv_qkv_proj", "gemv_o_proj", "gemm_qkv_proj", "gemm_o_proj",
        "attn_decode (split+combine)", "decode step", "prefill step"]);
    for k in ["rmsnorm", "silu_mul", "gemv_gate_up_proj", "gemv_down_proj", "gemm_gate_up_proj", "gemm_down_proj", "gemv_lm_head"] {
        assert!(names(&verified).iter().any(|n| n == k), "{k} should be verified: {:?}", names(&verified));
    }
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert!(report.passed && report.partial);
    assert_eq!((report.verified, report.stand_ins, report.skipped.len()), (verified.len(), 10, 1));
    assert_eq!(partial_summary(&report), format!("{} check(s) verified for this model, 10 stand-in(s) not counted, 0 check(s) whose behaviour for this model is unknown not counted, 1 gap(s) open", verified.len()));
    let j = serde_json::to_value(&report).unwrap();
    let row_of = |k: &str| j["rows"].as_array().unwrap().iter().find(|r| r["kernel"] == k).unwrap().clone();
    assert_eq!((row_of("decode step")["stand_in"].clone(), row_of("rmsnorm")["stand_in"].clone()), (json!(true), json!(false)));
}

#[test]
fn layer_types_marks_the_attention_block_and_a_passing_rope_row_is_not_verified() {
    // Every layer linear attention, planned as full attention: the fallback's RoPE-and-cache-append,
    // projections and attention are stand-ins, however well they pass.
    let mut c = llama();
    c["layer_types"] = json!(vec!["linear_attention"; 32]);
    let a = allow_gaps(&c.to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    let (stand, verified): (Vec<&Row>, Vec<&Row>) = rows.iter().partition(|r| stand_ins.row(r));
    let names = |v: &[&Row]| v.iter().map(|r| r.kernel.clone()).collect::<Vec<_>>();
    assert_eq!(names(&stand), ["rope_kv_append", "attn_prefill", "v_nonfinite", "gemv_qkv_proj", "gemv_o_proj", "gemm_qkv_proj", "gemm_o_proj",
        "attn_decode (split+combine)", "decode step", "prefill step"]);
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert!(report.passed && report.partial);
    assert_eq!((report.verified, report.stand_ins), (verified.len(), 10));
    let j = serde_json::to_value(&report).unwrap();
    let rope = j["rows"].as_array().unwrap().iter().find(|r| r["kernel"] == "rope_kv_append").unwrap();
    assert_eq!((rope["passed"].clone(), rope["stand_in"].clone()), (json!(true), json!(true)));
    assert!(!names(&verified).iter().any(|n| n == "rope_kv_append"));
}

#[test]
fn a_failing_stand_in_still_fails_the_run_and_is_not_verified() {
    let a = allow_gaps(&llama_with_yarn().to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    assert_eq!(stand_ins.entries().iter().map(String::as_str).collect::<Vec<_>>(), ["rope_kv_append"]);
    let mut rows = rows_like_verify(&g);
    let rope = rows.iter_mut().find(|r| r.kernel == "rope_kv_append").unwrap();
    rope.err = f64::INFINITY;
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert!(!report.passed, "a broken kernel fails the run, stand-in or not");
    // rope and the two step checks are stand-ins; nothing else is.
    assert_eq!((report.stand_ins, report.verified), (3, rows.len() - 3));
}

#[test]
fn plain_verify_and_a_partial_plan_that_removed_nothing_have_no_stand_ins() {
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&read(LLAMA), None).unwrap()));
    let rows = rows_like_verify(&g);
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), vec![], &StandIns::default());
    assert_eq!((report.verified, report.stand_ins, report.behaviour_unknown), (rows.len(), 0, 0));
    // Unread keys and an unknown family remove nothing from the plan, so no rule marks a stand-in.
    // Inkling's unread keys include ones whose effect nobody knows, so every row reads unknown,
    // and the work list names each key with the rows it marks.
    let text = read("configs/inkling-2-mini.json");
    let a = allow_gaps(&text).unwrap();
    let spec = ModelSpec::from_json(&a.config, None).unwrap();
    let g = codegen::generate(&plan_of(&spec));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    assert!(stand_ins.entries().is_empty() && !rows.iter().any(|r| stand_ins.row(r)));
    assert!(rows.iter().all(|r| stand_ins.unknown(r)));
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert_eq!((report.verified, report.stand_ins, report.behaviour_unknown), (0, 0, rows.len()));
    let lines = a.work_lines(&g);
    assert_eq!(lines.len(), a.skipped.len());
    assert!(lines.iter().any(|l| l.starts_with("  text_config.final_logit_softcapping: ")
        && l.ends_with("; it may change gemv_lm_head, argmax_advance and the step checks, so their rows read unknown")), "{lines:?}");
    assert!(lines.iter().any(|l| l.starts_with("  text_config.d_rel: ")
        && l.ends_with("; its effect on the kernels is unknown until someone reads it, so every row reads unknown")), "{lines:?}");
    assert!(lines.iter().any(|l| l.starts_with("  text_config.model_type: ")
        && l.ends_with("nothing has checked that the planner's math matches this family; until someone checks it, every row reads unknown")), "{lines:?}");
    assert!(a.records(&g).iter().all(|r| r.replaced_by.is_none() && r.stand_in_kernels.is_empty()));
}

/// Llama 3.1 8B with a tanh logit softcap, which the parser doesn't read.
fn llama_with_softcap() -> Value {
    let mut c = llama();
    c["final_logit_softcapping"] = json!(30.0);
    c
}

#[test]
fn a_logit_softcap_marks_the_logit_rows_and_the_step_checks_unknown() {
    let a = allow_gaps(&llama_with_softcap().to_string()).unwrap();
    assert_eq!(skipped(&a), [(GapKind::Unread, "final_logit_softcapping")]);
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    let names = |f: &dyn Fn(&Row) -> bool| rows.iter().filter(|r| f(r)).map(|r| r.kernel.clone()).collect::<Vec<_>>();
    assert!(names(&|r| stand_ins.row(r)).is_empty());
    assert_eq!(names(&|r| stand_ins.unknown(r)), ["argmax_advance", "gemv_lm_head", "decode step", "prefill step"]);
    for k in ["rmsnorm", "rope_kv_append", "gemv_qkv_proj", "attn_prefill", "gemv_down_proj"] {
        assert!(names(&|r| !stand_ins.unknown(r)).iter().any(|n| n == k), "{k} should be verified");
    }
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert!(report.passed && report.partial);
    assert_eq!((report.verified, report.stand_ins, report.behaviour_unknown), (rows.len() - 4, 0, 4));
    assert_eq!(partial_summary(&report), format!("{} check(s) verified for this model, 0 stand-in(s) not counted, 4 check(s) whose behaviour for this model is unknown not counted, 1 gap(s) open", rows.len() - 4));
    let j = serde_json::to_value(&report).unwrap();
    let row_of = |k: &str| j["rows"].as_array().unwrap().iter().find(|r| r["kernel"] == k).unwrap().clone();
    assert_eq!((row_of("decode step")["behaviour_unknown"].clone(), row_of("decode step")["passed"].clone()), (json!(true), json!(true)));
    assert_eq!((row_of("rmsnorm")["behaviour_unknown"].clone(), row_of("gemv_lm_head")["stand_in"].clone()), (json!(false), json!(false)));
    assert_eq!(j["behaviour_unknown"], json!(4));
}

#[test]
fn a_failing_row_an_unread_key_may_change_still_fails_the_run_and_is_not_verified() {
    let a = allow_gaps(&llama_with_softcap().to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    // `verify`'s shared sampling row is labelled apart from the kernels it covers, which read the logits.
    let rows = vec![row("gemv_lm_head", &["gemv_lm_head"], 1.0), row("rmsnorm", &["rmsnorm"], 1e-3),
        row("sample_temperature", &["sample_temperature_partials", "sample_temperature_advance"], 1e-3)];
    assert!(stand_ins.unknown(&rows[0]) && !stand_ins.unknown(&rows[1]) && stand_ins.unknown(&rows[2]));
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert!(!report.passed);
    assert_eq!((report.verified, report.behaviour_unknown), (1, 2));
}

/// Llama 3.1 8B under a family no shipped config covers, with no other gap.
fn llama_as_unknown_family() -> Value {
    let mut c = llama();
    c["model_type"] = json!("mistral");
    c
}

#[test]
fn an_unknown_family_marks_every_row_unknown_and_none_verified() {
    // Every row checks the kernels against the planner's math, which nothing has checked against this family.
    let a = allow_gaps(&llama_as_unknown_family().to_string()).unwrap();
    assert_eq!(skipped(&a), [(GapKind::UnknownFamily, "model_type")]);
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    assert!(rows.iter().all(|r| stand_ins.unknown(r) && !stand_ins.row(r)));
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert!(report.passed && report.partial);
    assert_eq!((report.verified, report.stand_ins, report.behaviour_unknown), (0, 0, rows.len()));
    assert_eq!(partial_summary(&report), format!("0 check(s) verified for this model, 0 stand-in(s) not counted, {} check(s) whose behaviour for this model is unknown not counted, 1 gap(s) open", rows.len()));
    let j = serde_json::to_value(&report).unwrap();
    assert!(j["rows"].as_array().unwrap().iter().all(|r| r["behaviour_unknown"] == json!(true) && r["stand_in"] == json!(false)));
    assert_eq!((j["verified"].clone(), j["skipped"][0]["kind"].clone()), (json!(0), json!("unknown_family")));
    assert_eq!(a.work_lines(&g), [format!("  model_type: {}; until someone checks it, every row reads unknown", a.skipped[0].reason)]);

    // A failing row still fails the run.
    let rows = vec![row("rmsnorm", &["rmsnorm"], 1.0), row("gemv_down_proj", &["gemv_down_proj"], 1e-3)];
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert!(!report.passed);
    assert_eq!((report.verified, report.behaviour_unknown), (0, 2));
}

#[test]
fn a_stand_in_row_stays_a_stand_in_under_an_unknown_family() {
    let mut c = llama_with_mla();
    c["model_type"] = json!("mistral");
    let a = allow_gaps(&c.to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    assert!(rows.iter().any(|r| r.kernel == "decode step" && stand_ins.row(r)));
    assert!(rows.iter().all(|r| stand_ins.row(r) != stand_ins.unknown(r)));
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert_eq!(report.verified, 0);
    assert_eq!(report.stand_ins + report.behaviour_unknown, rows.len());
    let family = a.work_lines(&g).into_iter().find(|l| l.starts_with("  model_type: ")).unwrap();
    assert!(family.ends_with("; until someone checks it, every row that is not a stand-in reads unknown"), "{family}");
}

#[test]
fn an_unread_key_with_no_known_effect_marks_every_row_unknown() {
    let mut c = llama();
    c["attention_logit_scale"] = json!(2.0);
    let a = allow_gaps(&c.to_string()).unwrap();
    assert_eq!(skipped(&a), [(GapKind::Unread, "attention_logit_scale")]);
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    assert!(rows.iter().all(|r| stand_ins.unknown(r) && !stand_ins.row(r)));
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert_eq!((report.verified, report.behaviour_unknown), (0, rows.len()));
    assert_eq!(a.work_lines(&g), [format!("  attention_logit_scale: {}; its effect on the kernels is unknown until someone reads it, so every row reads unknown", a.skipped[0].reason)]);
}

#[test]
fn a_stand_in_row_stays_a_stand_in_when_an_unread_key_may_also_change_it() {
    // MLA removed and a logit softcap unread: the step checks and the attention block are
    // stand-ins, the logit kernels read unknown, and nothing is both.
    let mut c = llama_with_mla();
    c["final_logit_softcapping"] = json!(30.0);
    let a = allow_gaps(&c.to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    let names = |f: &dyn Fn(&Row) -> bool| rows.iter().filter(|r| f(r)).map(|r| r.kernel.clone()).collect::<Vec<_>>();
    assert_eq!(names(&|r| stand_ins.unknown(r)), ["argmax_advance", "gemv_lm_head"]);
    assert!(names(&|r| stand_ins.row(r)).iter().any(|n| n == "decode step"));
    assert!(!rows.iter().any(|r| stand_ins.row(r) && stand_ins.unknown(r)));
    let report = verify_report(&rows, 1.0 / 64.0, Env::default(), a.records(&g), &stand_ins);
    assert_eq!(report.verified + report.stand_ins + report.behaviour_unknown, rows.len());
    // The work list agrees with the table: the step checks read stand-in, not unknown.
    let softcap = a.work_lines(&g).into_iter().find(|l| l.starts_with("  final_logit_softcapping: ")).unwrap();
    assert!(softcap.ends_with("; it may change gemv_lm_head and argmax_advance, so their rows read unknown, and the step checks, whose rows read stand-in"), "{softcap}");

    // The same for an unread key whose effect nobody knows: the stand-ins still read stand-in.
    let mut c = llama_with_mla();
    c["attention_logit_scale"] = json!(0.5);
    let a = allow_gaps(&c.to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    assert!(rows.iter().all(|r| stand_ins.row(r) != stand_ins.unknown(r)));
    let unread = a.work_lines(&g).into_iter().find(|l| l.starts_with("  attention_logit_scale: ")).unwrap();
    assert!(unread.ends_with("; its effect on the kernels is unknown until someone reads it, so every row that is not a stand-in reads unknown"), "{unread}");

    // A logit kernel that is itself a stand-in (a rejected quantization replaces gemv_lm_head)
    // is named under stand-in in the work list, as in the table.
    let mut c = llama_with_softcap();
    c["quantization_config"] = json!({"quant_method": "gptq", "bits": 3, "group_size": 128});
    let a = allow_gaps(&c.to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let stand_ins = a.stand_ins(&g);
    let rows = rows_like_verify(&g);
    let names = |f: &dyn Fn(&Row) -> bool| rows.iter().filter(|r| f(r)).map(|r| r.kernel.clone()).collect::<Vec<_>>();
    assert_eq!(names(&|r| stand_ins.unknown(r)), ["argmax_advance"]);
    let softcap = a.work_lines(&g).into_iter().find(|l| l.starts_with("  final_logit_softcapping: ")).unwrap();
    assert!(softcap.ends_with("; it may change argmax_advance, so their rows read unknown, and gemv_lm_head and the step checks, whose rows read stand-in"), "{softcap}");
}

#[test]
fn every_kernel_an_unread_key_names_is_classified_and_generated() {
    // A stale or misspelt name in the table would silently leave that kernel's rows verified.
    let generated: std::collections::BTreeSet<String> = every_plannable_spec().iter()
        .flat_map(|(_, spec)| codegen::generate(&plan_of(spec)).kernels).filter(|k| k.status == "generated").map(|k| k.entry).collect();
    for k in sparkforge::gaps::unread_effect_kernels() {
        assert!(facets(k).is_some(), "{k} is not classified in gaps::facets");
        assert!(generated.contains(k), "no plannable config generates {k}");
    }
    assert_eq!(sparkforge::gaps::unread_effect("text_config.final_logit_softcapping"), sparkforge::gaps::unread_effect("final_logit_softcapping"));
    assert!(sparkforge::gaps::unread_effect("final_logit_softcapping").is_some() && sparkforge::gaps::unread_effect("d_rel").is_none());
}

#[test]
fn the_work_list_names_what_a_removed_feature_was_planned_as() {
    let mut c = llama_with_yarn();
    c["kv_lora_rank"] = json!(512);
    let a = allow_gaps(&c.to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let lines = a.work_lines(&g);
    assert_eq!(lines, [
        format!("  kv_lora_rank: MLA attention (kv_lora_rank, DeepSeek V2/V3 style) is not supported; planned as {}; stand-in kernels: rope_kv_append, attn_decode_split, attn_decode_combine, attn_prefill, v_nonfinite, gemv_qkv_proj, gemv_o_proj, gemm_qkv_proj, gemm_o_proj",
            PlainForm::GroupedQueryAttention.replaced_by()),
        format!("  rope_scaling: {}; planned as unscaled RoPE with the config's rope_theta; stand-in kernels: rope_kv_append", a.skipped[1].reason),
    ]);
}

#[test]
fn a_shared_row_covers_its_case_kernels_and_a_failing_row_its_own() {
    // A shared row is a stand-in when a kernel it covers is, though its label names no kernel.
    static FUNC: () = ();
    let a = allow_gaps(&llama_with_mla().to_string()).unwrap();
    let g = codegen::generate(&plan_of(&ModelSpec::from_json(&a.config, None).unwrap()));
    let rows = sparkforge::estimate::Rows::default();
    let names = ["attn_decode_split", "attn_decode_combine"];
    let case = rows.case(&names, "attn_decode (split+combine)", "seq 1");
    for n in names {
        rows.launch(&sparkforge::estimate::Bound::find(n, |_| Some(&FUNC)).unwrap(), |_| Ok::<(), ()>(())).unwrap();
    }
    assert!(case.push("seq 1".into(), 0.0, None, None));
    let out = rows.finish(&g, |_| true);
    assert_eq!((out[0].kernel.as_str(), out[0].covers.as_slice()), ("attn_decode (split+combine)", &names.map(String::from)[..]));
    let stand_ins = a.stand_ins(&g);
    assert!(stand_ins.row(&out[0]));
    // The coverage guard's failing row for each unchecked kernel covers that kernel.
    let unchecked = |k: &str| out.iter().find(|r| r.kernel == k && r.err.is_infinite()).unwrap();
    assert_eq!(unchecked("gemv_qkv_proj").covers, ["gemv_qkv_proj"]);
    assert!(stand_ins.row(unchecked("gemv_qkv_proj")) && !stand_ins.row(unchecked("rmsnorm")));
}

#[test]
fn only_a_rejected_record_has_a_plain_form() {
    // An unread key with a removable key's name is still only unread: nothing was planned in its place.
    let a = allow_gaps(&llama_with_mla().to_string()).unwrap();
    let mut g = a.skipped[0].clone();
    assert_eq!(a.plain_form(&g), Some(PlainForm::GroupedQueryAttention));
    g.kind = GapKind::Unread;
    assert_eq!(a.plain_form(&g), None);
}

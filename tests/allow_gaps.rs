//! `verify <config> --allow-gaps` (spec `gpu-verification`, "Verify can check the plannable part
//! of a config with gaps"): which gaps are planned around, what the plan keeps, and the partial
//! result. The kernel checks themselves need a GB10 (the ignored test at the end).
use serde_json::{json, Value};
use sparkforge::config::{ModelSpec, RopeScaling, WeightFormat};
use sparkforge::gaps::{allow_gaps, GapKind};
use sparkforge::results::{verify_report, Env, SkippedGap};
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

fn plan_of(spec: &ModelSpec) -> plan::Plan {
    plan::build(spec, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096 })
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
    let rows = [sparkforge::estimate::Row { kernel: "rope_kv_append".into(), case: "c".into(), err: 1e-4, us: None, gbs: None }];
    let skipped: Vec<SkippedGap> = a.skipped.iter().map(Into::into).collect();
    let j = serde_json::to_value(verify_report(&rows, 1.0 / 64.0, Env::default(), skipped)).unwrap();
    assert_eq!((j["passed"].clone(), j["partial"].clone()), (json!(true), json!(true)));
    assert_eq!(j["skipped"], json!([{"kind": "rejected", "path": "kv_lora_rank",
        "reason": "MLA attention (kv_lora_rank, DeepSeek V2/V3 style) is not supported"}]));
    // Plain verify: not partial, nothing skipped.
    let j = serde_json::to_value(verify_report(&rows, 1.0 / 64.0, Env::default(), vec![])).unwrap();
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
    let out = serde_json::to_string(&verify_report(&[], 1.0 / 64.0, Env::default(), skipped)).unwrap();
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
    let rows = verify::run(&p, &g, &e, &verify::Opts { bench: false, seed: 0x5eed, cuda_include: "/usr/local/cuda/include".into() }).unwrap();
    let failed: Vec<_> = rows.iter().filter(|r| r.err.is_nan() || r.err >= verify::TOL).map(|r| format!("{} {} {}", r.kernel, r.case, r.err)).collect();
    assert!(failed.is_empty(), "{failed:?}");
    assert!(rows.iter().any(|r| r.kernel.starts_with("rope")), "{:?}", rows.iter().map(|r| &r.kernel).collect::<Vec<_>>());
    let j = serde_json::to_value(verify_report(&rows, verify::TOL, Env::default(), a.skipped.iter().map(Into::into).collect())).unwrap();
    assert_eq!((j["passed"].clone(), j["partial"].clone()), (json!(true), json!(true)));
}

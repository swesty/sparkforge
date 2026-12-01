//! `sparkforge gaps` (spec `model-config`): every reason a config can't be planned, and every key
//! the parser doesn't read.
use serde_json::{json, Value};
use sparkforge::config::ModelSpec;
use sparkforge::gaps::{report, GapKind, Report};

fn config(p: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn gaps_of(v: &Value) -> Report {
    report(&v.to_string()).unwrap()
}

#[test]
fn several_problems_are_all_reported_while_ordinary_parsing_stops_at_the_first() {
    let mut v = config("configs/llama-3.1-8b.json");
    v["kv_lora_rank"] = json!(512);
    v["rope_scaling"]["rope_type"] = json!("yarn");
    let r = gaps_of(&v);
    assert!(!r.parses);
    assert_eq!(r.paths(GapKind::Rejected), ["kv_lora_rank", "rope_scaling"]);
    let err = ModelSpec::from_json(&v.to_string(), None).unwrap_err().to_string();
    assert!(err.contains("MLA"), "{err}");
    // The first failure is one of the records, not reported a second time with no path.
    assert!(r.gaps.iter().all(|g| !g.path.is_empty()));
}

#[test]
fn a_failure_no_independent_check_covers_is_still_reported() {
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    v["text_config"].as_object_mut().unwrap().remove("hc_count");
    let r = gaps_of(&v);
    assert!(!r.parses);
    let parse = r.gaps.iter().find(|g| g.path.is_empty()).expect("a record for the parse failure");
    assert_eq!(parse.kind, GapKind::Rejected);
    assert!(parse.reason.contains("hc_count"), "{}", parse.reason);
}

#[test]
fn qwen3_has_no_rejections_and_flags_qk_norm() {
    let r = gaps_of(&config("configs/qwen3-30b-a3b.json"));
    assert!(r.parses && r.supported_family);
    assert!(r.paths(GapKind::Rejected).is_empty());
    let flagged: Vec<_> = r.gaps.iter().filter(|g| g.kind == GapKind::Flagged).collect();
    assert_eq!(flagged.len(), 1);
    assert_eq!(flagged[0].reason, sparkforge::plan::QK_NORM_NOTE);
}

#[test]
fn shipped_configs_read_every_key_that_affects_decode() {
    for p in ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json"] {
        let r = gaps_of(&config(p));
        assert!(r.supported_family && r.parses && r.unread_complete, "{p}");
        assert!(r.paths(GapKind::Unread).is_empty(), "{p}: {:?}", r.paths(GapKind::Unread));
    }
    // Flash Next's seven decode-relevant unread keys are SHA-946: the parser will read and check
    // them, and this list becomes empty. Until then they are pinned so a new one can't slip in.
    let r = gaps_of(&config("configs/qwen3.8-flash-next-nvfp4.json"));
    assert!(r.supported_family && r.parses && r.unread_complete);
    assert_eq!(r.paths(GapKind::Unread), [
        "text_config.hidden_act",
        "text_config.mamba_ssm_dtype",
        "text_config.mtp.hybrid",
        "text_config.mtp.layer_types",
        "text_config.mtp.mtp_use_hidden_state_from_layer",
        "text_config.mtp.rope_theta",
        "text_config.mtp_use_dedicated_embeddings",
    ]);
    assert_eq!(r.paths(GapKind::OutOfScope), ["vision_config"]);
}

#[test]
fn inkling_reports_its_family_its_unread_softcap_and_one_vision_record() {
    let r = gaps_of(&config("configs/inkling-2-mini.json"));
    assert!(!r.supported_family);
    assert_eq!(r.paths(GapKind::UnknownFamily), ["text_config.model_type"]);
    let softcap = r.gaps.iter().find(|g| g.path == "text_config.final_logit_softcapping").expect("softcap listed");
    assert_eq!((softcap.kind, &softcap.value), (GapKind::Unread, &json!(30.0)));
    for key in ["text_config.sliding_window_size", "text_config.loop_config", "text_config.model_max_length", "mtp_config"] {
        assert!(r.paths(GapKind::Unread).contains(&key), "{key}");
    }
    assert_eq!(r.paths(GapKind::OutOfScope), ["vision_config"]);
    assert!(r.gaps.iter().all(|g| !g.path.starts_with("vision_config.")));
    // Keys some supported family reads aren't unread, and decode-neutral keys aren't listed.
    for key in ["text_config.n_routed_experts", "text_config.hidden_size", "text_config.torch_dtype", "dtype", "eos_token_id"] {
        assert!(r.gaps.iter().all(|g| g.path != key), "{key}");
    }
}

#[test]
fn an_unread_key_added_to_a_shipped_config_is_reported() {
    let mut v = config("configs/llama-3.1-8b.json");
    v["final_logit_softcapping"] = json!(30.0);
    v["sliding_window"] = json!(4096);
    assert_eq!(gaps_of(&v).paths(GapKind::Unread), ["final_logit_softcapping", "sliding_window"]);
}

#[test]
fn a_top_level_key_beside_text_config_counts_as_read_only_when_text_config_repeats_it() {
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    // Same value as text_config's: read there.
    assert!(gaps_of(&v).gaps.iter().all(|g| g.path != "tie_word_embeddings"));
    v["tie_word_embeddings"] = json!(true);
    assert!(gaps_of(&v).paths(GapKind::Unread).contains(&"tie_word_embeddings"));
}

#[test]
fn an_unsupported_family_that_parses_is_still_reported() {
    let mut v = config("configs/llama-3.1-8b.json");
    v["model_type"] = json!("mistral");
    let r = gaps_of(&v);
    assert!(r.parses && !r.supported_family);
    assert_eq!(r.paths(GapKind::UnknownFamily), ["model_type"]);
}

#[test]
fn zero_kv_heads_is_an_error_not_a_panic() {
    let mut v = config("configs/llama-3.1-8b.json");
    v["num_key_value_heads"] = json!(0);
    let err = ModelSpec::from_json(&v.to_string(), None).unwrap_err().to_string();
    assert!(err.contains("kv_heads (0)"), "{err}");
    assert_eq!(gaps_of(&v).paths(GapKind::Rejected), ["num_key_value_heads"]);
}

#[test]
fn the_report_serializes_with_snake_case_kinds() {
    let r = gaps_of(&config("configs/inkling-2-mini.json"));
    let j = serde_json::to_value(&r).unwrap();
    assert_eq!(j["supported_family"], json!(false));
    assert_eq!(j["gaps"][0]["kind"], json!("unknown_family"));
    assert!(j["gaps"].as_array().unwrap().iter().any(|g| g["kind"] == "out_of_scope"));
}

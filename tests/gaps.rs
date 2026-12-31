//! `sparkforge gaps` (spec `model-config`): every reason a config can't be planned, and every key
//! the parser doesn't read.
mod common;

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
    // Both block planning, and the rejected RoPE object's keys aren't listed again as unread.
    assert!(r.gaps.iter().all(|g| g.blocking), "{:?}", r.gaps);
    assert_eq!(r.gaps.len(), 2, "{:?}", r.gaps);
    let err = ModelSpec::from_json(&v.to_string(), None).unwrap_err().to_string();
    assert!(err.contains("MLA"), "{err}");
    // The first failure is one of the records, not reported a second time with no path.
    assert!(r.gaps.iter().all(|g| !g.path.is_empty()));
}

#[test]
fn a_wrong_type_hybrid_field_is_reported_at_its_path() {
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    // A wrong type fails RawHybrid deserialization; the report names the field it fails on, with
    // parsing's own message, so parsing's failure isn't repeated without a path.
    v["text_config"]["hc_count"] = json!("four");
    let r = gaps_of(&v);
    assert!(!r.parses);
    assert_eq!(r.paths(GapKind::Rejected), ["text_config.hc_count"]);
    let hc = &r.gaps[0];
    assert!(hc.blocking);
    assert!(hc.reason.contains("parsing qwen4_exp fields"), "{}", hc.reason);
    let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
    assert_eq!(err, hc.reason);
}

#[test]
fn every_missing_hybrid_field_is_reported_not_only_the_first() {
    // codex-review fp:16e0aeed2b80: parsing stops at the missing layer_types; the report also
    // names the missing hc_count, each at its own path.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    let tc = v["text_config"].as_object_mut().unwrap();
    tc.remove("layer_types");
    tc.remove("hc_count");
    let r = gaps_of(&v);
    assert!(!r.parses);
    assert_eq!(r.paths(GapKind::Rejected), ["text_config.layer_types", "text_config.hc_count"]);
    let err = ModelSpec::from_json(&v.to_string(), None).unwrap_err().to_string();
    assert!(err.contains("missing layer_types"), "{err}");
    // Parsing's first failure is one of those records, not repeated without a path.
    assert!(r.gaps.iter().all(|g| !g.path.is_empty()), "{:?}", r.gaps);
}

#[test]
fn each_listed_hybrid_field_is_required_with_the_message_the_report_gives() {
    // The report's independent check and parsing agree on every field parsing requires.
    for f in [
        "layer_types", "partial_rotary_factor", "rope_parameters.mrope_section",
        "ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram", "ngram_vocab_size_base",
        "output_gate_type", "mamba_ssm_dtype",
        "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
        "indexer_n_heads", "indexer_head_dim", "indexer_kv_heads", "indexer_compress_ratio", "indexer_budget",
        "hc_count", "hc_lowrank",
    ] {
        let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
        let tc = &mut v["text_config"];
        match f.split_once('.') {
            Some((obj, k)) => { tc[obj].as_object_mut().unwrap().remove(k); }
            None => { tc.as_object_mut().unwrap().remove(f); }
        }
        if f == "partial_rotary_factor" {
            tc["rope_parameters"].as_object_mut().unwrap().remove(f);
        }
        let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
        assert_eq!(err, sparkforge::config::missing_field(f), "{f}");
        let r = gaps_of(&v);
        assert_eq!(r.paths(GapKind::Rejected), [format!("text_config.{f}")], "{f}");
    }
}

#[test]
fn qwen3_has_no_blocking_record_and_flags_qk_norm_as_informational() {
    let r = gaps_of(&config("configs/qwen3-30b-a3b.json"));
    assert!(r.parses && r.supported_family);
    assert!(r.paths(GapKind::Rejected).is_empty());
    // Its only record is the informational qk_norm flag.
    assert_eq!(r.gaps.len(), 1, "{:?}", r.gaps);
    assert_eq!((r.gaps[0].kind, r.gaps[0].blocking), (GapKind::Flagged, false));
    assert_eq!(r.gaps[0].reason, sparkforge::plan::QK_NORM_NOTE);
}

#[test]
fn shipped_configs_read_every_key_that_affects_decode() {
    for p in ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json"] {
        let r = gaps_of(&config(p));
        assert!(r.supported_family && r.parses && r.unread_complete, "{p}");
        assert!(r.paths(GapKind::Unread).is_empty(), "{p}: {:?}", r.paths(GapKind::Unread));
    }
    // Flash Next's seven once-unread keys are read and checked since SHA-946, so none is left.
    let r = gaps_of(&config("configs/qwen3.8-flash-next-nvfp4.json"));
    assert!(r.supported_family && r.parses && r.unread_complete);
    assert!(r.paths(GapKind::Unread).is_empty(), "{:?}", r.paths(GapKind::Unread));
    assert_eq!(r.paths(GapKind::OutOfScope), ["vision_config"]);
}

#[test]
fn inkling_reports_its_family_its_unread_softcap_and_one_vision_record() {
    let r = gaps_of(&config("configs/inkling-2-mini.json"));
    assert!(!r.supported_family);
    assert_eq!(r.paths(GapKind::UnknownFamily), ["text_config.model_type"]);
    let softcap = r.gaps.iter().find(|g| g.path == "text_config.final_logit_softcapping").expect("softcap listed");
    assert_eq!((softcap.kind, &softcap.value, softcap.blocking), (GapKind::Unread, &json!(30.0), true));
    for key in ["text_config.sliding_window_size", "text_config.loop_config", "text_config.model_max_length", "mtp_config"] {
        assert!(r.paths(GapKind::Unread).contains(&key), "{key}");
    }
    assert_eq!(r.paths(GapKind::OutOfScope), ["vision_config"]);
    assert!(r.gaps.iter().all(|g| !g.path.starts_with("vision_config.")));
    let vision = r.gaps.iter().find(|g| g.path == "vision_config").unwrap();
    assert!(!vision.blocking);
    // The unknown family blocks too: only the vision record is informational.
    assert!(r.gaps.iter().all(|g| g.blocking == (g.path != "vision_config")), "{:?}", r.gaps);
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
    assert_eq!(j["gaps"][0]["blocking"], json!(true));
    let vision = j["gaps"].as_array().unwrap().iter().find(|g| g["kind"] == "out_of_scope").unwrap();
    assert_eq!(vision["blocking"], json!(false));
}

#[test]
fn a_rope_key_the_parser_skips_is_reported() {
    // codex-review fp:733585360da1: rope_type wins over the legacy type spelling, so type has no
    // effect and is listed with its value.
    let mut v = config("configs/llama-3.1-8b.json");
    v["rope_scaling"]["type"] = json!("yarn");
    let r = gaps_of(&v);
    assert!(r.parses);
    let t = r.gaps.iter().find(|g| g.path == "rope_scaling.type").expect("rope_scaling.type listed");
    assert_eq!((t.kind, &t.value, t.blocking), (GapKind::Unread, &json!("yarn"), true));
    assert_eq!(r.paths(GapKind::Unread), ["rope_scaling.type"]);
    // A rope_parameters copy the parser doesn't read counts as read only when it agrees with the
    // value it shadows (Flash Next repeats partial_rotary_factor there).
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    v["text_config"]["rope_parameters"]["partial_rotary_factor"] = json!(0.5);
    assert!(gaps_of(&v).paths(GapKind::Unread).contains(&"text_config.rope_parameters.partial_rotary_factor"));
}

#[test]
fn an_aborted_hybrid_walk_does_not_claim_complete_unread_coverage() {
    // codex-review fp:d8c8609b7d25: a malformed mtp stops the hybrid reader's walk before it
    // reaches the later probe key, so the report can't say every key was checked.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    v["text_config"]["mtp"] = json!(false);
    v["text_config"]["zz_onboarding_probe"] = json!(true);
    let r = gaps_of(&v);
    assert!(!r.parses);
    assert!(!r.unread_complete, "{:?}", r.gaps);
}

#[test]
fn zero_attention_heads_is_a_rejection_not_a_panic() {
    // codex-review fp:cabd0dd9511d: 0 heads divides evenly by 8 KV heads, and the head_dim
    // fallback divided by it even when head_dim was given.
    for head_dim in [Some(128), None] {
        let mut v = config("configs/llama-3.1-8b.json");
        v["num_attention_heads"] = json!(0);
        v["num_key_value_heads"] = json!(8);
        match head_dim {
            Some(d) => v["head_dim"] = json!(d),
            None => { v.as_object_mut().unwrap().remove("head_dim"); }
        }
        let err = ModelSpec::from_json(&v.to_string(), None).unwrap_err().to_string();
        assert!(err.contains("num_attention_heads"), "{err}");
        let r = gaps_of(&v);
        assert_eq!(r.paths(GapKind::Rejected), ["num_attention_heads"], "{head_dim:?}");
    }
}

#[test]
fn literal_dots_in_a_key_do_not_hide_it() {
    // codex-review fp:b8c18e092196: `vendor.mode` is its own key, not a child of `vendor`.
    let mut v = config("configs/llama-3.1-8b.json");
    v["vendor"] = json!({"mode": "auto"});
    v["vendor.mode"] = json!("manual");
    let r = gaps_of(&v);
    assert_eq!(r.paths(GapKind::Unread), ["vendor", r#"["vendor.mode"]"#]);
    let value = |p: &str| &r.gaps.iter().find(|g| g.path == p).unwrap().value;
    assert_eq!(value("vendor"), &json!({"mode": "auto"}));
    assert_eq!(value(r#"["vendor.mode"]"#), &json!("manual"));
}

#[test]
fn the_json_report_never_overwrites_its_config() {
    // codex-review fp:3cbdbe5f26bd: the same path, a symlink or a hard link to the config is
    // refused before anything is written.
    let d = common::dir("gaps-json");
    let cfg = d.join("config.json");
    let bytes = std::fs::read("configs/inkling-2-mini.json").unwrap();
    std::fs::write(&cfg, &bytes).unwrap();
    let run = |out: &std::path::Path| {
        std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge"))
            .args(["gaps".as_ref(), cfg.as_os_str(), "--json".as_ref(), out.as_os_str()]).output().unwrap()
    };
    let link = d.join("link.json");
    std::os::unix::fs::symlink(&cfg, &link).unwrap();
    let hard = d.join("hard.json");
    std::fs::hard_link(&cfg, &hard).unwrap();
    for out in [cfg.clone(), d.join(".").join("config.json"), link, hard] {
        let o = run(&out);
        assert!(!o.status.success(), "{}", out.display());
        assert!(String::from_utf8_lossy(&o.stderr).contains("is the config"), "{}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(std::fs::read(&cfg).unwrap(), bytes, "{}", out.display());
    }
    let report = d.join("gaps.json");
    let o = run(&report);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let j: Value = serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
    assert_eq!(j["supported_family"], json!(false));
}

// ---- codex-review cycle 2 ----

#[test]
fn a_missing_hybrid_field_does_not_hide_an_invalid_one() {
    // codex-review fp:a24b1355730e: parsing stops at the missing layer_types; the zero hc_count is
    // its own blocking record, with its value.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    v["text_config"].as_object_mut().unwrap().remove("layer_types");
    v["text_config"]["hc_count"] = json!(0);
    let r = gaps_of(&v);
    assert!(!r.parses);
    assert_eq!(r.paths(GapKind::Rejected), ["text_config.layer_types", "text_config.hc_count"]);
    let hc = r.gaps.iter().find(|g| g.path == "text_config.hc_count").unwrap();
    assert_eq!((&hc.value, hc.blocking), (&json!(0), true));
    assert!(r.gaps.iter().all(|g| !g.path.is_empty()), "{:?}", r.gaps);
}

/// Single-field faults in Flash Next's config, the path the report names for each, and that
/// path's value afterwards.
fn hybrid_faults() -> Vec<(&'static str, Value, &'static str)> {
    vec![
        ("hc_count", json!(0), "text_config.hc_count"),
        ("linear_conv_kernel_dim", json!(0), "text_config.linear_conv_kernel_dim"),
        ("split_ngram_parts", json!(0), "text_config.split_ngram_parts"),
        ("full_attention_interval", json!(3), "text_config.layer_types[2]"),
        ("ngram_size", json!(1), "text_config.ngram_size"),
        ("ple_embed_dim", json!(2561), "text_config.ple_embed_dim"),
        ("ple_layer_ids", json!([2, 3]), "text_config.ple_layer_ids"),
        ("output_gate_type", json!("relu"), "text_config.output_gate_type"),
    ]
}

/// Records one fault gives: one, except an interval of 3 on Flash Next's every-4th-layer schedule,
/// which puts 20 of its 48 layers in the wrong place, each reported (codex-review fp:bdc206b2155b).
fn interval_records(fault: &str) -> usize {
    if fault == "full_attention_interval" { 20 } else { 1 }
}

#[test]
fn each_hybrid_value_rule_is_checked_on_its_own_with_parsings_message() {
    for (k, x, path) in hybrid_faults() {
        let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
        v["text_config"][k] = x;
        let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
        let r = gaps_of(&v);
        let rejected: Vec<_> = r.gaps.iter().filter(|g| g.kind == GapKind::Rejected).collect();
        assert_eq!(rejected.len(), interval_records(k), "{k}: {:?}", r.gaps);
        assert_eq!((rejected[0].path.as_str(), &rejected[0].reason), (path, &err), "{k}");
    }
    // All of them at once: every one is reported, not only parsing's first. (ngram_size 1 is left
    // out: the embed_dim rule divides by the head count it defines, so that rule can't run.)
    let faults: Vec<_> = hybrid_faults().into_iter().filter(|f| f.0 != "ngram_size").collect();
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    for (k, x, _) in &faults {
        v["text_config"][*k] = x.clone();
    }
    let r = gaps_of(&v);
    let rejected = r.paths(GapKind::Rejected);
    assert_eq!(rejected.len(), faults.iter().map(|f| interval_records(f.0)).sum::<usize>(), "{rejected:?}");
    for (k, _, path) in &faults {
        assert!(rejected.contains(path), "{k}: {rejected:?}");
    }
}

#[test]
fn an_architecture_only_qwen4_config_takes_the_hybrid_path() {
    // codex-review fp:db43615662df: with no model_type, the Qwen4 architecture still selects the
    // hybrid reader, so its missing fields block instead of a clean dense report.
    let mut v = config("configs/llama-3.1-8b.json");
    v.as_object_mut().unwrap().remove("model_type");
    v["architectures"] = json!(["Qwen4ExpForConditionalGeneration"]);
    let err = ModelSpec::from_json(&v.to_string(), None).unwrap_err().to_string();
    assert!(err.contains("missing layer_types"), "{err}");
    let r = gaps_of(&v);
    assert!(!r.parses);
    let lt = r.gaps.iter().find(|g| g.path == "layer_types").expect("missing layer_types reported");
    assert!(lt.kind == GapKind::Rejected && lt.blocking);
}

#[test]
fn rope_exemptions_follow_the_reader_the_config_takes() {
    // codex-review fp:5fd63fa481ff: Inkling takes the dense path, which doesn't read
    // mrope_section; Flash Next's hybrid reader does.
    let mut v = config("configs/inkling-2-mini.json");
    v["text_config"]["rope_parameters"] = json!({"mrope_section": [16, 16, 16]});
    let r = gaps_of(&v);
    let m = r.gaps.iter().find(|g| g.path == "text_config.rope_parameters.mrope_section").expect("mrope_section listed");
    assert_eq!((m.kind, &m.value, m.blocking), (GapKind::Unread, &json!([16, 16, 16]), true));
    let r = gaps_of(&config("configs/qwen3.8-flash-next-nvfp4.json"));
    assert!(r.gaps.iter().all(|g| !g.path.starts_with("text_config.rope_parameters")), "{:?}", r.gaps);
}

#[test]
fn a_rejected_rope_object_still_lists_keys_no_rope_scheme_defines() {
    // codex-review fp:d50a316bacf9: the yarn rejection covers yarn's own parameters, not an
    // unrelated vendor key beside them.
    let mut v = config("configs/llama-3.1-8b.json");
    v["rope_scaling"]["rope_type"] = json!("yarn");
    v["rope_scaling"]["vendor_mode"] = json!("manual");
    let r = gaps_of(&v);
    assert_eq!(r.paths(GapKind::Rejected), ["rope_scaling"]);
    assert_eq!(r.paths(GapKind::Unread), ["rope_scaling.vendor_mode"]);
    assert_eq!(r.gaps.iter().find(|g| g.path == "rope_scaling.vendor_mode").unwrap().value, json!("manual"));
}

#[test]
fn a_destination_swapped_for_a_link_to_the_config_after_the_check_is_replaced_not_followed() {
    // codex-review fp:a3bdeb04fe6d: the report is renamed over the destination path, so a symlink
    // to the config put there after the identity check is replaced and the config survives.
    let d = common::dir("gaps-swap");
    let cfg = d.join("config.json");
    let bytes = std::fs::read("configs/inkling-2-mini.json").unwrap();
    std::fs::write(&cfg, &bytes).unwrap();
    let dest = d.join("gaps.json");
    std::fs::write(&dest, b"old report\n").unwrap();
    let swap = || {
        std::fs::remove_file(&dest).unwrap();
        std::os::unix::fs::symlink(&cfg, &dest).unwrap();
    };
    sparkforge::gaps::publish(&dest, &cfg, |f| std::io::Write::write_all(f, b"{\"new\": true}\n"), swap).unwrap();
    assert_eq!(std::fs::read(&cfg).unwrap(), bytes);
    assert!(std::fs::symlink_metadata(&dest).unwrap().file_type().is_file());
    assert_eq!(std::fs::read(&dest).unwrap(), b"{\"new\": true}\n");
}

#[test]
fn a_failed_report_write_leaves_the_previous_report_intact() {
    // codex-review fp:b84b7df77d00: a write that fails partway (ENOSPC, say) never touches the
    // previous report, and its staging file is removed.
    let d = common::dir("gaps-enospc");
    let cfg = d.join("config.json");
    std::fs::copy("configs/inkling-2-mini.json", &cfg).unwrap();
    let dest = d.join("gaps.json");
    let r = gaps_of(&config("configs/inkling-2-mini.json"));
    sparkforge::gaps::write_json(&r, &dest, &cfg).unwrap();
    let previous = std::fs::read(&dest).unwrap();
    let err = sparkforge::gaps::publish(&dest, &cfg, |f| {
        std::io::Write::write_all(f, b"{\"partial\": ")?;
        Err(std::io::Error::other("injected: no space left on device"))
    }, || {}).unwrap_err();
    assert!(format!("{err:#}").contains("injected"), "{err:#}");
    assert_eq!(std::fs::read(&dest).unwrap(), previous);
    let mut left: Vec<_> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    left.sort();
    assert_eq!(left, ["config.json", "gaps.json"]);
}

// ---- codex-review cycle 3 ----

#[test]
fn replacing_a_private_report_keeps_it_private_and_a_new_report_is_owner_only() {
    // codex-review fp:70a6a1aa145b: under umask 022 the staging file would be 0644; it starts
    // 0600 and takes the replaced report's own bits, so the rename never widens access.
    use std::os::unix::fs::PermissionsExt;
    let d = common::dir("gaps-mode");
    let cfg = d.join("config.json");
    std::fs::copy("configs/inkling-2-mini.json", &cfg).unwrap();
    let run = |out: &std::path::Path| {
        let o = std::process::Command::new("sh")
            .args(["-c".as_ref(), "umask 022; exec \"$0\" \"$@\"".as_ref(), env!("CARGO_BIN_EXE_sparkforge").as_ref(),
                "gaps".as_ref(), cfg.as_os_str(), "--json".as_ref(), out.as_os_str()])
            .output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    };
    let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let private = d.join("private.json");
    std::fs::write(&private, b"old\n").unwrap();
    std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o600)).unwrap();
    run(&private);
    assert_eq!(mode(&private), 0o600);
    assert_ne!(std::fs::read(&private).unwrap(), b"old\n");
    let fresh = d.join("fresh.json");
    run(&fresh);
    assert_eq!(mode(&fresh), 0o600);
    // A report someone made readable stays as readable, no more.
    let shared = d.join("shared.json");
    std::fs::write(&shared, b"old\n").unwrap();
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o640)).unwrap();
    run(&shared);
    assert_eq!(mode(&shared), 0o640);
}

#[test]
fn a_malformed_hybrid_field_is_reported_behind_an_earlier_rejection() {
    // codex-review fp:a8a805bc74e3: parsing stops at MLA, before RawHybrid; the wrong-typed
    // hc_count is still its own record.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    v["text_config"]["kv_lora_rank"] = json!(512);
    v["text_config"]["hc_count"] = json!("four");
    let r = gaps_of(&v);
    assert_eq!(r.paths(GapKind::Rejected), ["text_config.kv_lora_rank", "text_config.hc_count"]);
    let hc = r.gaps.iter().find(|g| g.path == "text_config.hc_count").unwrap();
    assert_eq!((&hc.value, hc.blocking), (&json!("four"), true));
    assert!(hc.reason.contains("invalid type"), "{}", hc.reason);
}

#[test]
fn an_invalid_layer_name_does_not_hide_a_wrong_layer_count() {
    // codex-review fp:8c7731c755ba: the count is checked on the array, not on the converted kinds.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    v["text_config"]["layer_types"] = json!(["unsupported"]);
    v["text_config"]["num_hidden_layers"] = json!(24);
    let r = gaps_of(&v);
    let rejected = r.paths(GapKind::Rejected);
    assert!(rejected.contains(&"text_config.layer_types[0]"), "{rejected:?}");
    let count = r.gaps.iter().find(|g| g.path == "text_config.layer_types").expect("the count record");
    assert!(count.reason.contains("1 entries but num_hidden_layers is 24"), "{}", count.reason);
}

#[test]
fn every_unsupported_hybrid_format_entry_is_reported() {
    // codex-review fp:ef7cdc552bd7: two quantized HyperConnection modules are two records; parsing
    // still stops at the first.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    let entry = json!({"quant_algo": "NVFP4", "group_size": 16});
    let q = v["quantization_config"]["quantized_layers"].as_object_mut().unwrap();
    q.insert("model.language_model.layers.0.hyper_connection.mix_a".into(), entry.clone());
    q.insert("model.language_model.layers.0.hyper_connection.mix_b".into(), entry);
    let r = gaps_of(&v);
    let reasons: Vec<&str> = r.gaps.iter().filter(|g| g.kind == GapKind::Rejected).map(|g| g.reason.as_str()).collect();
    assert_eq!(reasons.len(), 2, "{reasons:?}");
    assert!(reasons[0].contains("hyper_connection.mix_a") && reasons[1].contains("hyper_connection.mix_b"), "{reasons:?}");
    let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
    assert_eq!(err, reasons[0]);
}

#[test]
fn a_quoted_rotary_factor_is_refused_not_ignored() {
    // codex-review fp:4b13862eabd7: rope_parameters.partial_rotary_factor "0.5" would have rotated
    // the whole head; it blocks in the report and in parsing, while a numeric 1.0 still plans.
    let mut v = config("configs/llama-3.1-8b.json");
    assert!(v.get("partial_rotary_factor").is_none());
    v["rope_parameters"] = json!({"partial_rotary_factor": "0.5"});
    let r = gaps_of(&v);
    assert!(!r.parses);
    assert_eq!(r.paths(GapKind::Rejected), ["rope_parameters.partial_rotary_factor"]);
    assert!(r.gaps[0].blocking && r.gaps[0].reason.contains("not a number"), "{:?}", r.gaps);
    let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
    assert_eq!(err, r.gaps[0].reason);
    v["rope_parameters"] = json!({"partial_rotary_factor": 1.0});
    let r = gaps_of(&v);
    assert!(r.parses && r.gaps.is_empty(), "{:?}", r.gaps);
}

#[test]
fn qwen3_moe_keeps_its_rmsnorm_note_without_architectures() {
    // codex-review fp:3b26b967b367: the family comes from model_type when architectures is empty,
    // for the plan and the report alike.
    let mut v = config("configs/qwen3-30b-a3b.json");
    v["model_type"] = json!("qwen3_moe");
    v["architectures"] = json!([]);
    let r = gaps_of(&v);
    assert!(r.supported_family && r.parses);
    let note = r.gaps.iter().find(|g| g.kind == GapKind::Flagged).expect("the RMSNorm note");
    assert_eq!((note.path.as_str(), &note.value, note.blocking), ("model_type", &json!("qwen3_moe"), false));
    assert!(note.reason.contains("RMSNorm"), "{}", note.reason);
    assert!(ModelSpec::from_json(&v.to_string(), None).unwrap().qk_norm);
}

#[test]
fn a_mirrored_unread_key_is_reported_at_both_paths() {
    // codex-review fp:9c0d8259f665: the top-level copy is exempt only when the nested copy is read.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    v["final_logit_softcapping"] = json!(30.0);
    v["text_config"]["final_logit_softcapping"] = json!(30.0);
    let hidden = v["text_config"]["hidden_size"].clone();
    v["hidden_size"] = hidden;
    let r = gaps_of(&v);
    let unread = r.paths(GapKind::Unread);
    assert!(unread.contains(&"final_logit_softcapping") && unread.contains(&"text_config.final_logit_softcapping"), "{unread:?}");
    assert!(!unread.contains(&"hidden_size"), "{unread:?}");
}

// ---- codex-review after the budget reset (cycle 1 of 3) ----

#[test]
fn an_explicit_null_rotary_factor_is_absent_as_in_parsing() {
    // codex-review fp:367bcd78d2e2: a nested null is no factor, so Llama plans and the report
    // matches the one with the key omitted; a quoted factor still blocks.
    let base = gaps_of(&config("configs/llama-3.1-8b.json"));
    let mut v = config("configs/llama-3.1-8b.json");
    v["rope_parameters"] = json!({"partial_rotary_factor": null});
    let r = gaps_of(&v);
    assert!(r.parses && r.gaps.is_empty() && base.gaps.is_empty(), "{:?}", r.gaps);
    ModelSpec::from_json(&v.to_string(), None).unwrap();
    v["rope_parameters"] = json!({"partial_rotary_factor": "0.5"});
    assert_eq!(gaps_of(&v).paths(GapKind::Rejected), ["rope_parameters.partial_rotary_factor"]);
}

#[test]
fn a_replaced_group_readable_report_keeps_its_group() {
    // codex-review fp:6ac0ee3765ca: a 0640 report whose group differs from the one a new file gets
    // keeps that group (and its bits); when the group can't be kept, only the owner's bits are.
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    assert_eq!(sparkforge::gaps::replacement_mode(0o100640, true), 0o640);
    assert_eq!(sparkforge::gaps::replacement_mode(0o100644, false), 0o600);
    let d = common::dir("gaps-group");
    let cfg = d.join("config.json");
    std::fs::copy("configs/inkling-2-mini.json", &cfg).unwrap();
    let dest = d.join("gaps.json");
    std::fs::write(&dest, b"old\n").unwrap();
    let fresh_gid = std::fs::metadata(&dest).unwrap().gid();
    // Another group this user belongs to, if any (`id -G`).
    let ids = std::process::Command::new("id").arg("-G").output().unwrap();
    let Some(other) = String::from_utf8_lossy(&ids.stdout).split_whitespace()
        .filter_map(|g| g.parse::<u32>().ok()).find(|&g| g != fresh_gid) else {
        eprintln!("skipped: this user is in no second group");
        return;
    };
    std::os::unix::fs::chown(&dest, None, Some(other)).unwrap();
    std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o640)).unwrap();
    let r = gaps_of(&config("configs/inkling-2-mini.json"));
    sparkforge::gaps::write_json(&r, &dest, &cfg).unwrap();
    let m = std::fs::metadata(&dest).unwrap();
    assert_eq!((m.gid(), m.permissions().mode() & 0o777), (other, 0o640));
}

#[test]
fn every_layer_off_the_full_attention_interval_is_reported() {
    // codex-review fp:bdc206b2155b: each recognized entry is checked against its own position, and
    // an unsupported name hides no other mismatch.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    let tc = &mut v["text_config"];
    tc["num_hidden_layers"] = json!(4);
    tc["full_attention_interval"] = json!(2);
    tc["layer_types"] = json!(["full_attention", "linear_attention", "linear_attention", "full_attention"]);
    let r = gaps_of(&v);
    let rejected = r.paths(GapKind::Rejected);
    assert!(rejected.contains(&"text_config.layer_types[0]") && rejected.contains(&"text_config.layer_types[1]"), "{rejected:?}");
    v["text_config"]["layer_types"][0] = json!("unsupported");
    let r = gaps_of(&v);
    let interval = |r: &Report, p: &str| r.gaps.iter().any(|g| g.path == p && g.reason.contains("full_attention_interval 2"));
    assert!(interval(&r, "text_config.layer_types[1]"), "{:?}", r.gaps);
    assert!(r.paths(GapKind::Rejected).contains(&"text_config.layer_types[0]"));
}

#[test]
fn a_malformed_mtp_object_is_reported_behind_an_earlier_rejection() {
    // codex-review fp:484453c02087: `mtp: false` is its own record even when parsing stops at MLA.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    v["text_config"]["kv_lora_rank"] = json!(512);
    v["text_config"]["mtp"] = json!(false);
    let r = gaps_of(&v);
    let rejected = r.paths(GapKind::Rejected);
    assert!(rejected.contains(&"text_config.kv_lora_rank") && rejected.contains(&"text_config.mtp"), "{rejected:?}");
    // Alone, the record carries parsing's own message, so parsing's failure isn't repeated.
    v["text_config"].as_object_mut().unwrap().remove("kv_lora_rank");
    let r = gaps_of(&v);
    let mtp = r.gaps.iter().find(|g| g.path == "text_config.mtp").unwrap();
    assert_eq!(format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err()), mtp.reason);
    assert!(r.gaps.iter().all(|g| !g.path.is_empty()), "{:?}", r.gaps);
}

#[test]
fn a_dropped_top_level_eos_id_is_reported_on_the_hybrid_path() {
    // codex-review fp:f191c47010b0: PLE pads with text_config's eos_token_id, so a different
    // top-level one is a record; a matching one stays exempt.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    v["text_config"]["eos_token_id"] = json!(7);
    v["eos_token_id"] = json!(9);
    let r = gaps_of(&v);
    let eos = r.gaps.iter().find(|g| g.path == "eos_token_id").expect("the dropped EOS id");
    assert_eq!((eos.kind, &eos.value, eos.blocking), (GapKind::Unread, &json!(9), true));
    v["eos_token_id"] = json!(7);
    assert!(gaps_of(&v).gaps.iter().all(|g| g.path != "eos_token_id"));
}

/// Sets `text_config.<path>`, a dotted path, in a config.
fn set_text(v: &mut Value, path: &str, x: Value) {
    let mut t = &mut v["text_config"];
    for k in path.split('.') {
        t = &mut t[k];
    }
    *t = x;
}

/// The seven keys with one implemented value (SHA-946): another value for each, and the start of
/// the message that names the key and the value.
fn single_value_faults() -> Vec<(&'static str, Value, &'static str)> {
    vec![
        ("hidden_act", json!("gelu"), "hidden_act \"gelu\" is not supported"),
        ("mamba_ssm_dtype", json!("bfloat16"), "mamba_ssm_dtype \"bfloat16\" is not supported"),
        ("mtp_use_dedicated_embeddings", json!(true), "mtp_use_dedicated_embeddings true is not supported"),
        ("mtp.hybrid", json!(false), "mtp.hybrid false is not supported"),
        ("mtp.layer_types", json!(["linear_attention"]), "mtp.layer_types [\"linear_attention\"] is not supported"),
        ("mtp.mtp_use_hidden_state_from_layer", json!(46), "mtp.mtp_use_hidden_state_from_layer 46 is not supported"),
        ("mtp.rope_theta", json!(1_000_000), "mtp.rope_theta 1000000 is not supported"),
    ]
}

#[test]
fn each_single_value_key_rejects_another_value_by_name() {
    for (k, x, msg) in single_value_faults() {
        let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
        set_text(&mut v, k, x);
        let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
        assert!(err.starts_with(msg), "{k}: {err}");
        let r = gaps_of(&v);
        let rejected: Vec<_> = r.gaps.iter().filter(|g| g.kind == GapKind::Rejected).collect();
        assert_eq!(rejected.len(), 1, "{k}: {:?}", r.gaps);
        assert_eq!((rejected[0].path.as_str(), &rejected[0].reason), (format!("text_config.{k}").as_str(), &err), "{k}");
        assert!(r.paths(GapKind::Unread).is_empty(), "{k}: {:?}", r.paths(GapKind::Unread));
    }
    // All seven at once: the report lists every one, not only parsing's first.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    for (k, x, _) in single_value_faults() {
        set_text(&mut v, k, x);
    }
    let want: Vec<String> = single_value_faults().iter().map(|f| format!("text_config.{}", f.0)).collect();
    let mut got = gaps_of(&v).paths(GapKind::Rejected).into_iter().map(String::from).collect::<Vec<_>>();
    got.sort();
    let mut want_sorted = want.clone();
    want_sorted.sort();
    assert_eq!(got, want_sorted);
}

#[test]
fn single_value_keys_may_be_absent_where_the_default_is_the_implemented_value() {
    // Every one but mamba_ssm_dtype, whose absent default (the model dtype) is not float32: that
    // one is in the required-field test above.
    for k in ["hidden_act", "mtp_use_dedicated_embeddings", "mtp.hybrid", "mtp.layer_types", "mtp.mtp_use_hidden_state_from_layer", "mtp.rope_theta"] {
        let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
        match k.split_once('.') {
            Some((obj, key)) => { v["text_config"][obj].as_object_mut().unwrap().remove(key); }
            None => { v["text_config"].as_object_mut().unwrap().remove(k); }
        }
        let s = ModelSpec::from_json(&v.to_string(), None).unwrap_or_else(|e| panic!("{k}: {e:#}"));
        assert_eq!(s.hybrid.as_ref().unwrap().mtp_layers, 1, "{k}");
        assert!(gaps_of(&v).paths(GapKind::Rejected).is_empty(), "{k}");
    }
}

#[test]
fn an_explicit_null_is_refused_where_no_reference_gives_it_a_meaning() {
    // codex-review fp:b1d1616f033f: null is not absence for these five. transformers refuses a null
    // hidden_act, and no reference reads the other four.
    let keys = ["hidden_act", "mtp_use_dedicated_embeddings", "mtp.hybrid", "mtp.layer_types", "mtp.rope_theta"];
    let mut all = config("configs/qwen3.8-flash-next-nvfp4.json");
    for k in keys {
        let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
        set_text(&mut v, k, Value::Null);
        set_text(&mut all, k, Value::Null);
        let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).expect_err(k));
        assert!(err.starts_with(&format!("{k} null is not supported")), "{k}: {err}");
        let r = gaps_of(&v);
        let rejected: Vec<_> = r.gaps.iter().filter(|g| g.kind == GapKind::Rejected).collect();
        assert_eq!(rejected.len(), 1, "{k}: {:?}", r.gaps);
        assert_eq!((rejected[0].path.as_str(), &rejected[0].reason), (format!("text_config.{k}").as_str(), &err), "{k}");
        assert_eq!(rejected[0].value, Value::Null, "{k}");
    }
    // All five at once: one record each.
    let r = gaps_of(&all);
    let mut got = r.paths(GapKind::Rejected);
    got.sort();
    let mut want = keys.map(|k| format!("text_config.{k}"));
    want.sort();
    assert_eq!(got, want);
}

#[test]
fn null_keeps_its_meaning_for_the_other_two_single_value_keys() {
    // Null is the implemented value of the hidden-state source, and a missing state dtype.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    set_text(&mut v, "mtp.mtp_use_hidden_state_from_layer", Value::Null);
    ModelSpec::from_json(&v.to_string(), None).unwrap();
    assert!(gaps_of(&v).paths(GapKind::Rejected).is_empty());
    set_text(&mut v, "mamba_ssm_dtype", Value::Null);
    let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
    assert_eq!(err, "qwen4_exp config is missing mamba_ssm_dtype");
    assert_eq!(gaps_of(&v).paths(GapKind::Rejected), ["text_config.mamba_ssm_dtype"]);
}

#[test]
fn mtp_layer_types_must_name_each_mtp_layer_once() {
    // One MTP layer: two entries disagree with the count even when both are full_attention.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    set_text(&mut v, "mtp.layer_types", json!(["full_attention", "full_attention"]));
    let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
    assert!(err.starts_with("mtp.layer_types [\"full_attention\", \"full_attention\"] is not supported: each of the 1 MTP layer(s)"), "{err}");
}

#[test]
fn mtp_rope_theta_follows_the_models_own() {
    // The MTP layer's base must match wherever the model's comes from: here rope_parameters'.
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    set_text(&mut v, "rope_parameters.rope_theta", json!(1_000_000));
    let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
    assert!(err.contains("mtp.rope_theta 10000000 is not supported: the MTP layer rotates with the model's rope_theta 1000000"), "{err}");
    set_text(&mut v, "mtp.rope_theta", json!(1_000_000));
    assert!(ModelSpec::from_json(&v.to_string(), None).is_ok());
}

#[test]
fn rotary_bases_are_compared_at_the_precision_the_planner_stores() {
    // codex-review fp:20c1c31db749: 2^53 and 2^53 + 1 are one f64, so both layers would rotate with
    // the same frequencies. The next f64, 2^53 + 2, is another base.
    let base = 1u64 << 53;
    let mut v = config("configs/qwen3.8-flash-next-nvfp4.json");
    set_text(&mut v, "rope_parameters.rope_theta", json!(base));
    set_text(&mut v, "mtp.rope_theta", json!(base + 1));
    assert_eq!(ModelSpec::from_json(&v.to_string(), None).unwrap().rope_theta, base as f64);
    assert!(gaps_of(&v).paths(GapKind::Rejected).is_empty());
    set_text(&mut v, "mtp.rope_theta", json!(base + 2));
    let err = format!("{:#}", ModelSpec::from_json(&v.to_string(), None).unwrap_err());
    assert!(err.starts_with("mtp.rope_theta 9007199254740994 is not supported"), "{err}");
    assert_eq!(gaps_of(&v).paths(GapKind::Rejected), ["text_config.mtp.rope_theta"]);
}

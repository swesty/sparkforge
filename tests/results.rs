//! JSON results for `verify --json` (spec `gpu-verification`) and `generate --bench-ctx --json`
//! (spec `gpu-runtime`): the layouts, checked on the host.
use serde_json::json;
use sparkforge::estimate::Row;
use sparkforge::results::{cuda_version, median, verify_report, BenchContext, BenchReport, Env};
use sparkforge::{codegen, config::ModelSpec, plan, target::GB10};
use std::collections::BTreeSet;

const TOL: f64 = 1.0 / 64.0;

fn row(kernel: &str, err: f64, us: Option<f64>, gbs: Option<f64>) -> Row {
    Row { kernel: kernel.into(), case: "c".into(), err, us, gbs }
}

#[test]
fn verify_rows_serialize_with_the_text_outputs_pass_rule() {
    let rows = [
        row("gemv_qkv", 3.8e-3, Some(41.2), Some(240.0)),
        row("rmsnorm", 1e-4, None, None),
        row("at_tolerance", TOL, None, None),
    ];
    let r = verify_report(&rows, TOL, Env::default());
    let j = serde_json::to_value(&r).unwrap();
    assert_eq!(j["rows"][0], json!({
        "kernel": "gemv_qkv", "case": "c", "worst_error": 3.8e-3, "tolerance": TOL, "passed": true, "us": 41.2, "gbs": 240.0,
    }));
    // Untimed rows carry no time; an error equal to the tolerance fails, as `err < TOL` does.
    assert_eq!((j["rows"][1]["us"].clone(), j["rows"][1]["gbs"].clone()), (json!(null), json!(null)));
    assert_eq!(j["rows"][2]["passed"], json!(false));
    assert_eq!(j["passed"], json!(false));
    assert!(verify_report(&rows[..2], TOL, Env::default()).passed);
}

#[test]
fn a_coverage_guard_failure_is_a_failing_row_with_null_error() {
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096 });
    let g = codegen::generate(&p);
    // No check ran at all, so the guard adds a failing row for every generated kernel.
    let guard = codegen::unchecked_rows(&g, &BTreeSet::new(), |_| true);
    assert!(!guard.is_empty());
    let j = serde_json::to_value(verify_report(&guard, TOL, Env::default())).unwrap();
    let first = &j["rows"][0];
    assert_eq!(first["case"], json!("generated, but no check ran"));
    // JSON has no infinity: an infinite error is null, and the row fails.
    assert_eq!((first["worst_error"].clone(), first["passed"].clone()), (json!(null), json!(false)));
    assert_eq!(j["passed"], json!(false));
}

#[test]
fn the_bench_record_holds_every_step_the_median_and_the_printed_mean() {
    let c = BenchContext::new(4096, [4098, 4130], vec![35.4, 35.1, 36.0, 35.2], 35.5, 31.9);
    assert_eq!(c.median_ms, (35.2 + 35.4) / 2.0);
    let j = serde_json::to_value(BenchReport { contexts: vec![c], env: Env::default() }).unwrap();
    let ctx = &j["contexts"][0];
    assert_eq!(ctx["ctx"], json!(4096));
    assert_eq!(ctx["positions"], json!([4098, 4130]));
    assert_eq!(ctx["step_ms"].as_array().unwrap().len(), 4);
    assert_eq!(ctx["mean_ms"], json!(35.5));
    assert_eq!(ctx["tok_s"], json!(1e3 / 35.5));
    assert_eq!(ctx["ceiling_tok_s"], json!(31.9));
    for k in ["host", "gpu", "nvidia_driver", "cuda_driver_api", "nvrtc", "commit", "dirty"] {
        assert!(j["env"].get(k).is_some(), "env.{k}");
    }
}

#[test]
fn median_handles_odd_even_and_empty() {
    assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    assert!(median(&[]).is_nan());
}

#[test]
fn cuda_versions_read_as_major_minor() {
    assert_eq!(cuda_version(13000), "13.0");
    assert_eq!(cuda_version(12080), "12.8");
}

#[test]
fn the_host_side_environment_names_the_host_and_commit() {
    let env = Env::host_side();
    assert!(env.host.as_deref().is_some_and(|h| !h.is_empty()));
    // The tests run from a git checkout, so the commit is a full hash.
    let commit = env.commit.expect("commit");
    assert!(commit.len() == 40 && commit.chars().all(|c| c.is_ascii_hexdigit()), "{commit}");
    assert!(env.dirty.is_some());
    assert!(env.gpu.is_none() && env.nvrtc.is_none());
}

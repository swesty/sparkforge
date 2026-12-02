//! JSON results for `verify --json` (spec `gpu-verification`) and `generate --bench-ctx --json`
//! (spec `gpu-runtime`): the layouts, checked on the host.
use serde_json::json;
use sparkforge::estimate::Row;
use sparkforge::results::{cuda_version, median, verify_report, write_atomic, write_json, BenchContext, BenchReport, Check, Env};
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
    let j = serde_json::to_value(BenchReport { check: Check::Skipped, contexts: vec![c], env: Env::default() }).unwrap();
    assert_eq!(j["check"], json!({"status": "skipped"}));
    let ctx = &j["contexts"][0];
    assert_eq!(ctx["ctx"], json!(4096));
    assert_eq!(ctx["positions"], json!([4098, 4130]));
    assert_eq!(ctx["step_ms"].as_array().unwrap().len(), 4);
    assert_eq!(ctx["mean_ms"], json!(35.5));
    assert_eq!(ctx["tok_s"], json!(1e3 / 35.5));
    assert_eq!(ctx["ceiling_tok_s"], json!(31.9));
    for k in ["host", "gpu", "nvidia_driver", "cuda_driver_api", "nvrtc", "commit", "dirty", "commit_source"] {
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
fn the_host_side_environment_names_the_host_and_the_build_time_commit() {
    let env = Env::host_side();
    assert!(env.host.as_deref().is_some_and(|h| !h.is_empty()));
    assert!(env.gpu.is_none() && env.nvrtc.is_none());
    // The commit is the one `build.rs` captured, so it is fixed for this binary whatever the
    // checkout holds when it runs (codex-review fp:d29007f79d13). Built from a checkout (or with
    // a marker or override) it is a full hash with a source; from a tree exported without Git
    // metadata it is absent, and so are the dirty flag and source (codex-review fp:760456f1e176).
    match &env.commit {
        Some(commit) => {
            assert!(commit.len() == 40 && commit.chars().all(|c| c.is_ascii_hexdigit()), "{commit}");
            assert!(matches!(env.commit_source.as_deref(), Some("git" | "spark-sync" | "env")), "{:?}", env.commit_source);
        }
        None => assert!(env.dirty.is_none() && env.commit_source.is_none(), "{env:?}"),
    }
    assert_eq!(env.commit.as_deref().unwrap_or(""), env!("SPARKFORGE_COMMIT"));
}

#[test]
fn the_bench_check_is_skipped_passed_or_failed() {
    // A report from a run that failed the reference check says so, and a skipped check is not a
    // pass (codex-review fp:5affa5764072).
    assert_eq!(Check::new(0, 0.0, 0.015625, 0), Check::Skipped);
    let passed = Check::new(3, 1e-3, 0.015625, 3);
    assert!(matches!(passed, Check::Passed { positions: 3, argmax_agree: 3, .. }));
    assert_eq!(serde_json::to_value(&passed).unwrap(), json!({"status": "passed", "positions": 3, "worst_error": 1e-3, "tolerance": 0.015625, "argmax_agree": 3}));
    // At the tolerance it fails, as `generate`'s `worst < TOL` rule does.
    assert!(matches!(Check::new(3, 0.015625, 0.015625, 2), Check::Failed { .. }));
    // A NaN worst error fails and serializes as null.
    let nan = serde_json::to_value(Check::new(1, f64::NAN, 0.015625, 0)).unwrap();
    assert_eq!(nan["status"], json!("failed"));
    assert!(nan["worst_error"].is_null());
}

#[test]
fn a_failed_report_write_keeps_the_previous_report() {
    // A write that fails partway leaves the previous report byte for byte and no temporary file
    // (codex-review fp:59150419d08d); a successful one replaces it.
    let dir = std::env::temp_dir().join(format!("sparkforge-results-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("verify.json");
    std::fs::write(&path, "previous report\n").unwrap();
    let err = write_atomic(&path, b"new report that does not fit\n", |f, b| {
        use std::io::Write;
        f.write_all(&b[..5])?;
        Err(std::io::Error::other("no space left on device"))
    }).unwrap_err();
    assert!(format!("{err:#}").contains("no space left on device"), "{err:#}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "previous report\n");
    let names = |d: &std::path::Path| std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect::<Vec<_>>();
    assert_eq!(names(&dir), vec!["verify.json".to_string()]);
    write_json(&path, &json!({"passed": true})).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\n  \"passed\": true\n}\n");
    // A symlink at the destination is replaced, not written through.
    let target = dir.join("config.json");
    std::fs::write(&target, "{\"model_type\": \"llama\"}").unwrap();
    let link = dir.join("report.json");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    write_json(&link, &json!({"passed": false})).unwrap();
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "{\"model_type\": \"llama\"}");
    assert!(!std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn overlapping_report_writes_do_not_delete_each_others_files() {
    // A second write to the same destination while the first is still writing uses its own
    // temporary file, so both finish and the destination holds one complete report (codex-review
    // fp:07c8f83a5b91). The last rename wins.
    let dir = std::env::temp_dir().join(format!("sparkforge-overlap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bench.json");
    write_atomic(&path, b"outer\n", |f, b| {
        use std::io::Write;
        f.write_all(b)?;
        write_atomic(&path, b"inner\n", |f, b| f.write_all(b)).map_err(std::io::Error::other)
    }).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "outer\n");
    let names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    assert_eq!(names, vec!["bench.json".to_string()]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_refreshed_report_keeps_its_permissions_and_is_private_while_written() {
    // A 0600 report stays 0600 after a refresh, whatever the umask, and the temporary file is
    // 0600 while it is written (codex-review fp:c5d239865409). A new report is 0600.
    use std::os::unix::fs::PermissionsExt;
    let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let dir = std::env::temp_dir().join(format!("sparkforge-perms-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("verify.json");
    write_atomic(&path, b"{}\n", |f, b| {
        use std::io::Write;
        assert_eq!(f.metadata()?.permissions().mode() & 0o777, 0o600, "the temporary file is private");
        f.write_all(b)
    }).unwrap();
    assert_eq!(mode(&path), 0o600);
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    write_json(&path, &json!({"passed": true})).unwrap();
    assert_eq!(mode(&path), 0o640, "an existing report's mode carries over");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    write_json(&path, &json!({"passed": false})).unwrap();
    assert_eq!(mode(&path), 0o600);
    std::fs::remove_dir_all(&dir).unwrap();
}


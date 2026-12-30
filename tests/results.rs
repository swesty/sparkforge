//! JSON results for `verify --json` (spec `gpu-verification`) and `generate --bench-ctx --json`
//! (spec `gpu-runtime`): the layouts, checked on the host.
use serde_json::json;
use sparkforge::estimate::Row;
use sparkforge::estimate::max_err_scaled;
use sparkforge::results::{cuda_version, median, refuse_input, verify_report, write_atomic, write_json, BenchContext, BenchReport, Check, Env};
use sparkforge::{codegen, config::ModelSpec, plan, target::GB10};
use std::collections::BTreeSet;

mod common;

const TOL: f64 = 1.0 / 64.0;

fn row(kernel: &str, err: f64, us: Option<f64>, gbs: Option<f64>) -> Row {
    Row { kernel: kernel.into(), case: "c".into(), err, us, gbs, covers: vec![kernel.into()], skipped: false }
}

#[test]
fn verify_rows_serialize_with_the_text_outputs_pass_rule() {
    let rows = [
        row("gemv_qkv", 3.8e-3, Some(41.2), Some(240.0)),
        row("rmsnorm", 1e-4, None, None),
        row("at_tolerance", TOL, None, None),
    ];
    let r = verify_report(&rows, TOL, Env::default(), vec![], &Default::default());
    let j = serde_json::to_value(&r).unwrap();
    assert_eq!(j["rows"][0], json!({
        "kernel": "gemv_qkv", "case": "c", "worst_error": 3.8e-3, "tolerance": TOL, "passed": true, "stand_in": false, "behaviour_unknown": false, "skipped": false, "us": 41.2, "gbs": 240.0,
    }));
    // Untimed rows carry no time; an error equal to the tolerance fails, as `err < TOL` does.
    assert_eq!((j["rows"][1]["us"].clone(), j["rows"][1]["gbs"].clone()), (json!(null), json!(null)));
    assert_eq!(j["rows"][2]["passed"], json!(false));
    assert_eq!(j["passed"], json!(false));
    assert!(verify_report(&rows[..2], TOL, Env::default(), vec![], &Default::default()).passed);
}

#[test]
fn a_skipped_row_neither_passes_nor_fails_and_is_not_verified() {
    let rows = [row("rmsnorm", 1e-4, None, None), Row::skip("quant_fp4_rows", "skipped: needs --moe-routes <dir>".into())];
    let r = verify_report(&rows, TOL, Env::default(), vec![], &Default::default());
    let j = serde_json::to_value(&r).unwrap();
    // The skip's NaN error is null, and it does not pass, so a reader that ignores `skipped` sees a
    // failing row; the report passes, and counts it as skipped rather than verified.
    assert_eq!((j["rows"][1]["skipped"].clone(), j["rows"][1]["passed"].clone(), j["rows"][1]["worst_error"].clone()), (json!(true), json!(false), json!(null)));
    assert_eq!((r.passed, r.skipped_checks, r.verified), (true, 1, 1));
    // A failing row still fails the report beside a skip.
    assert!(!verify_report(&[rows[1].clone(), row("x", 1.0, None, None)], TOL, Env::default(), vec![], &Default::default()).passed);
}

#[test]
fn a_coverage_guard_failure_is_a_failing_row_with_null_error() {
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    let g = codegen::generate(&p);
    // No check ran at all, so the guard adds a failing row for every generated kernel.
    let guard = codegen::unchecked_rows(&g, &BTreeSet::new(), |_| true);
    assert!(!guard.is_empty());
    let j = serde_json::to_value(verify_report(&guard, TOL, Env::default(), vec![], &Default::default())).unwrap();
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
    let dir = common::dir("results");
    let path = dir.join("verify.json");
    std::fs::write(&path, "previous report\n").unwrap();
    let err = write_atomic(&path, &[], b"new report that does not fit\n", |f, b| {
        use std::io::Write;
        f.write_all(&b[..5])?;
        Err(std::io::Error::other("no space left on device"))
    }).unwrap_err();
    assert!(format!("{err:#}").contains("no space left on device"), "{err:#}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "previous report\n");
    let names = |d: &std::path::Path| std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect::<Vec<_>>();
    assert_eq!(names(&dir), vec!["verify.json".to_string()]);
    write_json(&path, &[], &json!({"passed": true})).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\n  \"passed\": true\n}\n");
    // A symlink at the destination is replaced, not written through.
    let target = dir.join("config.json");
    std::fs::write(&target, "{\"model_type\": \"llama\"}").unwrap();
    let link = dir.join("report.json");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    write_json(&link, &[], &json!({"passed": false})).unwrap();
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "{\"model_type\": \"llama\"}");
    assert!(!std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn overlapping_report_writes_do_not_delete_each_others_files() {
    // A second write to the same destination while the first is still writing uses its own
    // temporary file, so both finish and the destination holds one complete report (codex-review
    // fp:07c8f83a5b91). The last rename wins.
    let dir = common::dir("overlap");
    let path = dir.join("bench.json");
    write_atomic(&path, &[], b"outer\n", |f, b| {
        use std::io::Write;
        f.write_all(b)?;
        write_atomic(&path, &[], b"inner\n", |f, b| f.write_all(b)).map_err(std::io::Error::other)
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
    let dir = common::dir("perms");
    let path = dir.join("verify.json");
    write_atomic(&path, &[], b"{}\n", |f, b| {
        use std::io::Write;
        assert_eq!(f.metadata()?.permissions().mode() & 0o777, 0o600, "the temporary file is private");
        f.write_all(b)
    }).unwrap();
    assert_eq!(mode(&path), 0o600);
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    write_json(&path, &[], &json!({"passed": true})).unwrap();
    assert_eq!(mode(&path), 0o640, "an existing report's mode carries over");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    write_json(&path, &[], &json!({"passed": false})).unwrap();
    assert_eq!(mode(&path), 0o600);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_report_path_naming_an_input_is_refused() {
    // `verify configs/x.json --json configs/x.json` must fail before it runs, not replace the config
    // (codex-review fp:9a0be9d4c215): the same path however spelled, a symlink or hard link to an
    // input, and a file inside an input directory (the checkpoint) are refused; a new path or an
    // unrelated file is not.
    let dir = common::dir("inputs");
    let ck = dir.join("ckpt");
    std::fs::create_dir_all(&ck).unwrap();
    let config = dir.join("config.json");
    std::fs::write(&config, "{\"model_type\": \"llama\"}").unwrap();
    std::fs::write(ck.join("model.safetensors"), "weights").unwrap();
    std::fs::write(dir.join("old.json"), "{}").unwrap();
    std::os::unix::fs::symlink(&config, dir.join("link.json")).unwrap();
    std::fs::hard_link(&config, dir.join("hard.json")).unwrap();
    let inputs = [config.as_path(), ck.as_path()];
    for dest in [config.clone(), dir.join(".").join("config.json"), dir.join("ckpt/../config.json"), dir.join("link.json"), dir.join("hard.json"), ck.join("model.safetensors")] {
        let err = refuse_input(&dest, &inputs).unwrap_err();
        assert!(format!("{err:#}").contains("refusing to overwrite"), "{}: {err:#}", dest.display());
    }
    for dest in [dir.join("verify.json"), dir.join("old.json"), dir.join("missing/verify.json")] {
        refuse_input(&dest, &inputs).unwrap_or_else(|e| panic!("{}: {e:#}", dest.display()));
    }
    assert_eq!(std::fs::read_to_string(&config).unwrap(), "{\"model_type\": \"llama\"}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_report_name_at_the_file_system_limit_still_writes() {
    // The temporary name does not embed the destination's, so a 255-byte report name (the limit
    // on ext4 and APFS) writes instead of failing with ENAMETOOLONG after the run (codex-review
    // fp:db9e4a2e28d0).
    let dir = common::dir("longname");
    let path = dir.join(format!("{}.json", "r".repeat(250)));
    write_json(&path, &[], &json!({"passed": true})).unwrap();
    write_json(&path, &[], &json!({"passed": false})).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\n  \"passed\": false\n}\n");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temporary file is left");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_non_finite_logits_difference_fails_the_reference_check() {
    // `generate --check` folds each position's `max_err_scaled` into its worst error with
    // `f64::max`, which drops a NaN; the error is never NaN, because a NaN or infinite difference
    // on either side counts as infinite, so the worst error and the check fail.
    let r = [1.0, -2.0, 0.5];
    assert_eq!(max_err_scaled(&[1.0, -2.0, 0.5], &r), 0.0);
    for (gpu, r) in [([f32::NAN, -2.0, 0.5], r), ([1.0, f32::INFINITY, 0.5], r), ([1.0, -2.0, 0.5], [f64::NAN, -2.0, 0.5]), ([1.0, -2.0, 0.5], [1.0, f64::INFINITY, 0.5])] {
        let err = max_err_scaled(&gpu, &r);
        assert_eq!(err, f64::INFINITY, "{gpu:?} against {r:?}");
        let worst = [3e-3, err, 1e-3].into_iter().fold(0f64, f64::max);
        assert_eq!(worst, f64::INFINITY, "the fold keeps the failure");
        assert!(matches!(Check::new(3, worst, TOL, 3), Check::Failed { .. }));
    }
}

#[test]
fn a_report_inside_a_checkpoint_can_be_refreshed() {
    // Only the files the loader reads are inputs, so a report written into the checkpoint
    // directory does not block the same command on its next run (codex-review fp:7b04b9f7c24b);
    // the config, the index and a shard, and their aliases, are still refused.
    let dir = common::dir("ckreport");
    let ck = dir.join("ckpt");
    std::fs::create_dir_all(&ck).unwrap();
    for f in ["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors"] {
        std::fs::write(ck.join(f), f).unwrap();
    }
    let report = ck.join("run-report.json");
    for passed in [true, false] {
        refuse_input(&report, &[ck.as_path()]).unwrap();
        write_json(&report, &[ck.as_path()], &json!({ "passed": passed })).unwrap();
    }
    assert_eq!(std::fs::read_to_string(&report).unwrap(), "{\n  \"passed\": false\n}\n");
    std::os::unix::fs::symlink(ck.join("model.safetensors.index.json"), dir.join("index-link.json")).unwrap();
    for dest in [ck.join("config.json"), ck.join("model.safetensors.index.json"), ck.join("model-00001-of-00002.safetensors"), dir.join("index-link.json")] {
        assert!(refuse_input(&dest, &[ck.as_path()]).is_err(), "{}", dest.display());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_report_lands_in_the_directory_it_was_opened_in() {
    // Retargeting a symlinked report directory onto the checkpoint while the report is written
    // does not move the report there (codex-review fp:a0da895f58e1): the write stays bound to the
    // directory opened first. Pointing it at the checkpoint before the write is refused just
    // before the rename, and leaves no temporary file there. A new report is invisible until the
    // rename.
    let dir = common::dir("retarget");
    let (ck, scratch, reports) = (dir.join("ckpt"), dir.join("scratch"), dir.join("reports"));
    std::fs::create_dir_all(&ck).unwrap();
    std::fs::create_dir_all(&scratch).unwrap();
    std::fs::write(ck.join("tokenizer.json"), "weights").unwrap();
    let input = ck.join("tokenizer.json");
    std::os::unix::fs::symlink(&scratch, &reports).unwrap();
    let path = reports.join("tokenizer.json");
    write_atomic(&path, &[input.as_path()], b"{}\n", |f, b| {
        use std::io::Write;
        assert!(!path.exists(), "a new report is invisible while it is written");
        std::fs::remove_file(&reports)?;
        std::os::unix::fs::symlink(&ck, &reports)?;
        f.write_all(b)
    }).unwrap();
    assert_eq!(std::fs::read_to_string(ck.join("tokenizer.json")).unwrap(), "weights");
    assert_eq!(std::fs::read_to_string(scratch.join("tokenizer.json")).unwrap(), "{}\n");
    // `reports` now points at the checkpoint: the check through the opened directory refuses.
    let err = write_json(&path, &[input.as_path()], &json!({"passed": true})).unwrap_err();
    assert!(format!("{err:#}").contains("refusing to overwrite"), "{err:#}");
    assert_eq!(std::fs::read_to_string(ck.join("tokenizer.json")).unwrap(), "weights");
    let names: Vec<String> = std::fs::read_dir(&ck).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    assert_eq!(names, vec!["tokenizer.json".to_string()]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_report_path_naming_a_directory_is_refused() {
    // `report.json/` names a directory, so it fails and leaves an existing report.json byte for
    // byte instead of replacing it (codex-review fp:d79ab4c30f5a).
    let dir = common::dir("slash");
    let path = dir.join("report.json");
    std::fs::write(&path, "previous report\n").unwrap();
    for spelling in ["report.json/", "report.json/."] {
        let err = write_json(&dir.join(spelling), &[], &json!({"passed": true})).unwrap_err();
        assert!(format!("{err:#}").contains("names no file"), "{err:#}");
    }
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "previous report\n");
    let names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    assert_eq!(names, vec!["report.json".to_string()]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_report_cannot_replace_another_writes_temporary_file() {
    // A report named like a temporary file, in any ASCII case, is refused, so it cannot replace
    // a write in progress (codex-review fp:1915f895c39d, fp:87969b6b029b). If the temporary file
    // is replaced anyway, the write fails, leaves the previous report and keeps the replacement.
    let dir = common::dir("staged");
    for name in [".sparkforge-1-0.tmp", ".SPARKFORGE-1-0.TMP"] {
        let err = write_json(&dir.join(name), &[], &json!({"passed": true})).unwrap_err();
        assert!(format!("{err:#}").contains("reserved for temporary files"), "{err:#}");
    }
    let path = dir.join("bench.json");
    std::fs::write(&path, "previous report\n").unwrap();
    let err = write_atomic(&path, &[], b"outer\n", |f, b| {
        use std::io::Write;
        f.write_all(b)?;
        let tmp = std::fs::read_dir(&dir)?.map(|e| e.unwrap().path()).find(|p| p.file_name().unwrap().to_str().unwrap().starts_with(".sparkforge-")).unwrap();
        std::fs::write(dir.join("other"), "another writer\n")?;
        std::fs::rename(dir.join("other"), tmp)
    }).unwrap_err();
    assert!(format!("{err:#}").contains("was replaced"), "{err:#}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "previous report\n");
    let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    assert_eq!(names.len(), 2, "{names:?}");
    assert_eq!(names[1], "bench.json");
    assert_eq!(std::fs::read_to_string(dir.join(&names[0])).unwrap(), "another writer\n");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_report_cannot_add_a_file_the_loader_reads_to_a_checkpoint() {
    // A new report named like a shard or config inside the checkpoint would be read as an input
    // by the next run, so it is refused before the run and at publication, and nothing is created
    // (codex-review fp:07d05e8470a4). An ordinary report there stays refreshable.
    let ck = common::dir("newshard");
    std::fs::write(ck.join("model.safetensors"), "weights").unwrap();
    for name in ["run.safetensors", "run.safetensors.index.json"] {
        let dest = ck.join(name);
        let err = refuse_input(&dest, &[ck.as_path()]).unwrap_err();
        assert!(format!("{err:#}").contains("refusing to overwrite"), "{err:#}");
        let err = write_json(&dest, &[ck.as_path()], &json!({"passed": true})).unwrap_err();
        assert!(format!("{err:#}").contains("refusing to overwrite"), "{err:#}");
    }
    let report = ck.join("report.json");
    refuse_input(&report, &[ck.as_path()]).unwrap();
    write_json(&report, &[ck.as_path()], &json!({"passed": true})).unwrap();
    write_json(&report, &[ck.as_path()], &json!({"passed": false})).unwrap();
    let mut names: Vec<String> = std::fs::read_dir(&ck).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    assert_eq!(names, vec!["model.safetensors".to_string(), "report.json".to_string()]);
    std::fs::remove_dir_all(&ck).unwrap();
}

#[test]
fn a_destination_that_cannot_be_looked_up_is_an_error_not_a_pass() {
    // A lookup error other than "does not exist" (here ELOOP, from a symlink to itself) fails the
    // write instead of skipping the input check (codex-review fp:7b1f32abdc6f).
    let dir = common::dir("lookup");
    let path = dir.join("loop.json");
    std::os::unix::fs::symlink("loop.json", &path).unwrap();
    assert!(refuse_input(&path, &[]).is_err());
    let err = write_json(&path, &[], &json!({"passed": true})).unwrap_err();
    assert_eq!(err.root_cause().downcast_ref::<std::io::Error>().and_then(|e| e.raw_os_error()), Some(libc::ELOOP), "{err:#}");
    assert!(std::fs::symlink_metadata(&path).unwrap().file_type().is_symlink());
    let names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    assert_eq!(names, vec!["loop.json".to_string()]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_failed_write_keeps_a_staging_file_another_process_put_there() {
    // If the staging entry is replaced and the write then fails, cleanup leaves the replacement
    // and the previous report alone (codex-review fp:79fb715454e0).
    let dir = common::dir("cleanup");
    let path = dir.join("bench.json");
    std::fs::write(&path, "previous report\n").unwrap();
    let mut tmp = None;
    let err = write_atomic(&path, &[], b"new\n", |_, _| {
        let t = std::fs::read_dir(&dir)?.map(|e| e.unwrap().path()).find(|p| p.file_name().unwrap().to_str().unwrap().starts_with(".sparkforge-")).unwrap();
        std::fs::write(dir.join("other"), "another writer\n")?;
        std::fs::rename(dir.join("other"), &t)?;
        tmp = Some(t);
        Err(std::io::Error::other("no space left on device"))
    }).unwrap_err();
    assert!(format!("{err:#}").contains("no space left on device"), "{err:#}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "previous report\n");
    assert_eq!(std::fs::read_to_string(tmp.unwrap()).unwrap(), "another writer\n");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_report_name_over_the_file_system_limit_fails_and_leaves_nothing() {
    // A 256-byte name (one over the ext4 and APFS limit) fails, and the temporary file created
    // before the report's name was looked up is removed, so each retry leaves the directory as it
    // was (codex-review fp:284fed63d467).
    let dir = common::dir("overlong");
    std::fs::write(dir.join("previous.json"), "kept\n").unwrap();
    let path = dir.join(format!("{}.json", "r".repeat(251)));
    for _ in 0..2 {
        let err = write_json(&path, &[], &json!({"passed": true})).unwrap_err();
        let os = err.root_cause().downcast_ref::<std::io::Error>().and_then(|e| e.raw_os_error());
        assert_eq!(os, Some(libc::ENAMETOOLONG), "{err:#}");
    }
    let names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    assert_eq!(names, vec!["previous.json".to_string()]);
    std::fs::remove_dir_all(&dir).unwrap();
}

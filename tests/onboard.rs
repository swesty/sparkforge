//! `sparkforge onboard` finds its harness package from the binary's own location, not from the
//! build machine's source path, so a binary copied with its `harness/` runs anywhere.

use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("sparkforge-onboard-{}-{nanos}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn copy_binary(to_dir: &Path) -> PathBuf {
    std::fs::create_dir_all(to_dir).unwrap();
    let exe = to_dir.join("sparkforge");
    std::fs::copy(env!("CARGO_BIN_EXE_sparkforge"), &exe).unwrap();
    exe
}

/// Copies the harness's pyproject.toml and Python sources (not its .venv), marking the copy's
/// help text so the test can tell which package ran.
fn copy_harness(to: &Path) {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("harness");
    let pkg = to.join("src").join("sparkforge_harness");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::copy(src.join("pyproject.toml"), to.join("pyproject.toml")).unwrap();
    for e in std::fs::read_dir(src.join("src").join("sparkforge_harness")).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "py") {
            let mut text = std::fs::read_to_string(&p).unwrap();
            if p.file_name().unwrap() == "__main__.py" {
                text = text.replace("Model-onboarding harness.", "Model-onboarding harness (relocated copy).");
            }
            std::fs::write(pkg.join(p.file_name().unwrap()), text).unwrap();
        }
    }
}

fn python() -> Option<&'static str> {
    ["python3", "python"]
        .into_iter()
        .find(|py| Command::new(py).arg("--version").output().is_ok_and(|o| o.status.success()))
}

fn onboard_help(exe: &Path, py: &str) -> std::process::Output {
    Command::new(exe)
        .args(["onboard", "--help"])
        .env_remove("SPARKFORGE_HARNESS")
        .env("SPARKFORGE_PYTHON", py)
        .current_dir(exe.parent().unwrap())
        .output()
        .unwrap()
}

#[test]
fn a_relocated_binary_runs_the_harness_beside_it() {
    let Some(py) = python() else {
        eprintln!("skipped: no python3 on PATH");
        return;
    };
    let root = scratch("relocated");
    copy_harness(&root.join("harness"));
    let exe = copy_binary(&root.join("bin")); // <root>/bin/sparkforge finds <root>/harness via ../harness
    let out = onboard_help(&exe, py);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stdout: {stdout}\nstderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("sparkforge onboard") && stdout.contains("(relocated copy)"), "{stdout}");

    let flat = scratch("flat"); // <dir>/sparkforge beside <dir>/harness
    copy_harness(&flat.join("harness"));
    let out = onboard_help(&copy_binary(&flat), py);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("(relocated copy)"), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    std::fs::remove_dir_all(&root).unwrap();
    std::fs::remove_dir_all(&flat).unwrap();
}

#[test]
fn a_relocated_binary_without_its_harness_does_not_fall_back_to_the_build_tree() {
    let root = scratch("alone");
    let exe = copy_binary(&root.join("a").join("b").join("c"));
    let out = onboard_help(&exe, python().unwrap_or("python3"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "the build tree's harness ran: {}", String::from_utf8_lossy(&out.stdout));
    assert!(stderr.contains("no harness package beside") && stderr.contains("SPARKFORGE_HARNESS"), "{stderr}");
    std::fs::remove_dir_all(&root).unwrap();
}

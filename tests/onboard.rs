//! `sparkforge onboard` finds its harness package from the binary's own location, not from the
//! build machine's source path, so a binary copied with its `harness/` runs anywhere.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::{Mutex, MutexGuard};

mod common;

/// Held while this file writes a file it later executes and while it starts a process. Linux
/// refuses to execute a file that any process has open for writing (ETXTBSY), and a child forked
/// by one test inherits every descriptor open in the process at that moment, including another
/// test's half-written copy of the binary, until the child's own exec. `Command::spawn` returns
/// only after that exec, so with every write of an executable and every spawn under this lock, no
/// child can be holding such a descriptor when a test runs its copy.
static EXEC: Mutex<()> = Mutex::new(());

fn exec_lock() -> MutexGuard<'static, ()> {
    // A test that panicked while holding the lock left nothing half-done that matters here.
    EXEC.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs `cmd` to completion like `Command::output` (stdin closed, stdout and stderr captured),
/// holding [`EXEC`] only while the child starts.
fn run(cmd: &mut Command) -> std::io::Result<Output> {
    let child = {
        let _exec = exec_lock();
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?
    };
    child.wait_with_output()
}

/// Writes `contents` to `path` and makes it executable, under [`EXEC`].
fn write_exec(path: &Path, contents: &str) {
    use std::os::unix::fs::PermissionsExt;
    let _exec = exec_lock();
    std::fs::write(path, contents).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn scratch(name: &str) -> PathBuf {
    common::dir(&format!("onboard-{name}"))
}

fn copy_binary(to_dir: &Path) -> PathBuf {
    std::fs::create_dir_all(to_dir).unwrap();
    let exe = to_dir.join("sparkforge");
    let _exec = exec_lock();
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

/// An interpreter the launcher can run: Python 3.11 or later, since it passes `-P`. A `python3`
/// that merely runs isn't enough (macOS's /usr/bin/python3 is 3.9), so each candidate is asked its
/// version, and a host with none skips the tests that need one.
fn python() -> Option<&'static str> {
    ["python3", "python3.14", "python3.13", "python3.12", "python3.11", "python"].into_iter().find(|py| {
        run(Command::new(py)
            .args(["-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"])
            )
            .is_ok_and(|o| o.status.success())
    })
}

fn onboard_help(exe: &Path, py: &str) -> Output {
    run(Command::new(exe)
        .args(["onboard", "--help"])
        .env_remove("SPARKFORGE_HARNESS")
        .env("SPARKFORGE_PYTHON", py)
        .current_dir(exe.parent().unwrap())
        )
        .unwrap()
}

#[test]
fn a_relocated_binary_runs_the_harness_beside_it() {
    let Some(py) = python() else {
        eprintln!("skipped: no Python 3.11 or later on PATH");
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

#[test]
fn a_package_of_the_same_name_in_the_working_directory_does_not_run() {
    let Some(py) = python() else {
        eprintln!("skipped: no Python 3.11 or later on PATH");
        return;
    };
    let root = scratch("cwd-decoy");
    copy_harness(&root.join("harness"));
    let exe = copy_binary(&root.join("bin"));
    // A downloaded checkpoint directory that ships its own `sparkforge_harness`.
    let ckpt = root.join("checkpoint");
    std::fs::create_dir_all(ckpt.join("sparkforge_harness")).unwrap();
    std::fs::write(ckpt.join("sparkforge_harness").join("__init__.py"), "").unwrap();
    std::fs::write(ckpt.join("sparkforge_harness").join("__main__.py"), "print('DECOY RAN')\n").unwrap();
    let out = run(Command::new(&exe)
        .args(["onboard", "--help"])
        .env_remove("SPARKFORGE_HARNESS")
        .env("SPARKFORGE_PYTHON", py)
        .current_dir(&ckpt)
        )
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.contains("DECOY RAN"), "the working directory's package ran: {stdout}");
    assert!(out.status.success() && stdout.contains("(relocated copy)"), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    std::fs::remove_dir_all(&root).unwrap();
}

/// A stand-in for `uv` that prints the environment directory it was given and its arguments.
fn fake_uv(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    write_exec(&dir.join("uv"), "#!/bin/sh\necho \"env=${UV_PROJECT_ENVIRONMENT:-unset}\"\necho \"args=$*\"\n");
}

fn onboard_with_uv(exe: &Path, fake_bin: &Path, cache: &Path) -> String {
    let out = run(Command::new(exe)
        .args(["onboard", "--help"])
        .env_remove("SPARKFORGE_HARNESS")
        .env_remove("SPARKFORGE_PYTHON")
        .env_remove("UV_PROJECT_ENVIRONMENT")
        .env("PATH", format!("{}:/usr/bin:/bin", fake_bin.display()))
        .env("XDG_CACHE_HOME", cache)
        .current_dir(exe.parent().unwrap())
        )
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn a_read_only_install_keeps_its_uv_environment_in_the_users_cache() {
    use std::os::unix::fs::PermissionsExt;
    let root = scratch("read-only");
    let harness = root.join("harness");
    copy_harness(&harness);
    let exe = copy_binary(&root.join("bin"));
    fake_uv(&root.join("fake-bin"));
    let cache = root.join("cache");

    // A writable checkout: uv's own <harness>/.venv, and the lock may be refreshed.
    let stdout = onboard_with_uv(&exe, &root.join("fake-bin"), &cache);
    assert!(stdout.contains("env=unset") && !stdout.contains("--locked"), "{stdout}");
    assert!(stdout.contains("python -P -m sparkforge_harness --help"), "{stdout}");

    // The same files installed read-only (as under a root-owned /opt/sparkforge).
    for d in [harness.join("src").join("sparkforge_harness"), harness.join("src"), harness.clone()] {
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o555)).unwrap();
    }
    let probe = harness.join(".probe");
    if std::fs::write(&probe, "").is_ok() {
        std::fs::remove_file(&probe).unwrap();
        eprintln!("skipped the read-only half: this user can write a 0555 directory (root?)");
    } else {
        let stdout = onboard_with_uv(&exe, &root.join("fake-bin"), &cache);
        let env = stdout.lines().find_map(|l| l.strip_prefix("env=")).unwrap();
        assert!(Path::new(env).starts_with(cache.join("sparkforge")) && env.contains("harness-env-"), "{stdout}");
        assert!(stdout.contains("--locked") && stdout.contains("python -P -m sparkforge_harness --help"), "{stdout}");
    }

    // An empty .venv left by setup isn't an environment, and nor is one whose interpreter link is
    // dangling: the cache is still used for both.
    std::fs::set_permissions(&harness, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::create_dir(harness.join(".venv")).unwrap();
    std::fs::set_permissions(&harness, std::fs::Permissions::from_mode(0o555)).unwrap();
    let still_cached = |what: &str| {
        let stdout = onboard_with_uv(&exe, &root.join("fake-bin"), &cache);
        assert!(stdout.contains("env=") && !stdout.contains("env=unset") && stdout.contains("--locked"),
            "{what} disabled the cache fallback: {stdout}");
    };
    let read_only = std::fs::write(&probe, "").is_err();
    if !read_only {
        std::fs::remove_file(&probe).unwrap();
    }
    if read_only {
        still_cached("an empty .venv");
        std::fs::set_permissions(&harness, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::write(harness.join(".venv").join("pyvenv.cfg"), "home = /nonexistent\n").unwrap();
        std::fs::create_dir(harness.join(".venv").join("bin")).unwrap();
        std::os::unix::fs::symlink("/nonexistent/python3.12", harness.join(".venv").join("bin").join("python")).unwrap();
        std::fs::set_permissions(&harness, std::fs::Permissions::from_mode(0o555)).unwrap();
        still_cached("a .venv with a dangling interpreter");
    }
    for d in [harness.clone(), harness.join("src"), harness.join("src").join("sparkforge_harness")] {
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// A stand-in for `uv run --project <dir> ... python <args>` that runs a real interpreter the way
/// uv does: inherited PYTHONPATH entries first, then the project (where uv's site-packages would put
/// the installed harness).
fn uv_running_python(dir: &Path, py: &str) {
    let exe = run(Command::new(py).args(["-c", "import sys; print(sys.executable)"])).unwrap();
    let exe = String::from_utf8(exe.stdout).unwrap().trim().to_string();
    std::fs::create_dir_all(dir).unwrap();
    write_exec(&dir.join("uv"), &format!(
        "#!/bin/sh\nwhile [ \"$1\" != python ]; do [ \"$1\" = --project ] && proj=\"$2\"; shift; done\nshift\n\
         PYTHONPATH=\"${{PYTHONPATH:+$PYTHONPATH:}}$proj/src\" exec '{exe}' \"$@\"\n"));
}

#[test]
fn an_inherited_pythonpath_dot_does_not_let_the_working_directory_shadow_the_harness() {
    let Some(py) = python() else {
        eprintln!("skipped: no Python 3.11 or later on PATH");
        return;
    };
    let root = scratch("pythonpath-dot");
    copy_harness(&root.join("harness"));
    let exe = copy_binary(&root.join("bin"));
    uv_running_python(&root.join("fake-bin"), py);
    let ckpt = root.join("checkpoint");
    std::fs::create_dir_all(ckpt.join("sparkforge_harness")).unwrap();
    std::fs::write(ckpt.join("sparkforge_harness").join("__init__.py"), "").unwrap();
    std::fs::write(ckpt.join("sparkforge_harness").join("__main__.py"), "print('DECOY RAN')\n").unwrap();
    let out = run(Command::new(&exe)
        .args(["onboard", "--help"])
        .env_remove("SPARKFORGE_HARNESS")
        .env_remove("SPARKFORGE_PYTHON")
        .env("PYTHONPATH", ".")
        .env("PATH", format!("{}:/usr/bin:/bin", root.join("fake-bin").display()))
        .current_dir(&ckpt)
        )
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.contains("DECOY RAN"), "PYTHONPATH=. let the working directory's package run: {stdout}");
    assert!(out.status.success() && stdout.contains("(relocated copy)"), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    std::fs::remove_dir_all(&root).unwrap();
}

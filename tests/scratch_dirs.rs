//! Scratch directories from `common::dir` are removed when the test that made them ends (SHA-1373).
//! libtest runs each test on a thread of its own, so each case here makes its directories on a
//! thread it spawns and joins, as libtest does with a test.

mod common;

use std::path::PathBuf;

/// Runs `f` on a new thread, as libtest runs a test, and returns the directories it made and
/// whether it panicked.
fn on_test_thread(f: impl FnOnce() -> Vec<PathBuf> + Send + 'static) -> (Vec<PathBuf>, bool) {
    let (tx, rx) = std::sync::mpsc::channel();
    let panicked = std::thread::spawn(move || {
        let dirs = f();
        tx.send(dirs.clone()).unwrap();
        dirs
    })
    .join()
    .is_err();
    (rx.recv().unwrap(), panicked)
}

#[test]
fn a_test_that_passes_leaves_no_scratch_directory() {
    let (dirs, panicked) = on_test_thread(|| {
        let a = common::dir("scratch-pass");
        std::fs::write(a.join("f"), b"x").unwrap();
        // Nested directories and files under a scratch directory go with it.
        let b = common::dir("scratch-pass-nested");
        std::fs::create_dir_all(b.join("x/y")).unwrap();
        vec![a, b]
    });
    assert!(!panicked);
    for d in dirs {
        assert!(!d.exists(), "{} survived its test", d.display());
    }
}

#[test]
fn a_panicking_test_thread_removes_its_directories() {
    // The path is sent before the panic, since a panicking thread returns nothing.
    let (tx, rx) = std::sync::mpsc::channel();
    let r = std::thread::spawn(move || {
        let d = common::dir("scratch-panic-sent");
        std::fs::write(d.join("f"), b"x").unwrap();
        tx.send(d).unwrap();
        panic!("a failing test");
    })
    .join();
    assert!(r.is_err());
    let d = rx.recv().unwrap();
    assert!(!d.exists(), "{} survived its panicking test", d.display());
}

#[cfg(unix)]
#[test]
fn a_read_only_directory_inside_scratch_is_still_removed() {
    use std::os::unix::fs::PermissionsExt;
    let (dirs, _) = on_test_thread(|| {
        let d = common::dir("scratch-read-only");
        let sub = d.join("sub");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(sub.join("f"), b"x").unwrap();
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o500)).unwrap();
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o500)).unwrap();
        vec![d]
    });
    assert!(!dirs[0].exists(), "{} survived its test", dirs[0].display());
}

#[cfg(unix)]
#[test]
fn a_symlink_out_of_scratch_is_removed_without_touching_its_target() {
    let outside = common::dir("scratch-outside");
    std::fs::write(outside.join("keep"), b"x").unwrap();
    let target = outside.clone();
    let (dirs, _) = on_test_thread(move || {
        let d = common::dir("scratch-link");
        std::os::unix::fs::symlink(&target, d.join("out")).unwrap();
        vec![d]
    });
    assert!(!dirs[0].exists());
    assert!(outside.join("keep").exists(), "removal followed a symlink out of the scratch directory");
}

/// Set only in the child process that `the_keep_variable_keeps_scratch_directories` starts with
/// `common::KEEP_TEST_DIRS=1`, so the keep variable reaches no other test.
const CHILD: &str = "SPARKFORGE_SCRATCH_KEEP_CHILD";

#[test]
fn the_keep_variable_keeps_scratch_directories() {
    if std::env::var_os(CHILD).is_some() {
        let (dirs, _) = on_test_thread(|| vec![common::dir("scratch-keep")]);
        assert!(dirs[0].exists(), "{} was removed with {}=1", dirs[0].display(), common::KEEP_TEST_DIRS);
        std::fs::remove_dir(&dirs[0]).unwrap();
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "the_keep_variable_keeps_scratch_directories", "--test-threads=1"])
        .env(CHILD, "1")
        .env(common::KEEP_TEST_DIRS, "1")
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success() && text.contains("1 passed"), "{text}");
}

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

/// When `common::KEEP_TEST_DIRS=1` is inherited, a test that checks removal reruns itself, test
/// `name` alone, in a child of this binary without the variable, and returns true; its own run
/// then checks nothing more.
fn rerun_without_keep(name: &str) -> bool {
    if !common::keep_test_dirs() {
        return false;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--test-threads=1"])
        .env_remove(common::KEEP_TEST_DIRS)
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success() && text.contains("1 passed"), "{text}");
    true
}

#[test]
fn a_test_that_passes_leaves_no_scratch_directory() {
    if rerun_without_keep("a_test_that_passes_leaves_no_scratch_directory") {
        return;
    }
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
    if rerun_without_keep("a_panicking_test_thread_removes_its_directories") {
        return;
    }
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
    if rerun_without_keep("a_read_only_directory_inside_scratch_is_still_removed") {
        return;
    }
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
    if rerun_without_keep("a_symlink_out_of_scratch_is_removed_without_touching_its_target") {
        return;
    }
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

#[test]
fn a_worker_threads_directory_from_the_tests_owner_lasts_until_the_test_ends() {
    if rerun_without_keep("a_worker_threads_directory_from_the_tests_owner_lasts_until_the_test_ends") {
        return;
    }
    let (dirs, panicked) = on_test_thread(|| {
        let owner = common::owner();
        let d = std::thread::spawn(move || {
            let d = owner.dir("scratch-worker");
            std::fs::write(d.join("f"), b"x").unwrap();
            d
        })
        .join()
        .unwrap();
        // The worker has ended; the directory belongs to this test thread and is still here.
        assert_eq!(std::fs::read(d.join("f")).unwrap(), b"x");
        vec![d]
    });
    assert!(!panicked);
    assert!(!dirs[0].exists(), "{} survived its test", dirs[0].display());
}

#[test]
fn a_directory_that_replaced_a_scratch_directory_is_left_alone() {
    if rerun_without_keep("a_directory_that_replaced_a_scratch_directory_is_left_alone") {
        return;
    }
    let parent = common::dir("scratch-replaced-parent");
    let p = parent.clone();
    let (dirs, _) = on_test_thread(move || {
        let d = common::dir_from(|| p.join("r"));
        // Moved away rather than removed, so the replacement cannot reuse its inode number.
        std::fs::rename(&d, p.join("moved")).unwrap();
        std::fs::create_dir(&d).unwrap();
        std::fs::write(d.join("keep"), b"x").unwrap();
        vec![d]
    });
    assert!(dirs[0].join("keep").exists(), "cleanup removed a directory it did not create");
}

#[cfg(unix)]
#[test]
fn a_symlink_that_replaced_a_scratch_directory_is_not_followed() {
    use std::os::unix::fs::PermissionsExt;
    if rerun_without_keep("a_symlink_that_replaced_a_scratch_directory_is_not_followed") {
        return;
    }
    let outside = common::dir("scratch-chmod-outside");
    std::fs::create_dir(outside.join("sub")).unwrap();
    std::fs::set_permissions(outside.join("sub"), std::fs::Permissions::from_mode(0o500)).unwrap();
    std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o500)).unwrap();
    let parent = common::dir("scratch-chmod-parent");
    let (p, target) = (parent.clone(), outside.clone());
    let (dirs, _) = on_test_thread(move || {
        let d = common::dir_from(|| p.join("s"));
        std::fs::remove_dir(&d).unwrap();
        std::os::unix::fs::symlink(&target, &d).unwrap();
        // An unwritable parent makes removing the link fail, the case that used to retry with chmod.
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o500)).unwrap();
        vec![d]
    });
    let mode = |q: &std::path::Path| std::fs::metadata(q).unwrap().permissions().mode() & 0o777;
    assert_eq!((mode(&outside), mode(&outside.join("sub"))), (0o500, 0o500), "cleanup changed modes outside scratch");
    assert!(dirs[0].symlink_metadata().unwrap().file_type().is_symlink());
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o700)).unwrap();
}

#[cfg(unix)]
#[test]
fn a_directory_that_replaced_a_scratch_directory_after_a_failed_removal_is_left_alone() {
    use std::os::unix::fs::PermissionsExt;
    let parent = common::dir("scratch-retry-parent");
    let t = common::tracked_dir(|| parent.join("d"));
    let d = t.path().to_path_buf();
    // A read-only subdirectory with a file in it makes the first removal fail.
    std::fs::create_dir(d.join("sub")).unwrap();
    std::fs::write(d.join("sub/f"), b"x").unwrap();
    std::fs::set_permissions(d.join("sub"), std::fs::Permissions::from_mode(0o500)).unwrap();
    let mut replaced = false;
    t.remove(|| {
        std::fs::rename(&d, parent.join("moved")).unwrap();
        std::fs::create_dir(&d).unwrap();
        std::fs::write(d.join("keep"), b"x").unwrap();
        replaced = true;
    });
    assert!(replaced, "the first removal did not fail, so the retry was not reached");
    assert!(d.join("keep").exists(), "the retry removed a directory it did not create");
}

#[test]
fn a_cleanup_message_to_a_failing_stderr_does_not_abort_the_tests() {
    // The replacement test's cleanup writes a "left ..." message. Its stderr here is a pipe with
    // no reader, so every write fails (Rust ignores SIGPIPE).
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "a_directory_that_replaced_a_scratch_directory_is_left_alone", "--nocapture", "--test-threads=1"])
        .env_remove(common::KEEP_TEST_DIRS)
        .stderr(writer)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text.contains("1 passed"), "{:?}\n{text}", out.status);
}

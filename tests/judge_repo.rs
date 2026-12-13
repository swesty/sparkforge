//! The judge's run repository and patch application (`tasks.md` 3.1; spec `model-onboarding`,
//! "Agents hand the judge a patch against the incumbent" and "Patches may not touch the judge or
//! its inputs"). Host tests: they need `git` and no GPU.
//!
//! Each test builds a small source repository shaped like sparkforge (a loader, a kernel
//! directory, `src/verify.rs`, `src/serve.rs`, `harness/`, `knowledge/`), creates a run repository
//! from it, and writes patches the way an agent does: export a commit, edit the copy, `git diff`.
use std::ffi::OsStr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use sparkforge::judge::repo::{Candidate, Outcome, RunRepo, INCOMPLETE_DIR, INCUMBENT_REF, REPO_DIR};

fn git_exe() -> &'static OsStr {
    OsStr::new("git")
}

/// A scratch directory under the target directory, removed on drop.
struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Scratch {
        let p = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("judge-repo-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p.canonicalize().unwrap())
    }
    fn path(&self, n: &str) -> PathBuf {
        self.0.join(n)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// git in `dir` with a fixed identity and no configuration of the caller's. Every git command the
/// tests run themselves sets its own configuration this way, since one test changes this process's
/// environment while the others run.
fn git(dir: &Path, args: &[&str]) -> Vec<u8> {
    let out = Command::new(git_exe())
        .current_dir(dir)
        .args(["-c", "user.name=agent", "-c", "user.email=agent@example.invalid", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"])
        .args(args)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success(), "git {args:?} failed: {}", String::from_utf8_lossy(&out.stderr));
    out.stdout
}

fn write(root: &Path, rel: &str, content: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, content).unwrap();
}

const LOADER: &str = "pub fn kernels() -> Vec<&'static str> {\n    vec![\n        \"gemv\",\n    ]\n}\n";

/// The source repository: one commit on `main`. Returns its directory.
fn source(s: &Scratch) -> PathBuf {
    let d = s.path("source");
    std::fs::create_dir_all(&d).unwrap();
    git(&d, &["init", "--quiet", "--initial-branch=main"]);
    write(&d, "src/loader.rs", LOADER);
    write(&d, "src/kernels/gemv.cu", "// gemv\nvoid gemv() {}\n");
    write(&d, "src/verify.rs", "pub fn verify() -> bool { true }\n");
    write(&d, "src/serve.rs", "pub fn serve() {}\n");
    write(&d, "src/main.rs", "fn main() {}\n");
    write(&d, "harness/oracle.py", "print('oracle')\n");
    write(&d, "knowledge/gb10.md", "# GB10\n");
    write(&d, "tools/run.sh", "#!/bin/sh\necho run\n");
    std::fs::set_permissions(d.join("tools/run.sh"), std::fs::Permissions::from_mode(0o755)).unwrap();
    std::os::unix::fs::symlink("gb10.md", d.join("knowledge/latest.md")).unwrap();
    git(&d, &["add", "-A"]);
    git(&d, &["commit", "--quiet", "-m", "base"]);
    d
}

struct Run {
    scratch: Scratch,
    repo: RunRepo,
    n: std::cell::Cell<u32>,
}

fn run(name: &str) -> Run {
    let scratch = Scratch::new(name);
    let src = source(&scratch);
    let run_dir = scratch.path("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let repo = RunRepo::create(git_exe(), &run_dir, &src, "main").unwrap();
    Run { scratch, repo, n: std::cell::Cell::new(0) }
}

impl Run {
    /// A patch against `at`, written the way an agent writes one: a working copy of that commit,
    /// edited by `edit`, then `git diff`.
    fn patch(&self, at: &str, edit: impl FnOnce(&Path)) -> Vec<u8> {
        self.n.set(self.n.get() + 1);
        let work = self.scratch.path(&format!("agent-{}", self.n.get()));
        self.repo.export(at, &work).unwrap();
        git(&work, &["init", "--quiet", "--initial-branch=work"]);
        git(&work, &["add", "-A"]);
        git(&work, &["commit", "--quiet", "-m", "start"]);
        edit(&work);
        git(&work, &["add", "-A"]);
        git(&work, &["diff", "--cached", "--binary", "HEAD"])
    }

    fn candidate(&self, patch: &[u8], task_base: &str) -> Candidate {
        match self.repo.apply(patch, task_base).unwrap() {
            Outcome::Candidate(c) => c,
            other => panic!("expected a candidate, got {other:?}"),
        }
    }

    /// The file `rel` as committed in `commit`.
    fn show(&self, commit: &str, rel: &str) -> String {
        let out = Command::new(git_exe()).env("GIT_CONFIG_GLOBAL", "/dev/null").env("GIT_CONFIG_NOSYSTEM", "1").env("GIT_DIR", self.repo.dir()).args(["show", &format!("{commit}:{rel}")]).output().unwrap();
        assert!(out.status.success(), "{rel} isn't in {commit}");
        String::from_utf8(out.stdout).unwrap()
    }

    fn incumbent_ref(&self) -> String {
        let out = Command::new(git_exe()).env("GIT_CONFIG_GLOBAL", "/dev/null").env("GIT_CONFIG_NOSYSTEM", "1").env("GIT_DIR", self.repo.dir()).args(["rev-parse", INCUMBENT_REF]).output().unwrap();
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    }

    /// The number of exports this run's tests made for candidates (directories named `built-*`).
    fn export_dir(&self, n: &str) -> PathBuf {
        self.scratch.path(&format!("built-{n}"))
    }
}

/// The first kept patch of the spec's scenario: a loader entry and a new kernel file.
fn add_kernel(root: &Path) {
    write(root, "src/loader.rs", &LOADER.replace("\"gemv\",\n", "\"gemv\",\n        \"softcap\",\n"));
    write(root, "src/kernels/softcap.cu", "// softcap v1\nvoid softcap() {}\n");
}

#[test]
fn an_accepted_patch_becomes_a_candidate_and_keeping_it_moves_the_incumbent() {
    let r = run("accepted");
    let base = r.repo.base().to_string();
    assert_eq!(r.repo.incumbent().unwrap(), base);
    let patch = r.patch(&base, add_kernel);
    let c = r.candidate(&patch, &base);
    assert_eq!(c.parent(), base);
    let mut changed = c.changed_from_base().to_vec();
    changed.sort();
    assert_eq!(changed, ["src/kernels/softcap.cu", "src/loader.rs"]);
    // a candidate is not the incumbent until it is kept
    assert_eq!(r.repo.incumbent().unwrap(), base);
    r.repo.keep(&c).unwrap();
    assert_eq!(r.repo.incumbent().unwrap(), c.commit());
    assert_eq!(r.incumbent_ref(), c.commit());
    assert_eq!(r.repo.base(), base);
    assert!(r.show(c.commit(), "src/loader.rs").contains("softcap"));
    // a reopened repository sees the same base and incumbent
    let again = RunRepo::open(git_exe(), &r.scratch.path("run")).unwrap();
    assert_eq!((again.base(), again.incumbent().unwrap().as_str()), (base.as_str(), c.commit()));
}

#[test]
fn a_patch_editing_verify_is_rejected_unbuilt_with_its_paths() {
    let r = run("verify");
    let base = r.repo.base().to_string();
    let patch = r.patch(&base, |w| {
        write(w, "src/verify.rs", "pub fn verify() -> bool { true } // always\n");
        write(w, "src/kernels/gemv.cu", "// gemv, faster\nvoid gemv() {}\n");
    });
    let outcome = r.repo.apply(&patch, &base).unwrap();
    let Outcome::Rejected { paths } = &outcome else { panic!("expected a rejection, got {outcome:?}") };
    assert_eq!(paths.len(), 1);
    assert_eq!((paths[0].path.as_str(), paths[0].what.as_str()), ("src/verify.rs", "verify"));
    // nothing to build: no candidate exists, and the incumbent is untouched
    assert_eq!(r.repo.incumbent().unwrap(), base);
    let json = serde_json::to_value(&outcome).unwrap();
    assert_eq!(json["outcome"], "rejected");
    assert_eq!(json["paths"][0]["path"], "src/verify.rs");
}

#[test]
fn every_protected_area_is_rejected_whatever_the_patch_does_to_it() {
    let r = run("areas");
    let base = r.repo.base().to_string();
    let cases: Vec<(&str, Box<dyn Fn(&Path)>)> = vec![
        ("src/serve.rs", Box::new(|w| write(w, "src/serve.rs", "pub fn serve() { loop {} }\n"))),
        ("harness/oracle.py", Box::new(|w| std::fs::remove_file(w.join("harness/oracle.py")).unwrap())),
        ("harness/new.py", Box::new(|w| write(w, "harness/new.py", "x = 1\n"))),
        ("knowledge/gb10.md", Box::new(|w| write(w, "knowledge/gb10.md", "# GB10, edited\n"))),
        ("src/judge/repo.rs", Box::new(|w| write(w, "src/judge/repo.rs", "// a judge of the agent's own\n"))),
        ("src/candidate.rs", Box::new(|w| write(w, "src/candidate.rs", "// no sandbox\n"))),
        // a rename out of a protected path deletes the protected file
        ("src/verify.rs", Box::new(|w| std::fs::rename(w.join("src/verify.rs"), w.join("src/checks.rs")).unwrap())),
        // a mode change alone
        ("src/verify.rs", Box::new(|w| std::fs::set_permissions(w.join("src/verify.rs"), std::fs::Permissions::from_mode(0o755)).unwrap())),
        // a link changed to point elsewhere
        ("knowledge/latest.md", Box::new(|w| {
            std::fs::remove_file(w.join("knowledge/latest.md")).unwrap();
            std::os::unix::fs::symlink("../src/main.rs", w.join("knowledge/latest.md")).unwrap();
        })),
    ];
    for (path, edit) in cases {
        let patch = r.patch(&base, |w| edit(w));
        match r.repo.apply(&patch, &base).unwrap() {
            Outcome::Rejected { paths } => assert!(paths.iter().any(|p| p.path == path), "{path}: {paths:?}"),
            other => panic!("{path}: expected a rejection, got {other:?}"),
        }
    }
    assert_eq!(r.repo.incumbent().unwrap(), base);
}

#[test]
fn the_protected_check_covers_the_whole_diff_from_the_base() {
    // A base whose source already differs from a later protected state can't arise through the
    // judge, so build the case directly: keep an ordinary patch, then offer a patch that names only
    // an ordinary file. It is a candidate, and its record lists everything changed since the base.
    let r = run("cumulative");
    let base = r.repo.base().to_string();
    let first = r.candidate(&r.patch(&base, add_kernel), &base);
    r.repo.keep(&first).unwrap();
    let second = r.candidate(&r.patch(first.commit(), |w| write(w, "src/main.rs", "fn main() { run() }\n")), first.commit());
    let mut changed = second.changed_from_base().to_vec();
    changed.sort();
    assert_eq!(changed, ["src/kernels/softcap.cu", "src/loader.rs", "src/main.rs"]);
    // And a second patch that reaches a protected file is rejected on top of a kept one too.
    let bad = r.patch(first.commit(), |w| write(w, "knowledge/gb10.md", "# rewritten\n"));
    assert!(matches!(r.repo.apply(&bad, first.commit()).unwrap(), Outcome::Rejected { .. }));
}

#[test]
fn a_patch_that_doesnt_apply_is_failed() {
    let r = run("failed");
    let base = r.repo.base().to_string();
    let good = r.patch(&base, |w| write(w, "src/kernels/gemv.cu", "// gemv v2\nvoid gemv() {}\n"));
    // the same patch with its context changed, so it matches no version of the file
    let broken = String::from_utf8(good).unwrap().replace("-// gemv\n", "-// some other first line\n").into_bytes();
    let outcome = r.repo.apply(&broken, &base).unwrap();
    let Outcome::Failed { reason } = &outcome else { panic!("expected a failure, got {outcome:?}") };
    assert!(reason.contains("doesn't apply to the incumbent") && reason.contains("gemv.cu"), "{reason}");
    assert_eq!(r.repo.incumbent().unwrap(), base);
    for (patch, why) in [(&b"this is not a patch\n"[..], "doesn't apply"), (&b""[..], "doesn't apply")] {
        match r.repo.apply(patch, &base).unwrap() {
            Outcome::Failed { reason } => assert!(reason.contains(why), "{reason}"),
            other => panic!("expected a failure, got {other:?}"),
        }
    }
}

#[test]
fn a_patch_that_no_longer_applies_after_another_keep_is_stale_and_requeued() {
    let r = run("stale");
    let base = r.repo.base().to_string();
    // two tasks start from the base and edit the same lines
    let a = r.patch(&base, |w| write(w, "src/kernels/gemv.cu", "// gemv by task a\nvoid gemv() {}\n"));
    let b = r.patch(&base, |w| write(w, "src/kernels/gemv.cu", "// gemv by task b\nvoid gemv() {}\n"));
    let kept = r.candidate(&a, &base);
    r.repo.keep(&kept).unwrap();
    let outcome = r.repo.apply(&b, &base).unwrap();
    assert_eq!(outcome, Outcome::Stale { task_base: base.clone(), incumbent: kept.commit().to_string(), requeue: true });
    assert_eq!(serde_json::to_value(&outcome).unwrap()["outcome"], "stale");
    assert_eq!(r.repo.incumbent().unwrap(), kept.commit());
    // The same conflict from a task that started on the new incumbent is its own failure, not
    // staleness: nothing moved under it.
    assert!(matches!(r.repo.apply(&b, kept.commit()).unwrap(), Outcome::Failed { .. }));
    // A patch that applies to neither the old base nor the new incumbent is the patch's own fault
    // too, however far the incumbent has moved.
    let nowhere = String::from_utf8(b.clone()).unwrap().replace("-// gemv\n", "-// never there\n").into_bytes();
    assert!(matches!(r.repo.apply(&nowhere, &base).unwrap(), Outcome::Failed { .. }));
    // A patch from the old base that still applies to the new incumbent is simply a candidate.
    let c = r.patch(&base, |w| write(w, "src/main.rs", "fn main() { println!() }\n"));
    let on_top = r.candidate(&c, &base);
    assert_eq!(on_top.parent(), kept.commit());
    assert!(r.show(on_top.commit(), "src/kernels/gemv.cu").contains("task a"));
}

#[test]
fn a_second_patch_edits_a_kernel_the_first_added_and_keeps_its_loader_changes() {
    let r = run("second");
    let base = r.repo.base().to_string();
    let first = r.candidate(&r.patch(&base, add_kernel), &base);
    r.repo.keep(&first).unwrap();
    let patch = r.patch(first.commit(), |w| write(w, "src/kernels/softcap.cu", "// softcap v2\nvoid softcap() { /* faster */ }\n"));
    assert!(!String::from_utf8_lossy(&patch).contains("loader.rs"));
    let second = r.candidate(&patch, first.commit());
    assert_eq!(second.parent(), first.commit());
    let built = r.export_dir("second");
    r.repo.export(second.commit(), &built).unwrap();
    assert!(std::fs::read_to_string(built.join("src/kernels/softcap.cu")).unwrap().contains("softcap v2"));
    assert!(std::fs::read_to_string(built.join("src/loader.rs")).unwrap().contains("\"softcap\""));
    r.repo.keep(&second).unwrap();
    assert_eq!(r.repo.incumbent().unwrap(), second.commit());
}

#[test]
fn a_candidate_made_on_an_incumbent_that_moved_cant_be_kept() {
    let r = run("moved");
    let base = r.repo.base().to_string();
    let a = r.candidate(&r.patch(&base, add_kernel), &base);
    let b = r.candidate(&r.patch(&base, |w| write(w, "src/main.rs", "fn main() { other() }\n")), &base);
    r.repo.keep(&a).unwrap();
    let err = r.repo.keep(&b).unwrap_err();
    assert!(format!("{err:#}").contains("no longer"), "{err:#}");
    assert_eq!(r.repo.incumbent().unwrap(), a.commit());
    // keeping the same candidate twice changes nothing either
    assert!(r.repo.keep(&a).is_err());
    assert_eq!(r.repo.incumbent().unwrap(), a.commit());
}

#[test]
fn a_task_base_from_outside_the_run_is_refused() {
    let r = run("outside");
    let base = r.repo.base().to_string();
    let patch = r.patch(&base, add_kernel);
    // a candidate that was never kept is not a base a task can have started from
    let unkept = r.candidate(&patch, &base);
    for bad in [unkept.commit(), "main", "HEAD", &"0".repeat(40), "--output=/tmp/x", ""] {
        match r.repo.apply(&patch, bad).unwrap() {
            Outcome::Failed { reason } => assert!(reason.contains("neither this run's base commit nor a commit kept in it"), "{bad:?}: {reason}"),
            other => panic!("{bad:?}: expected a failure, got {other:?}"),
        }
    }
}

#[test]
fn a_patch_that_reaches_outside_the_tree_or_changes_nothing_is_failed() {
    let r = run("outside-tree");
    let base = r.repo.base().to_string();
    let escape = b"diff --git a/../escape.txt b/../escape.txt\nnew file mode 100644\n--- /dev/null\n+++ b/../escape.txt\n@@ -0,0 +1 @@\n+out\n";
    let dotgit = b"diff --git a/.git/config b/.git/config\nnew file mode 100644\n--- /dev/null\n+++ b/.git/config\n@@ -0,0 +1 @@\n+[core]\n";
    for patch in [&escape[..], &dotgit[..]] {
        assert!(matches!(r.repo.apply(patch, &base).unwrap(), Outcome::Failed { .. }));
    }
    assert!(!r.scratch.path("escape.txt").exists() && !r.scratch.path("run/escape.txt").exists());
    // a patch and its reverse, concatenated, apply cleanly to nothing new
    let there = r.patch(&base, |w| write(w, "src/main.rs", "fn main() {}\n// note\n"));
    let c = r.candidate(&there, &base);
    r.repo.keep(&c).unwrap();
    let back = r.patch(c.commit(), |w| write(w, "src/main.rs", "fn main() {}\n// note\n"));
    assert!(back.is_empty());
    assert!(matches!(r.repo.apply(&back, c.commit()).unwrap(), Outcome::Failed { .. }));
    // a patch that applies cleanly and leaves every file as it was
    let same = b"diff --git a/src/serve.rs b/src/serve.rs\n--- a/src/serve.rs\n+++ b/src/serve.rs\n@@ -1 +1 @@\n-pub fn serve() {}\n+pub fn serve() {}\n";
    match r.repo.apply(same, c.commit()).unwrap() {
        Outcome::Failed { reason } => assert_eq!(reason, "the patch changes nothing"),
        other => panic!("expected a failure, got {other:?}"),
    }
}

#[test]
fn a_patch_that_adds_a_submodule_is_rejected() {
    let r = run("submodule");
    let base = r.repo.base().to_string();
    let id = "1234567890123456789012345678901234567890";
    let patch = format!("diff --git a/vendor/dep b/vendor/dep\nnew file mode 160000\nindex 0000000..{id}\n--- /dev/null\n+++ b/vendor/dep\n@@ -0,0 +1 @@\n+Subproject commit {id}\n");
    match r.repo.apply(patch.as_bytes(), &base).unwrap() {
        Outcome::Rejected { paths } => assert_eq!((paths[0].path.as_str(), paths[0].what.as_str()), ("vendor/dep", "a submodule")),
        other => panic!("expected a rejection, got {other:?}"),
    }
}

#[test]
fn an_export_is_the_committed_tree_byte_for_byte_as_fresh_files() {
    use std::os::unix::fs::MetadataExt;
    let r = run("export");
    let base = r.repo.base().to_string();
    // An attribute file that would rewrite or drop files in `git archive` or a checkout must not
    // change what the candidate container gets.
    let patch = r.patch(&base, |w| {
        write(w, ".gitattributes", "src/main.rs export-ignore\n*.cu text eol=crlf\n");
        write(w, "src/kernels/gemv.cu", "// gemv v2\nvoid gemv() {}\n");
    });
    let c = r.candidate(&patch, &base);
    let out = r.export_dir("export");
    r.repo.export(c.commit(), &out).unwrap();
    assert_eq!(std::fs::read(out.join("src/kernels/gemv.cu")).unwrap(), b"// gemv v2\nvoid gemv() {}\n");
    assert!(out.join("src/main.rs").is_file());
    assert_eq!(std::fs::metadata(out.join("tools/run.sh")).unwrap().mode() & 0o777, 0o755);
    assert_eq!(std::fs::metadata(out.join("src/loader.rs")).unwrap().mode() & 0o777, 0o644);
    assert_eq!(std::fs::read_link(out.join("knowledge/latest.md")).unwrap(), Path::new("gb10.md"));
    assert_eq!(std::fs::metadata(out.join("src/loader.rs")).unwrap().nlink(), 1);
    assert!(!out.join(".git").exists());
    // an existing destination is refused and left alone
    let err = r.repo.export(c.commit(), &out).unwrap_err();
    assert!(format!("{err:#}").contains("must not exist"), "{err:#}");
    assert!(out.join("src/loader.rs").is_file());
    assert!(r.repo.export("main", &r.export_dir("by-name")).is_err());
}

#[test]
fn the_run_repository_is_owner_only_and_made_once() {
    let r = run("owner");
    let dir = r.scratch.path("run").join(REPO_DIR);
    assert_eq!(r.repo.dir(), dir);
    assert_eq!(std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
    let again = RunRepo::create(git_exe(), &r.scratch.path("run"), &r.scratch.path("source"), "main");
    assert!(format!("{:#}", again.err().unwrap()).contains("must not exist"));
    // the first repository is intact
    assert_eq!(RunRepo::open(git_exe(), &r.scratch.path("run")).unwrap().base(), r.repo.base());
    // a base that isn't a commit leaves no half-made repository behind
    let other = r.scratch.path("run2");
    std::fs::create_dir_all(&other).unwrap();
    assert!(RunRepo::create(git_exe(), &other, &r.scratch.path("source"), "no-such-branch").is_err());
    assert!(!other.join(REPO_DIR).exists());
}

#[test]
fn the_base_can_be_any_commit_of_the_source_not_only_a_branch_tip() {
    let s = Scratch::new("anycommit");
    let src = source(&s);
    let first = String::from_utf8(git(&src, &["rev-parse", "HEAD"])).unwrap().trim().to_string();
    write(&src, "src/later.rs", "// later\n");
    git(&src, &["add", "-A"]);
    git(&src, &["commit", "--quiet", "-m", "later"]);
    let run_dir = s.path("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let repo = RunRepo::create(git_exe(), &run_dir, &src, &first).unwrap();
    assert_eq!(repo.base(), first);
    let out = s.path("built");
    repo.export(repo.base(), &out).unwrap();
    assert!(!out.join("src/later.rs").exists() && out.join("src/loader.rs").is_file());
}

#[test]
fn the_callers_git_configuration_and_hooks_dont_reach_the_judge() {
    // A global configuration git can't parse: any git command that reads it fails at once. (Its
    // hooks directory and identity are there for a git lenient enough to read past the error.)
    let s = Scratch::new("config");
    let src = source(&s);
    let home = s.path("home");
    std::fs::create_dir_all(home.join("hooks")).unwrap();
    write(&home, "hooks/reference-transaction", "#!/bin/sh\nexit 1\n");
    std::fs::set_permissions(home.join("hooks/reference-transaction"), std::fs::Permissions::from_mode(0o755)).unwrap();
    write(&home, ".gitconfig", &format!("[core]\n\thooksPath = {}\n[user]\n\tname = Someone Else\n\temail = someone@example.invalid\n[broken\n", home.join("hooks").display()));
    let direct = Command::new(git_exe()).current_dir(&src).env("GIT_CONFIG_GLOBAL", home.join(".gitconfig")).args(["status"]).output().unwrap();
    assert!(!direct.status.success(), "the planted configuration should stop a git that reads it");
    let run_dir = s.path("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    // The test process's environment is what the judge inherits.
    let saved: Vec<(&str, Option<std::ffi::OsString>)> = ["HOME", "GIT_CONFIG_GLOBAL", "XDG_CONFIG_HOME"].iter().map(|k| (*k, std::env::var_os(k))).collect();
    std::env::set_var("HOME", &home);
    std::env::set_var("GIT_CONFIG_GLOBAL", home.join(".gitconfig"));
    std::env::set_var("XDG_CONFIG_HOME", &home);
    let result = std::panic::catch_unwind(|| {
        let repo = RunRepo::create(git_exe(), &run_dir, &src, "main").unwrap();
        let work = s.path("work");
        repo.export(repo.base(), &work).unwrap();
        write(&work, "src/main.rs", "fn main() { changed() }\n");
        let patch = b"diff --git a/src/main.rs b/src/main.rs\n--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1 +1 @@\n-fn main() {}\n+fn main() { changed() }\n";
        let Outcome::Candidate(c) = repo.apply(patch, repo.base()).unwrap() else { panic!("expected a candidate") };
        repo.keep(&c).unwrap();
        let who = Command::new(git_exe()).env("GIT_CONFIG_GLOBAL", "/dev/null").env("GIT_CONFIG_NOSYSTEM", "1").env("GIT_DIR", repo.dir()).args(["log", "-1", "--format=%an <%ae> / %cn", c.commit()]).output().unwrap();
        String::from_utf8(who.stdout).unwrap().trim().to_string()
    });
    for (k, v) in saved {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
    assert_eq!(result.unwrap(), "sparkforge judge <judge@sparkforge.invalid> / sparkforge judge");
}

fn head(dir: &Path) -> String {
    String::from_utf8(git(dir, &["rev-parse", "HEAD"])).unwrap().trim().to_string()
}

/// Review finding fp:8912e7c731d6. git holds `TOOLS` (a link) and `tools/run.sh` as different
/// paths; a file system that ignores case doesn't. Whichever this host has, nothing may be
/// written where the link points.
#[test]
fn an_export_never_writes_through_a_link_that_shares_a_directorys_name() {
    let s = Scratch::new("caselink");
    let src = source(&s);
    let outside = s.path("outside");
    std::fs::create_dir_all(&outside).unwrap();
    // Added to the index directly: a working tree on a case-insensitive file system can't hold both.
    let target = Command::new(git_exe()).current_dir(&src).env("GIT_CONFIG_GLOBAL", "/dev/null").env("GIT_CONFIG_NOSYSTEM", "1").args(["hash-object", "-w", "--stdin"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    {
        use std::io::Write;
        target.stdin.as_ref().unwrap().write_all(outside.as_os_str().as_encoded_bytes()).unwrap();
    }
    let out = target.wait_with_output().unwrap();
    assert!(out.status.success());
    let blob = String::from_utf8(out.stdout).unwrap().trim().to_string();
    git(&src, &["-c", "core.ignorecase=false", "update-index", "--add", "--cacheinfo", &format!("120000,{blob},TOOLS")]);
    let tree = String::from_utf8(git(&src, &["write-tree"])).unwrap().trim().to_string();
    let listing = String::from_utf8(git(&src, &["ls-tree", "-r", "--name-only", &tree])).unwrap();
    assert!(listing.lines().any(|l| l == "TOOLS") && listing.lines().any(|l| l == "tools/run.sh"), "{listing}");
    let commit = String::from_utf8(git(&src, &["commit-tree", &tree, "-p", "HEAD", "-m", "link"])).unwrap().trim().to_string();
    let run_dir = s.path("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let repo = RunRepo::create(git_exe(), &run_dir, &src, &commit).unwrap();
    let dest = s.path("built");
    let exported = repo.export(repo.base(), &dest);
    assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0, "the export wrote through the link");
    match exported {
        // a file system that tells the two names apart
        Ok(()) => assert!(std::fs::symlink_metadata(dest.join("tools")).unwrap().is_dir() && dest.join("tools/run.sh").is_file()),
        Err(e) => {
            assert!(format!("{e:#}").contains("names both a directory and another entry"), "{e:#}");
            assert!(!dest.exists(), "a failed export leaves no directory");
        }
    }
}

/// Review finding fp:96967f30d611: git failing to store the result is the judge's fault, not the
/// patch's, so `apply` returns an error and no outcome.
#[test]
fn a_git_storage_failure_is_an_error_and_not_a_failed_patch() {
    let r = run("storage");
    let base = r.repo.base().to_string();
    let patch = r.patch(&base, |w| write(w, "src/kernels/gemv.cu", "// gemv v2\nvoid gemv() {}\n"));
    let objects = r.repo.dir().join("objects");
    let mut dirs = vec![objects.clone()];
    dirs.extend(std::fs::read_dir(&objects).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()));
    let set = |mode: u32| dirs.iter().for_each(|d| std::fs::set_permissions(d, std::fs::Permissions::from_mode(mode)).unwrap());
    set(0o500);
    if std::fs::write(objects.join("probe"), b"").is_ok() {
        // root writes anywhere, so there is no storage failure to make
        std::fs::remove_file(objects.join("probe")).unwrap();
        set(0o700);
        return;
    }
    let got = r.repo.apply(&patch, &base);
    set(0o700);
    let err = got.expect_err("a storage failure must not be reported as a patch outcome");
    assert!(format!("{err:#}").contains("on a patch its check accepted"), "{err:#}");
    assert_eq!(r.incumbent_ref(), base);
    // the same patch is a candidate once git can write
    r.candidate(&patch, &base);
}

/// Review finding fp:14b2c7954b57: a creation that was killed leaves only the unfinished
/// directory, and the next creation in the same run directory succeeds.
#[test]
fn an_unfinished_creation_doesnt_block_the_next_one() {
    let s = Scratch::new("unfinished");
    let src = source(&s);
    let run_dir = s.path("run");
    // what a kill between the two references leaves: a repository with a base and no incumbent
    let left = run_dir.join(INCOMPLETE_DIR);
    std::fs::create_dir_all(&left).unwrap();
    git(&left, &["init", "--quiet", "--bare"]);
    git(&left, &["fetch", "--quiet", src.to_str().unwrap(), "main"]);
    git(&left, &["update-ref", "refs/judge/base", "FETCH_HEAD"]);
    assert!(RunRepo::open(git_exe(), &run_dir).is_err(), "nothing to open before a creation finishes");
    let repo = RunRepo::create(git_exe(), &run_dir, &src, "main").unwrap();
    assert!(!left.exists());
    assert_eq!(repo.dir(), run_dir.canonicalize().unwrap().join(REPO_DIR));
    assert_eq!(RunRepo::open(git_exe(), &run_dir).unwrap().incumbent().unwrap(), head(&src));
    // a failed creation leaves neither directory
    let other = s.path("run2");
    std::fs::create_dir_all(&other).unwrap();
    assert!(RunRepo::create(git_exe(), &other, &src, "no-such-branch").is_err());
    assert_eq!(std::fs::read_dir(&other).unwrap().count(), 0);
}

/// Review finding fp:7b0eebc04d9e: the fetch brings the base's history along, and `export`
/// writes none of it.
#[test]
fn export_refuses_a_commit_from_before_the_run() {
    let s = Scratch::new("ancestor");
    let src = source(&s);
    let first = head(&src);
    write(&src, "src/later.rs", "// later\n");
    git(&src, &["add", "-A"]);
    git(&src, &["commit", "--quiet", "-m", "later"]);
    let run_dir = s.path("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let repo = RunRepo::create(git_exe(), &run_dir, &src, "main").unwrap();
    let r = Run { scratch: s, repo, n: std::cell::Cell::new(0) };
    let base = r.repo.base().to_string();
    let old = r.export_dir("old");
    let err = r.repo.export(&first, &old).unwrap_err();
    assert!(format!("{err:#}").contains("neither this run's base"), "{err:#}");
    assert!(!old.exists());
    // the base, a candidate, a kept commit and a candidate made on a kept commit all export
    r.repo.export(&base, &r.export_dir("base")).unwrap();
    let c = r.candidate(&r.patch(&base, add_kernel), &base);
    r.repo.export(c.commit(), &r.export_dir("candidate")).unwrap();
    r.repo.keep(&c).unwrap();
    r.repo.export(c.commit(), &r.export_dir("kept")).unwrap();
    let d = r.candidate(&r.patch(c.commit(), |w| write(w, "src/main.rs", "fn main() { run() }\n")), c.commit());
    r.repo.export(d.commit(), &r.export_dir("second")).unwrap();
    assert!(r.export_dir("second").join("src/kernels/softcap.cu").is_file());
}

/// Review finding fp:2ad37fd69336: a base that `export` couldn't write is refused when the run is
/// created, by path, instead of at the first export.
#[test]
fn a_base_holding_a_submodule_is_refused_at_creation() {
    let s = Scratch::new("basesub");
    let src = source(&s);
    git(&src, &["update-index", "--add", "--cacheinfo", "160000,1234567890123456789012345678901234567890,vendor/dep"]);
    let tree = String::from_utf8(git(&src, &["write-tree"])).unwrap().trim().to_string();
    let commit = String::from_utf8(git(&src, &["commit-tree", &tree, "-p", "HEAD", "-m", "submodule"])).unwrap().trim().to_string();
    let run_dir = s.path("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let err = RunRepo::create(git_exe(), &run_dir, &src, &commit).err().unwrap();
    assert!(format!("{err:#}").contains("vendor/dep is a submodule"), "{err:#}");
    assert_eq!(std::fs::read_dir(&run_dir).unwrap().count(), 0);
}

/// Review finding fp:e37b7bb442de: a `git apply --check` that a signal killed said nothing about
/// the patch, so `apply` returns an error, even where the task's own base would take the patch.
#[test]
fn a_killed_check_is_an_error_and_not_a_patch_outcome() {
    let r = run("killed");
    let base = r.repo.base().to_string();
    let a = r.candidate(&r.patch(&base, |w| write(w, "src/main.rs", "fn main() { run() }\n")), &base);
    r.repo.keep(&a).unwrap();
    // applies to the base and not to the incumbent: stale, when git answers
    let patch = r.patch(&base, |w| write(w, "src/main.rs", "fn main() { other() }\n"));
    let fake = r.scratch.path("git-killed-on-check");
    std::fs::write(&fake, "#!/bin/sh\nfor a in \"$@\"; do if [ \"$a\" = --check ]; then kill -KILL $$; fi; done\nexec git \"$@\"\n").unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let broken = RunRepo::open(fake.as_os_str(), &r.scratch.path("run")).unwrap();
    let err = broken.apply(&patch, &base).expect_err("a killed check must not become a patch outcome");
    assert!(format!("{err:#}").contains("was killed"), "{err:#}");
    assert!(matches!(r.repo.apply(&patch, &base).unwrap(), Outcome::Stale { requeue: true, .. }));
}

/// Review finding fp:af78c02798b3: a patch that changes nothing where it was written is failed,
/// not requeued, when a later keep stops it applying.
#[test]
fn a_patch_that_changed_nothing_on_its_base_is_failed_after_another_keep() {
    let r = run("noopstale");
    let base = r.repo.base().to_string();
    let a = r.candidate(&r.patch(&base, |w| write(w, "src/main.rs", "fn main() { println!() }\n")), &base);
    r.repo.keep(&a).unwrap();
    let same = b"diff --git a/src/main.rs b/src/main.rs\n--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1 +1 @@\n-fn main() {}\n+fn main() {}\n";
    match r.repo.apply(same, &base).unwrap() {
        Outcome::Failed { reason } => assert_eq!(reason, "the patch changes nothing"),
        other => panic!("expected a failed patch, got {other:?}"),
    }
}

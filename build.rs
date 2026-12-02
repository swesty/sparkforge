//! Records the source revision this binary is built from, so `verify --json` and the decode bench
//! report the code that ran rather than whatever the checkout holds when the binary runs.
//!
//! The revision comes from, in order: `SPARKFORGE_SOURCE_COMMIT` (and `SPARKFORGE_SOURCE_DIRTY`,
//! `1` or `0`) when set; `git` when a checkout tracks this package; the `.sparkforge-owner` marker that
//! sparkforge-probes `tools/spark-sync.sh` writes into the rsync copies built on spark-5, which
//! have no `.git`. With none of these, the commit and dirty flag are empty and report as null.
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    println!("cargo:rerun-if-env-changed=SPARKFORGE_SOURCE_COMMIT");
    println!("cargo:rerun-if-env-changed=SPARKFORGE_SOURCE_DIRTY");
    // Only paths that exist: Cargo treats a missing watched path as changed, which would rerun this
    // script on every build. So a marker added later, with no other change, is not noticed until
    // the sources or Git state change; spark-sync.sh writes it before each build.
    let watch = |p: &Path| if p.exists() { println!("cargo:rerun-if-changed={}", p.display()) };
    // What the dirty flag describes (the sources compiled in), and the marker.
    for p in ["build.rs", "Cargo.toml", "Cargo.lock", "src", ".sparkforge-owner"] {
        watch(&dir.join(p));
    }
    let git = |args: &[&str]| {
        Command::new("git").arg("-C").arg(&dir).args(args).output().ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    // Git describes this package only if it tracks the package's Cargo.toml. A copy placed inside
    // some other checkout (untracked there) would otherwise report that checkout's revision.
    let tracked = git(&["ls-files", "--error-unmatch", "Cargo.toml"]).is_some();
    // Git's own state, so a commit, a checkout or staging reruns this script.
    if tracked {
        for p in ["HEAD", "index", "packed-refs", "refs/heads"] {
            if let Some(path) = git(&["rev-parse", "--git-path", p]) {
                let path = Path::new(&path);
                watch(&if path.is_absolute() { path.to_path_buf() } else { dir.join(path) });
            }
        }
    }
    let (commit, dirty, source) = if let Ok(commit) = std::env::var("SPARKFORGE_SOURCE_COMMIT") {
        let dirty = std::env::var("SPARKFORGE_SOURCE_DIRTY").ok().map(|d| d == "1" || d == "true");
        (Some(commit), dirty, "env")
    } else if let Some(commit) = git(&["rev-parse", "HEAD"]).filter(|_| tracked) {
        (Some(commit), git(&["status", "--porcelain", "--untracked-files=no"]).map(|s| !s.is_empty()), "git")
    } else if let Ok(marker) = std::fs::read_to_string(dir.join(".sparkforge-owner")) {
        let field = |k: &str| marker.lines().find_map(|l| l.strip_prefix(k)).map(|v| v.trim().to_string());
        let dirty = field("dirty_files:").and_then(|n| n.parse::<u64>().ok()).map(|n| n > 0);
        (field("commit:"), dirty, "spark-sync")
    } else {
        (None, None, "none")
    };
    println!("cargo:rustc-env=SPARKFORGE_COMMIT={}", commit.unwrap_or_default());
    println!("cargo:rustc-env=SPARKFORGE_DIRTY={}", match dirty { Some(true) => "1", Some(false) => "0", None => "" });
    println!("cargo:rustc-env=SPARKFORGE_SOURCE={source}");
}

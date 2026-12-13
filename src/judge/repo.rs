//! The judge's run repository and patch application (spec `model-onboarding`, "Agents hand the
//! judge a patch against the incumbent" and "Patches may not touch the judge or its inputs";
//! `tasks.md` 3.1).
//!
//! A run has one bare git repository, `<run>/repo.git`, that only the judge writes. It holds the
//! run's base commit ([`BASE_REF`]) and one commit per kept patch; the newest of those is the
//! incumbent ([`INCUMBENT_REF`]). Nothing here has a working tree: a patch is applied to a
//! temporary index read from the incumbent's tree, so no checkout exists that an agent or an
//! earlier attempt could have left a file in.
//!
//! [`RunRepo::apply`] sorts a patch into one of four [`Outcome`]s, in this order:
//!
//! 1. It doesn't apply to the incumbent. If the incumbent has moved since the task's base and the
//!    patch applies to that base and changes it, it is **stale** and the task goes back on the list; otherwise it
//!    **failed**. A patch that applies and changes nothing also failed.
//! 2. It applies, and the paths that differ between the *base commit* and the resulting tree
//!    include a protected one ([`PROTECTED`]): **rejected**, with those paths. The diff is taken
//!    from the base, not from the incumbent, so a series of kept patches can't edit a protected
//!    file either. A path that becomes a submodule is rejected too.
//! 3. Otherwise it is a **candidate**: a commit on top of the incumbent, referenced by nothing.
//!
//! Only a candidate can be kept ([`RunRepo::keep`]), and [`RunRepo::export`] writes only the base,
//! a kept commit or a candidate, so a rejected, stale or failed patch is never built. `keep` moves
//! the incumbent only if it is still the commit the candidate was made on.
//!
//! The repository is built under another name ([`INCOMPLETE_DIR`]) and renamed to `repo.git` once
//! both references exist, so a creation that was killed leaves nothing `open` or a second
//! `create` would trip over. One judge creates a run's repository (the run lock, `tasks.md` 3.2).
//! A base commit holding anything `export` can't write (a submodule) is refused at creation.
//!
//! git runs as a subprocess with an environment made here: no system or user configuration, no
//! hooks, no prompt, a fixed identity. The patch reaches `git apply` on standard input and is
//! applied to the index only (`--cached`), where git refuses paths outside the tree and under
//! `.git`.
//!
//! Protected paths are the ones the spec names. Other files are open to a patch on purpose,
//! `src/main.rs` included: what runs inside the candidate container can only reject a candidate
//! (spec "Checks inside the candidate container can only reject"), and every keep rests on the
//! judge's own measurements from outside it.
use std::ffi::{OsStr, OsString};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;

pub const BASE_REF: &str = "refs/judge/base";
pub const INCUMBENT_REF: &str = "refs/judge/incumbent";

/// The repository's directory inside the run directory.
pub const REPO_DIR: &str = "repo.git";

/// Where [`RunRepo::create`] builds the repository before renaming it to [`REPO_DIR`].
pub const INCOMPLETE_DIR: &str = "repo.git.incomplete";

/// The largest patch the judge reads.
pub const MAX_PATCH_BYTES: usize = 64 << 20;

/// What a patch may not touch, as (path, what it is). A path ending in `/` covers everything under
/// that directory; any other names one file. The oracle's outputs are not in the tree at all (the
/// judge never passes them to a candidate); its code is under `harness/`.
pub const PROTECTED: &[(&str, &str)] = &[
    ("src/judge/", "the judge"),
    ("src/candidate.rs", "the judge's candidate container"),
    ("src/verify.rs", "verify"),
    ("src/serve.rs", "the step protocol"),
    ("harness/", "the harness and the oracle's code"),
    ("knowledge/", "the knowledge pack"),
];

/// What `path` is, if a patch may not touch it.
pub fn protected(path: &[u8]) -> Option<&'static str> {
    PROTECTED.iter().find_map(|(p, what)| {
        let hit = if p.ends_with('/') { path.starts_with(p.as_bytes()) } else { path == p.as_bytes() };
        hit.then_some(*what)
    })
}

/// One path a patch was rejected for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RejectedPath {
    /// The path, with any byte that isn't UTF-8 replaced.
    pub path: String,
    /// What the path is: "verify", "the harness and the oracle's code", "a submodule", ...
    pub what: String,
}

/// A patch that applied to the incumbent and touches nothing protected. Made only by
/// [`RunRepo::apply`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Candidate {
    commit: String,
    tree: String,
    parent: String,
    changed: Vec<String>,
}

impl Candidate {
    /// The candidate's commit: the incumbent it was made on, plus the patch.
    pub fn commit(&self) -> &str {
        &self.commit
    }
    pub fn tree(&self) -> &str {
        &self.tree
    }
    /// The incumbent the patch was applied to.
    pub fn parent(&self) -> &str {
        &self.parent
    }
    /// Every path that differs between the run's base commit and this candidate.
    pub fn changed_from_base(&self) -> &[String] {
        &self.changed
    }
}

/// What became of a patch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum Outcome {
    Candidate(Candidate),
    /// The cumulative diff from the base touches these; nothing is built.
    Rejected { paths: Vec<RejectedPath> },
    /// Another patch was kept after the task started and this one no longer applies; nothing is
    /// built and the task goes back on the list.
    Stale { task_base: String, incumbent: String, requeue: bool },
    /// The patch doesn't apply for any other reason; nothing is built.
    Failed { reason: String },
}

/// A run's repository.
pub struct RunRepo {
    git: OsString,
    dir: PathBuf,
    base: String,
}

static SCRATCH: AtomicU64 = AtomicU64::new(0);

fn is_object_id(s: &str) -> bool {
    matches!(s.len(), 40 | 64) && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn lossy(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// The last lines of what git wrote to standard error, shortened for a record.
fn stderr_tail(out: &Output) -> String {
    let text = String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let tail = lines[lines.len().saturating_sub(4)..].join("; ");
    tail.chars().take(600).collect()
}

impl RunRepo {
    fn command(git: &OsStr, dir: &Path) -> Command {
        let mut c = Command::new(git);
        c.env_clear();
        if let Some(path) = std::env::var_os("PATH") {
            c.env("PATH", path);
        }
        // No configuration but the repository's own, which only this code writes.
        c.env("GIT_DIR", dir)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_ATTR_NOSYSTEM", "1")
            .env("GIT_TERMINAL_PROMPT", "0")
            .env("HOME", dir)
            .env("LC_ALL", "C")
            .env("GIT_AUTHOR_NAME", "sparkforge judge")
            .env("GIT_AUTHOR_EMAIL", "judge@sparkforge.invalid")
            .env("GIT_COMMITTER_NAME", "sparkforge judge")
            .env("GIT_COMMITTER_EMAIL", "judge@sparkforge.invalid")
            .args(["-c", "core.hooksPath=/dev/null", "-c", "core.attributesFile=/dev/null", "-c", "gc.auto=0"])
            .stdin(Stdio::null());
        c
    }

    fn git(&self) -> Command {
        Self::command(&self.git, &self.dir)
    }

    /// Runs a git command that must succeed and returns its standard output.
    fn output(mut c: Command, what: &str) -> Result<Vec<u8>> {
        let out = c.output().with_context(|| format!("running {what}"))?;
        ensure!(out.status.success(), "{what} failed ({}): {}", out.status, stderr_tail(&out));
        Ok(out.stdout)
    }

    fn line(c: Command, what: &str) -> Result<String> {
        Ok(String::from_utf8(Self::output(c, what)?).with_context(|| format!("{what} printed bytes that aren't UTF-8"))?.trim().to_string())
    }

    fn rev_parse(&self, spec: &str) -> Result<String> {
        let mut c = self.git();
        c.args(["rev-parse", "--verify", "--quiet", "--end-of-options", spec]);
        let id = Self::line(c, &format!("git rev-parse {spec}"))?;
        ensure!(is_object_id(&id), "git rev-parse {spec} printed {id:?}, not an object id");
        Ok(id)
    }

    /// Creates `<run_dir>/repo.git` (which must not exist) holding the commit `rev` of the
    /// repository at `source`, as both the base and the incumbent. The directory is owner-only.
    /// It appears under that name only when complete; see the module documentation.
    pub fn create(git: &OsStr, run_dir: &Path, source: &Path, rev: &str) -> Result<RunRepo> {
        let run_dir = run_dir.canonicalize().with_context(|| format!("resolving the run directory {}", run_dir.display()))?;
        let source = source.canonicalize().with_context(|| format!("resolving the source repository {}", source.display()))?;
        let dir = run_dir.join(REPO_DIR);
        ensure!(std::fs::symlink_metadata(&dir).is_err(), "the run repository {} already exists (it must not exist yet)", dir.display());
        let making = run_dir.join(INCOMPLETE_DIR);
        if std::fs::symlink_metadata(&making).is_ok() {
            // what a creation that was killed left
            std::fs::remove_dir_all(&making).with_context(|| format!("removing the unfinished run repository {}", making.display()))?;
        }
        std::fs::DirBuilder::new().mode(0o700).create(&making).with_context(|| format!("creating {}", making.display()))?;
        let made = (|| -> Result<String> {
            let mut c = Self::command(git, &making);
            c.args(["init", "--quiet", "--bare", "--initial-branch=judge"]).arg(&making);
            Self::output(c, "git init")?;
            // The base may be any commit of the source, not only a branch tip: resolve it there, then
            // fetch that one object id.
            let mut c = Self::command(git, &making);
            c.env_remove("GIT_DIR").current_dir(&source).args(["rev-parse", "--verify", "--quiet", "--end-of-options"]).arg(format!("{rev}^{{commit}}"));
            let id = Self::line(c, &format!("git rev-parse {rev} in {}", source.display())).with_context(|| format!("{rev:?} doesn't name a commit in {}", source.display()))?;
            ensure!(is_object_id(&id), "git rev-parse printed {id:?}, not an object id");
            let mut c = Self::command(git, &making);
            c.args(["-c", "uploadpack.allowAnySHA1InWant=true", "fetch", "--quiet", "--no-tags", "--no-write-fetch-head", "--end-of-options"]).arg(&source).arg(&id);
            Self::output(c, "git fetch of the base commit")?;
            let unfinished = RunRepo { git: git.to_os_string(), dir: making.clone(), base: id.clone() };
            unfinished.entries(&id).with_context(|| format!("the base commit {id} can't be exported to a candidate container"))?;
            for name in [BASE_REF, INCUMBENT_REF] {
                let mut c = Self::command(git, &making);
                c.args(["update-ref", "--no-deref", name, &id, ""]);
                Self::output(c, &format!("git update-ref {name}"))?;
            }
            std::fs::rename(&making, &dir).with_context(|| format!("renaming {} to {}", making.display(), dir.display()))?;
            Ok(id)
        })();
        match made {
            Ok(base) => Ok(RunRepo { git: git.to_os_string(), dir, base }),
            Err(e) => {
                let _ = std::fs::remove_dir_all(&making); // this call's own directory, so a retry can run
                Err(e)
            }
        }
    }

    /// Opens the repository an earlier [`RunRepo::create`] made in `run_dir`.
    pub fn open(git: &OsStr, run_dir: &Path) -> Result<RunRepo> {
        let dir = run_dir.canonicalize().with_context(|| format!("resolving the run directory {}", run_dir.display()))?.join(REPO_DIR);
        ensure!(dir.is_dir(), "{} has no run repository", run_dir.display());
        let mut repo = RunRepo { git: git.to_os_string(), dir, base: String::new() };
        repo.base = repo.rev_parse(&format!("{BASE_REF}^{{commit}}")).context("the run repository has no base commit")?;
        let incumbent = repo.incumbent()?;
        let mut c = repo.git();
        c.args(["merge-base", "--is-ancestor", &repo.base, &incumbent]);
        ensure!(c.output().context("running git merge-base")?.status.success(), "the run repository's incumbent {incumbent} isn't built on its base {}", repo.base);
        Ok(repo)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The run's base commit.
    pub fn base(&self) -> &str {
        &self.base
    }

    /// The newest kept commit, or the base when nothing has been kept.
    pub fn incumbent(&self) -> Result<String> {
        self.rev_parse(&format!("{INCUMBENT_REF}^{{commit}}"))
    }

    /// Whether `id` is the base or a commit kept in this run.
    fn in_run(&self, id: &str, incumbent: &str) -> Result<bool> {
        if !is_object_id(id) || self.rev_parse(&format!("{id}^{{commit}}")).is_err() {
            return Ok(false);
        }
        for (older, newer) in [(self.base.as_str(), id), (id, incumbent)] {
            let mut c = self.git();
            c.args(["merge-base", "--is-ancestor", older, newer]);
            if !c.output().context("running git merge-base")?.status.success() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Applies `patch` to the tree of `head` in a temporary index. `Ok(Ok(tree))` is the resulting
    /// tree; `Ok(Err(why))` says why git wouldn't apply it. Whether the patch applies is decided
    /// by `git apply --check`, which writes nothing; a failure of the apply that follows (a full
    /// disk, a damaged repository) is the judge's own fault and an `Err`.
    fn try_apply(&self, head: &str, patch: &[u8]) -> Result<std::result::Result<String, String>> {
        let index = self.dir.join(format!("judge-index-{}-{}", std::process::id(), SCRATCH.fetch_add(1, Ordering::Relaxed)));
        let apply = |check: bool| -> Result<Output> {
            let mut c = self.git();
            c.env("GIT_INDEX_FILE", &index).args(["apply", "--cached", "--whitespace=nowarn"]);
            if check {
                c.arg("--check");
            }
            c.arg("-").stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());
            let mut child = c.spawn().context("starting git apply")?;
            let mut stdin = child.stdin.take().expect("piped stdin");
            // Written from a thread: git may fill its stderr pipe before it has read the whole patch.
            std::thread::scope(|s| {
                s.spawn(move || {
                    let _ = stdin.write_all(patch);
                });
                child.wait_with_output().context("waiting for git apply")
            })
        };
        let result = (|| {
            let mut c = self.git();
            c.env("GIT_INDEX_FILE", &index).args(["read-tree", head]);
            Self::output(c, "git read-tree")?;
            let checked = apply(true)?;
            // Killed by a signal, git said nothing about the patch.
            ensure!(checked.status.code().is_some(), "git apply --check was killed ({})", checked.status);
            if !checked.status.success() {
                let why = stderr_tail(&checked);
                return Ok(Err(if why.is_empty() { format!("git apply --check failed ({})", checked.status) } else { why }));
            }
            let out = apply(false)?;
            ensure!(out.status.success(), "git apply failed ({}) on a patch its check accepted: {}", out.status, stderr_tail(&out));
            let mut c = self.git();
            c.env("GIT_INDEX_FILE", &index).arg("write-tree");
            Ok(Ok(Self::line(c, "git write-tree")?))
        })();
        let _ = std::fs::remove_file(&index);
        let _ = std::fs::remove_file(index.with_extension("lock"));
        result
    }

    /// Every path that differs between the trees of `from` and `to`, with the mode it has in `to`
    /// (0 when deleted). A rename counts as a deletion and an addition, so both names are listed.
    fn changed(&self, from: &str, to: &str) -> Result<Vec<(Vec<u8>, u32)>> {
        let mut c = self.git();
        c.args(["diff-tree", "-r", "-z", "--raw", "--no-renames", "--no-abbrev", "--end-of-options", from, to]);
        let out = Self::output(c, "git diff-tree")?;
        // ":<old mode> <new mode> <old id> <new id> <status>\0<path>\0", repeated.
        let mut fields = out.split(|b| *b == 0);
        let mut paths = Vec::new();
        while let Some(meta) = fields.next() {
            if meta.is_empty() {
                continue;
            }
            let path = fields.next().context("git diff-tree ended in the middle of a record")?;
            let text = std::str::from_utf8(meta).context("git diff-tree printed a record that isn't UTF-8")?;
            let mode = text.strip_prefix(':').and_then(|t| t.split(' ').nth(1)).and_then(|m| u32::from_str_radix(m, 8).ok());
            paths.push((path.to_vec(), mode.with_context(|| format!("git diff-tree printed an unreadable record: {text:?}"))?));
        }
        Ok(paths)
    }

    /// Applies `patch`, which a task wrote against `task_base`, to the current incumbent. See the
    /// module documentation for how the outcome is decided. An `Err` is a fault of the judge's own
    /// (git missing, the repository damaged), never a property of the patch.
    pub fn apply(&self, patch: &[u8], task_base: &str) -> Result<Outcome> {
        let incumbent = self.incumbent()?;
        if patch.len() > MAX_PATCH_BYTES {
            return Ok(Outcome::Failed { reason: format!("the patch is {} bytes, over the {MAX_PATCH_BYTES} the judge reads", patch.len()) });
        }
        if !self.in_run(task_base, &incumbent)? {
            return Ok(Outcome::Failed { reason: format!("the task's base {task_base:?} is neither this run's base commit nor a commit kept in it") });
        }
        let tree = match self.try_apply(&incumbent, patch)? {
            Ok(tree) => tree,
            Err(why) => {
                if task_base != incumbent {
                    if let Ok(on_base) = self.try_apply(task_base, patch)? {
                        // A patch that changed nothing where it was written has nothing to retry.
                        if on_base == self.rev_parse(&format!("{task_base}^{{tree}}"))? {
                            return Ok(Outcome::Failed { reason: "the patch changes nothing".into() });
                        }
                        return Ok(Outcome::Stale { task_base: task_base.to_string(), incumbent, requeue: true });
                    }
                }
                return Ok(Outcome::Failed { reason: format!("the patch doesn't apply to the incumbent: {why}") });
            }
        };
        if tree == self.rev_parse(&format!("{incumbent}^{{tree}}"))? {
            return Ok(Outcome::Failed { reason: "the patch changes nothing".into() });
        }
        let changed = self.changed(&self.base, &tree)?;
        let rejected: Vec<RejectedPath> = changed
            .iter()
            .filter_map(|(path, mode)| {
                let what = protected(path).or((*mode == 0o160000).then_some("a submodule"))?;
                Some(RejectedPath { path: lossy(path), what: what.to_string() })
            })
            .collect();
        if !rejected.is_empty() {
            return Ok(Outcome::Rejected { paths: rejected });
        }
        let mut c = self.git();
        c.args(["commit-tree", &tree, "-p", &incumbent, "-m", "candidate"]);
        let commit = Self::line(c, "git commit-tree")?;
        ensure!(is_object_id(&commit), "git commit-tree printed {commit:?}, not an object id");
        Ok(Outcome::Candidate(Candidate { commit, tree, parent: incumbent, changed: changed.iter().map(|(p, _)| lossy(p)).collect() }))
    }

    /// Makes `candidate` the incumbent. Fails, changing nothing, unless the incumbent is still the
    /// commit the candidate was made on.
    pub fn keep(&self, candidate: &Candidate) -> Result<()> {
        ensure!(
            self.rev_parse(&format!("{}^{{tree}}", candidate.commit))? == candidate.tree && self.rev_parse(&format!("{}^", candidate.commit))? == candidate.parent,
            "{} isn't the candidate this repository made",
            candidate.commit
        );
        let mut c = self.git();
        c.args(["update-ref", "--no-deref", "-m", "kept", INCUMBENT_REF, &candidate.commit, &candidate.parent]);
        Self::output(c, "git update-ref").with_context(|| format!("the incumbent is no longer {}, so {} can't be kept on it", candidate.parent, candidate.commit))?;
        Ok(())
    }

    /// Every file of `tree` as (git mode, blob id, path), after checking that [`RunRepo::export`]
    /// can write each one: a regular file or a symbolic link, at a path that stays inside a
    /// checkout. A submodule is refused by name.
    fn entries(&self, tree: &str) -> Result<Vec<(String, String, PathBuf)>> {
        let mut c = self.git();
        c.args(["ls-tree", "-r", "-z", "--full-tree", tree]);
        let listing = Self::output(c, "git ls-tree")?;
        let mut entries = Vec::new();
        // "<mode> <type> <id>\t<path>\0", repeated.
        for entry in listing.split(|b| *b == 0).filter(|e| !e.is_empty()) {
            let tab = entry.iter().position(|b| *b == b'\t').context("git ls-tree printed an entry without a path")?;
            let meta = std::str::from_utf8(&entry[..tab]).context("git ls-tree printed an entry that isn't UTF-8")?;
            let rel = PathBuf::from(OsStr::from_bytes(&entry[tab + 1..]));
            let mut parts = meta.split(' ');
            let (mode, kind, id) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
            ensure!(mode != "160000", "{} is a submodule, which a candidate tree can't hold", rel.display());
            ensure!(kind == "blob" && is_object_id(id) && matches!(mode, "100644" | "100755" | "120000"), "{} is a {kind} with mode {mode}, which a candidate tree can't hold", rel.display());
            ensure!(
                rel.components().all(|p| matches!(p, Component::Normal(n) if n != ".git")),
                "the tree holds the path {}, which doesn't stay inside a checkout",
                rel.display()
            );
            entries.push((mode.to_string(), id.to_string(), rel));
        }
        Ok(entries)
    }

    /// Writes the tree of `commit` into the new directory `dest`, which must not exist: every file
    /// a fresh copy with the mode git records (0644 or 0755), symbolic links as links, byte for
    /// byte as committed (no attribute, filter or line ending conversion). `commit` must be the
    /// base, a commit kept in this run, or a candidate made on one; any other commit the
    /// repository happens to hold (the base's own history) is refused. A failed export removes
    /// `dest`.
    pub fn export(&self, commit: &str, dest: &Path) -> Result<()> {
        ensure!(is_object_id(commit), "{commit:?} isn't a commit id");
        let incumbent = self.incumbent()?;
        // A candidate is referenced by nothing, and only `apply` writes commits here, so a commit
        // whose parent is in the run is one.
        let ours = self.in_run(commit, &incumbent)?
            || match self.rev_parse(&format!("{commit}^1")) {
                Ok(parent) => self.in_run(&parent, &incumbent)?,
                Err(_) => false,
            };
        ensure!(ours, "{commit} is neither this run's base, a commit kept in it, nor a candidate made on one");
        let tree = self.rev_parse(&format!("{commit}^{{tree}}"))?;
        let entries = self.entries(&tree)?;
        std::fs::DirBuilder::new().mode(0o755).create(dest).with_context(|| format!("creating {} (it must not exist yet)", dest.display()))?;
        let done = self.export_into(&entries, dest);
        if done.is_err() {
            let _ = std::fs::remove_dir_all(dest);
        }
        done
    }

    /// Makes the directories between `dest` and the file `rel`, one at a time, and refuses to go
    /// through anything that isn't a directory this export made. Where the file system ignores
    /// case, a link the tree holds as `TOOLS` would otherwise stand in for the directory `tools`
    /// and carry the files under it to wherever the link points.
    fn make_parents(dest: &Path, rel: &Path) -> Result<()> {
        let mut at = dest.to_path_buf();
        for part in rel.parent().into_iter().flat_map(Path::components) {
            at.push(part);
            match std::fs::symlink_metadata(&at) {
                Ok(m) if m.file_type().is_dir() => {}
                Ok(_) => bail!("{} names both a directory and another entry of the tree on this file system", at.display()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::DirBuilder::new().mode(0o755).create(&at).with_context(|| format!("creating {}", at.display()))?,
                Err(e) => return Err(e).with_context(|| format!("reading {}", at.display())),
            }
        }
        Ok(())
    }

    fn export_into(&self, entries: &[(String, String, PathBuf)], dest: &Path) -> Result<()> {
        let mut c = self.git();
        c.args(["cat-file", "--batch"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = c.spawn().context("starting git cat-file")?;
        let mut requests = child.stdin.take().expect("piped stdin");
        let mut replies = BufReader::new(child.stdout.take().expect("piped stdout"));
        let result = (|| -> Result<()> {
            for (mode, id, rel) in entries {
                requests.write_all(format!("{id}\n").as_bytes()).and_then(|_| requests.flush()).context("asking git cat-file for a file")?;
                let mut header = String::new();
                replies.read_line(&mut header).context("reading git cat-file's answer")?;
                let size: usize = header.trim().strip_prefix(&format!("{id} blob ")).and_then(|s| s.parse().ok()).with_context(|| format!("git cat-file answered {:?} for {}", header.trim(), rel.display()))?;
                let mut body = vec![0u8; size + 1]; // the content, then a newline
                replies.read_exact(&mut body).context("reading a file from git cat-file")?;
                body.pop();
                Self::make_parents(dest, rel)?;
                let path = dest.join(rel);
                // Both refuse a name that is already there, and neither follows a link at it.
                if mode == "120000" {
                    std::os::unix::fs::symlink(OsStr::from_bytes(&body), &path).with_context(|| format!("creating the link {}", path.display()))?;
                } else {
                    let bits = if mode == "100755" { 0o755 } else { 0o644 };
                    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(bits).open(&path).with_context(|| format!("creating {}", path.display()))?;
                    f.write_all(&body).with_context(|| format!("writing {}", path.display()))?;
                    // whatever the umask
                    f.set_permissions(<std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(bits)).with_context(|| format!("setting the mode of {}", path.display()))?;
                }
            }
            Ok(())
        })();
        drop(requests);
        let status = child.wait().context("waiting for git cat-file")?;
        result?;
        ensure!(status.success(), "git cat-file failed ({status})");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protected_paths_are_the_ones_the_spec_names() {
        for (path, what) in [
            ("src/verify.rs", "verify"),
            ("src/serve.rs", "the step protocol"),
            ("src/judge/repo.rs", "the judge"),
            ("src/judge/deeper/x.rs", "the judge"),
            ("src/candidate.rs", "the judge's candidate container"),
            ("harness/src/sparkforge_harness/oracle.py", "the harness and the oracle's code"),
            ("knowledge/gb10.md", "the knowledge pack"),
        ] {
            assert_eq!(protected(path.as_bytes()), Some(what), "{path}");
        }
        // A name that only starts like a protected one, a directory entry that only looks like a
        // file rule, and ordinary engine files are all open.
        for path in ["src/verify.rs.bak", "src/verify", "src/verify_extra.rs", "src/judgement.rs", "harness.md", "knowledge", "src/main.rs", "src/qsa.rs", "Src/verify.rs", "x/src/verify.rs"] {
            assert_eq!(protected(path.as_bytes()), None, "{path}");
        }
    }

    #[test]
    fn object_ids_are_full_lowercase_hex() {
        assert!(is_object_id(&"a1".repeat(20)) && is_object_id(&"0f".repeat(32)));
        for bad in ["", "HEAD", "abc123", &"A1".repeat(20), &"g1".repeat(20), &format!("{} ", "a1".repeat(20)), "--help"] {
            assert!(!is_object_id(bad), "{bad:?}");
        }
    }
}

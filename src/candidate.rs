//! The candidate container: where the judge builds, verifies, drives and profiles code an agent
//! wrote (spec `model-onboarding`, "Candidate code is built and run only in a candidate container"
//! and "The candidate container has the GPU and nothing else"; `tasks.md` 6.3).
//!
//! One container per attempt. [`create_args`] describes it for `docker create`:
//!
//! * the GPU through the NVIDIA Container Toolkit (`--gpus all`), and no network (`--network none`);
//! * all capabilities dropped, no privilege escalation, a read-only root filesystem, and the host
//!   user's uid and gid, so the candidate can write only what that user owns in its two writable
//!   mounts;
//! * an environment of fixed values only: nothing from the judge's environment reaches it, so it
//!   holds no credential;
//! * these bind mounts, and no others:
//!
//!   | in the container | host directory              | access     |
//!   |------------------|-----------------------------|------------|
//!   | `/work`          | the candidate tree copy     | read-write |
//!   | `/out`           | the attempt's output dir    | read-write |
//!   | `/checkpoint`    | the checkpoint (optional)   | read-only  |
//!   | `/vendor`        | `cargo vendor` of the base  | read-only  |
//!   | `/opt/rust`      | the host's Rust sysroot     | read-only  |
//!   | `/usr/local/cuda`| the host's CUDA toolkit     | read-only  |
//!
//!   No mount may contain another, so no read-only directory is also reachable through a
//!   writable one, and none may be a judge-owned directory (the caller's rule: the judge binary,
//!   the oracle's files, the ledger and earlier results are never passed here). Each is bound
//!   non-recursively (`bind-recursive=disabled`), so a host mount that happens to sit inside a
//!   source directory is not carried into the container.
//!
//! [`create`] reads the created container back and removes it unless its environment is exactly
//! [`environment`] and its mounts are exactly these binds: the Docker client adds proxy variables
//! from its own configuration (`proxies` in `~/.docker/config.json`), which can carry a credential,
//! and an image under the candidate tag that declares a `VOLUME` would add a writable mount.
//!
//! The writable sources (the tree and the output directory) may hold no file with another hard
//! link: a write through it would change the other name's file, which may be a read-only input.
//! The judge makes them as fresh copies, which have none.
//!
//! The image is [`DOCKERFILE`]: Ubuntu 24.04 (the DGX OS base, so the host's Rust toolchain and
//! CUDA libraries run in it) plus the C compiler and libc headers that `rustc` links with and the
//! `sha2` and `io-uring` crates build with. It holds no toolchain of its own: Rust and CUDA are the
//! host's, mounted read-only, so the candidate and the incumbent are built by the same compiler.
//! Kernels compile at run time through NVRTC, which needs only `libnvrtc` and the CUDA headers.
//!
//! The container's main process is `sleep infinity`; the judge runs each step with
//! [`exec_command`], which inherits the container's user, capabilities and environment. Crates
//! come only from `/vendor`: [`cargo_build_args`] builds `--frozen` with crates.io replaced by the
//! vendored directory, and with no network a fetch fails whatever the candidate sets.
//!
//! Recording the container before it exists, the run lock and reclaiming orphans are the judge's
//! (`tasks.md` 3.2): [`create`] takes the name and nonce the judge has already recorded.
use std::ffi::OsStr;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};

/// The candidate image: the DGX OS base and a C toolchain, nothing else.
pub const DOCKERFILE: &str = "\
FROM ubuntu:24.04
RUN apt-get update \\
 && apt-get install -y --no-install-recommends gcc libc6-dev \\
 && rm -rf /var/lib/apt/lists/*
";

pub const TREE: &str = "/work";
pub const OUT: &str = "/out";
pub const CHECKPOINT: &str = "/checkpoint";
pub const VENDOR: &str = "/vendor";
pub const TOOLCHAIN: &str = "/opt/rust";
pub const CUDA: &str = "/usr/local/cuda";

pub const ROLE_LABEL: &str = "sparkforge.role=candidate";

/// `sparkforge-candidate:<first 12 hex of the Dockerfile's SHA-256>`, so a changed Dockerfile is a
/// new image and an old one is never reused under the new name.
pub fn image_tag() -> String {
    let digest = Sha256::digest(DOCKERFILE.as_bytes());
    let hex: String = digest.iter().take(6).map(|b| format!("{b:02x}")).collect();
    format!("sparkforge-candidate:{hex}")
}

/// Host directories mounted into a candidate container.
#[derive(Debug, Clone)]
pub struct Mounts {
    /// The candidate tree copy (writable): the incumbent with the agent's patch applied.
    pub tree: PathBuf,
    /// The attempt's one output directory (writable).
    pub out: PathBuf,
    /// The checkpoint, read-only; `None` for a run that needs none (random-weight `verify`).
    pub checkpoint: Option<PathBuf>,
    /// The base commit's `cargo vendor` directory, read-only.
    pub vendor: PathBuf,
    /// The host's Rust sysroot (`rustc --print sysroot`), read-only.
    pub toolchain: PathBuf,
    /// The host's CUDA toolkit directory, read-only.
    pub cuda: PathBuf,
}

/// One candidate container.
#[derive(Debug, Clone)]
pub struct Spec {
    /// The unique name the judge recorded before creating the container.
    pub name: String,
    /// The random nonce the judge recorded with the name, set as a label.
    pub nonce: String,
    pub run_id: String,
    pub image: String,
    pub uid: u32,
    pub gid: u32,
    pub mounts: Mounts,
}

/// Each mount as (host path, container path, read-only).
fn mount_table(m: &Mounts) -> Vec<(&Path, &'static str, bool)> {
    let mut t: Vec<(&Path, &'static str, bool)> = vec![(&m.tree, TREE, false), (&m.out, OUT, false)];
    if let Some(c) = &m.checkpoint {
        t.push((c, CHECKPOINT, true));
    }
    t.extend([(m.vendor.as_path(), VENDOR, true), (m.toolchain.as_path(), TOOLCHAIN, true), (m.cuda.as_path(), CUDA, true)]);
    t
}

/// A label or name value: Docker's own name rule, which keeps it to one argument and one label.
fn check_token(what: &str, v: &str) -> Result<()> {
    let ok = !v.is_empty()
        && v.len() <= 128
        && v.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
        && v.chars().all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c));
    ensure!(ok, "candidate container {what} {v:?} must be 1-128 of [A-Za-z0-9_.-], starting with a letter or digit");
    Ok(())
}

/// The mount sources, resolved: each must be an existing directory given as an absolute path, with
/// no character `--mount`'s comma-separated syntax would read as a field boundary or a quote, and
/// no source may be inside another (or equal to it).
fn resolved_mounts(m: &Mounts) -> Result<Vec<(PathBuf, &'static str, bool)>> {
    let mut out = Vec::new();
    for (host, dst, ro) in mount_table(m) {
        ensure!(host.is_absolute(), "candidate mount {dst}: {} is not an absolute path", host.display());
        let real = host
            .canonicalize()
            .with_context(|| format!("candidate mount {dst}: {} doesn't resolve", host.display()))?;
        ensure!(real.is_dir(), "candidate mount {dst}: {} is not a directory", real.display());
        let s = real.to_str().with_context(|| format!("candidate mount {dst}: {} is not UTF-8", real.display()))?;
        ensure!(
            !s.contains([',', '"', '\'', '\n', '\r']),
            "candidate mount {dst}: {s} contains a character `docker --mount` would split or quote on"
        );
        scan(&real, dst, !ro)?;
        out.push((real, dst, ro));
    }
    for (i, (a, da, _)) in out.iter().enumerate() {
        for (b, db, _) in &out[i + 1..] {
            ensure!(
                !a.starts_with(b) && !b.starts_with(a),
                "candidate mounts {da} ({}) and {db} ({}) overlap: one would be reachable through the other",
                a.display(),
                b.display()
            );
        }
    }
    Ok(out)
}

/// Checks everything under a mount source `dir` (not following symlinks): only directories,
/// regular files and symlinks, so no host socket, pipe or device is reachable through the mount;
/// every directory listable, so nothing is hidden from this check; and, for a `writable` mount,
/// no regular file with another hard link, since a write through it would change that other
/// name's file, which may be a read-only input.
fn scan(dir: &Path, dst: &str, writable: bool) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries = std::fs::read_dir(&d)
            .with_context(|| format!("candidate mount {dst}: {} can't be listed, so it can't be checked", d.display()))?;
        for e in entries {
            let e = e.with_context(|| format!("candidate mount {dst}: listing {}", d.display()))?;
            let m = std::fs::symlink_metadata(e.path())
                .with_context(|| format!("candidate mount {dst}: reading {}", e.path().display()))?;
            let t = m.file_type();
            if t.is_dir() {
                stack.push(e.path());
            } else if t.is_file() {
                ensure!(
                    !writable || m.nlink() == 1,
                    "candidate mount {dst}: {} has another hard link, so a write through it would change a file outside \
                     the mount; give the candidate a fresh copy",
                    e.path().display()
                );
            } else if !t.is_symlink() {
                bail!(
                    "candidate mount {dst}: {} is a socket, pipe or device; only files, directories and symlinks may be \
                     mounted in, so no other host service is reachable",
                    e.path().display()
                );
            }
        }
    }
    Ok(())
}

/// The container's whole environment. Nothing else is passed: `docker create` copies no variable
/// from the judge's environment unless named, and these are fixed values.
pub fn environment() -> Vec<(&'static str, String)> {
    vec![
        ("HOME", TREE.to_string()),
        ("PATH", format!("{TOOLCHAIN}/bin:/usr/bin:/bin")),
        ("CARGO_HOME", format!("{TREE}/.cargo-home")),
        ("CARGO_TARGET_DIR", format!("{TREE}/target")),
        ("CARGO_NET_OFFLINE", "true".to_string()),
        ("TMPDIR", format!("{TREE}/.tmp")),
        ("LD_LIBRARY_PATH", format!("{CUDA}/lib64")),
    ]
}

/// `docker create` arguments (without the client itself) for `spec`, with `sleep infinity` as the
/// main process. Fails, creating nothing, on an invalid name, nonce or run id, or a mount that is
/// missing, relative, unsplittable or nested in another.
pub fn create_args(spec: &Spec) -> Result<Vec<String>> {
    check_token("name", &spec.name)?;
    check_token("nonce", &spec.nonce)?;
    check_token("run id", &spec.run_id)?;
    ensure!(!spec.image.is_empty() && !spec.image.starts_with('-'), "candidate image {:?} is not an image name", spec.image);
    let mut a: Vec<String> = vec!["create".into(), "--name".into(), spec.name.clone()];
    for label in [ROLE_LABEL.to_string(), format!("sparkforge.run={}", spec.run_id), format!("sparkforge.nonce={}", spec.nonce)] {
        a.extend(["--label".into(), label]);
    }
    a.extend(
        [
            "--gpus", "all",
            "--network", "none",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--read-only",
            "--workdir", TREE,
        ]
        .map(String::from),
    );
    a.extend(["--user".into(), format!("{}:{}", spec.uid, spec.gid)]);
    for (k, v) in environment() {
        a.extend(["--env".into(), format!("{k}={v}")]);
    }
    for (host, dst, ro) in resolved_mounts(&spec.mounts)? {
        let mut m = format!("type=bind,source={},target={dst},bind-recursive=disabled", host.display());
        if ro {
            m.push_str(",readonly");
        }
        a.extend(["--mount".into(), m]);
    }
    a.extend(["--entrypoint".into(), "sleep".into(), spec.image.clone(), "infinity".into()]);
    Ok(a)
}

/// `cargo build` arguments for a candidate tree: `--frozen` (the lock file as given, no network),
/// crates.io replaced by the vendored directory.
pub fn cargo_build_args(release: bool, features: &[&str]) -> Vec<String> {
    let mut a: Vec<String> = vec!["build".into(), "--frozen".into()];
    if release {
        a.push("--release".into());
    }
    if !features.is_empty() {
        a.extend(["--features".into(), features.join(",")]);
    }
    a.extend([
        "--config".into(),
        "source.crates-io.replace-with=\"sparkforge-vendored\"".into(),
        "--config".into(),
        format!("source.sparkforge-vendored.directory=\"{VENDOR}\""),
    ]);
    a
}

fn run(cmd: &mut Command, what: &str) -> Result<String> {
    let o = cmd.output().with_context(|| format!("{what}: couldn't run {:?}", cmd.get_program()))?;
    if !o.status.success() {
        bail!("{what} failed ({}): {}", o.status, String::from_utf8_lossy(&o.stderr).trim());
    }
    Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// The candidate image's tag, building it from [`DOCKERFILE`] (no build context) when the daemon
/// doesn't have it yet. The build is the only step that uses the network, and it runs no
/// candidate code.
pub fn ensure_image(docker: &OsStr) -> Result<String> {
    let tag = image_tag();
    let have = Command::new(docker).args(["image", "inspect", "--format", "{{.Id}}", &tag]).output();
    if have.is_ok_and(|o| o.status.success()) {
        return Ok(tag);
    }
    let mut child = Command::new(docker)
        .args(["build", "--tag", &tag, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("building the candidate image: couldn't run docker")?;
    child.stdin.take().context("docker build stdin")?.write_all(DOCKERFILE.as_bytes())?;
    let o = child.wait_with_output()?;
    ensure!(o.status.success(), "building the candidate image {tag} failed: {}", String::from_utf8_lossy(&o.stderr).trim());
    Ok(tag)
}

/// Creates the container stopped and returns its ID. The judge records that ID before
/// [`start`], and removes the container at once if it can't. A container whose environment is not
/// exactly [`environment`] (the client added a variable, such as a proxy from its configuration)
/// is removed here and refused, naming the extra variables but not their values.
pub fn create(docker: &OsStr, spec: &Spec) -> Result<String> {
    let args = create_args(spec)?;
    let id = run(Command::new(docker).args(&args).stdin(Stdio::null()), "docker create")?;
    ensure!(
        id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()),
        "docker create printed {id:?}, not a container ID"
    );
    if let Err(e) = check_container(docker, &id, &spec.mounts) {
        remove(docker, &id).with_context(|| format!("removing {id} after: {e:#}"))?;
        return Err(e);
    }
    Ok(id)
}

/// The created container, as Docker recorded it, must have [`environment`] and nothing else as its
/// environment, and exactly the binds of [`create_args`] as its mounts.
fn check_container(docker: &OsStr, id: &str, mounts: &Mounts) -> Result<()> {
    let raw = run(
        Command::new(docker)
            .args(["container", "inspect", "--format", "{{json .Config.Env}}\n{{json .Mounts}}", id])
            .stdin(Stdio::null()),
        "docker container inspect",
    )?;
    let (env_json, mounts_json) = raw.split_once('\n').context("docker container inspect: expected two lines")?;
    #[derive(serde::Deserialize)]
    struct M {
        #[serde(rename = "Type")]
        kind: String,
        #[serde(rename = "Source", default)]
        source: String,
        #[serde(rename = "Destination")]
        destination: String,
        #[serde(rename = "RW")]
        rw: bool,
    }
    let got_mounts: Vec<M> =
        serde_json::from_str(mounts_json).context("docker container inspect: .Mounts is not a JSON list")?;
    let mut got_m: Vec<(String, String, String, bool)> =
        got_mounts.into_iter().map(|m| (m.kind, m.source, m.destination, m.rw)).collect();
    let mut want_m: Vec<(String, String, String, bool)> = resolved_mounts(mounts)?
        .into_iter()
        .map(|(src, dst, ro)| ("bind".to_string(), src.display().to_string(), dst.to_string(), !ro))
        .collect();
    got_m.sort();
    want_m.sort();
    if got_m != want_m {
        let extra: Vec<String> =
            got_m.iter().filter(|m| !want_m.contains(m)).map(|(k, _, d, rw)| format!("{k} at {d} (rw {rw})")).collect();
        bail!("candidate container {id} has mounts beyond its binds: {}", extra.join(", "));
    }
    let got: Vec<String> = serde_json::from_str(env_json).context("docker container inspect: .Config.Env is not a JSON list")?;
    let mut want: Vec<String> = environment().into_iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mut got_sorted = got.clone();
    want.sort();
    got_sorted.sort();
    if got_sorted != want {
        let mut extra: Vec<&str> = got.iter().filter(|e| !want.contains(e)).map(|e| e.split('=').next().unwrap_or("")).collect();
        extra.sort();
        extra.dedup();
        bail!(
            "candidate container {id}'s environment is not the fixed one (unexpected or changed: {}); \
             a Docker client configuration can add variables such as proxies, which may carry a credential",
            extra.join(", ")
        );
    }
    Ok(())
}

pub fn start(docker: &OsStr, id: &str) -> Result<()> {
    run(Command::new(docker).args(["start", id]).stdin(Stdio::null()), "docker start").map(drop)
}

/// A command that runs `argv` inside the started container with the container's own user,
/// capabilities and environment, plus `env`: values the judge sets for this step (such as
/// `SPARKFORGE_SOURCE_COMMIT` for a build, since the tree copy has no `.git`), each written out so
/// nothing is copied from the judge's own environment. Stdin is kept open for the step pipe; the
/// caller sets stdio.
pub fn exec_command<S: AsRef<OsStr>>(docker: &OsStr, id: &str, env: &[(&str, &str)], argv: &[S]) -> Command {
    let mut c = Command::new(docker);
    c.args(["exec", "--interactive"]);
    for (k, v) in env {
        c.arg("--env").arg(format!("{k}={v}"));
    }
    c.arg(id).args(argv);
    c
}

/// Removes the container and its anonymous volumes (`docker rm --force --volumes`, which kills what
/// still runs in it) and confirms
/// Docker no longer lists it.
pub fn remove(docker: &OsStr, id: &str) -> Result<()> {
    // --volumes: an anonymous volume an image declared goes with the container.
    let _ = Command::new(docker).args(["rm", "--force", "--volumes", id]).stdin(Stdio::null()).output();
    let left = run(
        Command::new(docker).args(["ps", "--all", "--quiet", "--no-trunc", "--filter", &format!("id={id}")]).stdin(Stdio::null()),
        "docker ps",
    )?;
    ensure!(left.is_empty(), "candidate container {id} is still present after `docker rm --force`");
    Ok(())
}

/// Creates the scratch directories [`environment`] points into the tree (`TMPDIR`, `CARGO_HOME`),
/// on the host before the container starts: the root filesystem is read-only, so nothing else
/// in the container is writable.
pub fn prepare_tree(tree: &Path) -> Result<()> {
    for d in [".tmp", ".cargo-home"] {
        std::fs::create_dir_all(tree.join(d)).with_context(|| format!("creating {}", tree.join(d).display()))?;
    }
    Ok(())
}

/// The host's Rust sysroot, the directory mounted at [`TOOLCHAIN`].
pub fn host_toolchain(rustc: &OsStr) -> Result<PathBuf> {
    let p = PathBuf::from(run(Command::new(rustc).args(["--print", "sysroot"]), "rustc --print sysroot")?);
    ensure!(p.join("bin/cargo").is_file(), "{} has no bin/cargo, so a candidate can't be built with it", p.display());
    Ok(p)
}

/// Vendors the crates of the tree at `manifest_dir` into `dest` (on the host, before any candidate
/// exists; this is the step that downloads). `dest` must not exist yet. Only crates.io packages are
/// supported, since [`cargo_build_args`] replaces only that source: a lock file with any other
/// source (a Git dependency, another registry) is refused before anything is fetched. Cargo writes
/// into a staging directory beside `dest`, renamed to `dest` only once it succeeds, so a failed or
/// interrupted run leaves `dest` absent and can be retried.
pub fn vendor(cargo: &OsStr, manifest_dir: &Path, dest: &Path) -> Result<()> {
    ensure!(!dest.exists(), "vendor directory {} already exists", dest.display());
    let lock_path = manifest_dir.join("Cargo.lock");
    let lock = std::fs::read_to_string(&lock_path).with_context(|| format!("reading {}", lock_path.display()))?;
    let others = foreign_sources(&lock);
    ensure!(
        others.is_empty(),
        "{} has packages from sources other than crates.io ({}); a candidate build replaces only crates.io",
        lock_path.display(),
        others.join(", ")
    );
    let name = dest.file_name().context("vendor directory has no name")?.to_string_lossy().into_owned();
    // Named for this call (process and sequence number), so a concurrent `vendor` to the same
    // destination, in this process or another, never touches it.
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let staging = dest.with_file_name(format!(".{name}.partial-{}-{n}", std::process::id()));
    if staging.exists() {
        std::fs::remove_dir_all(&staging).with_context(|| format!("removing the earlier partial {}", staging.display()))?;
    }
    let result = run(
        Command::new(cargo)
            .args(["vendor", "--locked", "--versioned-dirs", "--manifest-path"])
            .arg(manifest_dir.join("Cargo.toml"))
            .arg(&staging)
            .stdin(Stdio::null()),
        "cargo vendor",
    )
    .and_then(|_| std::fs::rename(&staging, dest).with_context(|| format!("renaming {} to {}", staging.display(), dest.display())));
    if result.is_err() {
        let _ = std::fs::remove_dir_all(&staging);
    }
    result
}

/// The distinct package sources in a Cargo.lock that are not crates.io. Every source Cargo records
/// starts `registry+`, `sparse+` or `git+`, so each occurrence of those is taken, up to its closing
/// quote, wherever it is: the result doesn't depend on how the `source` key or its spacing is
/// written.
fn foreign_sources(lock: &str) -> Vec<String> {
    const CRATES_IO: &[&str] = &[
        "registry+https://github.com/rust-lang/crates.io-index",
        "sparse+https://index.crates.io/",
    ];
    let mut v: Vec<String> = Vec::new();
    for kind in ["registry+", "sparse+", "git+"] {
        for (i, _) in lock.match_indices(kind) {
            let rest = &lock[i..];
            let end = rest.find(['"', '\'', '\n']).unwrap_or(rest.len());
            let src = &rest[..end];
            if !CRATES_IO.contains(&src) {
                v.push(src.to_string());
            }
        }
    }
    v.sort();
    v.dedup();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dirs {
        _root: TempDir,
        mounts: Mounts,
    }

    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn dirs() -> Dirs {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = TempDir(std::env::temp_dir().join(format!("sparkforge-candidate-test-{}-{n}", std::process::id())));
        let d = |n: &str| {
            let p = root.0.join(n);
            std::fs::create_dir_all(&p).unwrap();
            p
        };
        let mounts = Mounts {
            tree: d("tree"),
            out: d("out"),
            checkpoint: Some(d("ckpt")),
            vendor: d("vendor"),
            toolchain: d("toolchain"),
            cuda: d("cuda"),
        };
        Dirs { _root: root, mounts }
    }

    fn spec(mounts: Mounts) -> Spec {
        Spec {
            name: "sparkforge-cand-run1-a1".into(),
            nonce: "0123abcd".into(),
            run_id: "run1".into(),
            image: image_tag(),
            uid: 1000,
            gid: 1000,
            mounts,
        }
    }

    fn pairs(a: &[String], flag: &str) -> Vec<String> {
        a.windows(2).filter(|w| w[0] == flag).map(|w| w[1].clone()).collect()
    }

    #[test]
    fn the_container_gets_the_gpu_and_none_of_the_rest() {
        let d = dirs();
        let a = create_args(&spec(d.mounts.clone())).unwrap();
        assert_eq!(a[0], "create");
        assert_eq!(pairs(&a, "--gpus"), ["all"]);
        assert_eq!(pairs(&a, "--network"), ["none"]);
        assert_eq!(pairs(&a, "--cap-drop"), ["ALL"]);
        assert_eq!(pairs(&a, "--security-opt"), ["no-new-privileges"]);
        assert_eq!(pairs(&a, "--user"), ["1000:1000"]);
        assert!(a.contains(&"--read-only".to_string()));
        for forbidden in ["--privileged", "--cap-add", "--device", "--volume", "-v", "--env-file", "--pid", "--ipc", "--userns"] {
            assert!(!a.contains(&forbidden.to_string()), "{forbidden} in {a:?}");
        }
        assert_eq!(a[a.len() - 4..], ["--entrypoint", "sleep", &image_tag(), "infinity"]);
    }

    #[test]
    fn labels_carry_the_role_the_run_and_the_nonce() {
        let d = dirs();
        let a = create_args(&spec(d.mounts.clone())).unwrap();
        assert_eq!(pairs(&a, "--label"), ["sparkforge.role=candidate", "sparkforge.run=run1", "sparkforge.nonce=0123abcd"]);
        assert_eq!(pairs(&a, "--name"), ["sparkforge-cand-run1-a1"]);
    }

    #[test]
    fn only_the_tree_and_the_output_are_writable() {
        let d = dirs();
        let a = create_args(&spec(d.mounts.clone())).unwrap();
        let m = pairs(&a, "--mount");
        assert_eq!(m.len(), 6);
        let real = |p: &PathBuf| p.canonicalize().unwrap().display().to_string();
        let want = [
            (real(&d.mounts.tree), TREE, false),
            (real(&d.mounts.out), OUT, false),
            (real(d.mounts.checkpoint.as_ref().unwrap()), CHECKPOINT, true),
            (real(&d.mounts.vendor), VENDOR, true),
            (real(&d.mounts.toolchain), TOOLCHAIN, true),
            (real(&d.mounts.cuda), CUDA, true),
        ];
        for ((src, dst, ro), got) in want.iter().zip(&m) {
            let mut exp = format!("type=bind,source={src},target={dst},bind-recursive=disabled");
            if *ro {
                exp.push_str(",readonly");
            }
            assert_eq!(got, &exp);
        }
        let mut no_ckpt = d.mounts.clone();
        no_ckpt.checkpoint = None;
        let a = create_args(&spec(no_ckpt)).unwrap();
        assert!(!pairs(&a, "--mount").iter().any(|m| m.contains(CHECKPOINT)));
    }

    #[test]
    fn the_environment_is_fixed_values_only() {
        let d = dirs();
        let a = create_args(&spec(d.mounts.clone())).unwrap();
        let env = pairs(&a, "--env");
        let want: Vec<String> = environment().into_iter().map(|(k, v)| format!("{k}={v}")).collect();
        assert_eq!(env, want);
        // A bare `--env NAME` would copy the judge's value; every entry has its value written out.
        assert!(env.iter().all(|e| e.contains('=')));
        for e in &env {
            let k = e.split('=').next().unwrap();
            assert!(!["KEY", "TOKEN", "SECRET", "PASSWORD", "AWS", "HF_"].iter().any(|s| k.contains(s)), "{k}");
        }
    }

    #[test]
    fn a_mount_that_is_relative_missing_or_splittable_is_refused() {
        let d = dirs();
        let mut m = d.mounts.clone();
        m.vendor = PathBuf::from("vendor");
        assert!(create_args(&spec(m)).unwrap_err().to_string().contains("not an absolute path"));
        let mut m = d.mounts.clone();
        m.out = d.mounts.out.join("missing");
        assert!(create_args(&spec(m)).unwrap_err().to_string().contains("/out"));
        let comma = d.mounts.tree.parent().unwrap().join("a,target=/etc");
        std::fs::create_dir_all(&comma).unwrap();
        let mut m = d.mounts.clone();
        m.checkpoint = Some(comma);
        assert!(create_args(&spec(m)).unwrap_err().to_string().contains("split or quote"));
    }

    #[test]
    fn nested_mounts_are_refused() {
        let d = dirs();
        // The vendored crates inside the writable tree would be writable through /work.
        let inner = d.mounts.tree.join("vendor");
        std::fs::create_dir_all(&inner).unwrap();
        let mut m = d.mounts.clone();
        m.vendor = inner;
        let e = create_args(&spec(m)).unwrap_err().to_string();
        assert!(e.contains("overlap"), "{e}");
        // A link to the same directory is the same directory.
        let link = d.mounts.tree.parent().unwrap().join("out-link");
        std::os::unix::fs::symlink(&d.mounts.out, &link).unwrap();
        let mut m = d.mounts.clone();
        m.checkpoint = Some(link);
        assert!(create_args(&spec(m)).unwrap_err().to_string().contains("overlap"));
    }

    #[test]
    fn names_nonces_and_run_ids_stay_single_tokens() {
        let d = dirs();
        for bad in ["", "-x", "a b", "a=b", "a,b", "a\nb", "x/y"] {
            let mut s = spec(d.mounts.clone());
            s.nonce = bad.into();
            assert!(create_args(&s).is_err(), "nonce {bad:?}");
            let mut s = spec(d.mounts.clone());
            s.run_id = bad.into();
            assert!(create_args(&s).is_err(), "run id {bad:?}");
            let mut s = spec(d.mounts.clone());
            s.name = bad.into();
            assert!(create_args(&s).is_err(), "name {bad:?}");
        }
        let mut s = spec(d.mounts.clone());
        s.image = "--privileged".into();
        assert!(create_args(&s).is_err());
    }

    #[test]
    fn only_crates_io_packages_are_vendored() {
        let lock = "[[package]]\nname = \"a\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\n\
                    [[package]]\nname = \"b\"\nsource = \"git+https://example.com/b?rev=1#abc\"\n\
                    [[package]]\nname = \"c\"\nsource = \"git+https://example.com/b?rev=1#abc\"\n\
                    [[package]]\nname = \"d\"\nsource = \"registry+https://other.example/index\"\n\
                    [[package]]\nname = \"local\"\n";
        assert_eq!(foreign_sources(lock), ["git+https://example.com/b?rev=1#abc", "registry+https://other.example/index"]);
        // However the key is written: compact, single-quoted, a quoted key.
        for line in ["source=\"git+https://e.example/x#1\"", "source = 'git+https://e.example/x#1'", "\"source\" = \"git+https://e.example/x#1\""] {
            assert_eq!(foreign_sources(&format!("[[package]]\nname = \"x\"\n{line}\n")), ["git+https://e.example/x#1"], "{line}");
        }
        assert_eq!(foreign_sources("source=\"sparse+https://index.crates.io/\"\n"), Vec::<String>::new());
        let real = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.lock")).unwrap();
        assert!(foreign_sources(&real).is_empty());

        // Refused before cargo runs: the "cargo" here doesn't exist.
        let d = dirs();
        let root = &d._root.0;
        std::fs::write(root.join("Cargo.lock"), lock).unwrap();
        let e = vendor(OsStr::new("/nonexistent/cargo"), root, &root.join("vendored")).unwrap_err().to_string();
        assert!(e.contains("other than crates.io") && e.contains("git+https://example.com/b"), "{e}");
        assert!(!root.join("vendored").exists());
    }

    #[test]
    fn a_failed_vendor_leaves_no_destination_and_can_be_retried() {
        use std::os::unix::fs::PermissionsExt;
        let d = dirs();
        let root = &d._root.0;
        std::fs::write(root.join("Cargo.lock"), "version = 4\n").unwrap();
        // A stand-in cargo that writes into the directory it is given, then fails or succeeds.
        let cargo = |name: &str, status: i32| {
            let p = root.join(name);
            std::fs::write(&p, format!("#!/bin/sh\nfor a; do last=\"$a\"; done\nmkdir -p \"$last\" && echo x > \"$last/crate\"\nexit {status}\n")).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
            p
        };
        let dest = root.join("vendored");
        assert!(vendor(cargo("fails", 1).as_os_str(), root, &dest).is_err());
        let partial = std::fs::read_dir(root).unwrap().filter_map(|e| e.ok()).any(|e| e.file_name().to_string_lossy().contains(".partial"));
        assert!(!dest.exists() && !partial);
        vendor(cargo("works", 0).as_os_str(), root, &dest).unwrap();
        assert_eq!(std::fs::read_to_string(dest.join("crate")).unwrap(), "x\n");
        // A completed directory is kept, never overwritten.
        assert!(vendor(cargo("works", 0).as_os_str(), root, &dest).unwrap_err().to_string().contains("already exists"));
        assert_eq!(std::fs::read_to_string(dest.join("crate")).unwrap(), "x\n");
    }

    #[test]
    fn a_writable_mount_with_a_hard_linked_file_is_refused() {
        let d = dirs();
        let ckpt = d.mounts.checkpoint.clone().unwrap();
        std::fs::write(ckpt.join("model.safetensors"), b"weights").unwrap();
        std::fs::create_dir_all(d.mounts.tree.join("sub")).unwrap();
        std::fs::hard_link(ckpt.join("model.safetensors"), d.mounts.tree.join("sub/alias")).unwrap();
        let e = create_args(&spec(d.mounts.clone())).unwrap_err().to_string();
        assert!(e.contains("sub/alias") && e.contains("hard link"), "{e}");
        // In a read-only mount the same file is fine: nothing writes through it.
        std::fs::remove_file(d.mounts.tree.join("sub/alias")).unwrap();
        std::fs::hard_link(ckpt.join("model.safetensors"), d.mounts.vendor.join("alias")).unwrap();
        create_args(&spec(d.mounts.clone())).unwrap();
        std::fs::hard_link(ckpt.join("model.safetensors"), d.mounts.out.join("alias")).unwrap();
        assert!(create_args(&spec(d.mounts.clone())).unwrap_err().to_string().contains("hard link"));
    }

    #[test]
    fn a_socket_pipe_or_unlistable_directory_in_any_mount_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let d = dirs();
        let ckpt = d.mounts.checkpoint.clone().unwrap();
        let sock = std::os::unix::net::UnixListener::bind(ckpt.join("service.sock")).unwrap();
        let e = create_args(&spec(d.mounts.clone())).unwrap_err().to_string();
        assert!(e.contains("service.sock is a socket, pipe or device"), "{e}");
        drop(sock);
        std::fs::remove_file(ckpt.join("service.sock")).unwrap();
        let fifo = d.mounts.vendor.join("deep");
        std::fs::create_dir_all(&fifo).unwrap();
        let c = std::ffi::CString::new(fifo.join("fifo").to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        assert!(create_args(&spec(d.mounts.clone())).unwrap_err().to_string().contains("fifo is a socket, pipe or device"));
        std::fs::remove_file(fifo.join("fifo")).unwrap();
        create_args(&spec(d.mounts.clone())).unwrap();
        if unsafe { libc::geteuid() } != 0 {
            let hidden = d.mounts.cuda.join("hidden");
            std::fs::create_dir(&hidden).unwrap();
            std::fs::set_permissions(&hidden, std::fs::Permissions::from_mode(0o111)).unwrap();
            let e = create_args(&spec(d.mounts.clone())).unwrap_err().to_string();
            std::fs::set_permissions(&hidden, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert!(e.contains("hidden can't be listed"), "{e}");
        }
    }

    #[test]
    fn concurrent_vendors_to_one_destination_leave_one_complete_copy() {
        use std::os::unix::fs::PermissionsExt;
        let d = dirs();
        let root = d._root.0.clone();
        std::fs::write(root.join("Cargo.lock"), "version = 4\n").unwrap();
        let cargo = root.join("slow-cargo");
        // Each run stamps its own pid into a file before a pause and another after it, so a published
        // copy that mixes two runs' files shows.
        std::fs::write(
            &cargo,
            "#!/bin/sh\nfor a; do last=\"$a\"; done\nmkdir -p \"$last\" && echo $$ > \"$last/first\"\nsleep 0.3\necho $$ > \"$last/second\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&cargo, std::fs::Permissions::from_mode(0o755)).unwrap();
        let dest = root.join("vendored");
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..2)
                .map(|i| {
                    let (cargo, root, dest) = (&cargo, &root, &dest);
                    s.spawn(move || {
                        std::thread::sleep(std::time::Duration::from_millis(150 * i));
                        vendor(cargo.as_os_str(), root, dest)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        // One publishes; the other finds the destination taken. Either way it is one run's whole copy.
        assert!(results.iter().filter(|r| r.is_ok()).count() >= 1, "{results:?}");
        let read = |f: &str| std::fs::read_to_string(dest.join(f)).unwrap();
        assert_eq!(read("first"), read("second"), "the published copy mixes two runs");
        let partials: Vec<_> = std::fs::read_dir(&root).unwrap().filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".partial")).collect();
        assert!(partials.is_empty());
    }

    #[test]
    fn builds_are_frozen_to_the_vendored_crates() {
        let a = cargo_build_args(true, &["cuda"]);
        assert_eq!(a[..2], ["build", "--frozen"]);
        assert!(a.windows(2).any(|w| w == ["--features", "cuda"]));
        assert!(a.contains(&"source.crates-io.replace-with=\"sparkforge-vendored\"".to_string()));
        assert!(a.contains(&format!("source.sparkforge-vendored.directory=\"{VENDOR}\"")));
    }

    #[test]
    fn a_step_gets_only_the_values_the_judge_writes_out() {
        let c = exec_command(OsStr::new("docker"), "abc", &[("SPARKFORGE_SOURCE_COMMIT", "deadbeef")], &["cargo", "build"]);
        let a: Vec<_> = c.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(a, ["exec", "--interactive", "--env", "SPARKFORGE_SOURCE_COMMIT=deadbeef", "abc", "cargo", "build"]);
    }

    #[test]
    fn the_image_tag_follows_the_dockerfile() {
        let t = image_tag();
        assert!(t.starts_with("sparkforge-candidate:"));
        assert_eq!(t.len(), "sparkforge-candidate:".len() + 12);
        assert!(DOCKERFILE.starts_with("FROM ubuntu:24.04\n"));
    }
}

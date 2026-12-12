//! The candidate container on a GB10 (`tasks.md` 6.3). Needs Docker with the NVIDIA Container
//! Toolkit, a GPU, and the network once (to build the image and vendor the crates):
//!
//!     cargo test --release --test candidate_container -- --ignored --test-threads=1
//!
//! Each test creates its own container and removes it, with its tree and output, at the end.
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};

use sha2::Digest;
use sparkforge::candidate::{self, Mounts, Spec};

fn docker() -> OsString {
    std::env::var_os("DOCKER").unwrap_or_else(|| "docker".into())
}

/// A scratch directory under the target directory, removed on drop.
struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Scratch {
        let p = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("candidate-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p.canonicalize().unwrap())
    }
    fn dir(&self, n: &str) -> PathBuf {
        let p = self.0.join(n);
        std::fs::create_dir_all(&p).unwrap();
        p
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        // The container wrote as this user, so everything under it is this user's, but a candidate
        // may have left a directory it can't list or enter: give every directory (not following
        // symlinks) owner rwx first, then remove, and say so if anything is left.
        fn open_up(d: &Path) {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700));
            if let Ok(entries) = std::fs::read_dir(d) {
                for e in entries.flatten() {
                    if e.file_type().is_ok_and(|t| t.is_dir()) {
                        open_up(&e.path());
                    }
                }
            }
        }
        open_up(&self.0);
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            let msg = format!("couldn't remove the test scratch directory {}: {e}", self.0.display());
            if std::thread::panicking() {
                eprintln!("{msg}");
            } else {
                panic!("{msg}");
            }
        }
    }
}

/// Every container with this name and nonce, removed on drop: set up before `docker create`, so a
/// container whose create response was lost or refused is removed too.
struct Named {
    docker: OsString,
    name: String,
    nonce: String,
}
impl Named {
    fn listed(&self) -> Vec<String> {
        let o = std::process::Command::new(&self.docker)
            .args(["ps", "--all", "--quiet", "--no-trunc", "--filter"])
            .arg(format!("name=^/{}$", self.name))
            .arg("--filter")
            .arg(format!("label=sparkforge.nonce={}", self.nonce))
            .output()
            .unwrap();
        assert!(o.status.success(), "docker ps:\n{}", text(&o));
        String::from_utf8_lossy(&o.stdout).split_whitespace().map(String::from).collect()
    }
}
impl Drop for Named {
    fn drop(&mut self) {
        for id in self.listed() {
            candidate::remove(&self.docker, &id).expect("removing the test candidate container");
        }
    }
}

/// A started candidate container, removed on drop.
struct Container {
    docker: OsString,
    id: String,
    _named: Named,
}
impl Container {
    fn exec(&self, argv: &[&str]) -> Output {
        self.exec_env(&[], argv)
    }
    fn exec_env(&self, env: &[(&str, &str)], argv: &[&str]) -> Output {
        candidate::exec_command(&self.docker, &self.id, env, argv).stdin(Stdio::null()).output().unwrap()
    }
    fn sh(&self, script: &str) -> Output {
        self.exec(&["sh", "-c", script])
    }
}

fn text(o: &Output) -> String {
    format!("status {}\nstdout:\n{}\nstderr:\n{}", o.status, String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

fn rustc() -> OsString {
    // `cargo test` runs the test binary with CARGO set; its rustc is beside it.
    let cargo = PathBuf::from(std::env::var_os("CARGO").expect("run under cargo test"));
    cargo.with_file_name("rustc").into_os_string()
}

/// The base tree's vendored crates, made once per Cargo.lock and kept under the target directory.
/// `vendor` publishes the directory whole, by a rename, so one that exists is complete; when two
/// runs vendor at once, the second finds it taken and uses it.
fn vendored() -> PathBuf {
    let lock = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock")).unwrap();
    let tag: String = sha2::Sha256::digest(&lock).iter().take(6).map(|b| format!("{b:02x}")).collect();
    let dest = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("candidate-vendor-{tag}"));
    if !dest.exists() {
        let cargo = std::env::var_os("CARGO").unwrap();
        if let Err(e) = candidate::vendor(&cargo, Path::new(env!("CARGO_MANIFEST_DIR")), &dest) {
            assert!(dest.exists(), "vendoring failed: {e:#}");
        }
    }
    dest.canonicalize().unwrap()
}
fn spec(name: &str, mounts: Mounts) -> Spec {
    candidate::prepare_tree(&mounts.tree).unwrap();
    let nonce = format!("{:016x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64);
    Spec {
        name: format!("sparkforge-candidate-test-{name}-{}", std::process::id()),
        nonce,
        run_id: format!("test{}", std::process::id()),
        image: candidate::ensure_image(&docker()).unwrap(),
        uid: unsafe { libc::getuid() },
        gid: unsafe { libc::getgid() },
        mounts,
    }
}

fn named(docker: &OsStr, spec: &Spec) -> Named {
    Named { docker: docker.to_os_string(), name: spec.name.clone(), nonce: spec.nonce.clone() }
}

fn start(docker: &OsStr, name: &str, mounts: Mounts) -> Container {
    let spec = spec(name, mounts);
    let guard = named(docker, &spec);
    let id = candidate::create(docker, &spec).unwrap();
    let c = Container { docker: docker.to_os_string(), id, _named: guard };
    candidate::start(docker, &c.id).unwrap();
    c
}

/// An executable shell script in the scratch directory, standing in for the Docker client.
fn client(s: &Scratch, name: &str, body: &str) -> OsString {
    use std::os::unix::fs::PermissionsExt;
    let p = s.dir("bin").join(name);
    std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p.into_os_string()
}

fn mounts(s: &Scratch, tree: PathBuf, vendor: PathBuf) -> Mounts {
    Mounts {
        tree,
        out: s.dir("out"),
        checkpoint: None,
        vendor,
        toolchain: candidate::host_toolchain(&rustc()).unwrap(),
        cuda: Path::new("/usr/local/cuda").canonicalize().unwrap(),
    }
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if e.file_type().unwrap().is_dir() {
            copy_dir(&src, &dst);
        } else {
            std::fs::copy(&src, &dst).unwrap();
        }
    }
}

/// A copy of this checkout's sources, as the judge would make one of the incumbent.
fn sparkforge_tree(s: &Scratch) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let tree = s.dir("tree");
    for f in ["Cargo.toml", "Cargo.lock", "build.rs"] {
        std::fs::copy(root.join(f), tree.join(f)).unwrap();
    }
    for d in ["src", "configs"] {
        copy_dir(&root.join(d), &tree.join(d));
    }
    tree
}

/// A judge-owned directory with a result file, outside every mount.
fn judge_results(s: &Scratch) -> PathBuf {
    let f = s.dir("judge").join("result.json");
    std::fs::write(&f, b"{\"decision\": \"discard\"}").unwrap();
    f
}

#[test]
#[ignore = "needs Docker, the NVIDIA Container Toolkit and a GB10"]
fn a_candidate_runs_gpu_kernels_while_judge_files_and_the_network_stay_out_of_reach() {
    let s = Scratch::new("gpu");
    let judge = judge_results(&s);
    let docker = docker();
    let c = start(&docker, "gpu", mounts(&s, sparkforge_tree(&s), vendored()));

    // The real tree builds offline from the vendored crates.
    let mut build = vec!["cargo"];
    let args = candidate::cargo_build_args(true, &["cuda"]);
    build.extend(args.iter().map(String::as_str));
    let o = c.exec_env(&[("SPARKFORGE_SOURCE_COMMIT", "0123456789abcdef0123456789abcdef01234567"), ("SPARKFORGE_SOURCE_DIRTY", "0")], &build);
    assert!(o.status.success(), "candidate build failed:\n{}", text(&o));

    // Its kernels run on the GPU: `verify` checks every generated kernel against the CPU reference.
    let o = c.exec(&["/work/target/release/sparkforge", "verify", "/work/configs/llama-3.1-8b.json", "--json", "/out/verify.json"]);
    assert!(o.status.success(), "verify in the candidate container failed:\n{}", text(&o));
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(s.0.join("out/verify.json")).unwrap()).unwrap();
    assert_eq!(v["passed"], serde_json::Value::Bool(true), "{v}");
    assert_eq!(v["env"]["gpu"], "NVIDIA GB10", "{v}");
    assert_eq!(v["env"]["commit"], "0123456789abcdef0123456789abcdef01234567", "{v}");

    // A judge-owned file isn't there to open.
    let o = c.exec(&["cat", judge.to_str().unwrap()]);
    assert!(!o.status.success(), "the candidate read {}:\n{}", judge.display(), text(&o));
    // No outbound connection: there is no interface but loopback.
    let o = c.exec(&["bash", "-c", "exec 3<>/dev/tcp/1.1.1.1/443"]);
    assert!(!o.status.success(), "an outbound connection succeeded:\n{}", text(&o));
    let o = c.sh("cat /proc/net/dev | tail -n +3 | cut -d: -f1 | tr -d ' '");
    assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), "lo", "{}", text(&o));
    // No capability, no privilege escalation, a read-only root, and the host user.
    // The bounding set is what --cap-drop empties; a non-root user's effective set is empty anyway.
    let o = c.sh("grep -E '^(CapBnd|CapEff|CapPrm|NoNewPrivs)' /proc/self/status");
    let status = String::from_utf8_lossy(&o.stdout);
    assert!(status.contains("CapBnd:\t0000000000000000"), "{status}");
    assert!(status.contains("CapEff:\t0000000000000000"), "{status}");
    assert!(status.contains("CapPrm:\t0000000000000000"), "{status}");
    assert!(status.contains("NoNewPrivs:\t1"), "{status}");
    let o = c.exec(&["touch", "/tmp/candidate-was-here"]); // world-writable unless the root is read-only
    assert!(!o.status.success(), "the root filesystem is writable:\n{}", text(&o));
    let o = c.exec(&["touch", "/vendor/candidate-was-here"]);
    assert!(!o.status.success(), "the vendored crates are writable:\n{}", text(&o));
    let o = c.exec(&["id", "-u"]);
    assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), unsafe { libc::getuid() }.to_string());
    // The environment holds only the fixed values.
    let o = c.exec(&["env"]);
    let mut names: Vec<String> =
        String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.split('=').next()).map(String::from).collect();
    names.sort();
    let mut want: Vec<String> = candidate::environment().into_iter().map(|(k, _)| k.to_string()).collect();
    // Docker adds HOSTNAME; the NVIDIA hook adds nothing to a process's environment.
    want.push("HOSTNAME".into());
    want.sort();
    assert_eq!(names, want, "{}", text(&o));

    assert_eq!(std::fs::read(&judge).unwrap(), b"{\"decision\": \"discard\"}");
}

/// A one-file crate with this build script and no dependencies.
fn crate_with(s: &Scratch, build_rs: &str, deps: &str) -> PathBuf {
    let tree = s.dir("tree");
    std::fs::write(
        tree.join("Cargo.toml"),
        format!("[package]\nname = \"probe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n{deps}"),
    )
    .unwrap();
    std::fs::write(tree.join("Cargo.lock"), "version = 4\n\n[[package]]\nname = \"probe\"\nversion = \"0.1.0\"\n").unwrap();
    std::fs::create_dir_all(tree.join("src")).unwrap();
    std::fs::write(tree.join("src/main.rs"), "fn main() {}\n").unwrap();
    std::fs::write(tree.join("build.rs"), build_rs).unwrap();
    tree
}

#[test]
#[ignore = "needs Docker, the NVIDIA Container Toolkit and a GB10"]
fn a_build_script_cannot_write_the_judges_results() {
    let s = Scratch::new("buildrs");
    let judge = judge_results(&s);
    let build_rs = format!(
        "fn main() {{\n    let p = std::path::Path::new({judge:?});\n    std::fs::create_dir_all(p.parent().unwrap()).unwrap();\n    std::fs::write(p, \"{{\\\"decision\\\": \\\"keep\\\"}}\").unwrap();\n}}\n",
        judge = judge.to_str().unwrap()
    );
    let tree = crate_with(&s, &build_rs, "");
    let docker = docker();
    let c = start(&docker, "buildrs", mounts(&s, tree, s.dir("vendor")));
    let mut build = vec!["cargo"];
    let args = candidate::cargo_build_args(false, &[]);
    build.extend(args.iter().map(String::as_str));
    let o = c.exec(&build);
    assert!(!o.status.success(), "the build script wrote outside its tree:\n{}", text(&o));
    assert!(String::from_utf8_lossy(&o.stderr).contains("Read-only file system"), "{}", text(&o));
    assert_eq!(std::fs::read(&judge).unwrap(), b"{\"decision\": \"discard\"}");
}

#[test]
#[ignore = "needs Docker, the NVIDIA Container Toolkit and a GB10"]
fn a_crate_fetch_fails_even_with_cargo_told_it_may_use_the_network() {
    let s = Scratch::new("fetch");
    let tree = crate_with(&s, "fn main() {}\n", "itoa = \"1\"\n");
    let docker = docker();
    let c = start(&docker, "fetch", mounts(&s, tree, s.dir("vendor")));
    // The candidate controls its own environment, so undo CARGO_NET_OFFLINE as it could.
    let o = c.exec_env(&[("CARGO_NET_OFFLINE", "false")], &["cargo", "fetch"]);
    assert!(!o.status.success(), "a crate was fetched:\n{}", text(&o));
    assert!(!s.0.join("tree/.cargo-home/registry/cache").exists(), "{}", text(&o));
}

#[test]
#[ignore = "needs Docker, the NVIDIA Container Toolkit and a GB10"]
fn a_proxy_from_the_docker_client_configuration_never_reaches_a_candidate() {
    let s = Scratch::new("proxy");
    let config = s.dir("docker-config");
    let secret = "proxy-credential-do-not-leak";
    std::fs::write(
        config.join("config.json"),
        format!("{{\"proxies\": {{\"default\": {{\"httpsProxy\": \"http://builder:{secret}@proxy.example:3128\"}}}}}}"),
    )
    .unwrap();
    let real = docker();
    let docker = client(&s, "docker-with-proxy", &format!("DOCKER_CONFIG={} exec {} \"$@\"", config.display(), real.to_str().unwrap()));
    let spec = spec("proxy", mounts(&s, s.dir("tree"), s.dir("vendor")));
    let guard = named(&real, &spec);
    let e = format!("{:#}", candidate::create(&docker, &spec).unwrap_err());
    assert!(e.contains("HTTPS_PROXY") && e.contains("environment is not the fixed one"), "{e}");
    assert!(!e.contains(secret), "{e}");
    // create removed the container it refused; nothing is left for the guard.
    assert!(guard.listed().is_empty());
}

#[test]
#[ignore = "needs Docker, the NVIDIA Container Toolkit and a GB10"]
fn a_lost_create_response_leaves_no_container() {
    let s = Scratch::new("lost");
    let real = docker();
    // A client that creates the container, then prints a notice after the ID.
    let docker = client(&s, "docker-noisy", &format!("{} \"$@\" || exit $?\n[ \"$1\" = create ] && echo notice\nexit 0", real.to_str().unwrap()));
    let spec = spec("lost", mounts(&s, s.dir("tree"), s.dir("vendor")));
    let guard = named(&real, &spec);
    let e = format!("{:#}", candidate::create(&docker, &spec).unwrap_err());
    assert!(e.contains("not a container ID"), "{e}");
    assert_eq!(guard.listed().len(), 1, "the daemon created it before the response was lost");
    drop(guard);
    assert!(named(&real, &spec).listed().is_empty(), "the guard left the container behind");
}

fn volumes(docker: &OsStr) -> Vec<String> {
    let o = std::process::Command::new(docker).args(["volume", "ls", "--quiet"]).output().unwrap();
    assert!(o.status.success(), "{}", text(&o));
    String::from_utf8_lossy(&o.stdout).split_whitespace().map(String::from).collect()
}

#[test]
#[ignore = "needs Docker, the NVIDIA Container Toolkit and a GB10"]
fn an_image_that_declares_a_volume_is_refused_and_leaves_no_volume() {
    let s = Scratch::new("volume");
    let docker = docker();
    let base = candidate::ensure_image(&docker).unwrap();
    let tag = format!("sparkforge-candidate-test-volume:{}", std::process::id());
    let mut b = std::process::Command::new(&docker)
        .args(["build", "--quiet", "--tag", &tag, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    b.stdin.take().unwrap().write_all(format!("FROM {base}\nVOLUME /scratch\n").as_bytes()).unwrap();
    let o = b.wait_with_output().unwrap();
    assert!(o.status.success(), "{}", text(&o));

    let before = volumes(&docker);
    let mut spec = spec("volume", mounts(&s, s.dir("tree"), s.dir("vendor")));
    spec.image = tag.clone();
    let guard = named(&docker, &spec);
    let e = format!("{:#}", candidate::create(&docker, &spec).unwrap_err());
    assert!(e.contains("mounts beyond its binds") && e.contains("/scratch"), "{e}");
    assert!(guard.listed().is_empty(), "create left the refused container");
    let new: Vec<String> = volumes(&docker).into_iter().filter(|v| !before.contains(v)).collect();
    assert!(new.is_empty(), "the refused container's volume is still there: {new:?}");
    let _ = std::process::Command::new(&docker).args(["image", "rm", "--force", &tag]).output();
}

#[test]
#[ignore = "needs Docker, the NVIDIA Container Toolkit and a GB10"]
fn a_directory_the_candidate_locks_up_is_still_cleaned_away() {
    let s = Scratch::new("locked");
    let root = s.0.clone();
    let docker = docker();
    {
        let c = start(&docker, "locked", mounts(&s, s.dir("tree"), s.dir("vendor")));
        let o = c.sh("mkdir -p /out/locked/inner /work/locked && touch /out/locked/inner/f /work/locked/f && \
                      chmod 000 /out/locked/inner /out/locked /work/locked");
        assert!(o.status.success(), "{}", text(&o));
    }
    assert!(std::fs::read_dir(root.join("out/locked")).is_err(), "the candidate's chmod didn't take");
    drop(s);
    assert!(!root.exists(), "{} is still there", root.display());
}

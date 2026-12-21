//! Machine-readable results for `verify --json` (spec `gpu-verification`) and
//! `generate --bench-ctx ... --json` (spec `gpu-runtime`), so the model-onboarding judge reads
//! numbers instead of parsing text. Host only: the GPU side fills these in, and `cargo test`
//! checks the layout without a GPU.
use crate::estimate::Row;
use anyhow::{Context, Result};
use serde::Serialize;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Where and from what a result was produced. A field is `None` when it couldn't be read.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Env {
    pub host: Option<String>,
    /// CUDA device name (`CudaContext::name`).
    pub gpu: Option<String>,
    /// NVIDIA kernel driver version (`/sys/module/nvidia/version`), for example `580.95.05`.
    pub nvidia_driver: Option<String>,
    /// CUDA driver API version (`cuDriverGetVersion`), for example `13.0`.
    pub cuda_driver_api: Option<String>,
    /// NVRTC version, which compiles the generated kernels, for example `13.0`.
    pub nvrtc: Option<String>,
    /// The commit this binary was built from, captured at build time (`build.rs`), so a binary
    /// reports its own source even after the checkout moves.
    pub commit: Option<String>,
    /// Whether that tree had uncommitted changes to tracked files when it was built.
    pub dirty: Option<bool>,
    /// Where the build read the commit: `git`, `spark-sync` (the `.sparkforge-owner` marker in a
    /// spark-5 rsync copy, which has no `.git`), or `env` (`SPARKFORGE_SOURCE_COMMIT`).
    pub commit_source: Option<String>,
}

impl Env {
    /// The fields the host can read: hostname and the build-time source revision. The GPU fields
    /// stay `None`. The revision is `None` when the build found none (a tree exported without
    /// Git metadata and no marker).
    pub fn host_side() -> Env {
        let built = |v: &'static str| Some(v.to_string()).filter(|v| !v.is_empty());
        let commit = built(env!("SPARKFORGE_COMMIT"));
        Env {
            host: hostname(),
            dirty: built(env!("SPARKFORGE_DIRTY")).map(|d| d == "1"),
            commit_source: commit.as_ref().map(|_| env!("SPARKFORGE_SOURCE").to_string()),
            commit,
            ..Env::default()
        }
    }
}

fn hostname() -> Option<String> {
    let mut buf = [0u8; 256];
    // SAFETY: the buffer is valid for its length, and gethostname writes at most that many bytes.
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
    if rc != 0 {
        return None;
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..end]).into_owned())
}

/// `major.minor` from a CUDA-style version number (`13000` -> `13.0`).
pub fn cuda_version(v: i32) -> String {
    format!("{}.{}", v / 1000, (v % 1000) / 10)
}

/// One `verify` row.
#[derive(Clone, Debug, Serialize)]
pub struct VerifyRecord {
    pub kernel: String,
    pub case: String,
    /// Worst scaled error; `null` when infinite or NaN (a failed launch, a non-finite output, or a
    /// generated kernel no check covered), since JSON has no infinity.
    pub worst_error: f64,
    pub tolerance: f64,
    pub passed: bool,
    /// True when the row checks a kernel `verify --allow-gaps` planned in place of the model's own
    /// ([`crate::gaps::PlainForm`]): it passing verifies nothing about the model.
    pub stand_in: bool,
    /// True when the row checks the model's own kernels but an unread key the plan ignores may
    /// change what they compute, or nothing has checked the planner against the model's family
    /// ([`crate::gaps::StandIns::unknown`]): a pass says nothing certain about the model, so it is
    /// not counted in `verified`.
    pub behaviour_unknown: bool,
    /// True when the check did not run because an input it needs was not given (`case` says
    /// which): not passed, not counted as a failure, not counted in `verified`.
    pub skipped: bool,
    pub us: Option<f64>,
    pub gbs: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct VerifyReport {
    /// True when every row passed or was skipped, which is when `verify` exits zero. A stand-in row
    /// can only make it false: one that fails is still a broken kernel, and one that passes is not
    /// counted in `verified`. A skipped row is counted in `skipped_checks`, never in `verified`.
    pub passed: bool,
    /// Rows whose check did not run because an input it needs was not given.
    pub skipped_checks: usize,
    /// True when `verify --allow-gaps` planned around blocking gaps: the rows cover only the part
    /// of the config the planner can plan, so a pass is not a pass for the whole model.
    pub partial: bool,
    /// Rows that passed and check the model's own kernels, with nothing that leaves their behaviour
    /// for the model unknown (an unread key that may change them, or an unchecked family).
    pub verified: usize,
    /// Stand-in rows, passed or not; none are counted in `verified`.
    pub stand_ins: usize,
    /// Rows whose behaviour for the model is unknown, because an unread key may change them or
    /// nothing has checked the family, passed or not; none are counted in `verified`.
    pub behaviour_unknown: usize,
    /// The blocking gaps the plan set aside, empty unless partial: the work still open for this model.
    pub skipped: Vec<SkippedGap>,
    pub tolerance: f64,
    pub rows: Vec<VerifyRecord>,
    pub env: Env,
}

/// A gap `verify --allow-gaps` set aside: a `sparkforge gaps` record without its value, plus what
/// the plan has in its place. The verify result is shared more widely than the config (a CI
/// artifact, the judge's results), and an unread key may hold anything, a credential included, so
/// the value stays in the config and in the owner-only `gaps --json` report.
#[derive(Clone, Debug, Serialize)]
pub struct SkippedGap {
    pub kind: crate::gaps::GapKind,
    pub path: String,
    pub reason: String,
    /// What the plan has in place of a removed feature ([`crate::gaps::PlainForm::replaced_by`]);
    /// null for an unread key, an unknown family, or a gap with no plain form.
    pub replaced_by: Option<String>,
    /// The generated kernels the plain form replaced, so their rows are stand-ins.
    pub stand_in_kernels: Vec<String>,
}

impl From<&crate::gaps::Gap> for SkippedGap {
    fn from(g: &crate::gaps::Gap) -> Self {
        SkippedGap { kind: g.kind, path: g.path.clone(), reason: g.reason.clone(), replaced_by: None, stand_in_kernels: vec![] }
    }
}

/// The report for `verify`'s rows, with the same pass rule as its text output (`err < tol`), the
/// rows that check `stand_ins` or whose behaviour it leaves unknown, and the blocking gaps
/// `verify --allow-gaps` skipped (none for a plain `verify`, with neither).
pub fn verify_report(rows: &[Row], tol: f64, env: Env, skipped: Vec<SkippedGap>, stand_ins: &crate::gaps::StandIns) -> VerifyReport {
    let rows: Vec<VerifyRecord> = rows.iter().map(|r| VerifyRecord {
        kernel: r.kernel.clone(),
        case: r.case.clone(),
        worst_error: r.err,
        tolerance: tol,
        passed: !r.skipped && r.err < tol,
        stand_in: stand_ins.row(r),
        behaviour_unknown: stand_ins.unknown(r),
        skipped: r.skipped,
        us: r.us,
        gbs: r.gbs,
    }).collect();
    VerifyReport {
        passed: rows.iter().all(|r| r.passed || r.skipped),
        skipped_checks: rows.iter().filter(|r| r.skipped).count(),
        partial: !skipped.is_empty(),
        verified: rows.iter().filter(|r| r.passed && !r.stand_in && !r.behaviour_unknown).count(),
        stand_ins: rows.iter().filter(|r| r.stand_in).count(),
        behaviour_unknown: rows.iter().filter(|r| r.behaviour_unknown).count(),
        skipped,
        tolerance: tol,
        rows,
        env,
    }
}

/// The line `verify --allow-gaps` ends a partial result with.
pub fn partial_summary(r: &VerifyReport) -> String {
    format!("{} check(s) verified for this model, {} stand-in(s) not counted, {} check(s) whose behaviour for this model is unknown not counted, {} gap(s) open",
        r.verified, r.stand_ins, r.behaviour_unknown, r.skipped.len())
}

/// One context length of the decode bench.
#[derive(Debug, Serialize)]
pub struct BenchContext {
    pub ctx: usize,
    /// The timed steps' positions, `from..to`.
    pub positions: [usize; 2],
    /// Each timed step, from CUDA events recorded between graph replays in a second pass over the
    /// same positions, after the wall-clock measurement, so the events never add to `mean_ms`.
    pub step_ms: Vec<f64>,
    pub median_ms: f64,
    /// Wall-clock mean over the timed steps: the ms per token the text output prints.
    pub mean_ms: f64,
    /// `1000 / mean_ms`, as printed.
    pub tok_s: f64,
    /// The planner's ceiling over the same positions.
    pub ceiling_tok_s: f64,
}

/// The decode bench's reference check (`generate --check N`): skipped, or the positions checked
/// against the CPU reference, the worst logits error and whether it is under the tolerance (the
/// rule `generate` exits non-zero on). `argmax_agree` counts positions where the greedy token
/// matched the reference's; it is reported, not part of the pass rule.
#[derive(Debug, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum Check {
    Skipped,
    Passed { positions: usize, worst_error: f64, tolerance: f64, argmax_agree: usize },
    Failed { positions: usize, worst_error: f64, tolerance: f64, argmax_agree: usize },
}

impl Check {
    /// `Skipped` for no positions; otherwise `Passed` only when `worst_error < tolerance` (so a NaN
    /// worst error fails, and serializes as `null`).
    pub fn new(positions: usize, worst_error: f64, tolerance: f64, argmax_agree: usize) -> Check {
        match positions {
            0 => Check::Skipped,
            _ if worst_error < tolerance => Check::Passed { positions, worst_error, tolerance, argmax_agree },
            _ => Check::Failed { positions, worst_error, tolerance, argmax_agree },
        }
    }
}

#[derive(Debug, Serialize)]
pub struct BenchReport {
    /// The reference check, so a report saved from a run that failed it says so.
    pub check: Check,
    pub contexts: Vec<BenchContext>,
    pub env: Env,
}

impl BenchContext {
    pub fn new(ctx: usize, positions: [usize; 2], step_ms: Vec<f64>, mean_ms: f64, ceiling_tok_s: f64) -> Self {
        BenchContext { ctx, positions, median_ms: median(&step_ms), step_ms, mean_ms, tok_s: 1e3 / mean_ms, ceiling_tok_s }
    }
}

/// The middle value, or the mean of the two middle values; NaN for an empty slice.
pub fn median(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

/// Refuses a report path that is one of the command's inputs, so `verify configs/x.json --json
/// configs/x.json` fails before it runs instead of replacing the config. `inputs` are files, or
/// checkpoint directories standing for the files the loader reads in them ([`checkpoint_input`]),
/// so a report written into a checkpoint directory can be refreshed. The test is file identity
/// (device and inode, following symlinks), so the same path spelled differently, a symlink to an
/// input and a hard link to one are all refused. A `dest` that does not exist yet is no input,
/// unless it would add a file the loader reads to a checkpoint directory in `inputs` (a new
/// `ckpt/run.safetensors` would block the next run). A `dest` whose metadata cannot be read for
/// another reason is an error, not a pass. [`write_atomic`] repeats both tests just before it
/// publishes.
pub fn refuse_input(dest: &Path, inputs: &[&Path]) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    match std::fs::metadata(dest) {
        Ok(d) => refuse_id((d.dev(), d.ino()), dest, &input_files(inputs)?),
        Err(e) if absent(&e) => {
            let (Some(name), Some(dir)) = (dest.file_name(), dest.parent()) else { return Ok(()) };
            let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
            match std::fs::metadata(dir) {
                Ok(m) => refuse_checkpoint_name((m.dev(), m.ino()), name, dest, inputs),
                Err(e) if absent(&e) => Ok(()),
                Err(e) => Err(e).with_context(|| format!("reading {}", dir.display())),
            }
        }
        Err(e) => Err(e).with_context(|| format!("reading {}", dest.display())),
    }
}

/// Whether a lookup error means the entry does not exist.
fn absent(e: &std::io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::ENOENT | libc::ENOTDIR))
}

/// Refuses a new [`checkpoint_input`] file `name` in the directory `dir`, when `dir` is one of the
/// checkpoint directories in `inputs`.
fn refuse_checkpoint_name(dir: FileId, name: &std::ffi::OsStr, dest: &Path, inputs: &[&Path]) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    if !checkpoint_input(name) { return Ok(()) }
    for &input in inputs {
        if std::fs::metadata(input).is_ok_and(|m| m.is_dir() && (m.dev(), m.ino()) == dir) {
            anyhow::bail!("--json {} names a file the loader reads in the checkpoint {}; refusing to overwrite it", dest.display(), input.display());
        }
    }
    Ok(())
}

/// Whether the loader reads the checkpoint file `name`: the config, the shard index and the
/// shards.
pub fn checkpoint_input(name: &std::ffi::OsStr) -> bool {
    name.to_str().is_some_and(|n| n == "config.json" || n.ends_with(".safetensors") || n.ends_with(".safetensors.index.json"))
}

type FileId = (u64, u64);

/// The identity of each existing file `inputs` names; a directory stands for its
/// [`checkpoint_input`] entries.
fn input_files(inputs: &[&Path]) -> Result<Vec<(PathBuf, FileId)>> {
    use std::os::unix::fs::MetadataExt;
    let mut files = Vec::new();
    for &input in inputs {
        let Ok(m) = std::fs::metadata(input) else { continue };
        if !m.is_dir() {
            files.push((input.to_path_buf(), (m.dev(), m.ino())));
            continue;
        }
        for e in std::fs::read_dir(input).with_context(|| format!("reading {}", input.display()))? {
            let p = e?.path();
            if !p.file_name().is_some_and(checkpoint_input) { continue }
            if let Ok(m) = std::fs::metadata(&p) { files.push((p, (m.dev(), m.ino()))) }
        }
    }
    Ok(files)
}

fn refuse_id(id: FileId, dest: &Path, inputs: &[(PathBuf, FileId)]) -> Result<()> {
    match inputs.iter().find(|(_, i)| *i == id) {
        Some((p, _)) => anyhow::bail!("--json {} is the input {}; refusing to overwrite it", dest.display(), p.display()),
        None => Ok(()),
    }
}

/// Writes `value` as pretty JSON with a trailing newline, atomically, never over one of `inputs`
/// ([`write_atomic`]).
pub fn write_json(path: &Path, inputs: &[&Path], value: &impl Serialize) -> Result<()> {
    let text = serde_json::to_string_pretty(value)? + "\n";
    write_atomic(path, inputs, text.as_bytes(), |f, b| f.write_all(b))
}

/// Writes `bytes` with `write` to a new temporary file beside `path`, syncs it, and renames it
/// over `path`. A failure at any step removes the temporary file and leaves an existing `path`
/// as it was, so a failed refresh never destroys the last complete report. The rename replaces a
/// symlink at `path` instead of writing through it. `write` is a parameter so a test can inject a
/// partial write or a change made while the report is written.
///
/// `path`'s directory is opened once, and every later step (the temporary file, the mode, the
/// input check, the rename) names entries relative to that descriptor, so retargeting a symlink
/// in `path` while the report is written cannot move where it lands. Just before the rename, the
/// entry it would replace is checked against `inputs` as [`refuse_input`] does, through the same
/// descriptor.
///
/// The temporary name is `.sparkforge-<pid>-<n>.tmp`, at most 47 bytes and not derived from
/// `path`'s, so any destination name the file system accepts works here, except one matching that
/// pattern (ignoring ASCII case): a report there could replace another write's temporary file.
/// A path ending in `/` or `/.` is refused, since it names a directory. A candidate already
/// present, or that the file system resolves to `path`'s entry (a case-insensitive alias), is
/// skipped, so the report stays invisible until the rename and overlapping writes never share or
/// delete each other's files: only a file this call created is removed. Just before the rename,
/// the temporary entry must still be the file this call wrote. It is created mode 0600, so it is
/// private while written; before the rename it takes the mode of an existing regular file at
/// `path`, so a refresh never widens a report's mode bits. A new report stays 0600.
///
/// After the rename the directory is synced. An I/O error there is returned, because the report
/// may not survive a crash; a file system that cannot sync a directory (EINVAL, ENOTSUP) is not
/// an error.
///
/// Known limits, out of scope because every Spark runs as one account: only the mode bits carry
/// over, so an extended ACL on an existing report is not copied to its replacement; `path`'s
/// directory must be readable as well as writable and searchable (a mode-0300 drop directory
/// fails); and the input check reads `inputs` again at publication, so retargeting both an input
/// symlink and a report-directory symlink during one run can slip past it.
pub fn write_atomic(path: &Path, inputs: &[&Path], bytes: &[u8], write: impl FnOnce(&mut std::fs::File, &[u8]) -> std::io::Result<()>) -> Result<()> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let ctx = || format!("writing {}", path.display());
    let raw = path.as_os_str().as_bytes();
    let name = path.file_name().filter(|_| !raw.ends_with(b"/") && !raw.ends_with(b"/.")).with_context(|| format!("{} names no file", path.display()))?;
    if staging_name(name.as_bytes()) {
        anyhow::bail!("--json {}: names like .sparkforge-<pid>-<n>.tmp are reserved for temporary files", path.display());
    }
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let dir = std::fs::File::open(dir).with_context(ctx)?;
    let cname = std::ffi::CString::new(name.as_bytes()).with_context(ctx)?;
    let (mut f, tmp) = at::stage(&dir, &cname, || NEXT.fetch_add(1, Ordering::Relaxed)).with_context(ctx)?;
    let me = f.metadata().map(|m| (m.dev(), m.ino())).ok();
    // Set once the temporary entry is not this call's file: renamed into place, or replaced.
    let mut gone = false;
    let result = (|| -> Result<()> {
        write(&mut f, bytes)?;
        if let Some(mode) = at::stat(&dir, &cname, false)?.filter(|st| st.regular).map(|st| st.mode) {
            f.set_permissions(std::fs::Permissions::from_mode(mode & 0o7777))?;
        }
        f.sync_all()?;
        match at::stat(&dir, &cname, true)? {
            Some(st) => refuse_id(st.id, path, &input_files(inputs)?)?,
            None => {
                let d = dir.metadata()?;
                refuse_checkpoint_name((d.dev(), d.ino()), name, path, inputs)?;
            }
        }
        let me = me.context("reading the temporary file's identity")?;
        if at::stat(&dir, &tmp, false)?.map(|st| st.id) != Some(me) {
            gone = true;
            anyhow::bail!("the temporary file {} was replaced while the report was written", tmp.to_string_lossy());
        }
        at::rename(&dir, &tmp, &cname)?;
        gone = true;
        dir_synced(dir.sync_all()).context("the report was renamed into place, but syncing its directory failed, so it may not survive a crash")
    })();
    // Only this call's own file is removed: a staging entry another process replaced stays.
    if let (true, false, Some(me)) = (result.is_err(), gone, me) {
        at::unlink_if_ours(&dir, &tmp, me);
    }
    result.with_context(ctx)
}

/// Whether `name` matches the temporary-file pattern `.sparkforge-*.tmp`, ignoring ASCII case.
fn staging_name(name: &[u8]) -> bool {
    let (pre, suf) = (b".sparkforge-", b".tmp");
    name.len() >= pre.len() + suf.len() && name[..pre.len()].eq_ignore_ascii_case(pre) && name[name.len() - suf.len()..].eq_ignore_ascii_case(suf)
}

/// A directory sync's result, with "this file system cannot sync a directory" (EINVAL, ENOTSUP)
/// counted as success.
fn dir_synced(r: std::io::Result<()>) -> std::io::Result<()> {
    match r {
        Err(e) if matches!(e.raw_os_error(), Some(libc::EINVAL | libc::ENOTSUP)) => Ok(()),
        r => r,
    }
}

/// File operations relative to an open directory (`openat`, `fstatat`, `renameat`, `unlinkat`).
mod at {
    use std::ffi::{CStr, CString};
    use std::fs::File;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd};
    pub struct Stat {
        pub id: super::FileId,
        pub mode: u32,
        pub regular: bool,
    }

    /// Creates a new file mode 0600 in `dir` under the first name `.sparkforge-<pid>-<n>.tmp`, `n`
    /// from `next`, that does not exist yet and that the file system does not resolve to `name`'s
    /// entry (a differently cased alias on a case-insensitive file system).
    /// A candidate it created but could not check (for example, ENAMETOOLONG looking up an
    /// over-long `name`) is removed before the error is returned, if the entry is still that file.
    /// Removal is best effort, as in [`super::write_atomic`]'s cleanup: a failed unlink is not
    /// reported, since it needs the directory to lose write access during the call; if fstat on
    /// the new descriptor fails, the file stays, since it cannot be identified; and a replacement
    /// renamed in between the identity check and the unlink would be removed, since POSIX has no
    /// identity-checked unlink (out of scope: every Spark runs as one account).
    pub fn stage(dir: &File, name: &CStr, mut next: impl FnMut() -> u64) -> io::Result<(File, CString)> {
        use std::os::unix::fs::MetadataExt;
        for _ in 0..64 {
            let c = CString::new(format!(".sparkforge-{}-{}.tmp", std::process::id(), next()))?;
            let flags = libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC;
            // SAFETY: `c` is NUL-terminated and outlives the call; a non-negative result is a new fd we own.
            let fd = unsafe { libc::openat(dir.as_raw_fd(), c.as_ptr(), flags, 0o600 as libc::c_uint) };
            if fd < 0 {
                let e = io::Error::last_os_error();
                if e.kind() != io::ErrorKind::AlreadyExists { return Err(e) }
                continue;
            }
            // SAFETY: `fd` is a new descriptor nothing else owns.
            let f = unsafe { File::from_raw_fd(fd) };
            // The file exists from here on, so an error before it is handed back removes it, but
            // only while the entry is still this file: another process may have replaced it.
            // Without the file's identity it cannot be told apart from a replacement, so a failed
            // fstat returns without removing it.
            let m = f.metadata()?;
            let me = (m.dev(), m.ino());
            match stat(dir, name, false) {
                Ok(Some(st)) if st.id == me => unlink(dir, &c),
                Ok(_) => return Ok((f, c)),
                Err(e) => {
                    unlink_if_ours(dir, &c, me);
                    return Err(e);
                }
            }
        }
        Err(io::Error::new(io::ErrorKind::AlreadyExists, "no free temporary file name"))
    }

    /// `dir/name`'s identity and mode, following a symlink when `follow`; None if it does not
    /// exist (ENOENT, or ENOTDIR through a symlink), and any other lookup error as an error, so a
    /// failed lookup never reads as "nothing there".
    pub fn stat(dir: &File, name: &CStr, follow: bool) -> io::Result<Option<Stat>> {
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        let flags = if follow { 0 } else { libc::AT_SYMLINK_NOFOLLOW };
        // SAFETY: `st` is written in full when fstatat returns 0, and read only then.
        let st = unsafe {
            if libc::fstatat(dir.as_raw_fd(), name.as_ptr(), st.as_mut_ptr(), flags) != 0 {
                let e = io::Error::last_os_error();
                return if super::absent(&e) { Ok(None) } else { Err(e) };
            }
            st.assume_init()
        };
        let mode = st.st_mode as u32;
        #[allow(clippy::unnecessary_cast)]
        let id = (st.st_dev as u64, st.st_ino as u64);
        Ok(Some(Stat { id, mode, regular: mode & libc::S_IFMT as u32 == libc::S_IFREG as u32 }))
    }

    pub fn rename(dir: &File, from: &CStr, to: &CStr) -> io::Result<()> {
        // SAFETY: both names are NUL-terminated and outlive the call.
        match unsafe { libc::renameat(dir.as_raw_fd(), from.as_ptr(), dir.as_raw_fd(), to.as_ptr()) } {
            0 => Ok(()),
            _ => Err(io::Error::last_os_error()),
        }
    }

    pub fn unlink(dir: &File, name: &CStr) {
        // SAFETY: `name` is NUL-terminated and outlives the call.
        unsafe { libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), 0) };
    }

    /// Unlinks `dir/name` only if it is still the file `me` (device, inode), so a failure path
    /// never removes a file another process put under that name.
    pub fn unlink_if_ours(dir: &File, name: &CStr, me: super::FileId) {
        if stat(dir, name, false).ok().flatten().is_some_and(|st| st.id == me) {
            unlink(dir, name);
        }
    }

    #[cfg(test)]
    mod tests {
        /// A new private directory for one test: a non-recursive mkdir under an unpredictable
        /// name, retried on any existing entry, so a test never reuses or deletes a directory it
        /// didn't create. The crate's version of `tests/common::dir`.
        fn scratch(name: &str) -> std::path::PathBuf {
            use std::os::unix::fs::DirBuilderExt;
            use std::sync::atomic::{AtomicU64, Ordering};
            static N: AtomicU64 = AtomicU64::new(0);
            loop {
                let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
                let d = std::env::temp_dir().join(format!("sparkforge-test-{}-{nanos}-{}-{name}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
                match std::fs::DirBuilder::new().mode(0o700).create(&d) {
                    Ok(()) => return d,
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("creating {}: {e}", d.display()),
                }
            }
        }

        #[test]
        fn the_staging_name_skips_occupied_names_and_aliases_of_the_report() {
            // codex-review fp:f9dd7e8c5e61: a candidate left by an earlier process with the same ID
            // is skipped and kept. fp:87969b6b029b: a report name the file system resolves to the
            // next candidate (a different case, on a case-insensitive file system) is skipped too,
            // so the staging file is never the report itself.
            use std::os::unix::fs::MetadataExt;
            let dir = scratch("stage");
            let pid = std::process::id();
            std::fs::write(dir.join(format!(".sparkforge-{pid}-0.tmp")), "left over").unwrap();
            let name = format!(".SPARKFORGE-{pid}-1.TMP");
            let d = std::fs::File::open(&dir).unwrap();
            let mut n = 0;
            let (f, tmp) = super::stage(&d, &std::ffi::CString::new(name.clone()).unwrap(), || { n += 1; n - 1 }).unwrap();
            assert_eq!(std::fs::read_to_string(dir.join(format!(".sparkforge-{pid}-0.tmp"))).unwrap(), "left over");
            let staged = f.metadata().unwrap().ino();
            assert!(std::fs::metadata(dir.join(&name)).map_or(true, |m| m.ino() != staged), "{tmp:?} is an alias of {name}");
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn failure_cleanup_removes_only_the_callers_own_file() {
            // codex-review fp:c008c27e1d5b: a staging name another process replaced keeps the
            // replacement; the caller's own file is removed.
            use std::os::unix::fs::MetadataExt;
            let dir = scratch("ours");
            let d = std::fs::File::open(&dir).unwrap();
            let name = std::ffi::CString::new("staged.tmp").unwrap();
            std::fs::write(dir.join("staged.tmp"), "mine").unwrap();
            let m = std::fs::metadata(dir.join("staged.tmp")).unwrap();
            let me = (m.dev(), m.ino());
            std::fs::write(dir.join("other"), "theirs").unwrap();
            std::fs::rename(dir.join("other"), dir.join("staged.tmp")).unwrap();
            super::unlink_if_ours(&d, &name, me);
            assert_eq!(std::fs::read_to_string(dir.join("staged.tmp")).unwrap(), "theirs");
            let m = std::fs::metadata(dir.join("staged.tmp")).unwrap();
            super::unlink_if_ours(&d, &name, (m.dev(), m.ino()));
            assert!(!dir.join("staged.tmp").exists());
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn only_a_directory_sync_that_cannot_work_counts_as_synced() {
            // codex-review fp:ff7b35cf9377: an I/O error syncing the directory is returned.
            let os = std::io::Error::from_raw_os_error;
            assert!(super::super::dir_synced(Ok(())).is_ok());
            assert!(super::super::dir_synced(Err(os(libc::EINVAL))).is_ok());
            assert!(super::super::dir_synced(Err(os(libc::ENOTSUP))).is_ok());
            assert_eq!(super::super::dir_synced(Err(os(libc::EIO))).unwrap_err().raw_os_error(), Some(libc::EIO));
        }
    }
}

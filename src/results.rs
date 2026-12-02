//! Machine-readable results for `verify --json` (spec `gpu-verification`) and
//! `generate --bench-ctx ... --json` (spec `gpu-runtime`), so the model-onboarding judge reads
//! numbers instead of parsing text. Host only: the GPU side fills these in, and `cargo test`
//! checks the layout without a GPU.
use crate::estimate::Row;
use anyhow::{Context, Result};
use serde::Serialize;
use std::io::Write;
use std::path::Path;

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
    pub us: Option<f64>,
    pub gbs: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct VerifyReport {
    /// True when every row passed, which is when `verify` exits zero.
    pub passed: bool,
    pub tolerance: f64,
    pub rows: Vec<VerifyRecord>,
    pub env: Env,
}

/// The report for `verify`'s rows, with the same pass rule as its text output (`err < tol`).
pub fn verify_report(rows: &[Row], tol: f64, env: Env) -> VerifyReport {
    let rows: Vec<VerifyRecord> = rows.iter().map(|r| VerifyRecord {
        kernel: r.kernel.clone(),
        case: r.case.clone(),
        worst_error: r.err,
        tolerance: tol,
        passed: r.err < tol,
        us: r.us,
        gbs: r.gbs,
    }).collect();
    VerifyReport { passed: rows.iter().all(|r| r.passed), tolerance: tol, rows, env }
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
/// directories standing for every entry directly inside them (a checkpoint directory). The test
/// is file identity (device and inode, following symlinks), so the same path spelled
/// differently, a symlink to an input and a hard link to one are all refused. A `dest` that does
/// not exist yet is no input.
pub fn refuse_input(dest: &Path, inputs: &[&Path]) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let Ok(d) = std::fs::metadata(dest) else { return Ok(()) };
    let id = |m: &std::fs::Metadata| (m.dev(), m.ino());
    for &input in inputs {
        let Ok(m) = std::fs::metadata(input) else { continue };
        let same = |p: &Path, m: &std::fs::Metadata| -> Result<()> {
            anyhow::ensure!(id(m) != id(&d), "--json {} is the input {}; refusing to overwrite it", dest.display(), p.display());
            Ok(())
        };
        if !m.is_dir() {
            same(input, &m)?;
            continue;
        }
        for e in std::fs::read_dir(input).with_context(|| format!("reading {}", input.display()))? {
            let p = e?.path();
            if let Ok(m) = std::fs::metadata(&p) { same(&p, &m)? }
        }
    }
    Ok(())
}

/// Writes `value` as pretty JSON with a trailing newline, atomically ([`write_atomic`]).
pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let text = serde_json::to_string_pretty(value)? + "\n";
    write_atomic(path, text.as_bytes(), |f, b| f.write_all(b))
}

/// Writes `bytes` with `write` to a new temporary file beside `path`, syncs it, and renames it
/// over `path`. A failure at any step removes the temporary file and leaves an existing `path`
/// as it was, so a failed refresh never destroys the last complete report. The rename replaces a
/// symlink at `path` instead of writing through it. `write` is a parameter so a test can inject a
/// partial write.
///
/// The temporary file's name is unique to this call (process ID and a per-process counter), and
/// only a file this call created is removed, so overlapping writes never delete each other's. The
/// name does not include `path`'s, so it is at most 47 bytes and any destination name the file
/// system accepts also works here. It is created mode 0600, so it is private while written; before
/// the rename it takes the mode of an existing regular file at `path`, so a refresh never widens
/// a report's permissions. A new report stays 0600.
///
/// Known limit: only the mode bits carry over, so an extended ACL on an existing report is not
/// copied to its replacement. Every Spark runs as one account, so no other user's access depends
/// on one.
pub fn write_atomic(path: &Path, bytes: &[u8], write: impl FnOnce(&mut std::fs::File, &[u8]) -> std::io::Result<()>) -> Result<()> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    path.file_name().with_context(|| format!("{} names no file", path.display()))?;
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let tmp = dir.join(format!(".sparkforge-{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)
        .with_context(|| format!("writing {}", path.display()))?;
    let result = (|| {
        write(&mut f, bytes)?;
        if let Some(old) = std::fs::symlink_metadata(path).ok().filter(|m| m.file_type().is_file()) {
            f.set_permissions(std::fs::Permissions::from_mode(old.permissions().mode() & 0o7777))?;
        }
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.with_context(|| format!("writing {}", path.display()))
}

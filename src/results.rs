//! Machine-readable results for `verify --json` (spec `gpu-verification`) and
//! `generate --bench-ctx ... --json` (spec `gpu-runtime`), so the model-onboarding judge reads
//! numbers instead of parsing text. Host only: the GPU side fills these in, and `cargo test`
//! checks the layout without a GPU.
use crate::estimate::Row;
use anyhow::{Context, Result};
use serde::Serialize;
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
    /// `git rev-parse HEAD` of the source tree this binary was built from, read at run time.
    pub commit: Option<String>,
    /// Whether that tree had uncommitted changes.
    pub dirty: Option<bool>,
}

impl Env {
    /// The fields the host can read: hostname and source commit. The GPU fields stay `None`.
    pub fn host_side() -> Env {
        let git = |args: &[&str]| {
            std::process::Command::new("git").arg("-C").arg(env!("CARGO_MANIFEST_DIR")).args(args).output().ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        };
        Env {
            host: hostname(),
            commit: git(&["rev-parse", "HEAD"]),
            dirty: git(&["status", "--porcelain", "--untracked-files=no"]).map(|s| !s.is_empty()),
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
    /// Each timed step, from CUDA events recorded between graph replays.
    pub step_ms: Vec<f64>,
    pub median_ms: f64,
    /// Wall-clock mean over the timed steps: the ms per token the text output prints.
    pub mean_ms: f64,
    /// `1000 / mean_ms`, as printed.
    pub tok_s: f64,
    /// The planner's ceiling over the same positions.
    pub ceiling_tok_s: f64,
}

#[derive(Debug, Serialize)]
pub struct BenchReport {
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

/// Writes `value` as pretty JSON with a trailing newline.
pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(value)? + "\n").with_context(|| format!("writing {}", path.display()))
}

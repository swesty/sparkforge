//! On-GPU check of every generated kernel against a CPU reference, plus optional timing.
//! Needs `--features cuda` and a GB10. Inputs are random bf16 in [-1, 1).
//!
//! Error metric, per element: |gpu - ref| / (|ref| + 0.01 * max|ref|). A kernel passes when the
//! worst element is below 1/64 (about two bf16 ulps). References are computed in f64 from the
//! same bf16 inputs the GPU sees, so input rounding is not counted as kernel error.
use crate::codegen::{Generated, KernelEntry};
use crate::plan::Plan;
use crate::runtime::Engine;
use anyhow::{Context, Result};
use cudarc::driver::sys::CUevent_flags;
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

pub const TOL: f64 = 1.0 / 64.0;

/// Recurrent steps the `gdn_recurrence` check runs against the f64 reference.
pub const GDN_STEPS: usize = 1000;
/// The recurrence's time budget per layer, for 6.3 MB of FP32 state read and written (the GDN decode bar).
pub const GDN_BUDGET_US: f64 = 35.0;

pub use crate::reference::{bf2f, f2bf};
use crate::reference::Rng;

mod block_round;
pub mod drafter;
mod gdn_prefill;
pub mod gdn_widths;
mod hc_prefill;
mod input_prefill;
mod moe_layer_prefill;
mod moe_prefill;
mod mx8_rows;
mod qsa_prefill;
mod accept;
mod mtp_input;
mod draft_selection;
mod mtp_prefill;
mod round_graph;
mod shared_drafts;
mod speculate;
mod mtp_layer;
mod ple_rows;
mod ple_prefill_rows;
mod state_select;
mod verify_pass;
mod verify_rows;

/// Layers of random weights the decode-step check runs.
pub const STEP_LAYERS: usize = 2;

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

pub use crate::estimate::{max_err, max_err_scaled, token_estimate_us, Row};
pub use block_round::{block_round, changing_rounds, compare_runs, record_scores, recorded_drafts_are_the_rounds, time_counts, Models, Replay, Timed};
pub use mtp_layer::mtp_layer;
pub use mtp_prefill::mtp_prefill;
pub use round_graph::round_graph;
pub use shared_drafts::shared_drafts;
pub use speculate::{speculate, speculate_chunked};
pub use verify_pass::verify_pass;

pub struct Opts {
    pub bench: bool,
    pub seed: u64,
    /// CUDA headers for NVRTC, for the second engine the binding check compiles.
    pub cuda_include: String,
    /// Also check each BF16 and MXFP8 width variant with K-chunked staging and with x read
    /// through L1/L2, and with `bench` time them beside the generated kernel (task 3.2).
    pub width_staging: bool,
    /// Route files from a real prefill for the grouped NVFP4 prefill checks (`--moe-routes`);
    /// without them those checks are skipped rows.
    pub moe_routes: Option<std::path::PathBuf>,
}

fn cfg(grid: [u32; 3], block: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid[0], grid[1], grid[2]), block_dim: (block, 1, 1), shared_mem_bytes: smem }
}

/// Untimed launches `time_us` runs before its timed ones.
const WARMUPS: u32 = 3;

/// Mean microseconds of `iters` launches of `f`, back to back on `s` behind [`WARMUPS`] untimed
/// ones, for a row that reads the same data every launch, or gigabytes between two reads of the
/// same bytes. A `verify --bench` row that indexes copies of its data uses [`time_us_rotated`], even
/// when its data is large enough that there is one copy.
fn time_us(s: &Arc<CudaStream>, iters: u32, f: impl FnMut(u32) -> Result<()>) -> Result<f64> {
    time_us_from(s, 0, iters, f)
}

/// Reads 3 x L2 of a scratch buffer of its own before a rotated series ([`time_us_rotated`]). The
/// buffer is allocated once, so a row that fills memory cannot leave its own series without one.
struct Evictor {
    flush: CudaFunction,
    scratch: CudaSlice<u8>,
}

impl Evictor {
    fn new(e: &Engine, cuda_include: &str, l2_bytes: u64) -> Result<Self> {
        // SAFETY: the buffer is left uninitialised; `read_flush` only reads it, and any bytes do.
        let scratch = unsafe { e.stream().alloc::<u8>(3 * l2_bytes as usize) }.context("the L2 eviction buffer")?;
        Ok(Self { flush: read_flush(e, cuda_include)?, scratch })
    }

    /// Evicts L2 on `s` and waits for it: a short row queued right behind the read runs slower
    /// (`rmsnorm` by 11 to 15%, SHA-1341).
    fn evict(&self, s: &Arc<CudaStream>) -> Result<()> {
        launch_read_flush(s, &self.flush, &self.scratch)?;
        Ok(s.synchronize()?)
    }
}

/// [`time_us`] for a row whose launch `i` reads copy `i % copies`, so that it reads DRAM: L2 is
/// evicted first, and the timed launches are `f(WARMUPS..WARMUPS + iters)`, so each reads a copy
/// not read since the eviction or read a full rotation before. Without the eviction some of the
/// copies setup had just written were still in L2 when the timed launches read them, and short rows
/// read up to 13% low; with the timed launches numbered from 0, `gdn_recurrence` read its warm-ups'
/// states again (SHA-1341). An untimed rotation in place of the eviction did not clear setup's
/// writes, and rotating up to 12 x L2 did not replace it.
fn time_us_rotated(s: &Arc<CudaStream>, ev: &Evictor, iters: u32, f: impl FnMut(u32) -> Result<()>) -> Result<f64> {
    ev.evict(s)?;
    time_us_from(s, WARMUPS, iters, f)
}

/// Launches a prefill kernel is timed over ([`time_us_cold`]). On spark-5 these kernels run slower for a
/// few ms in every 20, and a launch that meets that window can take twice its usual time, so a median
/// of 7 launches could be one of those (SHA-1353).
const COLD_LAUNCHES: usize = 41;

/// The median and the 10th and 90th percentiles of a kernel's launch times, in us.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Spread {
    median: f64,
    p10: f64,
    p90: f64,
}

impl Spread {
    /// Of a non-empty sample, by nearest rank.
    fn of(mut us: Vec<f64>) -> Self {
        us.sort_by(f64::total_cmp);
        let at = |q: usize| us[(us.len() * q).div_ceil(100) - 1];
        Self { median: at(50), p10: at(10), p90: at(90) }
    }
}

impl std::fmt::Display for Spread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "p10-p90 {:.1}-{:.1} us", self.p10, self.p90)
    }
}

/// The spread over [`COLD_LAUNCHES`] launches of `f`, each alone on an idle stream after an L2
/// eviction: a prefill kernel's operands are too large to rotate copies of.
fn time_us_cold(s: &Arc<CudaStream>, ev: &Evictor, mut f: impl FnMut() -> Result<()>) -> Result<Spread> {
    f()?;
    let mut us = vec![];
    for _ in 0..COLD_LAUNCHES {
        ev.evict(s)?;
        us.push(time_us_once(s, &mut f)?);
    }
    Ok(Spread::of(us))
}

/// One launch of `f` between two events.
fn time_us_once(s: &Arc<CudaStream>, f: &mut impl FnMut() -> Result<()>) -> Result<f64> {
    let a = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    f()?;
    let b = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    b.synchronize()?;
    Ok(a.elapsed_ms(&b)? as f64 * 1e3)
}

/// Runs `f(0..WARMUPS)` untimed, then times `f(first..first + iters)`.
fn time_us_from(s: &Arc<CudaStream>, first: u32, iters: u32, mut f: impl FnMut(u32) -> Result<()>) -> Result<f64> {
    for i in 0..WARMUPS {
        f(i)?;
    }
    let a = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    for i in first..first + iters {
        f(i)?;
    }
    let b = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    b.synchronize()?;
    Ok(a.elapsed_ms(&b)? as f64 * 1e3 / iters as f64)
}

/// Iterations for a [`time_us_pdl`] graph over `copies` rotated weight copies: at least 30, in whole
/// rotations, so each replay ends on the last copy and the next starts on the first. A partial
/// rotation would leave the next replay's first copies in L2 from the one before.
fn pdl_iters(copies: usize) -> u32 {
    (30usize.max(copies).div_ceil(copies.max(1)) * copies.max(1)) as u32
}

/// `copies` copies of `w` in one buffer, for a row whose time depends on its values: zero router
/// weights tie every score, which leaves the top-k far more candidates than real scores do.
fn copies_of(s: &Arc<CudaStream>, w: &[u16], copies: usize) -> Result<CudaSlice<u16>> {
    let one = s.memcpy_stod(w)?;
    let mut big = s.alloc_zeros::<u16>(copies * w.len())?;
    for c in 0..copies {
        s.memcpy_dtod(&one, &mut big.slice_mut(c * w.len()..(c + 1) * w.len()))?;
    }
    Ok(big)
}

/// The launches of one [`time_us_pdl`] graph, issued in order on its capture stream.
struct Chain<'a> {
    s: &'a Arc<CudaStream>,
    launches: usize,
}

impl<'a> Chain<'a> {
    /// A launch of `f` on the capture stream, behind a programmatic edge from the launch before it
    /// (none for the first): the edge `DecodeGraph::capture` records with PDL.
    fn launch<'f>(&mut self, f: &'f CudaFunction) -> Result<cudarc::driver::LaunchArgs<'f>> where 'a: 'f {
        if self.launches > 0 {
            unsafe { crate::engine::graph::programmatic_edge(self.s)? };
        }
        self.launches += 1;
        Ok(self.s.launch_builder(f))
    }
}

/// Times `iters` iterations the way the decode graph runs them with PDL: `f(i, chain)` issues
/// iteration `i`'s launches through `chain`, all `iters` are captured into one graph with every
/// launch after the first behind a programmatic edge, and the graph is replayed once untimed and
/// once timed. Each kernel launched must wait for its predecessor (`Generated::pdl`), as the decode
/// graph requires before it adds an edge. The buffers come from `e`'s default stream, which cannot
/// be captured, so the graph runs on a stream of its own after that stream is drained.
fn time_us_pdl(e: &Engine, iters: u32, f: impl for<'a> FnMut(u32, &mut Chain<'a>) -> Result<()>) -> Result<f64> {
    time_us_pdl_reset(e, iters, f, || Ok(()))
}

/// `time_us_pdl`, with `reset` run between the untimed and the timed replay, once the untimed one
/// has finished and before the timed one is submitted, outside the timed region: a caller re-seeds
/// sentinels there so the timed replay must write its outputs again. `reset` must finish its own
/// work (synchronize its stream) before it returns.
fn time_us_pdl_reset(e: &Engine, iters: u32, mut f: impl for<'a> FnMut(u32, &mut Chain<'a>) -> Result<()>,
                     mut reset: impl FnMut() -> Result<()>) -> Result<f64> {
    use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
    e.stream().synchronize()?;
    let s = e.ctx().new_stream()?;
    s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let mut chain = Chain { s: &s, launches: 0 };
    let counted = (0..iters).try_for_each(|i| f(i, &mut chain))
        .and_then(|()| unsafe { Ok((crate::engine::graph::captured_nodes(&s)?, crate::engine::graph::programmatic_edges(&s)?)) });
    let launches = chain.launches;
    let finished = s.end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
    let (nodes, edges) = counted?;
    anyhow::ensure!(nodes == launches && edges + 1 == launches,
        "PDL timing graph has {nodes} nodes and {edges} programmatic edges for {launches} chained launches");
    let g = finished?.context("PDL timing graph recorded nothing")?;
    let timed = (|| -> Result<f64> {
        g.launch()?;
        s.synchronize()?;
        reset()?;
        let a = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        g.launch()?;
        let b = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        b.synchronize()?;
        Ok(a.elapsed_ms(&b)? as f64 * 1e3 / iters as f64)
    })();
    // The caller frees the buffers on its own stream once this returns, so every submitted replay
    // must finish first, whichever step above failed.
    let drained = s.synchronize();
    let us = timed?;
    drained?;
    Ok(us)
}

/// The kernel [`evict_l2`] launches: reads `n` 16-byte words of `p` and writes nothing. No result
/// is used, so the load itself must be `ld.volatile`: with a plain `ld.global` in `asm volatile`, the
/// PTX assembler removed the loads and nothing was evicted (SHA-1319).
const READ_FLUSH: &str = r#"
extern "C" __global__ void read_flush(const uint4* p, unsigned n) {
  const unsigned step = gridDim.x * blockDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
    unsigned x, y, z, w;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(p + i));
  }
}
"#;

/// Compiles [`READ_FLUSH`]. The function keeps its module loaded.
fn read_flush(e: &Engine, cuda_include: &str) -> Result<CudaFunction> {
    let module = e.ctx().load_module(crate::runtime::compile(READ_FLUSH, cuda_include)?)?;
    Ok(module.load_function("read_flush")?)
}

/// Evicts L2 by reading `bytes` of a scratch buffer on `s` with `flush` ([`read_flush`]), freed in
/// stream order. It never writes the buffer: an eviction that writes leaves L2 full of dirty lines,
/// and their write-back slowed the first timed launches (SHA-1319: the select read about 2% high at
/// 2,051 tokens and 3% high at 32K). Setup's own dirty lines are written back during the read. False, with nothing read,
/// when the driver has no memory for the buffer (out of memory is not a sticky error, so the
/// context stays usable); any other error is returned.
fn evict_l2(s: &Arc<CudaStream>, flush: &CudaFunction, bytes: usize) -> Result<bool> {
    // SAFETY: the buffer is left uninitialised; the kernel only reads it, and any bytes do.
    let scratch = match unsafe { s.alloc::<u8>(bytes) } {
        Ok(scratch) => scratch,
        Err(cudarc::driver::DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)) => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    launch_read_flush(s, flush, &scratch)?;
    Ok(true)
}

/// Launches `flush` ([`read_flush`]) over all of `scratch` on `s`.
fn launch_read_flush(s: &Arc<CudaStream>, flush: &CudaFunction, scratch: &CudaSlice<u8>) -> Result<()> {
    let words = u32::try_from(scratch.len() / 16).context("the L2 eviction buffer is too large")?;
    // SAFETY: the kernel reads words 0..n of a buffer of that size and writes nothing.
    unsafe { s.launch_builder(flush).arg(scratch).arg(&words).launch(cfg([192, 1, 1], 256, 0))? };
    Ok(())
}

fn to_f32(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&h| bf2f(h)).collect()
}

/// A GPU state's drift from the f64 reference: the largest |GPU - f64| over the largest |f64|
/// (infinite if any GPU element is not finite).
fn state_drift(gpu: &[f32], r: &[f64]) -> f64 {
    let amax = r.iter().fold(0f64, |a, &b| a.max(b.abs())).max(1e-30);
    gpu.iter().zip(r).map(|(&a, &b)| if a.is_finite() { (a as f64 - b).abs() } else { f64::INFINITY }).fold(0.0, f64::max) / amax
}

struct Ctx<'a> {
    p: &'a Plan,
    g: &'a Generated,
    e: &'a Engine,
    o: &'a Opts,
    rng: Rng,
    /// The one accumulator for result rows, the kernel entries they cover and the launches of the
    /// open shared-row case. A reference, so a check's launch closures copy it without borrowing
    /// the `Ctx`.
    rows: &'a crate::estimate::Rows,
    /// Evicts L2 before a rotated series; made once, for `--bench` only.
    ev: Option<&'a Evictor>,
}

/// Looks up a generated kernel and its loaded function. Borrows `g`/`e`, not the `Ctx`, so the
/// result can be held across `&mut self` calls.
fn kernel<'a>(g: &'a Generated, e: &'a Engine, entry: &str) -> Option<(&'a KernelEntry, &'a CudaFunction)> {
    let k = g.kernels.iter().find(|k| k.entry == entry && k.status == "generated")?;
    Some((k, e.func(entry)?))
}

/// Looks up a kernel a shared row covers: its manifest entry, and its function bound to that entry
/// by name ([`crate::estimate::Bound`]), so a launch through [`launched`] is recorded under the
/// kernel whose function ran.
fn bound<'a>(g: &'a Generated, e: &'a Engine, entry: &str) -> Option<(&'a KernelEntry, crate::estimate::Bound<'a, CudaFunction>)> {
    let (k, _) = kernel(g, e, entry)?;
    Some((k, crate::estimate::Bound::find(&k.entry, |name| e.func(name))?))
}

/// Runs `launch` with `k`'s function and records `k`'s entry in `rows` when it succeeded
/// ([`crate::estimate::Rows::launch`]). The closure gets the function to build its launch from, so
/// no other kernel's launch can be recorded under this entry. A launch error stops `verify` with an
/// error naming the kernel, as every other launch error does, rather than becoming a row.
fn launched<T>(rows: &crate::estimate::Rows, k: &crate::estimate::Bound<'_, CudaFunction>,
               launch: impl FnOnce(&CudaFunction) -> std::result::Result<T, cudarc::driver::DriverError>) -> Result<T> {
    rows.launch(k, launch).with_context(|| format!("launching {}", k.entry()))
}

impl<'a> Ctx<'a> {
    /// The evictor of a `--bench` run.
    fn ev(&self) -> Result<&'a Evictor> {
        need_ev(self.ev)
    }
}

fn need_ev(ev: Option<&Evictor>) -> Result<&Evictor> {
    ev.context("a rotated series is timed only with --bench")
}

impl Ctx<'_> {

    fn push(&mut self, kernel: &str, case: String, err: f64, us: Option<f64>, bytes: f64) {
        self.push_covering(kernel, &[kernel], case, err, us, bytes);
    }

    /// [`Ctx::push`] for a row that runs other kernels than the one it is named for (`covers`), so
    /// `verify --allow-gaps` can tell whether it ran a stand-in.
    fn push_covering(&mut self, kernel: &str, covers: &[&str], case: String, err: f64, us: Option<f64>, bytes: f64) {
        let gbs = us.map(|t| bytes / (t * 1e3));
        self.rows.push(Row { kernel: kernel.into(), case, err, us, gbs, covers: covers.iter().map(|c| c.to_string()).collect(), skipped: false });
    }

    /// Ends a shared-row case with its row ([`crate::estimate::Case::push`]), with the launches
    /// recorded since the case opened as evidence. A kernel the check looked up but never launched
    /// (or never recorded launching) is not in it, so the row is dropped and every kernel the case
    /// names fails.
    fn push_case(&mut self, c: crate::estimate::Case<'_>, case: String, err: f64, us: Option<f64>, bytes: f64) {
        let gbs = us.map(|t| bytes / (t * 1e3));
        c.push(case, err, us, gbs);
    }

    fn rmsnorm(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "rmsnorm") else { return Ok(()) };
        let s = self.e.stream().clone();
        let h = self.p.model.hidden as usize;
        let rows = 4;
        let x = self.rng.bf16(rows * h);
        let w = self.rng.bf16(h);
        let eps = self.p.model.rms_eps as f32;
        let (dx, dw) = (s.memcpy_stod(&x)?, s.memcpy_stod(&w)?);
        let mut dy = s.alloc_zeros::<u16>(rows * h)?;
        unsafe { s.launch_builder(f).arg(&dx).arg(&dw).arg(&mut dy).arg(&eps).launch(cfg([rows as u32, 1, 1], k.block, 0))? };
        let yb = s.memcpy_dtov(&dy)?;
        let y = to_f32(&yb);
        let mut r = vec![0f64; rows * h];
        // Where rounding x * r before the weight (HF) and rounding once at the end give different
        // bf16 values, the kernel must give the first: the tolerance alone can't tell them apart.
        let (mut differ, mut agree) = (0usize, 0usize);
        for row in 0..rows {
            let xs = &x[row * h..(row + 1) * h];
            let ss: f64 = xs.iter().map(|&v| (bf2f(v) as f64).powi(2)).sum();
            let inv = 1.0 / (ss / h as f64 + eps as f64).sqrt();
            // x * inv is rounded to bf16 before the weight multiply, as HF and the kernel do.
            for i in 0..h {
                let xr = crate::reference::f64_to_bf16(bf2f(xs[i]) as f64 * inv);
                r[row * h + i] = bf2f(w[i]) as f64 * bf2f(xr) as f64;
                let (two, once) = (f2bf(bf2f(w[i]) * bf2f(xr)), crate::reference::f64_to_bf16(bf2f(xs[i]) as f64 * inv * bf2f(w[i]) as f64));
                if two != once {
                    differ += 1;
                    agree += (yb[row * h + i] == two) as usize;
                }
            }
        }
        let us = if self.o.bench {
            Some(time_us(&s, 200, |_| {
                unsafe { s.launch_builder(f).arg(&dx).arg(&dw).arg(&mut dy).arg(&eps).launch(cfg([1, 1, 1], k.block, 0))? };
                Ok(())
            })?)
        } else { None };
        let rounds_first = differ >= 16 && agree * 10 >= differ * 9;
        let err = if rounds_first { max_err(&y, &r) } else { f64::INFINITY };
        self.push("rmsnorm", format!("{rows}x{h}, x*r rounded {agree}/{differ}"), err, us, (3 * h * 2) as f64);
        Ok(())
    }

    fn rope(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "rope_kv_append") else { return Ok(()) };
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let (hd, heads, kvh) = (m.head_dim as usize, m.heads as usize, m.kv_heads as usize);
        let n = (heads + 2 * kvh) * hd;
        // inv_freq comes from the generator (host-side, checked against transformers' values in
        // tests/rope_golden.rs); this check covers the kernel: precise sin/cos at large angles, the
        // rotation, and the cache writes.
        let inv_freq = crate::codegen::rope_inv_freq(m);
        let mut positions: Vec<usize> = vec![1, 4095, 32767, m.max_pos as usize - 1];
        positions.retain(|&p| p < m.max_pos as usize);
        positions.dedup();
        for pos in positions {
            let qkv = self.rng.bf16(n);
            let mut dq = s.memcpy_stod(&qkv)?;
            let slots = (pos + 1) * kvh * hd;
            let mut kc = s.alloc_zeros::<u16>(slots)?;
            let mut vc = s.alloc_zeros::<u16>(slots)?;
            // The kernel reads the position from device memory (one graph serves every step).
            let p32 = s.memcpy_stod(&[pos as i32])?;
            unsafe {
                s.launch_builder(f).arg(&mut dq).arg(&mut kc).arg(&mut vc).arg(&p32)
                    .launch(cfg(k.grid, k.block, 0))?
            };
            let off = pos * kvh * hd;
            let mut got = to_f32(&s.memcpy_dtov(&dq)?);
            got.extend(to_f32(&s.memcpy_dtov(&kc.slice(off..off + kvh * hd))?));
            got.extend(to_f32(&s.memcpy_dtov(&vc.slice(off..off + kvh * hd))?));
            // Reference follows HF: inv_freq and pos*inv_freq in f32, then an exact sin/cos.
            let mut r: Vec<f64> = qkv.iter().map(|&v| bf2f(v) as f64).collect();
            for h in 0..heads + kvh {
                for i in 0..hd / 2 {
                    let ang = (pos as f32 * inv_freq[i]) as f64;
                    let (x1, x2) = (bf2f(qkv[h * hd + i]) as f64, bf2f(qkv[h * hd + i + hd / 2]) as f64);
                    r[h * hd + i] = x1 * ang.cos() - x2 * ang.sin();
                    r[h * hd + i + hd / 2] = x2 * ang.cos() + x1 * ang.sin();
                }
            }
            let kref: Vec<f64> = r[heads * hd..(heads + kvh) * hd].to_vec();
            let vref: Vec<f64> = r[(heads + kvh) * hd..].to_vec();
            r.extend(kref);
            r.extend(vref);
            let err = max_err(&got, &r);
            let us = if self.o.bench && pos == 4095 {
                Some(time_us(&s, 200, |_| {
                    unsafe { s.launch_builder(f).arg(&mut dq).arg(&mut kc).arg(&mut vc).arg(&p32).launch(cfg(k.grid, k.block, 0))? };
                    Ok(())
                })?)
            } else { None };
            self.push("rope_kv_append", format!("pos {pos}"), err, us, (n * 4) as f64);
        }
        Ok(())
    }

    fn attention(&mut self) -> Result<()> {
        let (Some((ks, bs)), Some((kc, bc))) = (bound(self.g, self.e, "attn_decode_split"), bound(self.g, self.e, "attn_decode_combine")) else {
            return Ok(());
        };
        let (s, log) = (self.e.stream().clone(), self.rows);
        let a = &self.p.attn;
        let (hd, kvh, group, splits, heads) = (a.head_dim as usize, a.kv_heads as usize, a.group as usize, a.splits as usize, a.heads as usize);
        let ctx = a.ref_ctx as usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let kh = self.rng.bf16(ctx * kvh * hd);
        let vh = self.rng.bf16(ctx * kvh * hd);
        let q = self.rng.bf16(heads * hd);
        let (dk, dv, dq) = (s.memcpy_stod(&kh)?, s.memcpy_stod(&vh)?, s.memcpy_stod(&q)?);
        let mut ml = s.alloc_zeros::<f32>(heads * splits * 2)?;
        let mut acc = s.alloc_zeros::<f32>(heads * splits * hd)?;
        let mut out = s.alloc_zeros::<u16>(heads * hd)?;
        let mut lens = vec![1usize, 37, 1000, ctx];
        lens.retain(|&l| l <= ctx);
        lens.dedup();
        for len in lens {
            // Each sequence length is its own case: its row needs its own launches.
            let row_case = log.case(&["attn_decode_split", "attn_decode_combine"], "attn_decode (split+combine)", &format!("seq {len}"));
            // seq_len = *pos + 1: the kernel attends over positions 0..=pos.
            let l32 = s.memcpy_stod(&[len as i32 - 1])?;
            let run = |ml: &mut cudarc::driver::CudaSlice<f32>, acc: &mut cudarc::driver::CudaSlice<f32>, out: &mut cudarc::driver::CudaSlice<u16>| -> Result<()> {
                unsafe {
                    launched(log, &bs, |f| s.launch_builder(f).arg(&dq).arg(&dk).arg(&dv).arg(&mut *ml).arg(&mut *acc).arg(&l32).arg(&scale)
                        .launch(cfg(ks.grid, ks.block, ks.dyn_smem)))?;
                    launched(log, &bc, |f| s.launch_builder(f).arg(&*ml).arg(&*acc).arg(&mut *out).launch(cfg(kc.grid, kc.block, 0)))?;
                }
                Ok(())
            };
            run(&mut ml, &mut acc, &mut out)?;
            let got = to_f32(&s.memcpy_dtov(&out)?);
            let mut r = vec![0f64; heads * hd];
            for h in 0..heads {
                let kv = h / group;
                let qs: Vec<f64> = (0..hd).map(|d| (bf2f(q[h * hd + d]) * scale) as f64).collect();
                let sc: Vec<f64> = (0..len)
                    .map(|t| (0..hd).map(|d| qs[d] * bf2f(kh[(t * kvh + kv) * hd + d]) as f64).sum())
                    .collect();
                let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = sc.iter().map(|&x| (x - mx).exp()).collect();
                let z: f64 = p.iter().sum();
                for d in 0..hd {
                    r[h * hd + d] = (0..len).map(|t| p[t] * bf2f(vh[(t * kvh + kv) * hd + d]) as f64).sum::<f64>() / z;
                }
            }
            let err = max_err(&got, &r);
            let us = if self.o.bench && len == ctx {
                Some(time_us(&s, 50, |_| run(&mut ml, &mut acc, &mut out))?)
            } else { None };
            self.push_case(row_case, format!("seq {len}, {kvh}x{splits} CTAs"), err, us, (2 * len * kvh * hd * 2) as f64);
        }
        Ok(())
    }

    fn residual(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "residual_add") else { return Ok(()) };
        let s = self.e.stream().clone();
        let h = self.p.model.hidden as usize;
        let (a, b) = (self.rng.bf16(h), self.rng.bf16(h));
        let mut da = s.memcpy_stod(&a)?;
        let db = s.memcpy_stod(&b)?;
        unsafe { s.launch_builder(f).arg(&mut da).arg(&db).launch(cfg(k.grid, k.block, 0))? };
        let got = to_f32(&s.memcpy_dtov(&da)?);
        let r: Vec<f64> = a.iter().zip(&b).map(|(&x, &y)| bf2f(x) as f64 + bf2f(y) as f64).collect();
        let us = if self.o.bench {
            Some(time_us(&s, 200, |_| {
                unsafe { s.launch_builder(f).arg(&mut da).arg(&db).launch(cfg(k.grid, k.block, 0))? };
                Ok(())
            })?)
        } else { None };
        self.push("residual_add", format!("hidden {h}"), max_err(&got, &r), us, (h * 6) as f64);
        Ok(())
    }

    /// `embed_gather` copies the row its device-side token names, bitwise; `argmax_advance` picks
    /// the greatest logit (lowest index on ties, NaN never wins), records it at the position and
    /// increments the position.
    fn token_kernels(&mut self) -> Result<()> {
        let (Some((ke, fe)), Some((ka, fa))) = (kernel(self.g, self.e, "embed_gather"), kernel(self.g, self.e, "argmax_advance")) else { return Ok(()) };
        let s = self.e.stream().clone();
        let (h, vocab) = (self.p.model.hidden as usize, self.p.model.vocab as usize);
        let rows = 3;
        let table = self.rng.bf16(rows * h);
        let dt = s.memcpy_stod(&table)?;
        let streams = self.p.model.hybrid.as_ref().map_or(1, |h| h.hc.streams as usize);
        let mut dx = s.alloc_zeros::<u16>(h * streams)?;
        let mut history = s.alloc_zeros::<i32>(rows)?;
        let mut same = true;
        for row in 0..rows {
            let tok = s.memcpy_stod(&[row as i32])?;
            unsafe {
                let mut launch = s.launch_builder(fe);
                launch.arg(&dt).arg(&tok);
                if self.p.model.hybrid.is_some() {
                    let pos = s.memcpy_stod(&[row as i32])?;
                    launch.arg(&pos).arg(&mut history).arg(&mut dx).launch(cfg(ke.grid, ke.block, 0))?;
                } else {
                    launch.arg(&mut dx).launch(cfg(ke.grid, ke.block, 0))?;
                }
            }
            let got = s.memcpy_dtov(&dx)?;
            same &= got.chunks_exact(h).all(|stream| stream == &table[row * h..(row + 1) * h]);
        }
        if self.p.model.hybrid.is_some() {
            same &= s.memcpy_dtov(&history)?.into_iter().eq(0..rows as i32);
        }
        self.push("embed_gather", format!("{rows} rows x {h}, {}", if same { "bitwise" } else { "ROW DIFFERS" }), if same { 0.0 } else { f64::INFINITY }, None, 0.0);
        // Logits in [-1, 1) with the maximum planted twice (the lower index must win) and NaNs placed
        // before it, at two positions of a 4-slot output.
        let mut ok = true;
        for (case, pos) in [(0usize, 0i32), (1, 2)] {
            let mut lg = self.rng.bf16(vocab);
            let (a, b) = if case == 0 { (vocab / 3, vocab - 1) } else { (17, 18) };
            lg[a] = f2bf(4.0);
            lg[b] = f2bf(4.0);
            lg[0] = 0x7fc0;
            lg[a / 2] = 0x7fc0;
            let dl = s.memcpy_stod(&lg)?;
            let mut tok = s.alloc_zeros::<i32>(1)?;
            let mut out = s.memcpy_stod(&[-1i32; 4])?;
            let mut dp = s.memcpy_stod(&[pos])?;
            unsafe { s.launch_builder(fa).arg(&dl).arg(&mut tok).arg(&mut out).arg(&mut dp).launch(cfg(ka.grid, ka.block, 0))? };
            let (t, o, p) = (s.memcpy_dtov(&tok)?[0], s.memcpy_dtov(&out)?, s.memcpy_dtov(&dp)?[0]);
            ok &= t == a as i32 && o[pos as usize] == a as i32 && p == pos + 1 && o.iter().enumerate().all(|(i, &v)| i == pos as usize || v == -1);
        }
        // NaN at 0 and -inf everywhere else: -inf wins at index 1. All NaN: the fallback, 0.
        for (fill, want) in [(0xff80u16, 1i32), (0x7fc0, 0)] {
            let mut lg = vec![fill; vocab];
            lg[0] = 0x7fc0;
            let dl = s.memcpy_stod(&lg)?;
            let mut tok = s.alloc_zeros::<i32>(1)?;
            let mut out = s.memcpy_stod(&[-1i32; 4])?;
            let mut dp = s.memcpy_stod(&[1i32])?;
            unsafe { s.launch_builder(fa).arg(&dl).arg(&mut tok).arg(&mut out).arg(&mut dp).launch(cfg(ka.grid, ka.block, 0))? };
            ok &= s.memcpy_dtov(&tok)?[0] == want && s.memcpy_dtov(&out)?[1] == want && s.memcpy_dtov(&dp)?[0] == 2;
        }
        self.push("argmax_advance", format!("vocab {vocab}, ties, NaN, -inf: {}", if ok { "ok" } else { "WRONG" }), if ok { 0.0 } else { f64::INFINITY }, None, 0.0);
        Ok(())
    }

    fn temperature_sampler(&mut self) -> Result<()> {
        let (Some((kp, bp)), Some((ka, ba))) = (
            bound(self.g, self.e, "sample_temperature_partials"),
            bound(self.g, self.e, "sample_temperature_advance"),
        ) else { return Ok(()) };
        let (s, log) = (self.e.stream().clone(), self.rows);
        let vocab = self.p.model.vocab as usize;
        // One row for the pair: every case below launches both kernels.
        let row_case = log.case(&["sample_temperature_partials", "sample_temperature_advance"], "sample_temperature", &format!("vocab {vocab}"));
        let seed = self.o.seed ^ 0x9e3779b900000000;
        let seed_gpu = s.memcpy_stod(&[seed])?;
        let start = s.memcpy_stod(&[2i32])?;
        let mut logits = s.alloc_zeros::<u16>(vocab)?;
        let mut partials = s.alloc_zeros::<u32>(kp.grid[0] as usize * 3)?;
        let mut temperature = s.alloc_zeros::<f64>(1)?;
        let mut offset = s.alloc_zeros::<u64>(1)?;
        let mut pos = s.alloc_zeros::<i32>(1)?;
        let mut token = s.alloc_zeros::<i32>(1)?;
        let mut out = s.alloc_zeros::<i32>(80)?;
        let launch = |
            partials: &mut CudaSlice<u32>, offset: &mut CudaSlice<u64>,
            pos: &mut CudaSlice<i32>, token: &mut CudaSlice<i32>,
            out: &mut CudaSlice<i32>, logits: &CudaSlice<u16>, temperature: &CudaSlice<f64>,
        | -> Result<()> {
            unsafe {
                launched(log, &bp, |f| s.launch_builder(f).arg(logits).arg(temperature).arg(&seed_gpu).arg(&*offset)
                    .arg(&*pos).arg(&start).arg(&mut *partials).launch(cfg(kp.grid, kp.block, 0)))?;
                launched(log, &ba, |f| s.launch_builder(f).arg(&*partials).arg(temperature).arg(&start)
                    .arg(offset).arg(token).arg(out).arg(pos).launch(cfg(ka.grid, ka.block, 0)))?;
            }
            Ok(())
        };
        let mut cases = vec![
            (self.rng.bf16(vocab), 0.5),
            (vec![0x7f7f; vocab], f64::from(f32::from_bits(1))), // Equal near-max logits, tiny temperature.
            (vec![0x7fc0; vocab], 1.0),
            (vec![0xff80; vocab], 1.0),
        ];
        // Two positive infinities, with finite logits, negative infinity and NaN elsewhere.
        if vocab >= 4 {
            let mut mixed = vec![f2bf(4.0); vocab];
            mixed[..4].copy_from_slice(&[0xff80, 0x7f80, 0x7fc0, 0x7f80]);
            cases.push((mixed, 2.0));
        }
        let initial_offset = u64::from(u32::MAX) - 2;
        let samples = 8;
        let mut ok = true;
        for (host_logits, temp) in cases {
            s.memcpy_htod(&host_logits, &mut logits)?;
            s.memcpy_htod(&[temp], &mut temperature)?;
            s.memcpy_htod(&[initial_offset], &mut offset)?;
            s.memcpy_htod(&[0], &mut pos)?;
            s.memcpy_htod(&[-1], &mut token)?;
            s.memcpy_htod(&[-1; 80], &mut out)?;
            for _ in 0..2 + samples {
                launch(&mut partials, &mut offset, &mut pos, &mut token, &mut out, &logits, &temperature)?;
            }
            let written = s.memcpy_dtov(&out)?;
            let expected: Vec<i32> = (initial_offset..initial_offset + samples)
                .map(|i| temperature_reference(&host_logits, temp, seed, i) as i32)
                .collect();
            ok &= written[..2] == [-1, -1] && written[2..2 + samples as usize] == expected
                && written[2 + samples as usize..].iter().all(|&id| id == -1);
            ok &= s.memcpy_dtov(&pos)?[0] == 2 + samples as i32
                && s.memcpy_dtov(&offset)?[0] == initial_offset + samples
                && s.memcpy_dtov(&token)?[0] == expected[samples as usize - 1];
        }
        let us = if self.o.bench {
            s.memcpy_htod(&self.rng.bf16(vocab), &mut logits)?;
            s.memcpy_htod(&[0.8], &mut temperature)?;
            s.memcpy_htod(&[2], &mut pos)?;
            Some(time_us(&s, 64, |_| {
                launch(&mut partials, &mut offset, &mut pos, &mut token, &mut out, &logits, &temperature)
            })?)
        } else { None };
        self.push_case(row_case, format!("vocab {vocab}, Philox IDs and device advance"), if ok { 0.0 } else { f64::INFINITY }, us, 2.0 * vocab as f64);
        Ok(())
    }

    /// A decode step of `STEP_LAYERS` layers of random weights, wired from the generated kernels
    /// (`forward::Runtime`), against the CPU reference (`reference::decode_step`) at every layer
    /// boundary and at the logits. Two cases: four steps from an empty cache (positions 0 to 3),
    /// and two steps after a random 1000-position prefix, so attention spans every split. Each row
    /// is the worst error over the case's steps. The same steps replayed from a captured CUDA Graph
    /// must give bitwise the same logits, and the greedy token must be their argmax. A dense model
    /// only (`reference::require_dense`).
    fn decode_step(&mut self) -> Result<()> {
        use crate::forward::{Kernels, Runtime, UploadedWeights};
        use crate::reference::{decode_step, DenseWeights, KvCache};
        let m = &self.p.model;
        if crate::reference::require_dense(m).is_err() {
            return Ok(());
        }
        let s = self.e.stream().clone();
        // The default stream cannot be captured; the graph runs on its own stream.
        let gs = self.e.ctx().new_stream()?;
        let prefix = 1000.min(m.max_pos as usize - 2);
        // Each case's cache has one spare slot, for the refused autonomous replay below.
        let cases = [("fresh".to_string(), 0usize, 4usize), (format!("prefix {prefix}"), prefix, 2)];
        let mut rng = Rng(self.rng.next_u64() | 1);
        let w = DenseWeights::random(m, STEP_LAYERS, cases.iter().map(|c| c.2).sum(), &mut rng);
        let up = UploadedWeights::new(&s, m, &w)?;
        s.synchronize()?;
        let to_f64 = |v: &[u16]| v.iter().map(|&x| bf2f(x) as f64).collect::<Vec<_>>();
        let argmax = |v: &[u16]| v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if bf2f(x) > b.1 { (i, bf2f(x)) } else { b }).0;
        let mut row = 0;
        for (name, start, steps) in cases {
            let mut cache = KvCache::new(m, STEP_LAYERS, start + steps + 1);
            cache.fill_random(m, start, &mut rng);
            let mut plain = Runtime::from_host(&s, Kernels::new(self.p, self.g, self.e)?, m, &up, &cache)?;
            let mut graph = Runtime::from_host(&gs, Kernels::new(self.p, self.g, self.e)?, m, &up, &cache)?;
            gs.synchronize()?;
            graph.capture()?;
            // [L0 attn, L0 mlp, L1 attn, ..., logits]
            let mut errs = [0f64; 2 * STEP_LAYERS + 1];
            let (mut replay, mut greedy) = (true, true);
            for i in 0..steps {
                let pos = start + i;
                let r = decode_step(m, &w, &mut cache, row, pos)?;
                plain.set(pos, row)?;
                let g = plain.step_traced()?;
                for l in 0..STEP_LAYERS {
                    errs[2 * l] = errs[2 * l].max(max_err_scaled(&to_f32(&g.after_attn[l]), &to_f64(&r.after_attn[l])));
                    errs[2 * l + 1] = errs[2 * l + 1].max(max_err_scaled(&to_f32(&g.after_mlp[l]), &to_f64(&r.after_mlp[l])));
                }
                errs[2 * STEP_LAYERS] = errs[2 * STEP_LAYERS].max(max_err_scaled(&to_f32(&g.logits), &r.logits));
                graph.set(pos, row)?;
                graph.step()?;
                replay &= graph.logits()? == g.logits;
                greedy &= plain.tokens(pos, pos + 1)?[0] as usize == argmax(&g.logits) && graph.tokens(pos, pos + 1)?[0] as usize == argmax(&g.logits);
                row += 1;
            }
            for (i, e) in errs.iter().enumerate() {
                let at = if i == 2 * STEP_LAYERS { "logits".to_string() } else { format!("L{} {}", i / 2, if i % 2 == 0 { "attn" } else { "mlp" }) };
                self.push("decode step", format!("{name}: {at}"), *e, None, 0.0);
            }
            // These weights upload only the embedding rows the steps use, so a replay that would look
            // up the previous step's greedy token (any vocabulary index) must be refused.
            let bounded = graph.pos() < graph.capacity() && graph.step().is_err();
            let ok = replay && greedy && bounded;
            let what = match (replay, greedy, bounded) {
                (true, true, true) => "graph bitwise, argmax ok",
                (false, _, _) => "GRAPH DIFFERS",
                (_, false, _) => "ARGMAX WRONG",
                _ => "UNBOUNDED GREEDY GATHER",
            };
            self.push("decode step", format!("{name}: {what}"), if ok { 0.0 } else { f64::INFINITY }, None, 0.0);
        }
        Ok(())
    }

    /// `attn_prefill` against f64 causal attention at prompt lengths 1, 128, 2048 and 8192 from
    /// position 0, and 128 rows from position 1000 (a later chunk). Long prompts check sampled rows
    /// (both sides of every tile edge, the middle and the end), every head and dimension, with
    /// `max_err_scaled`: P is rounded to bf16 before the P.V product (FlashAttention-2), so an
    /// output near zero carries an absolute error of that rounding. Causality is checked bitwise:
    /// rewriting the cache past a row's position must not change that row. With `--bench`, TFLOP/s
    /// at 2048 and 8192.
    fn prefill_attention(&mut self) -> Result<()> {
        // Not planned: nothing to check. Planned but missing: already failed in `run`.
        let (Some(pa), Some((k, f)), Some((kv_scan, f_scan))) = (self.p.prefill_attn.clone(), kernel(self.g, self.e, "attn_prefill"), kernel(self.g, self.e, "v_nonfinite")) else { return Ok(()) };
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let (hd, heads, kvh) = (m.head_dim as usize, m.heads as usize, m.kv_heads as usize);
        let (group, qkv, kvd) = (heads / kvh, m.qkv_dim() as usize, kvh * hd);
        let scale = 1.0 / (hd as f64).sqrt();
        let scale_log2 = std::f32::consts::LOG2_E / (hd as f32).sqrt();
        let (bm, bn) = (pa.block_m as usize, pa.block_n as usize);
        // The planned prompt length is the case the prefill estimate uses.
        let mut cases = vec![(0usize, 1usize), (0, 128), (0, pa.prompt_tokens as usize), (0, 2048), (0, 8192), (1000, 128)];
        cases.dedup();
        cases.sort();
        cases.dedup();
        let cap = cases.iter().map(|c| c.0 + c.1).max().unwrap_or(1);
        let max_len = cases.iter().map(|c| c.1).max().unwrap_or(1);
        let kc = self.rng.bf16(cap * kvd);
        let vc = self.rng.bf16(cap * kvd);
        let qh = self.rng.bf16(max_len * qkv);
        let (dk, dv, dq) = (s.memcpy_stod(&kc)?, s.memcpy_stod(&vc)?, s.memcpy_stod(&qh)?);
        let mut dout = s.alloc_zeros::<u16>(max_len * heads * hd)?;
        // Each launch is what `Runtime::prefill` runs per layer: `v_nonfinite` over the V positions
        // read (0..start + len) into a zeroed flag, then attention reading it.
        let flag = std::cell::RefCell::new(s.alloc_zeros::<u32>(1)?);
        let launch_q = |dq: &cudarc::driver::CudaSlice<u16>, dk: &cudarc::driver::CudaSlice<u16>, dv: &cudarc::driver::CudaSlice<u16>, out: &mut cudarc::driver::CudaSlice<u16>, len: usize, start: usize| -> Result<()> {
            let (l32, s32, n64) = (len as i32, start as i32, ((start + len) * kvd) as i64);
            let grid = [heads as u32, len.div_ceil(bm) as u32, 1];
            let mut fl = flag.borrow_mut();
            s.memset_zeros(&mut *fl)?;
            unsafe {
                s.launch_builder(f_scan).arg(dv).arg(&n64).arg(&mut *fl).launch(cfg(kv_scan.grid, kv_scan.block, 0))?;
                s.launch_builder(f).arg(dq).arg(dk).arg(dv).arg(out).arg(&l32).arg(&s32).arg(&scale_log2).arg(&*fl).launch(cfg(grid, k.block, k.dyn_smem))?;
            }
            Ok(())
        };
        let launch = |dk: &cudarc::driver::CudaSlice<u16>, dv: &cudarc::driver::CudaSlice<u16>, out: &mut cudarc::driver::CudaSlice<u16>, len: usize, start: usize| launch_q(&dq, dk, dv, out, len, start);
        for (start, len) in cases {
            launch(&dk, &dv, &mut dout, len, start)?;
            let got = s.memcpy_dtov(&dout.slice(..len * heads * hd))?;
            let mut rows: Vec<usize> = if len <= 256 {
                (0..len).collect()
            } else {
                let edges = [0, 1, bm - 1, bm, bn - 1, bn, len / 2, len - bm - 1, len - bm, len - 2, len - 1];
                edges.into_iter().chain((0..48).map(|i| i * (len - 1) / 47)).collect()
            };
            rows.retain(|&r| r < len);
            rows.sort();
            rows.dedup();
            // f64 reference for each sampled (row, head), rows spread over threads.
            let reference = |r: usize| -> Vec<f64> {
                let n = start + r + 1;
                let mut o = vec![0f64; heads * hd];
                for h in 0..heads {
                    let kv = h / group;
                    let q: Vec<f64> = (0..hd).map(|d| bf2f(qh[r * qkv + h * hd + d]) as f64).collect();
                    let sc: Vec<f64> = (0..n).map(|t| scale * (0..hd).map(|d| q[d] * bf2f(kc[t * kvd + kv * hd + d]) as f64).sum::<f64>()).collect();
                    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let p: Vec<f64> = sc.iter().map(|&x| (x - mx).exp()).collect();
                    let z: f64 = p.iter().sum();
                    for (t, &pt) in p.iter().enumerate() {
                        for d in 0..hd {
                            o[h * hd + d] += pt * bf2f(vc[t * kvd + kv * hd + d]) as f64;
                        }
                    }
                    for d in 0..hd {
                        o[h * hd + d] /= z;
                    }
                }
                o
            };
            let refs: Vec<Vec<f64>> = std::thread::scope(|sc| {
                let hs: Vec<_> = rows.chunks(rows.len().div_ceil(16)).map(|c| sc.spawn(move || c.iter().map(|&r| reference(r)).collect::<Vec<_>>())).collect();
                hs.into_iter().flat_map(|h| h.join().expect("reference thread")).collect()
            });
            let want: Vec<f64> = refs.into_iter().flatten().collect();
            let gotv: Vec<f32> = rows.iter().flat_map(|&r| got[r * heads * hd..(r + 1) * heads * hd].iter().map(|&v| bf2f(v))).collect();
            let err = max_err_scaled(&gotv, &want);
            let flop = 4.0 * (hd * heads) as f64 * (0..len).map(|r| (start + r + 1) as f64).sum::<f64>();
            let us = if self.o.bench && start == 0 && (len >= 2048 || len == pa.prompt_tokens as usize) {
                Some(time_us(&s, 10, |_| launch(&dk, &dv, &mut dout, len, start))?)
            } else { None };
            let tf = us.map_or(String::new(), |u| format!(", {:.1} TFLOP/s", flop / (u * 1e-6) / 1e12));
            let case = format!("{len} rows from position {start}, {} sampled{tf}", rows.len());
            self.push("attn_prefill", case, err, us, (2 * (start + len) * kvd * 2 + len * qkv * 2) as f64);
        }
        // Causality: rows up to `keep` must be bitwise unchanged when the cache past position `keep`
        // is rewritten (the rows after it attend there).
        let (len, keep) = (512.min(cap), 300.min(cap - 1));
        launch(&dk, &dv, &mut dout, len, 0)?;
        let before = s.memcpy_dtov(&dout.slice(..(keep + 1) * heads * hd))?;
        let (mut k2, mut v2) = (kc.clone(), vc.clone());
        let tail = (len - keep - 1) * kvd;
        k2[(keep + 1) * kvd..len * kvd].copy_from_slice(&self.rng.bf16(tail));
        v2[(keep + 1) * kvd..len * kvd].copy_from_slice(&self.rng.bf16(tail));
        let (dk2, dv2) = (s.memcpy_stod(&k2)?, s.memcpy_stod(&v2)?);
        launch(&dk2, &dv2, &mut dout, len, 0)?;
        let same = s.memcpy_dtov(&dout.slice(..(keep + 1) * heads * hd))? == before;
        self.push("attn_prefill", format!("causal: rows 0..={keep} of {len} {}", if same { "unchanged by later keys" } else { "CHANGED BY LATER KEYS" }),
            if same { 0.0 } else { f64::INFINITY }, None, 0.0);
        // NaN past row `keep` (in V, then in K and V): a masked key's P is 0, and 0 x NaN is NaN, so
        // rows 0..=keep must still be bitwise what they are with finite values there, and every later
        // row, which attends a NaN value, must be NaN. Two rows (keep 0) is the smallest case.
        let mut nan_ok = true;
        let mut cases = vec![];
        for (len, keep, k_too) in [(512.min(cap), 300.min(cap - 1), false), (512.min(cap), 300.min(cap - 1), true), (2.min(cap), 0, false)] {
            if keep + 1 >= len {
                continue;
            }
            launch(&dk, &dv, &mut dout, len, 0)?;
            let before = s.memcpy_dtov(&dout.slice(..(keep + 1) * heads * hd))?;
            let (mut k3, mut v3) = (kc.clone(), vc.clone());
            v3[(keep + 1) * kvd..len * kvd].fill(0x7fc0);
            if k_too {
                k3[(keep + 1) * kvd..len * kvd].fill(0x7fc0);
            }
            let (dk3, dv3) = (s.memcpy_stod(&k3)?, s.memcpy_stod(&v3)?);
            launch(&dk3, &dv3, &mut dout, len, 0)?;
            let out = s.memcpy_dtov(&dout.slice(..len * heads * hd))?;
            let (head, tail) = out.split_at((keep + 1) * heads * hd);
            let ok = head == before.as_slice() && tail.iter().all(|&x| bf2f(x).is_nan());
            nan_ok &= ok;
            cases.push(format!("{len}/{keep}{}", if k_too { " K+V" } else { "" }));
        }
        self.push("attn_prefill", format!("NaN past row (rows/keep {}): {}", cases.join(", "), if nan_ok { "earlier rows bitwise, later rows NaN" } else { "NaN REACHED AN EARLIER ROW OR WAS LOST" }),
            if nan_ok { 0.0 } else { f64::INFINITY }, None, 0.0);
        // Values that aren't finite in V at dimension 5 of KV head 0: +inf at key bn - 1 (the last key
        // of the first tile), -inf there, +inf there with -inf at key bn - 3, and +inf there with Q
        // and K set so that key's weight underflows to 0 (query component 0 is 64, key 0's is 64,
        // key bn - 1's is -64, everything else 0 in KV head 0's heads). The query at bn - 1 gives
        // bitwise the same output alone (one row from bn - 1) as after the query at bn - 2 (two rows
        // from bn - 2, whose launch has that key in its future). Each row is NaN at that dimension of
        // the heads reading KV head 0 where it attends such a value, and bitwise its finite-value
        // output elsewhere.
        let mut inf_ok = bn >= 3 && cap > bn;
        if inf_ok {
            let key = bn - 1;
            let row = heads * hd;
            let (pinf, ninf) = (0x7f80u16, 0xff80u16);
            // (query rows for positions key - 1 and key, K cache, infinities as (key, bf16 bits))
            type InfCase = (Vec<u16>, Vec<u16>, Vec<(usize, u16)>);
            let mut cases: Vec<InfCase> = vec![];
            let q_rand = [&qh[qkv..2 * qkv], &qh[..qkv]].concat();
            for infs in [vec![(key, pinf)], vec![(key, ninf)], vec![(key, pinf), (key - 2, ninf)]] {
                cases.push((q_rand.clone(), kc.clone(), infs));
            }
            let mut q_gap = q_rand.clone();
            let mut k_gap = kc.clone();
            for r in 0..2 {
                for h in 0..group {
                    q_gap[r * qkv + h * hd..r * qkv + (h + 1) * hd].fill(0);
                    q_gap[r * qkv + h * hd] = f2bf(64.0);
                }
            }
            for t in 0..bn {
                k_gap[t * kvd..t * kvd + hd].fill(0);
            }
            k_gap[0] = f2bf(64.0);
            k_gap[key * kvd] = f2bf(-64.0);
            cases.push((q_gap, k_gap, vec![(key, pinf)]));
            let mut out_two = s.alloc_zeros::<u16>(2 * row)?;
            let mut out_one = s.alloc_zeros::<u16>(row)?;
            for (q2, kk, infs) in cases {
                let (dq_two, dq_one, dkk) = (s.memcpy_stod(&q2)?, s.memcpy_stod(&q2[qkv..])?, s.memcpy_stod(&kk)?);
                launch_q(&dq_two, &dkk, &dv, &mut out_two, 2, key - 1)?;
                launch_q(&dq_one, &dkk, &dv, &mut out_one, 1, key)?;
                let (clean_two, clean_one) = (s.memcpy_dtov(&out_two)?, s.memcpy_dtov(&out_one)?);
                let mut v4 = vc.clone();
                for &(t, bits) in &infs {
                    v4[t * kvd + 5] = bits;
                }
                let dv4 = s.memcpy_stod(&v4)?;
                launch_q(&dq_two, &dkk, &dv4, &mut out_two, 2, key - 1)?;
                launch_q(&dq_one, &dkk, &dv4, &mut out_one, 1, key)?;
                let (two, one) = (s.memcpy_dtov(&out_two)?, s.memcpy_dtov(&out_one)?);
                // A row at position `pos` with output `got`, against its finite-value output `clean`.
                let row_ok = |got: &[u16], clean: &[u16], pos: usize| {
                    let attends = infs.iter().any(|&(t, _)| t <= pos);
                    (0..row).all(|i| if attends && i / hd < group && i % hd == 5 { bf2f(got[i]).is_nan() } else { got[i] == clean[i] })
                };
                inf_ok &= one[..] == two[row..] && row_ok(&one, &clean_one, key) && row_ok(&two[..row], &clean_two[..row], key - 1);
            }
        }
        self.push("attn_prefill", format!("+/-inf at key {} (one with a weight of 0): {}", bn - 1, if inf_ok { "same alone and after an earlier row, NaN where attended" } else { "DEPENDS ON THE LAUNCH OR WRONG VALUE" }),
            if inf_ok { 0.0 } else { f64::INFINITY }, None, 0.0);
        // `v_nonfinite` alone: finite values leave the flag 0; a NaN as the last value read, or -inf
        // as the first, sets it; a NaN just past the values read doesn't.
        let scan_ok = {
            let n = 1000 * kvd;
            let mut ok = true;
            for (at, bits, want) in [(None, 0u16, 0u32), (Some(n - 1), 0x7fc0, 1), (Some(0), 0xff80, 1), (Some(n), 0x7fc0, 0)] {
                let mut v5 = vc[..n + kvd].to_vec();
                if let Some(i) = at {
                    v5[i] = bits;
                }
                let dv5 = s.memcpy_stod(&v5)?;
                let mut fl = flag.borrow_mut();
                s.memset_zeros(&mut *fl)?;
                let n64 = n as i64;
                unsafe { s.launch_builder(f_scan).arg(&dv5).arg(&n64).arg(&mut *fl).launch(cfg(kv_scan.grid, kv_scan.block, 0))? };
                ok &= s.memcpy_dtov(&*fl)?[0] == want;
            }
            ok
        };
        self.push("v_nonfinite", format!("{} V values: {}", 1000 * kvd, if scan_ok { "flags NaN and -inf at either end, not past it" } else { "WRONG FLAG" }),
            if scan_ok { 0.0 } else { f64::INFINITY }, None, 0.0);
        Ok(())
    }

    /// `forward::Runtime::prefill` against token-by-token decode steps (`step`), both on
    /// `STEP_LAYERS` layers of random weights: a 100-token prompt in one chunk and in chunks of 48
    /// (so later chunks attend to earlier ones through the cache). The KV cache of every layer and
    /// the last position's logits must agree (`max_err_scaled`), the prefill's greedy token must be
    /// the argmax of its logits, and the captured decode graph, replayed right after the prefill
    /// with no host input, must decode that token at the next position as a plain step does. Every
    /// row's result is independent of the chunk it ran in, so both chunkings give bitwise the same
    /// logits.
    fn prefill_step(&mut self) -> Result<()> {
        use crate::forward::{Kernels, PrefillKernels, Runtime, UploadedWeights};
        use crate::reference::DenseWeights;
        let m = &self.p.model;
        // Skipped for a plan without dense prefill, one with a dense GEMM no tile covers (the planner
        // notes it), or one whose prefill kernels are planned but not generated yet (listed as
        // skipped). A planned kernel missing from the manifest already failed in `run`; any other
        // reason `PrefillKernels` refuses the bundle fails here.
        let not_generated = crate::forward::PREFILL_KERNELS.iter().any(|n| self.g.kernels.iter().any(|k| k.entry == *n && k.status != "generated"));
        let untiled = crate::forward::PREFILL_KERNELS[..4].iter().any(|n| !self.p.gemm.iter().any(|t| format!("gemm_{}", t.linear) == *n));
        if crate::reference::require_dense(m).is_err() || self.p.prefill_attn.is_none() || not_generated || untiled
            || !crate::codegen::missing_prefill_kernels(self.p, self.g).is_empty() {
            return Ok(());
        }
        if let Err(e) = PrefillKernels::new(self.p, self.g, self.e) {
            self.push("prefill step", format!("BUNDLE REFUSED: {e}"), f64::INFINITY, None, 0.0);
            return Ok(());
        }
        let s = self.e.stream().clone();
        let gs = self.e.ctx().new_stream()?;
        // Every embedding row: the graph replay after the prefill looks up its greedy token, which
        // can be any vocabulary index.
        let (prompt, rows_emb) = (100usize, m.vocab as usize);
        let mut rng = Rng(self.rng.next_u64() | 1);
        let w = DenseWeights::random(m, STEP_LAYERS, rows_emb, &mut rng);
        let up = UploadedWeights::new(&s, m, &w)?;
        // The prefill runtime reads these weights from its own stream.
        s.synchronize()?;
        let tokens: Vec<u32> = (0..prompt).map(|_| (rng.next_u64() % rows_emb as u64) as u32).collect();
        let argmax = |v: &[u16]| v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if bf2f(x) > b.1 { (i, bf2f(x)) } else { b }).0;
        let to_f32v = |v: &[u16]| v.iter().map(|&x| bf2f(x)).collect::<Vec<f32>>();
        let to_f64v = |v: &[u16]| v.iter().map(|&x| bf2f(x) as f64).collect::<Vec<f64>>();
        // The token-by-token reference: one decode step per prompt position.
        // Kernels genuinely generated and compiled for another model with the same fused projection
        // widths, which the GEMM size checks alone can't tell apart, are refused before anything is
        // allocated or written: named with this plan, mixed with this plan's manifest or engine, or
        // bound to their own plan and given to this model's runtime. The other layout is half the
        // heads at twice the head dimension, or twice the heads at half, whichever plans prefill
        // attention and generates every kernel the runtime needs.
        let pa = self.p.prefill_attn.as_ref().expect("checked above");
        let candidates = [(m.heads / 2, m.kv_heads / 2, m.head_dim * 2), (m.heads * 2, m.kv_heads * 2, m.head_dim / 2)];
        let other = candidates.iter().filter(|&&(h, kv, hd)| h > 0 && kv > 0 && h % kv == 0 && hd % 16 == 0).find_map(|&(h, kv, hd)| {
            let mut o = m.clone();
            (o.heads, o.kv_heads, o.head_dim) = (h, kv, hd);
            let op = crate::plan::build(&o, &self.p.target, &crate::plan::PlanOpts { prefill_tokens: pa.prompt_tokens, ctx: self.p.budget.ctx, verify_rows: vec![], mtp: None });
            let og = crate::codegen::generate(&op);
            let complete = op.prefill_attn.is_some() && crate::codegen::missing_prefill_kernels(&op, &og).is_empty()
                && crate::forward::KERNELS.iter().chain(&crate::forward::PREFILL_KERNELS).all(|n| og.kernels.iter().any(|k| k.entry == *n && k.status == "generated"));
            complete.then_some((op, og))
        });
        match other {
            None => self.push("prefill step", "kernels for another head layout: SKIPPED, no layout with the same widths plans every kernel".into(), 0.0, None, 0.0),
            Some((op, og)) => {
                let oe = Engine::load(&og, &self.o.cuda_include).context("compiling the other layout's kernels")?;
                let os = oe.ctx().new_stream()?;
                let refused = [
                    Kernels::new(self.p, &og, &oe).is_err(),
                    PrefillKernels::new(self.p, &og, &oe).is_err(),
                    crate::prefill::Gemm::new(self.p, &og, &oe, "gate_up_proj").is_err(),
                    Kernels::new(self.p, self.g, &oe).is_err(),
                    crate::prefill::Gemm::new(self.p, self.g, &oe, "gate_up_proj").is_err(),
                    Runtime::new(&os, Kernels::new(&op, &og, &oe)?, m, &up, 1).is_err(),
                    Runtime::new(&s, Kernels::new(self.p, self.g, self.e)?, m, &up, 1)?.enable_prefill(PrefillKernels::new(&op, &og, &oe)?, 8).is_err(),
                ];
                let foreign = refused.iter().all(|&r| r);
                self.push("prefill step", format!("kernels compiled for {}x{} heads: {}", op.model.heads, op.model.head_dim, if foreign { "refused".to_string() } else { format!("ACCEPTED {refused:?}") }),
                    if foreign { 0.0 } else { f64::INFINITY }, None, 0.0);
                drop((os, oe));
            }
        }
        // A weight at an address no allocation holds (as one on an unreachable device would be) is
        // refused by both constructors before they allocate; the uploaded weights pass.
        {
            use crate::forward::{DeviceWeights, LayerPtrs, WeightPtrs};
            struct Unreachable(WeightPtrs);
            impl DeviceWeights for Unreachable {
                fn weight_ptrs(&self) -> &WeightPtrs {
                    &self.0
                }
            }
            let u = up.weight_ptrs();
            let layers = u.layers.iter().map(|l| LayerPtrs { attn_norm: l.attn_norm, qkv: l.qkv, o_proj: l.o_proj, mlp_norm: l.mlp_norm, gate_up: l.gate_up, down: l.down }).collect();
            let bad = Unreachable(WeightPtrs { embed: u.embed, embed_rows: u.embed_rows, final_norm: u.final_norm, lm_head: 0x10, layers });
            let cache = crate::reference::KvCache::new(m, STEP_LAYERS, 1);
            let refused = Runtime::new(&s, Kernels::new(self.p, self.g, self.e)?, m, &bad, 1).is_err_and(|e| e.to_string().contains("lm_head"))
                && Runtime::from_host(&s, Kernels::new(self.p, self.g, self.e)?, m, &bad, &cache).is_err();
            self.push("prefill step", format!("weights CUDA can't reach: {}", if refused { "refused" } else { "ACCEPTED" }), if refused { 0.0 } else { f64::INFINITY }, None, 0.0);
        }
        let mut dec = Runtime::new(&s, Kernels::new(self.p, self.g, self.e)?, m, &up, prompt + 1)?;
        for (pos, &t) in tokens.iter().enumerate() {
            dec.set(pos, t as usize)?;
            dec.step()?;
        }
        let dec_logits = dec.logits()?;
        let dec_kv: Vec<(Vec<u16>, Vec<u16>)> = (0..STEP_LAYERS).map(|l| dec.kv(l, prompt)).collect::<Result<_>>()?;
        let mut first: Option<Vec<u16>> = None;
        for chunk in [128usize, 48] {
            let mut pre = Runtime::new(&gs, Kernels::new(self.p, self.g, self.e)?, m, &up, prompt + 1)?;
            pre.enable_prefill(PrefillKernels::new(self.p, self.g, self.e)?, chunk)?;
            gs.synchronize()?;
            pre.capture()?;
            pre.prefill(&tokens, 0)?;
            let logits = pre.logits()?;
            let mut kv_err = 0f64;
            for (l, (dk, dv)) in dec_kv.iter().enumerate() {
                let (k, v) = pre.kv(l, prompt)?;
                kv_err = kv_err.max(max_err_scaled(&to_f32v(&k), &to_f64v(dk))).max(max_err_scaled(&to_f32v(&v), &to_f64v(dv)));
            }
            let logit_err = max_err_scaled(&to_f32v(&logits), &to_f64v(&dec_logits));
            let tok = pre.tokens(prompt - 1, prompt)?[0];
            let greedy = tok as usize == argmax(&logits);
            // The graph replay decodes the prefill's token at position `prompt`; a plain step from the
            // decode runtime with that token set by the host must agree.
            let handoff = pre.pos() == prompt && {
                pre.step()?;
                dec.set(prompt, tok as usize)?;
                dec.step()?;
                max_err_scaled(&to_f32v(&pre.logits()?), &to_f64v(&dec.logits()?)) < TOL
            };
            let name = format!("{prompt} tokens in chunks of {chunk}");
            self.push("prefill step", format!("{name}: KV cache, {STEP_LAYERS} layers"), kv_err, None, 0.0);
            self.push("prefill step", format!("{name}: logits"), logit_err, None, 0.0);
            let same = first.get_or_insert_with(|| logits.clone()) == &logits;
            let ok = greedy && handoff && same;
            let what = match (greedy, handoff, same) {
                (true, true, true) => "argmax ok, graph decodes on, chunking bitwise",
                (false, _, _) => "ARGMAX WRONG",
                (_, false, _) => "GRAPH HANDOFF WRONG",
                _ => "CHUNKING CHANGES LOGITS",
            };
            self.push("prefill step", format!("{name}: {what}"), if ok { 0.0 } else { f64::INFINITY }, None, 0.0);
        }
        Ok(())
    }

    /// `silu_mul` over every row of the manifest's grid (one per token at prefill, one per expert slot
    /// in a composed layer), each row with its own input, at the width the kernel was generated for;
    /// then the first row launched alone, which is the launch timed ([`token_estimate_us`] counts it per
    /// expert).
    fn silu(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "silu_mul") else { return Ok(()) };
        let s = self.e.stream().clone();
        let inter = self.g.files.iter().find(|(n, _)| *n == k.file).and_then(|(_, src)| crate::codegen::silu_mul_inter(src))
            .with_context(|| format!("{} does not state one silu_mul width", k.file))? as usize;
        let rows = k.grid[1] as usize;
        // Rows past the first come from their own stream, so the inputs of every later check do not
        // change with `--prefill-tokens`.
        let mut gu = self.rng.bf16(2 * inter);
        gu.extend(Rng((self.o.seed ^ 0x9e37_79b9_7f4a_7c15) | 1).bf16((rows - 1) * 2 * inter));
        let dg = s.memcpy_stod(&gu)?;
        let mut dout = s.alloc_zeros::<u16>(rows * inter)?;
        unsafe { s.launch_builder(f).arg(&dg).arg(&mut dout).launch(cfg(k.grid, k.block, 0))? };
        let (err, worst) = crate::reference::silu_mul_worst(&gu, &s.memcpy_dtov(&dout)?, inter)?;
        // Its own zeroed output, so a one-row launch that writes nothing fails (codex-review fp:ecbc6a3392a3).
        let one = [k.grid[0], 1, 1];
        let mut dout = s.alloc_zeros::<u16>(inter)?;
        unsafe { s.launch_builder(f).arg(&dg).arg(&mut dout).launch(cfg(one, k.block, 0))? };
        let (alone, _) = crate::reference::silu_mul_worst(&gu[..2 * inter], &s.memcpy_dtov(&dout)?, inter)?;
        let us = if self.o.bench {
            Some(time_us(&s, 200, |_| {
                unsafe { s.launch_builder(f).arg(&dg).arg(&mut dout).launch(cfg(one, k.block, 0))? };
                Ok(())
            })?)
        } else { None };
        let of = match (rows, us.is_some()) {
            (1, _) => String::new(),
            (_, timed) => format!(", {rows} rows, worst in row {worst}; 1 row alone {alone:.1e}{}", if timed { ", timed" } else { "" }),
        };
        self.push("silu_mul", format!("inter {inter}{of}"), err.max(alone), us, (inter * 6) as f64);
        Ok(())
    }

    /// One NVFP4 GEMV (gpu-verification: checkpoint-format inputs against an independent f64
    /// reference, edge scales, distinct segment scales, unordered expert ids, bitwise replay), then
    /// with `--bench` its timing over DRAM-resident weights.
    fn fp4_gemv(&mut self, entry: &str, gp: &crate::plan::GemvPlan, fp: &crate::plan::Fp4Gemv, k: &KernelEntry, f: &CudaFunction) -> Result<()> {
        use crate::fp4::{Operands, Rng as FpRng};
        let s = self.e.stream().clone();
        let (n, kk, slots, splits) = (gp.n as usize, gp.k as usize, fp.slots as usize, fp.splits as usize);
        let grouped = fp.experts > 0;
        // Twice the slots in copies, read by distinct ids that are neither contiguous nor sorted:
        // slot s reads (step * s + 3) % copies, with step odd, >= 7 and coprime with copies.
        let copies = if grouped { (2 * slots).min(fp.experts as usize) } else { 1 };
        let step = (7..).step_by(2).find(|&st| gcd(st, copies) == 1).unwrap_or(1);
        let ids: Vec<u32> = if grouped { (0..slots).map(|i| ((step * i + 3) % copies) as u32).collect() } else { vec![] };
        let mut frng = FpRng(self.rng.next_u64() | 1);
        let ops = Operands::random(fp, n, kk, copies, &mut frng);
        let (w, sf) = ops.packed()?;
        // Several activation vectors, each checked against its own reference on the same workspace
        // and counters (no clearing between launches), so a stale partial or counter shows up as a
        // wrong round, not only as a replay mismatch.
        const ROUNDS: usize = 4;
        let xs: Vec<Vec<u16>> = (0..ROUNDS).map(|_| self.rng.bf16((slots - 1) * fp.x_stride as usize + kk)).collect();
        let refs = xs.iter().map(|x| ops.reference(fp, &ids, &x.iter().map(|&v| bf2f(v) as f64).collect::<Vec<_>>())).collect::<Result<Vec<_>>>()?;
        let tiles = n / crate::plan::FP4_TILE_N as usize;
        let (dw, dsf, dgs) = (s.memcpy_stod(&w)?, s.memcpy_stod(&sf)?, s.memcpy_stod(&ops.gscale)?);
        let ids_i32: Vec<i32> = if grouped { ids.iter().map(|&i| i as i32).collect() } else { vec![0] };
        let did = s.memcpy_stod(&ids_i32)?;
        let dxs = xs.iter().map(|x| s.memcpy_stod(x)).collect::<Result<Vec<_>, _>>()?;
        let mut dy = s.alloc_zeros::<u16>(slots * n)?;
        // Zeroed once: the last split of each tile resets its counter, so no clearing between launches.
        let mut part = s.alloc_zeros::<f32>((slots * splits * n).max(1))?;
        let mut cnt = s.alloc_zeros::<u32>((slots * tiles).max(1))?;
        let launch = |dx: &cudarc::driver::CudaSlice<u16>, dy: &mut cudarc::driver::CudaSlice<u16>, part: &mut cudarc::driver::CudaSlice<f32>, cnt: &mut cudarc::driver::CudaSlice<u32>| -> Result<()> {
            unsafe {
                s.launch_builder(f).arg(&dw).arg(&dsf).arg(&dgs).arg(&did).arg(dx).arg(&mut *dy).arg(&mut *part).arg(&mut *cnt)
                    .launch(cfg(k.grid, k.block, k.dyn_smem))?
            };
            Ok(())
        };
        let mut err = 0f64;
        let mut first = vec![];
        for (r, dx) in dxs.iter().enumerate() {
            launch(dx, &mut dy, &mut part, &mut cnt)?;
            let out = s.memcpy_dtov(&dy)?;
            err = err.max(max_err(&to_f32(&out), &refs[r]));
            if r == 0 {
                first = out;
            }
        }
        let mut case = format!("N {n} K {kk}, {splits} split(s), {slots} slot(s), {ROUNDS} inputs");
        if splits > 1 {
            // 63 more launches alternating the inputs, then the first input once more over a NaN
            // sentinel: a split that never writes (a stale counter) or a stale partial cannot pass.
            for i in 0..63 {
                launch(&dxs[1 + i % (ROUNDS - 1)], &mut dy, &mut part, &mut cnt)?;
            }
            s.memcpy_htod(&vec![0xffffu16; slots * n], &mut dy)?;
            launch(&dxs[0], &mut dy, &mut part, &mut cnt)?;
            let again = s.memcpy_dtov(&dy)?;
            let same = first == again;
            case += if same { ", replay bitwise identical" } else { ", REPLAY DIFFERS" };
            if !same {
                err = f64::INFINITY;
            }
        }
        // An activation at the BF16 limit times a small block scale (`Operands::overflow_case`):
        // the rows `OVERFLOW_ROWS` of each slot must be finite and match the reference.
        {
            use crate::fp4::OVERFLOW_ROWS;
            let (big, bx) = ops.overflow_case(fp, slots);
            let (bw, bsf) = big.packed()?;
            let br = big.reference(fp, &ids, &bx.iter().map(|&v| bf2f(v) as f64).collect::<Vec<_>>())?;
            let (dbw, dbsf, dbx, dbgs) = (s.memcpy_stod(&bw)?, s.memcpy_stod(&bsf)?, s.memcpy_stod(&bx)?, s.memcpy_stod(&big.gscale)?);
            unsafe {
                s.launch_builder(f).arg(&dbw).arg(&dbsf).arg(&dbgs).arg(&did).arg(&dbx).arg(&mut dy).arg(&mut part).arg(&mut cnt)
                    .launch(cfg(k.grid, k.block, k.dyn_smem))?
            };
            let out = to_f32(&s.memcpy_dtov(&dy)?);
            let at: Vec<usize> = (0..slots).flat_map(|sl| OVERFLOW_ROWS.map(|r| sl * n + r)).collect();
            let e = max_err(&at.iter().map(|&i| out[i]).collect::<Vec<_>>(), &at.iter().map(|&i| br[i]).collect::<Vec<_>>());
            case += if e <= 1.0 / 64.0 { ", BF16-max activation finite" } else { ", BF16-MAX ACTIVATION WRONG" };
            err = err.max(e);
        }
        let dx = &dxs[0];
        if grouped {
            case += &format!(", experts {ids:?}");
        }
        drop((dw, dsf));
        let bytes_one = n * kk / 2 + n * kk / 16;
        let us = if self.o.bench { Some(self.fp4_time(fp, k, f, n, kk, bytes_one, dx)?) } else { None };
        self.push(entry, case, err, us, (bytes_one * slots) as f64);
        Ok(())
    }

    /// One MXFP8 GEMV (gpu-verification: checkpoint-format bytes against an independent f64
    /// reference, the edge scales, and a BF16-max activation times a small block scale), then with
    /// `--bench` its timing over at least `mx8::BENCH_MIN_COPIES` rotated weight copies.
    fn mx8_gemv(&mut self, entry: &str, gp: &crate::plan::GemvPlan, k: &KernelEntry, f: &CudaFunction) -> Result<()> {
        use crate::mx8::{bench_copies, Operands, BLOCK, PROBE_ROW};
        let s = self.e.stream().clone();
        let (n, kk) = (gp.n as usize, gp.k as usize);
        let ops = Operands::random(n, kk, &mut crate::fp4::Rng(self.rng.next_u64() | 1))?;
        let x = self.rng.bf16(kk);
        let xf: Vec<f64> = x.iter().map(|&v| bf2f(v) as f64).collect();
        let dx = s.memcpy_stod(&x)?;
        let mut dy = s.alloc_zeros::<u16>(n)?;
        let (mut dw, mut ds) = (s.memcpy_stod(&ops.w)?, s.memcpy_stod(&ops.s)?);
        // `gemv_gdn_in_proj` runs its first `qkv_rows` rows through the conv1d epilogue; their
        // projections are the newest column of the conv state it writes (`gdn_conv` checks the conv).
        let conv = self.p.gdn.as_ref().filter(|_| gp.linear == "gdn_in_proj").map(|d| d.qkv_rows as usize);
        let cw = s.alloc_zeros::<u16>(conv.map_or(1, |q| 4 * q))?;
        let cin = s.alloc_zeros::<u16>(conv.map_or(1, |q| 3 * q))?;
        let mut cout = s.alloc_zeros::<u16>(conv.map_or(1, |q| 3 * q))?;
        let mut launch = |dw: &cudarc::driver::CudaSlice<u8>, ds: &cudarc::driver::CudaSlice<u8>, x: &cudarc::driver::CudaSlice<u16>, dy: &mut cudarc::driver::CudaSlice<u16>| -> Result<Vec<f32>> {
            unsafe {
                let mut b = s.launch_builder(f);
                b.arg(dw).arg(ds).arg(x).arg(&mut *dy);
                if conv.is_some() { b.arg(&cw).arg(&cin).arg(&mut cout); }
                b.launch(cfg(k.grid, k.block, k.dyn_smem))?;
            }
            let mut y = to_f32(&s.memcpy_dtov(dy)?);
            if let Some(q) = conv {
                let c = s.memcpy_dtov(&cout)?;
                (0..q).for_each(|r| y[r] = bf2f(c[3 * r + 2]));
            }
            Ok(y)
        };
        let mut err = max_err(&launch(&dw, &ds, &dx, &mut dy)?, &ops.reference(&xf)?);
        // With a single scale byte (N = 1, K = 32), the second edge scale takes a launch of its own.
        if let Some(sw) = ops.edge_swapped() {
            s.memcpy_htod(&sw.s, &mut ds)?;
            err = err.max(max_err(&launch(&dw, &ds, &dx, &mut dy)?, &sw.reference(&xf)?));
        }
        let mut case = format!("N {n} K {kk}");
        // Each probe rewrites row PROBE_ROW in place on the GPU (O(K) host memory whatever N is).
        let kb = kk / BLOCK;
        for p in ops.probes() {
            s.memcpy_htod(&p.w, &mut dw.slice_mut(PROBE_ROW * kk..(PROBE_ROW + 1) * kk))?;
            s.memcpy_htod(&p.s, &mut ds.slice_mut(PROBE_ROW * kb..(PROBE_ROW + 1) * kb))?;
            let want = p.reference(&p.x.iter().map(|&v| bf2f(v) as f64).collect::<Vec<_>>());
            let got = launch(&dw, &ds, &s.memcpy_stod(&p.x)?, &mut dy)?[PROBE_ROW];
            // Exact probes must return the reference bit for bit; the other within one BF16 ulp.
            let ok = got.is_finite() && if p.exact { got as f64 == want } else { (got as f64 - want).abs() <= want.abs() / 256.0 };
            case += &format!(", {} {}", p.name, if ok { "ok" } else { "WRONG" });
            if !ok {
                err = f64::INFINITY;
            }
        }
        drop(launch);
        drop((dw, ds));
        let (wb, sb) = (n * kk, n * kk / crate::mx8::BLOCK);
        let us = if self.o.bench {
            // Weights are zero (the time does not depend on them); scales take both sides of the
            // kernel's split at 1 in every warp step (`mx8::bench_scales`), not the tiny-scale path
            // that zero bytes would time.
            let copies = bench_copies(wb + sb, self.p.target.l2_bytes as usize);
            let bw = s.alloc_zeros::<u8>(copies * wb)?;
            let bs = s.memcpy_stod(&crate::mx8::bench_scales(copies * sb))?;
            case += &format!(", {copies} copies timed with scales 2^-6..2^1");
            if !crate::mx8::bench_dram(wb + sb, self.p.target.l2_bytes as usize) {
                case += " (L2-resident, launch-bound: not a DRAM figure)";
            }
            Some(time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                let c = i as usize % copies;
                let (w, sc) = (bw.slice(c * wb..(c + 1) * wb), bs.slice(c * sb..(c + 1) * sb));
                unsafe {
                    let mut b = s.launch_builder(f);
                    b.arg(&w).arg(&sc).arg(&dx).arg(&mut dy);
                    if conv.is_some() { b.arg(&cw).arg(&cin).arg(&mut cout); }
                    b.launch(cfg(k.grid, k.block, k.dyn_smem))?;
                }
                Ok(())
            })?)
        } else { None };
        self.push(entry, case, err, us, (wb + sb) as f64);
        Ok(())
    }

    /// The conv1d epilogue of `gemv_gdn_in_proj` over three steps against f64 (`gdn::conv_step`):
    /// two steps in place on one conv state, then one into a second slot, whose source must stay
    /// untouched. Each step checks the z, a and b rows and the q, k and v projections (the newest
    /// state column) against the MXFP8 reference, the shifted state columns bit for bit, and the
    /// conv output against f64 from the kernel's own projections.
    fn gdn_conv(&mut self, entry: &str, gp: &crate::plan::GemvPlan, d: &crate::plan::GdnPlan, k: &KernelEntry, f: &CudaFunction) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let s = self.e.stream().clone();
        let (n, kk, q) = (gp.n as usize, gp.k as usize, d.qkv_rows as usize);
        let ops = crate::mx8::Operands::random(n, kk, &mut crate::fp4::Rng(self.rng.next_u64() | 1))?;
        let (dw, ds) = (s.memcpy_stod(&ops.w)?, s.memcpy_stod(&ops.s)?);
        let w = self.rng.bf16(4 * q);
        let dcw = s.memcpy_stod(&w)?;
        let init = self.rng.bf16(3 * q);
        let (sa, sb) = (s.memcpy_stod(&init)?, s.alloc_zeros::<u16>(3 * q)?);
        let (pa, pb) = (sa.device_ptr(&s).0, sb.device_ptr(&s).0);
        let mut dy = s.alloc_zeros::<u16>(n)?;
        let (mut err, mut shift_ok, mut prev) = (0f64, true, init.clone());
        for step in 0..3 {
            let x = self.rng.bf16(kk);
            let xf: Vec<f64> = x.iter().map(|&v| bf2f(v) as f64).collect();
            let dx = s.memcpy_stod(&x)?;
            let out = if step < 2 { pa } else { pb };
            unsafe { s.launch_builder(f).arg(&dw).arg(&ds).arg(&dx).arg(&mut dy).arg(&dcw).arg(&pa).arg(&out).launch(cfg(k.grid, k.block, k.dyn_smem))? };
            let y = s.memcpy_dtov(&dy)?;
            let st = s.memcpy_dtov(if step < 2 { &sa } else { &sb })?;
            let want = ops.reference(&xf)?;
            let proj: Vec<f32> = (0..n).map(|r| if r < q { bf2f(st[3 * r + 2]) } else { bf2f(y[r]) }).collect();
            err = err.max(max_err(&proj, &want));
            let (mut got, mut conv) = (vec![0f32; q], vec![0f64; q]);
            for r in 0..q {
                let c = [prev[3 * r], prev[3 * r + 1], prev[3 * r + 2]];
                let (o, ns) = crate::gdn::conv_step(c, [w[4 * r], w[4 * r + 1], w[4 * r + 2], w[4 * r + 3]], st[3 * r + 2]);
                shift_ok &= ns == [st[3 * r], st[3 * r + 1], st[3 * r + 2]];
                (got[r], conv[r]) = (bf2f(y[r]), o);
            }
            err = err.max(max_err(&got, &conv));
            if step == 2 {
                shift_ok &= s.memcpy_dtov(&sa)? == prev; // the source slot is not written
            }
            prev = st;
        }
        if !shift_ok {
            err = f64::INFINITY;
        }
        self.push(entry, format!("conv1d epilogue, {q} channels, 3 steps (2 in place, 1 into a second slot): state shift {}", if shift_ok { "ok" } else { "WRONG" }),
            err, None, 0.0);
        Ok(())
    }

    /// `gdn_recurrence` over `GDN_STEPS` steps against the f64 reference (`gdn::step`), with random
    /// inputs each step: every step's output, and the state's drift (largest |GPU - f64| over the
    /// largest |f64|) after steps 1, 10, 100 and the last, every sample counting. Step 1 writes a
    /// second slot, whose source must stay untouched; later steps run in place. The inputs are packed
    /// at `Shape::in_stride` so each step's row is 16-byte aligned. Nine more single steps start
    /// from crafted states, each run into a second slot (whose source must stay untouched) and then in
    /// place: 2^126 under a strong decay (finite only if the decay comes before the reductions), a
    /// large and a small term where the update cancels the large one (the output must come from the
    /// updated state), 2^80 (its outputs' squares pass FP32), a 2^64 q and a 2^64 k (their squares
    /// pass FP32), and four gates: exp(A_log) overflowing while softplus underflows, a + dt_bias past
    /// FP32, a dt_bias that the FP32 sum a + dt_bias drops before A_log cancels a, and a = -inf (no
    /// decay, as in the fork). A plan with a GDN
    /// layer whose recurrence kernel is missing is an error. With `--bench`, timed over rotated states.
    fn gdn_recurrence(&mut self) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let Some(d) = self.p.gdn.clone() else { return Ok(()) };
        // A plan with a Gated DeltaNet layer must have generated (and loaded) its recurrence.
        let (k, f) = kernel(self.g, self.e, "gdn_recurrence")
            .context("the plan has a Gated DeltaNet layer, but gdn_recurrence is not a generated, loaded kernel")?;
        let s = self.e.stream().clone();
        let sh = crate::gdn::Shape { key_heads: d.key_heads as usize, value_heads: d.value_heads as usize, key_head_dim: d.key_head_dim as usize,
            value_head_dim: d.value_head_dim as usize };
        let (rows, stride, vd, sl, eps) = (sh.in_rows(), sh.in_stride(), sh.vd(), sh.state_len(), self.p.model.rms_eps);
        let mut rng = crate::fp4::Rng(self.rng.next_u64() | 1);
        let par = crate::gdn::Params::random(&sh, &mut rng);
        let inputs: Vec<u16> = (0..GDN_STEPS).flat_map(|_| {
            let mut v = crate::gdn::random_input(&sh, &mut rng);
            v.resize(stride, 0);
            v
        }).collect();
        let h0: Vec<f32> = (0..sl).map(|_| ((rng.next() >> 40) as f64 / (1u64 << 24) as f64 * 0.2 - 0.1) as f32).collect();
        let (din, dal, ddt, dnw) = (s.memcpy_stod(&inputs)?, s.memcpy_stod(&par.a_log)?, s.memcpy_stod(&par.dt_bias)?, s.memcpy_stod(&par.norm)?);
        // Every separate destination starts as a sentinel NaN (a payload no arithmetic produces), so an
        // element the kernel does not store is counted, never mistaken for a stored 0.
        let sentinel = |n: usize| vec![f32::from_bits(crate::gdn::SENTINEL); n];
        let unwritten = crate::gdn::unwritten;
        let (sa, sb) = (s.memcpy_stod(&h0)?, s.memcpy_stod(&sentinel(sl))?);
        let (pa, pb) = (sa.device_ptr(&s).0, sb.device_ptr(&s).0);
        let mut dy = s.memcpy_stod(&vec![0xffffu16; GDN_STEPS * vd])?;
        let mut href: Vec<f64> = h0.iter().map(|&v| v as f64).collect();
        let (mut yerr, mut drift, mut slot_ok, mut stale) = (0f64, vec![], true, 0usize);
        for t in 0..GDN_STEPS {
            let (src, dst) = if t == 0 { (pa, pb) } else { (pb, pb) };
            let x = din.slice(t * stride..t * stride + rows);
            let mut y = dy.slice_mut(t * vd..(t + 1) * vd);
            unsafe { s.launch_builder(f).arg(&x).arg(&dal).arg(&ddt).arg(&dnw).arg(&src).arg(&dst).arg(&mut y).launch(cfg(k.grid, k.block, k.dyn_smem))? };
            let want = crate::gdn::step(&sh, &par, &mut href, &inputs[t * stride..t * stride + rows], eps)?;
            if t == 0 {
                slot_ok = crate::gdn::same_bits(&s.memcpy_dtov(&sa)?, &h0);
                stale += unwritten(&s.memcpy_dtov(&sb)?);
            }
            if [0, 9, 99, GDN_STEPS - 1].contains(&t) {
                drift.push((t + 1, state_drift(&s.memcpy_dtov(&sb)?, &href)));
            }
            // A NaN on either side counts (f64::max would drop it; max_err already maps one to inf).
            let e = max_err(&to_f32(&s.memcpy_dtov(&y)?), &want.y);
            yerr = if e.is_nan() || yerr.is_nan() { f64::NAN } else { yerr.max(e) };
        }
        // Single steps from the crafted states (`gdn::crafted`), each against the reference:
        // (output error, state drift, source slot untouched, second-slot elements left unwritten), into
        // a second slot that starts as the sentinel, then in place; y starts as BF16 NaN each time.
        let edge = |c: &crate::gdn::Crafted| -> Result<(f64, f64, bool, usize)> {
            let (mut x, pz, h0) = (c.input.clone(), &c.params, &c.state);
            x.resize(stride, 0);
            let mut hr: Vec<f64> = h0.iter().map(|&v| v as f64).collect();
            let want = crate::gdn::step(&sh, pz, &mut hr, &x[..rows], eps)?;
            let (dx, dal0, ddt0, dnw1) = (s.memcpy_stod(&x)?, s.memcpy_stod(&pz.a_log)?, s.memcpy_stod(&pz.dt_bias)?, s.memcpy_stod(&pz.norm)?);
            let (st, st2) = (s.memcpy_stod(h0)?, s.memcpy_stod(&sentinel(sl))?);
            let (p, p2) = (st.device_ptr(&s).0, st2.device_ptr(&s).0);
            let (mut yerr, mut drift, mut stale) = (0f64, 0f64, 0usize);
            for dst in [p2, p] {
                let mut y = s.memcpy_stod(&vec![0xffffu16; vd])?;
                unsafe { s.launch_builder(f).arg(&dx).arg(&dal0).arg(&ddt0).arg(&dnw1).arg(&p).arg(&dst).arg(&mut y).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                let e = max_err(&to_f32(&s.memcpy_dtov(&y)?), &want.y);
                let h = s.memcpy_dtov(if dst == p2 { &st2 } else { &st })?;
                let d = state_drift(&h, &hr);
                // A NaN on either side counts (f64::max would drop it).
                yerr = if e.is_nan() || yerr.is_nan() { f64::NAN } else { yerr.max(e) };
                drift = if d.is_nan() || drift.is_nan() { f64::NAN } else { drift.max(d) };
                if dst == p2 {
                    stale = unwritten(&h);
                    if !crate::gdn::same_bits(&s.memcpy_dtov(&st)?, h0) {
                        return Ok((yerr, drift, false, stale));
                    }
                }
            }
            Ok((yerr, drift, true, stale))
        };
        let edges = crate::gdn::crafted(&sh).iter().map(|c| Ok((c.name, edge(c)?))).collect::<Result<Vec<_>>>()?;
        let untouched = slot_ok && edges.iter().all(|(_, (_, _, ok, _))| *ok);
        stale += edges.iter().map(|(_, (_, _, _, n))| n).sum::<usize>();
        let outputs: Vec<f64> = std::iter::once(yerr).chain(edges.iter().map(|(_, (e, _, _, _))| *e)).collect();
        let samples: Vec<f64> = drift.iter().map(|d| d.1).chain(edges.iter().map(|(_, (_, d, _, _))| *d)).collect();
        let err = crate::gdn::recurrence_err(&outputs, &samples, untouched && stale == 0);
        let slot = match (untouched, stale) {
            (true, 0) => "ok".to_string(),
            (u, n) => format!("WRONG ({}{n} elements left unwritten)", if u { "" } else { "source written, " }),
        };
        let mut case = format!("{} value heads, {GDN_STEPS} steps: output {yerr:.1e}, state drift {}; second slot {slot}; {}", d.value_heads,
            drift.iter().map(|(t, e)| format!("{e:.1e} at {t}")).collect::<Vec<_>>().join(", "),
            edges.iter().map(|(n, (y, dr, _, _))| format!("{n}: output {y:.1e}, drift {dr:.1e}")).collect::<Vec<_>>().join("; "));
        let bytes = 2.0 * d.state_bytes as f64;
        let us = if self.o.bench {
            let copies = crate::mx8::bench_copies(d.state_bytes as usize, self.p.target.l2_bytes as usize);
            let states = s.alloc_zeros::<f32>(copies * sl)?;
            let base = states.device_ptr(&s).0;
            let x = din.slice(0..rows);
            let mut y = dy.slice_mut(0..vd);
            case += &format!(", {copies} states timed in place; budget {GDN_BUDGET_US} us");
            Some(time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                let p = base + ((i as usize % copies) * sl * 4) as u64;
                unsafe { s.launch_builder(f).arg(&x).arg(&dal).arg(&ddt).arg(&dnw).arg(&p).arg(&p).arg(&mut y).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                Ok(())
            })?)
        } else { None };
        self.push("gdn_recurrence", case, err, us, bytes);
        Ok(())
    }

    /// One HyperConnection kernel against the f64 `GatedResidual` reference (`hc::Operands`): the
    /// down kernel with and without a pending combine (its combined state, normalized streams and
    /// down rows), three inputs on the same counters and a bitwise replay ([`Ctx::hc_down`]); the up
    /// kernel from reference down outputs and normalized streams. With `--bench`, each is timed over
    /// rotated weight copies.
    fn hc_gemv(&mut self, entry: &str, gp: &crate::plan::GemvPlan, hc: &crate::plan::HcGemv, k: &KernelEntry, f: &CudaFunction) -> Result<()> {
        use crate::hc::{bf2f as hbf, f2bf, Operands};
        if hc.kind == "down" {
            return self.hc_down(entry, gp, hc, k, f);
        }
        let s = self.e.stream().clone();
        let (sn, h, l, inj) = (hc.streams as usize, hc.hidden as usize, hc.lowrank as usize, hc.inject as usize);
        let r = sn * h;
        let eps = self.p.model.rms_eps;
        let mut rng = crate::fp4::Rng(self.rng.next_u64() | 1);
        let ops = Operands::random(sn, h, l, inj, &mut rng)?;
        let to_f64 = |v: &[u16]| v.iter().map(|&x| hbf(x)).collect::<Vec<f64>>();
        let want_down = ops.down(true, eps);
        let down: Vec<u16> = want_down.y.iter().map(|&v| f2bf(v)).collect();
        let normed: Vec<u16> = want_down.normalized.iter().map(|&v| f2bf(v)).collect();
        let want = ops.up(&to_f64(&down), &to_f64(&normed));
        let (dwu, dd, dn) = (s.memcpy_stod(&ops.w_up)?, s.memcpy_stod(&down)?, s.memcpy_stod(&normed)?);
        let mut dout = s.alloc_zeros::<u16>(h)?;
        unsafe { s.launch_builder(f).arg(&dwu).arg(&dd).arg(&dn).arg(&mut dout).launch(cfg(k.grid, k.block, k.dyn_smem))? };
        let err = max_err(&to_f32(&s.memcpy_dtov(&dout)?), &want);
        let case = format!("{h} outputs from {sn} x {l}");
        let bytes = gp.n as usize * gp.k as usize * 2;
        let (us, pdl) = if self.o.bench { let (t, c) = self.hc_time(hc, k, f, gp.n as usize, r, l)?; (Some(t), c) } else { (None, None) };
        self.push(entry, case, err, us, bytes as f64);
        if let Some((t, case)) = pdl {
            self.push_covering(&format!("{entry} pdl"), &[entry], format!("{case}; timing only, error from the row above"), err, Some(t), bytes as f64);
        }
        Ok(())
    }

    /// A HyperConnection down kernel (`gemv_hc_down_inject`, `gemv_hc_down_final`) against the f64
    /// `GatedResidual` reference: three inputs with a pending combine and one without (a NaN block
    /// output that must not be read, a state that must pass through bit for bit), then the first
    /// input again over a NaN sentinel, which must give the same bits.
    ///
    /// For a packed down linear (`GemvPlan::bf12`; gpu-verification "The 12-bit down kernel is
    /// checked bitwise against the BF16 down kernel") the weights are planted with escapes
    /// (`bf12::plant_stream_escapes`: the corners, every stream's first and last column, a down row
    /// and an injection row at the per-row limit with large normal values) and packed by thread by
    /// the loader's packer. The BF16 down kernel of the same shape, compiled in an engine of its own
    /// since this plan's source has none, runs the same inputs on the unpacked weights, and the row
    /// passes only if every combined state, normalized stream and down row has its bits, a row base
    /// moved by one changes that row's output and nothing else, and so does the flipped sign of the
    /// last large escape of the down row at the limit. With `--bench`, both kernels are timed in this
    /// run on rotated copies of these weights, and the last timed launches must still give the
    /// checked outputs.
    fn hc_down(&mut self, entry: &str, gp: &crate::plan::GemvPlan, hc: &crate::plan::HcGemv, k: &KernelEntry, f: &CudaFunction) -> Result<()> {
        use crate::bf12::{self, Layout};
        use crate::hc::{f2bf, Operands};
        let s = self.e.stream().clone();
        let (sn, h, l, inj) = (hc.streams as usize, hc.hidden as usize, hc.lowrank as usize, hc.inject as usize);
        let (r, n) = (sn * h, gp.n as usize);
        let eps = self.p.model.rms_eps;
        let mut rng = crate::fp4::Rng(self.rng.next_u64() | 1);
        let mut ops = Operands::random(sn, h, l, inj, &mut rng)?;
        // The packed form, with the escapes that can go wrong planted before anything is computed.
        let packed = if gp.bf12 {
            let planted = bf12::plant_stream_escapes(&mut ops.w_down, l, r, sn);
            let planted_i = (inj > 0).then(|| bf12::plant_stream_escapes(&mut ops.w_inject, inj, r, sn));
            let pd = bf12::pack_in(Layout::ByThread, entry, &ops.w_down, l, r)?;
            let pi = if inj > 0 { Some(bf12::pack_in(Layout::ByThread, entry, &ops.w_inject, inj, r)?) } else { None };
            anyhow::ensure!(planted.limit_row.is_none_or(|row| pd.row(row).1.len() == planted.limit), "the planted down row holds {} escapes, not {}", pd.row(1).1.len(), planted.limit);
            // The limit row's last large escape (2^10 or more by construction), and a combined state
            // of 4 with a norm weight of 0 at its column, so its normalized value is well above 1
            // and its sign shows in the row's output.
            let last = planted.limit_row.and_then(|row| {
                let at = pd.row(row).1.iter().rposition(|e| (e >> 7) & 0xff >= 137)?;
                Some((row, pd.table[2 * row] as usize + at))
            });
            if let Some((_, at)) = last {
                let col = (pd.escapes[at] >> 16) as usize;
                (ops.state[col], ops.norm[col]) = (f2bf(4.0), 0.0);
            }
            // Row 0's large escape at a stream's first column, where the by-thread chunks change owner
            // (`plant_stream_escapes`): stream 1's in the down matrix, stream 2's in the injection
            // matrix, each with the same state and norm weight, so zeroing it changes its row.
            let width = r / sn;
            let boundary = |p: &bf12::Packed, col: usize| p.row(0).1.iter().position(|e| (e >> 16) as usize == col && (e >> 7) & 0xff >= 137)
                .map(|at| p.table[0] as usize + at);
            let bd = if sn > 1 { boundary(&pd, width) } else { None };
            let bi = if sn > 2 { pi.as_ref().and_then(|p| boundary(p, 2 * width)) } else { None };
            for (found, col) in [(bd.is_some(), width), (bi.is_some(), 2 * width)] {
                if found {
                    (ops.state[col], ops.norm[col]) = (f2bf(4.0), 0.0);
                }
            }
            // Rows whose large planted escapes dominate their outputs (the limit rows, and row 0 of
            // each matrix with more than one stream): checked against the reference on their own, so
            // they do not widen the tolerance of the others.
            let mut large: Vec<usize> = planted.limit_row.into_iter().chain(planted_i.and_then(|p| p.limit_row).map(|row| l + row)).collect();
            if sn > 1 {
                large.push(0);
                if inj > 0 {
                    large.push(l);
                }
            }
            Some((pd, pi, planted, last, large, bd, bi))
        } else { None };
        let weights = match &packed {
            Some((pd, pi, ..)) => DownWeights::bf12(&s, pd, pi.as_ref(), &pd.table, &pd.escapes)?,
            None => DownWeights::Bf16(s.memcpy_stod(&ops.w_down)?, s.memcpy_stod(&if inj > 0 { ops.w_inject.clone() } else { vec![0u16; 8] })?),
        };
        let large: &[usize] = packed.as_ref().map_or(&[], |p| p.4.as_slice());
        let dnw = s.memcpy_stod(&ops.norm)?;
        let mut out = DownOut::new(&s, r, n)?;
        // Three inputs with a pending combine, then one without.
        let mut inputs: Vec<(Operands, bool)> = (0..3).map(|i| {
            let mut o = ops.clone();
            if i > 0 {
                let x = Operands::random(sn, h, l, inj, &mut rng).expect("shape checked");
                (o.state, o.block, o.injection) = (x.state, x.block, x.injection);
            }
            (o, true)
        }).collect();
        // Without a combine, a NaN-poisoned block output must not matter (the kernel never reads it),
        // and the state passes through bit for bit, signed zeros included.
        let mut poisoned = ops.clone();
        poisoned.block.iter_mut().for_each(|b| *b = 0x7fc0);
        (poisoned.state[0], poisoned.state[1]) = (0x8000, 0x0000);
        inputs.push((poisoned, false));
        let mut err = 0f64;
        let mut got = vec![];
        let dins = inputs.iter().map(|(o, c)| DownIn::new(&s, o, *c)).collect::<Result<Vec<_>>>()?;
        for ((o, combine), din) in inputs.iter().zip(&dins) {
            let want = o.down(*combine, eps);
            launch_down(&s, f, k, &weights, din, &dnw, &mut out)?;
            let (y, so, no) = out.read(&s)?;
            err = err.max(down_err(&y, &want.y, large));
            if !*combine && so != o.state {
                err = f64::INFINITY; // the no-combine state must pass through bit for bit
            }
            err = err.max(max_err(&to_f32(&so), &want.state_out));
            err = err.max(max_err(&to_f32(&no), &want.normalized));
            got.push((y, so, no));
        }
        // The first input again, over a NaN sentinel: the output must be rewritten, bit for bit.
        s.memcpy_htod(&vec![0xffffu16; n], &mut out.y)?;
        launch_down(&s, f, k, &weights, &dins[0], &dnw, &mut out)?;
        let same = out.read(&s)?.0 == got[0].0;
        if !same {
            err = f64::INFINITY;
        }
        let mut case = format!("N {n} K {r}, {sn} streams, with and without combine, 4 inputs, replay {}", if same { "bitwise identical" } else { "DIFFERS" });
        let mut bytes = (n * r * 2) as f64;
        let (mut us, mut pdl, mut escape_free) = (None, None, None);
        if let Some((pd, pi, planted, last, _, bd, bi)) = &packed {
            bytes = bf12::decode_bytes(n, r) as f64;
            // One row's base off by one in the down matrix's row table: that row's output changes, and
            // nothing else; then the last large escape's sign flipped in its escape table.
            let probe = bf12::probe_row(l, planted);
            let mut table = pd.table.clone();
            let base = &mut table[2 * probe + 1];
            *base = if *base >> 23 < 200 { *base + (1 << 23) } else { *base - (1 << 23) };
            let only = |bad: &(Vec<u16>, Vec<u16>, Vec<u16>), row: usize| {
                let (y, so, no) = &got[0];
                bad.0[row] != y[row] && bad.0.iter().zip(y).enumerate().all(|(i, (a, b))| i == row || a == b) && bad.1 == *so && bad.2 == *no
            };
            launch_down(&s, f, k, &DownWeights::bf12(&s, pd, pi.as_ref(), &table, &pd.escapes)?, &dins[0], &dnw, &mut out)?;
            let base_caught = only(&out.read(&s)?, probe);
            let escape_caught = match last {
                Some((row, at)) => {
                    let mut escapes = pd.escapes.clone();
                    escapes[*at] ^= 0x8000;
                    launch_down(&s, f, k, &DownWeights::bf12(&s, pd, pi.as_ref(), &pd.table, &escapes)?, &dins[0], &dnw, &mut out)?;
                    Some(only(&out.read(&s)?, *row))
                }
                None => None,
            };
            // Each stream-boundary escape's value zeroed (its column kept): only its row may change,
            // so a decoder that read a zero there instead of the escape would fail the comparison.
            let mut zero_caught = vec![];
            if let Some(at) = bd {
                let mut escapes = pd.escapes.clone();
                escapes[*at] &= 0xffff_0000;
                launch_down(&s, f, k, &DownWeights::bf12(&s, pd, pi.as_ref(), &pd.table, &escapes)?, &dins[0], &dnw, &mut out)?;
                zero_caught.push(("down", only(&out.read(&s)?, 0)));
            }
            if let (Some(at), Some(p)) = (bi, pi.as_ref()) {
                let mut zeroed = p.clone();
                zeroed.escapes[*at] &= 0xffff_0000;
                launch_down(&s, f, k, &DownWeights::bf12(&s, pd, Some(&zeroed), &pd.table, &pd.escapes)?, &dins[0], &dnw, &mut out)?;
                zero_caught.push(("injection", only(&out.read(&s)?, l)));
            }
            // The BF16 down kernel at this plan's launch shape, on the weights before packing.
            let mut other = self.p.clone();
            other.gemv.iter_mut().find(|g| g.linear == gp.linear).context("the packed linear's plan")?.bf12 = false;
            let og = crate::codegen::generate(&other);
            let ok = og.kernels.iter().find(|x| x.entry == entry && x.status == "generated" && x.args == crate::codegen::HC_DOWN_ARGS)
                .with_context(|| format!("the plan without 12-bit storage generates no BF16 down kernel for {entry}"))?;
            anyhow::ensure!((ok.grid, ok.block, ok.dyn_smem) == (k.grid, k.block, k.dyn_smem), "the BF16 down kernel of {entry} has another launch shape");
            let oe = Engine::load(&og, &self.o.cuda_include).context("compiling the BF16 down kernel of the same shape")?;
            // As `run` does for this engine: the PDL timing captures its launches on a stream of its own,
            // and cudarc's per-argument events, recorded on the default stream, would make the capture
            // depend on uncaptured work (CUDA_ERROR_STREAM_CAPTURE_ISOLATION).
            unsafe { oe.ctx().disable_event_tracking() };
            let (os, of) = (oe.stream().clone(), oe.func(entry).context("the BF16 down kernel is loaded")?);
            let ow = DownWeights::Bf16(os.memcpy_stod(&ops.w_down)?, os.memcpy_stod(&if inj > 0 { ops.w_inject.clone() } else { vec![0u16; 8] })?);
            let (onw, mut oout) = (os.memcpy_stod(&ops.norm)?, DownOut::new(&os, r, n)?);
            let oins = inputs.iter().map(|(o, c)| DownIn::new(&os, o, *c)).collect::<Result<Vec<_>>>()?;
            let mut differ = 0;
            let mut want16 = vec![];
            for (oin, g12) in oins.iter().zip(&got) {
                launch_down(&os, of, ok, &ow, oin, &onw, &mut oout)?;
                let g16 = oout.read(&os)?;
                differ += [(&g12.0, &g16.0), (&g12.1, &g16.1), (&g12.2, &g16.2)].iter().map(|(a, b)| a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()).sum::<usize>();
                want16.push(g16);
            }
            let mut timing = String::new();
            let mut bench_ok = true;
            if self.o.bench {
                let (t12, p12, ok12) = self.hc_time_bf12(k, f, pd, pi.as_ref(), &dins[0], &dnw, &got[0].0)?;
                // The same kernel on zeroed packed rows and tables (no escape codes), the workload
                // `hc_mixer` times, so the down row and the mixer row compare like with like.
                let dims = MixerDims { sn, h, l, n };
                let (z12, zp12) = mixer_time(self.e, self.ev()?, (k, f), None, self.waits(&k.entry), true, &dims, self.hc_copies(dims.down_bytes(true)))?;
                escape_free = Some(z12);
                let chained16 = og.pdl.iter().any(|x| x == entry);
                let (t16, p16, ok16) = hc_time_bf16(&oe, self.ev()?, of, ok, chained16, &ops, inj, &oins[0], &onw, &want16[0].0, self.hc_copies(n * r * 2))?;
                bench_ok = ok12 && ok16;
                let b16 = (n * r * 2) as f64;
                timing = format!("; BF16 down kernel of this shape {t16:.1} us, {:.0} GB/s on {:.1} MB, time ratio {:.3}; escape-free (zeroed rows, as hc_mixer) {z12:.1} us, time ratio {:.3}",
                    b16 / (t16 * 1e3), b16 / 1e6, t12 / t16, z12 / t16);
                us = Some(t12);
                // The chained row carries the BF16 kernel's chained time from this run, or says it has none.
                pdl = p12.map(|(t, c)| match p16 {
                    Some(t16) => (t, format!("{c}; BF16 down kernel of this shape PDL-chained {t16:.1} us, time ratio {:.3}{}", t / t16,
                        zp12.map_or(String::new(), |z| format!("; escape-free PDL-chained {z:.1} us, time ratio {:.3}", z / t16)))),
                    None => (t, format!("{c}; the BF16 down kernel is not PDL-chained in the plan without 12-bit storage")),
                });
            }
            drop(oe);
            let bitwise = if differ == 0 { "every output has the BF16 down kernel's bits".to_string() } else { format!("{differ} OUTPUTS DIFFER FROM THE BF16 DOWN KERNEL") };
            let mut extra = format!(", 12-bit rows by thread with {} + {} escapes ({} in one row), {bitwise}, a wrong base is {}",
                pd.escape_count(), pi.as_ref().map_or(0, |p| p.escape_count()), (0..l).map(|row| pd.row(row).1.len()).max().unwrap_or(0),
                if base_caught { "caught" } else { "NOT CAUGHT" });
            extra += match escape_caught {
                Some(true) => ", a wrong last escape of the full row is caught",
                Some(false) => ", A WRONG LAST ESCAPE OF THE FULL ROW IS NOT CAUGHT",
                None => ", no normal-valued escape fits this matrix",
            };
            for (m, caught) in &zero_caught {
                extra += &if *caught { format!(", a zeroed stream-boundary escape of the {m} matrix is caught") } else { format!(", A ZEROED STREAM-BOUNDARY ESCAPE OF THE {} MATRIX IS NOT CAUGHT", m.to_uppercase()) };
            }
            if sn > 1 && zero_caught.len() < 1 + usize::from(inj > 0 && sn > 2) {
                extra += ", NO STREAM-BOUNDARY ESCAPE WAS FOUND TO ZERO";
            }
            if !bench_ok {
                extra += "; THE TIMED COPIES GAVE OTHER OUTPUTS";
            }
            case += &extra;
            case += &timing;
            let zero_missed = zero_caught.iter().any(|(_, c)| !c) || (sn > 1 && zero_caught.len() < 1 + usize::from(inj > 0 && sn > 2));
            if differ > 0 || !base_caught || escape_caught == Some(false) || zero_missed || !bench_ok {
                err = f64::INFINITY;
            }
        } else if self.o.bench {
            let (t, c) = self.hc_time(hc, k, f, n, r, l)?;
            (us, pdl) = (Some(t), c);
        }
        self.push(entry, case, err, us, bytes);
        // Timing only: the chained replay's output is not checked, so the row carries the plain
        // row's error and fails whenever that check does.
        if let Some((t, c)) = pdl {
            self.push_covering(&format!("{entry} pdl"), &[entry], format!("{c}; timing only, error from the row above"), err, Some(t), bytes);
        }
        // The 12-bit kernel's time on the workload its width variants are timed on (zeroed packed
        // rows and tables, no escape codes): the M = 1 side of the verify-step estimate and the
        // basis of the width rows' share. The row above keeps the time with planted escapes.
        if let Some(t) = escape_free {
            self.push_covering(&format!("{entry} escape-free"), &[entry],
                "zeroed packed rows and tables (no escape codes), as hc_mixer and the width rows time it; timing only, error from the row above".into(),
                err, Some(t), bf12::decode_bytes(n, r) as f64);
        }
        Ok(())
    }

    /// Times the 12-bit down kernel over rotated copies of the checked packed rows (the copies share
    /// the one row table and escape table of each matrix), with the checked first input: back to
    /// back, and chained by PDL when the decode graph captures it behind a programmatic edge. Also
    /// says whether the last timed launch still gave the checked down rows `want`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn hc_time_bf12(&mut self, k: &KernelEntry, f: &CudaFunction, pd: &crate::bf12::Packed, pi: Option<&crate::bf12::Packed>,
                    din: &DownIn, dnw: &CudaSlice<f32>, want: &[u16]) -> Result<(f64, Option<(f64, String)>, bool)> {
        let s = self.e.stream().clone();
        let rows = pd.rows.len() + pi.map_or(0, |p| p.rows.len());
        let copies = self.hc_copies(rows);
        let iters = 30.max(copies as u32);
        let (bd, bi) = (s.memcpy_stod(&pd.rows.repeat(copies))?, pi.map(|p| s.memcpy_stod(&p.rows.repeat(copies))).transpose()?);
        let (td, ed) = (s.memcpy_stod(&pd.table)?, s.memcpy_stod(&pd.escapes)?);
        let ti = pi.map(|p| Ok::<_, anyhow::Error>((s.memcpy_stod(&p.table)?, s.memcpy_stod(&p.escapes)?))).transpose()?;
        let (rd, ri) = (pd.rows.len(), pi.map_or(0, |p| p.rows.len()));
        let mut out = DownOut::new(&s, din.state.len(), want.len())?;
        let null = 0u64;
        let launch_cfg = cfg(k.grid, k.block, k.dyn_smem);
        let mut one = |i: u32, b: cudarc::driver::LaunchArgs<'_>| -> Result<()> {
            // Shortened to this call, so the builder can take the slices made here.
            let mut b: cudarc::driver::LaunchArgs<'_> = b;
            let c = i as usize % copies;
            let vd = bd.slice(c * rd..(c + 1) * rd);
            b.arg(&vd).arg(&td).arg(&ed);
            let vi = bi.as_ref().map(|bi| bi.slice(c * ri..(c + 1) * ri));
            match (&vi, &ti) {
                (Some(vi), Some((t, e))) => { b.arg(vi).arg(t).arg(e); }
                _ => { b.arg(&null).arg(&null).arg(&null); }
            }
            b.arg(&din.state);
            if din.combine { b.arg(&din.block); } else { b.arg(&null); }
            b.arg(&din.injection).arg(dnw).arg(&mut out.state).arg(&mut out.normalized).arg(&mut out.y);
            unsafe { b.launch(launch_cfg)? };
            Ok(())
        };
        let plain = time_us_rotated(&s, self.ev()?, iters, |i| one(i, s.launch_builder(f)))?;
        let pi_iters = pdl_iters(copies);
        let pdl = if self.waits(&k.entry) { Some(time_us_pdl(self.e, pi_iters, |i, ch| one(i, ch.launch(f)?))?) } else { None };
        drop(one);
        let ok = s.memcpy_dtov(&out.y)? == want;
        Ok((plain, pdl.map(|t| (t, format!("PDL-chained graph of {pi_iters} launches, {copies} copies"))), ok))
    }

    /// Rotated BF16 weight copies for a HyperConnection timing: max(8, enough for 3 x L2).
    fn hc_copies(&self, bytes: usize) -> usize {
        crate::mx8::bench_copies(bytes, self.p.target.l2_bytes as usize)
    }

    /// Whether the decode graph captures `entry` behind a programmatic edge (`Generated::pdl`).
    fn waits(&self, entry: &str) -> bool {
        self.g.pdl.iter().any(|name| name == entry)
    }

    /// Times one HyperConnection kernel over rotated weight copies (activations fixed; weights zero):
    /// back-to-back stream launches, and, for a kernel the decode graph captures behind a
    /// programmatic edge, the same launches chained by PDL in one graph ([`time_us_pdl`]) with its
    /// case text.
    fn hc_time(&mut self, hc: &crate::plan::HcGemv, k: &KernelEntry, f: &CudaFunction, n: usize, r: usize, l: usize) -> Result<(f64, Option<(f64, String)>)> {
        let s = self.e.stream().clone();
        let (sn, h) = (hc.streams as usize, hc.hidden as usize);
        let chained = self.waits(&k.entry);
        if hc.kind == "down" {
            let wb = n * r;
            let copies = self.hc_copies(wb * 2);
            let iters = 30.max(copies as u32);
            let w = s.alloc_zeros::<u16>(copies * wb)?;
            let (st, blk, inj) = (s.alloc_zeros::<u16>(r)?, s.alloc_zeros::<u16>(h)?, s.alloc_zeros::<u16>(sn)?);
            let nw = s.alloc_zeros::<f32>(r)?;
            let (mut so, mut no, mut y) = (s.alloc_zeros::<u16>(r)?, s.alloc_zeros::<u16>(r)?, s.alloc_zeros::<u16>(n)?);
            let mut one = |i: u32, b: cudarc::driver::LaunchArgs<'_>| -> Result<()> {
                // Shortened to this call, so the builder can take the slices made here.
                let mut b: cudarc::driver::LaunchArgs<'_> = b;
                let c = i as usize % copies;
                // The final mixer (n == l) has no injection rows; its W_inject is never read.
                let wd = w.slice(c * wb..c * wb + l * r);
                let wi = if n > l { w.slice(c * wb + l * r..(c + 1) * wb) } else { w.slice(c * wb..c * wb + 8) };
                unsafe {
                    b.arg(&wd).arg(&wi).arg(&st).arg(&blk).arg(&inj).arg(&nw).arg(&mut so).arg(&mut no).arg(&mut y)
                        .launch(cfg(k.grid, k.block, k.dyn_smem))?
                };
                Ok(())
            };
            let plain = time_us_rotated(&s, self.ev()?, iters, |i| one(i, s.launch_builder(f)))?;
            let pi = pdl_iters(copies);
            let pdl = if chained { Some(time_us_pdl(self.e, pi, |i, ch| one(i, ch.launch(f)?))?) } else { None };
            Ok((plain, pdl.map(|t| (t, format!("PDL-chained graph of {pi} launches, {copies} copies")))))
        } else {
            let wb = r * l;
            let copies = self.hc_copies(wb * 2);
            let iters = 30.max(copies as u32);
            let w = s.alloc_zeros::<u16>(copies * wb)?;
            let (d, nm) = (s.alloc_zeros::<u16>(l)?, s.alloc_zeros::<u16>(r)?);
            let mut out = s.alloc_zeros::<u16>(h)?;
            let mut one = |i: u32, b: cudarc::driver::LaunchArgs<'_>| -> Result<()> {
                // Shortened to this call, so the builder can take the slices made here.
                let mut b: cudarc::driver::LaunchArgs<'_> = b;
                let c = i as usize % copies;
                let wu = w.slice(c * wb..(c + 1) * wb);
                unsafe { b.arg(&wu).arg(&d).arg(&nm).arg(&mut out).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                Ok(())
            };
            let plain = time_us_rotated(&s, self.ev()?, iters, |i| one(i, s.launch_builder(f)))?;
            let pi = pdl_iters(copies);
            let pdl = if chained { Some(time_us_pdl(self.e, pi, |i, ch| one(i, ch.launch(f)?))?) } else { None };
            Ok((plain, pdl.map(|t| (t, format!("PDL-chained graph of {pi} launches, {copies} copies")))))
        }
    }

    /// One whole HyperConnection mixer, `gemv_hc_down_inject` then `gemv_hc_up` back to back, over
    /// rotated weight copies: the per-mixer time the kernel-planning budget (1.15 x weights / 245
    /// GB/s) is checked against. When the decode graph captures both behind programmatic edges, a
    /// second row times the same pairs chained by PDL in one graph ([`time_us_pdl`]). A packed down
    /// linear's kernel reads rotated copies of zeroed 12-bit rows (no escape codes, so the time is
    /// the bytes'), the row's bytes are its packed bytes, and both rows also carry the BF16 mixer's
    /// time from the same run: the plan without 12-bit down storage, in an engine of its own.
    fn hc_mixer_time(&mut self) -> Result<()> {
        let (Some((kd, fd)), Some((ku, fu))) = (kernel(self.g, self.e, "gemv_hc_down_inject"), kernel(self.g, self.e, "gemv_hc_up")) else { return Ok(()) };
        let Some(gd) = self.p.gemv.iter().find(|g| g.linear == "hc_down_inject").cloned() else { return Ok(()) };
        let Some(hc) = gd.hc.clone() else { return Ok(()) };
        let chained = self.waits(&kd.entry) && self.waits(&ku.entry);
        let dims = MixerDims { sn: hc.streams as usize, h: hc.hidden as usize, l: hc.lowrank as usize, n: gd.n as usize };
        let packed = gd.bf12;
        let copies = self.hc_copies(dims.weight_bytes(packed));
        let (us, pdl) = mixer_time(self.e, self.ev()?, (kd, fd), Some((ku, fu)), chained, packed, &dims, copies)?;
        let (mut base, mut pdl_base) = (String::new(), String::new());
        if packed {
            let mut other = self.p.clone();
            for g in other.gemv.iter_mut().filter(|g| g.bf12 && g.hc.is_some()) {
                g.bf12 = false;
            }
            let og = crate::codegen::generate(&other);
            let oe = Engine::load(&og, &self.o.cuda_include).context("compiling the BF16 mixer of the same shape")?;
            // As `run` does for this engine: the PDL timing captures its launches on a stream of its own,
            // and cudarc's per-argument events, recorded on the default stream, would make the capture
            // depend on uncaptured work (CUDA_ERROR_STREAM_CAPTURE_ISOLATION).
            unsafe { oe.ctx().disable_event_tracking() };
            let (Some((okd, ofd)), Some((oku, ofu))) = (kernel(&og, &oe, "gemv_hc_down_inject"), kernel(&og, &oe, "gemv_hc_up")) else {
                anyhow::bail!("the plan without 12-bit storage generates no BF16 mixer kernels");
            };
            anyhow::ensure!(okd.args == crate::codegen::HC_DOWN_ARGS, "the plan without 12-bit storage generates no BF16 down kernel");
            let ochained = ["gemv_hc_down_inject", "gemv_hc_up"].iter().all(|e| og.pdl.iter().any(|x| x == e));
            let ocopies = self.hc_copies(dims.weight_bytes(false));
            let (t16, p16) = mixer_time(&oe, self.ev()?, (okd, ofd), Some((oku, ofu)), ochained, false, &dims, ocopies)?;
            base = format!("; the BF16 mixer of this shape {t16:.1} us, time ratio {:.3}", us / t16);
            pdl_base = match (pdl, p16) {
                (Some(t), Some(t16)) => format!("; the BF16 mixer PDL-chained {t16:.1} us, time ratio {:.3}", t / t16),
                _ => "; the BF16 mixer is not PDL-chained in the plan without 12-bit storage".into(),
            };
        }
        let bytes = dims.decode_bytes(packed);
        let budget = 1.15 * bytes / (245.0 * 1e3);
        self.push_covering("hc_mixer", &["gemv_hc_down_inject", "gemv_hc_up"], format!("gemv_hc_down_inject + gemv_hc_up back to back, {copies} copies; budget {budget:.1} us (1.15 x weights / 245 GB/s){base}"), 0.0, Some(us), bytes);
        if let Some(t) = pdl {
            // Timing only: the chained replay's output is not checked, so the row carries the larger
            // error of the two kernels' own rows (infinite if either is missing or not finite) and
            // fails whenever either check does.
            let err = [&kd.entry, &ku.entry].iter().map(|e| self.rows.err(e).filter(|x| x.is_finite()).unwrap_or(f64::INFINITY)).fold(0.0, f64::max);
            self.push_covering("hc_mixer pdl", &["gemv_hc_down_inject", "gemv_hc_up"], format!("the same pairs, PDL-chained graph of {pi} pairs ({} launches); budget {budget:.1} us; timing only, error from the two kernels' rows{pdl_base}", 2 * pdl_iters(copies), pi = pdl_iters(copies)), err, Some(t), bytes);
        }
        Ok(())
    }

    /// Times an NVFP4 GEMV over weights that cannot sit in L2: a grouped one over banks of the whole
    /// expert table with each launch's experts unread for the last 3 x L2 bytes, a dense one rotating
    /// through enough copies to make 3 x L2. Weights are zero: the time does not depend on them.
    #[allow(clippy::too_many_arguments)]
    fn fp4_time(&mut self, fp: &crate::plan::Fp4Gemv, k: &KernelEntry, f: &CudaFunction, n: usize, kk: usize, bytes_one: usize,
        dx: &cudarc::driver::CudaSlice<u16>) -> Result<f64> {
        let s = self.e.stream().clone();
        let (slots, splits) = (fp.slots as usize, fp.splits as usize);
        let tiles = n / crate::plan::FP4_TILE_N as usize;
        let l2 = self.p.target.l2_bytes as usize;
        let iters = 64u32;
        // Grouped: banks of the whole expert table, each launch's experts disjoint from every launch
        // in the last 3 x L2 bytes (`fp4::bench_sets`), with a set for every launch, the
        // warm-ups included, so the numbering never wraps. Dense: enough copies to make 3 x L2.
        let experts = fp.experts as usize;
        let (banks, sets) = if experts > 0 {
            crate::fp4::bench_sets(experts, slots, bytes_one, l2, (WARMUPS + iters) as usize, &mut crate::fp4::Rng(self.rng.next_u64() | 1))
        } else {
            (0, vec![])
        };
        let copies = if experts > 0 { banks * experts } else if bytes_one < 3 * l2 { (3 * l2).div_ceil(bytes_one) } else { 1 };
        let (wb, sb) = (n * kk / 2, n * kk / 16);
        let dw = s.alloc_zeros::<u8>(copies * wb)?;
        let dsf = s.alloc_zeros::<u8>(copies * sb)?;
        let dgs = s.alloc_zeros::<f32>(copies.max(1) * 3)?;
        let mut dy = s.alloc_zeros::<u16>(slots * n)?;
        let mut part = s.alloc_zeros::<f32>((slots * splits * n).max(1))?;
        let mut cnt = s.alloc_zeros::<u32>((slots * tiles).max(1))?;
        if experts > 0 {
            let flat: Vec<i32> = sets.iter().flat_map(|(_, ids)| ids.iter().map(|&i| i as i32)).collect();
            let dsets = s.memcpy_stod(&flat)?;
            time_us_rotated(&s, self.ev()?, iters, |i| {
                let i = i as usize;
                let b = sets[i].0;
                let ids = dsets.slice(i * slots..(i + 1) * slots);
                let (w, sf) = (dw.slice(b * experts * wb..(b + 1) * experts * wb), dsf.slice(b * experts * sb..(b + 1) * experts * sb));
                unsafe {
                    s.launch_builder(f).arg(&w).arg(&sf).arg(&dgs).arg(&ids).arg(dx).arg(&mut dy).arg(&mut part).arg(&mut cnt)
                        .launch(cfg(k.grid, k.block, k.dyn_smem))?
                };
                Ok(())
            })
        } else {
            let did = s.alloc_zeros::<i32>(1)?;
            time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                let c = i as usize % copies;
                let (w, sf) = (dw.slice(c * wb..(c + 1) * wb), dsf.slice(c * sb..(c + 1) * sb));
                unsafe {
                    s.launch_builder(f).arg(&w).arg(&sf).arg(&dgs).arg(&did).arg(dx).arg(&mut dy).arg(&mut part).arg(&mut cnt)
                        .launch(cfg(k.grid, k.block, k.dyn_smem))?
                };
                Ok(())
            })
        }
    }

    /// Every generated prefill GEMM against an f64 reference, at the planned M and at a ragged M
    /// (37 rows fewer), on 8 sampled rows across all columns and on every row across 16 sampled
    /// columns, so each warp and lane mapping is covered; rows past M must stay untouched. A
    /// misaligned A of one row is refused by the alignment check. The largest GEMM also runs with
    /// cudarc's event tracking on, on a stream held at a host gate: a copy of its output queued on
    /// another stream must not complete until the gate opens, and must then hold the finished
    /// output. With `--bench`, TFLOP/s at the planned M.
    fn gemms(&mut self) -> Result<()> {
        let s = self.e.stream().clone();
        let tiles: Vec<_> = self.p.bf16_gemms().cloned().collect();
        let largest = tiles.iter().filter(|t| kernel(self.g, self.e, &format!("gemm_{}", t.linear)).is_some()).max_by_key(|t| t.n as u64 * t.k as u64).map(|t| t.linear.clone());
        for t in tiles {
            let entry = format!("gemm_{}", t.linear);
            // A planned GEMM missing from the manifest already failed in `run`.
            let Some((k, f)) = kernel(self.g, self.e, &entry) else { continue };
            let gm = crate::prefill::Gemm::new(self.p, self.g, self.e, &t.linear)?;
            let (m, n, kk, bm, bn) = (t.m as usize, t.n as usize, t.k as usize, t.bm as usize, t.bn as usize);
            let a = self.rng.bf16(m * kk);
            let w = self.rng.bf16(n * kk);
            let (da, dw) = (s.memcpy_stod(&a)?, s.memcpy_stod(&w)?);
            let mut err = 0f64;
            let mut untouched = true;
            // The planned M and 37 rows fewer through `prefill::gemm` (grid from M), then half the
            // planned M launched raw with the manifest's grid (for the planned M): its extra blocks
            // must exit without touching anything.
            for (mr, manifest_grid) in [(m, false), (m.saturating_sub(37).max(1), false), ((m / 2).max(1), true)] {
                let mut dc = s.memcpy_stod(&vec![0xffffu16; m * n])?;
                if manifest_grid {
                    let m32 = mr as i32;
                    unsafe { s.launch_builder(f).arg(&da).arg(&dw).arg(&mut dc).arg(&m32).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                } else {
                    crate::prefill::gemm(&s, &gm, &da.slice(..), &dw.slice(..), &mut dc.slice_mut(..), mr)?;
                }
                let c = s.memcpy_dtov(&dc)?;
                untouched &= c[mr * n..].iter().all(|&v| v == 0xffff);
                let mut rows: Vec<usize> = vec![0, 1, bm - 1, bm, mr / 2, mr.saturating_sub(bm), mr.saturating_sub(2), mr - 1];
                rows.retain(|&r| r < mr);
                rows.sort();
                rows.dedup();
                let mut cols: Vec<usize> = (0..16).map(|i| i * (n - 1) / 15).chain([bn - 1, bn.min(n - 1)]).collect();
                cols.sort();
                cols.dedup();
                let dot = |r: usize, j: usize| -> f64 { (0..kk).map(|x| bf2f(a[r * kk + x]) as f64 * bf2f(w[j * kk + x]) as f64).sum() };
                for &r in &rows {
                    let want: Vec<f64> = gemm_row(&a[r * kk..(r + 1) * kk], &w, n);
                    err = err.max(max_err(&to_f32(&c[r * n..(r + 1) * n]), &want));
                }
                for &j in &cols {
                    let want: Vec<f64> = (0..mr).map(|r| dot(r, j)).collect();
                    let got: Vec<f32> = (0..mr).map(|r| bf2f(c[r * n + j])).collect();
                    err = err.max(max_err(&got, &want));
                }
            }
            // One row of A one element (2 bytes) past an aligned base, with room for the row, is refused
            // by the A alignment check (not by the row count or a length), whatever the planned M.
            let refused = {
                let probe = s.alloc_zeros::<u16>(2 * kk)?;
                let mut dc = s.alloc_zeros::<u16>(n)?;
                crate::prefill::gemm(&s, &gm, &probe.slice(1..), &dw.slice(..), &mut dc.slice_mut(..), 1)
                    .is_err_and(|e| e.to_string().starts_with("A at ") && e.to_string().contains("16-byte aligned"))
            };
            // A device address no allocation holds is refused by the operand check.
            let refused = refused && crate::prefill::check_accessible(&s, 0x10, "A").is_err();
            // Event tracking is off for the rest of `verify` (one stream); it is on only for these
            // buffers, allocated while it is.
            let tracked = if largest.as_deref() == Some(t.linear.as_str()) {
                unsafe { self.e.ctx().enable_event_tracking() };
                let r = (|| -> Result<bool> {
                    let (s1, s2) = (self.e.ctx().new_stream()?, self.e.ctx().new_stream()?);
                    let (ta, tw) = (s1.memcpy_stod(&a)?, s1.memcpy_stod(&w)?);
                    let mut tc = s1.memcpy_stod(&vec![0xffffu16; m * n])?;
                    let mut copy = s2.alloc_zeros::<u16>(m * n)?;
                    s1.synchronize()?;
                    s2.synchronize()?;
                    // The GEMM's stream is held at a host gate, so the GEMM can't have run when the
                    // copy on the second stream is observed, whatever its size. The gate opens on
                    // every path out of here.
                    let gate = HostGate::close(&s1)?;
                    crate::prefill::gemm(&s1, &gm, &ta.slice(..), &tw.slice(..), &mut tc.slice_mut(..), m)?;
                    s2.memcpy_dtod(&tc, &mut copy)?;
                    let copied = s2.record_event(None)?;
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    // Done while the GEMM is still held: the copy didn't wait for its write.
                    let raced = copied.is_complete();
                    drop(gate);
                    s1.synchronize()?;
                    s2.synchronize()?;
                    let (early, late) = (s2.memcpy_dtov(&copy)?, s1.memcpy_dtov(&tc)?);
                    Ok(!raced && early == late && late.iter().any(|&v| v != 0xffff))
                })();
                unsafe { self.e.ctx().disable_event_tracking() };
                Some(r?)
            } else { None };
            if !untouched || !refused || tracked == Some(false) {
                err = f64::INFINITY;
            }
            let flop = 2.0 * (m * n * kk) as f64;
            let us = if self.o.bench {
                let mut dc = s.alloc_zeros::<u16>(m * n)?;
                let m32 = m as i32;
                Some(time_us(&s, 20, |_| {
                    unsafe { s.launch_builder(f).arg(&da).arg(&dw).arg(&mut dc).arg(&m32).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                    Ok(())
                })?)
            } else { None };
            let tf = us.map_or(String::new(), |u| format!(", {:.1} TFLOP/s", flop / (u * 1e-6) / 1e12));
            let stream2 = match tracked { None => "", Some(true) => ", 2nd stream waits", Some(false) => ", 2ND STREAM READ STALE OUTPUT" };
            let case = format!("{m}x{n}x{kk}{}{}{stream2}{tf}", if untouched { "" } else { ", ROWS PAST M WRITTEN" }, if refused { "" } else { ", MISALIGNED A NOT REFUSED BY ITS CHECK" });
            self.push(&entry, case, err, us, ((m * kk + n * kk + m * n) * 2) as f64);
        }
        Ok(())
    }

    /// The MXFP8 prefill kernels (gpu-verification "MXFP8 prefill GEMMs are checked from quantized
    /// activations"). Per planned GEMM: `quant_mx8_rows` byte for byte against the host on sampled
    /// rows and on edge blocks, then the GEMM on the GPU's quantized rows against an f64 reference
    /// at the planned M, 37 rows fewer, and half of it with the manifest's grid, on sampled rows across
    /// all columns and sampled columns across all rows. Rows past M must stay as they were, and
    /// misaligned values and scales must be refused. The largest GEMM also runs tracked behind a
    /// host gate, as in [`Ctx::gemms`]. With `--bench`, L2-cold medians at the planned M.
    fn mx8_gemms(&mut self) -> Result<()> {
        use crate::mx8;
        use crate::prefill::{mx8_gemm, mx8_quantize, Mx8Gemm, Mx8View};
        let s = self.e.stream().clone();
        let largest = self.p.mx8_gemm.iter().max_by_key(|t| t.n as u64 * t.k as u64).map(|t| t.linear.clone());
        for t in self.p.mx8_gemm.clone() {
            let entry = format!("gemm_{}", t.linear);
            let (Some((k, _)), Some(_)) = (kernel(self.g, self.e, &entry), kernel(self.g, self.e, "quant_mx8_rows")) else {
                anyhow::bail!("{entry} or quant_mx8_rows is planned but not generated and loaded");
            };
            let gm = Mx8Gemm::new(self.p, self.g, self.e, &t.linear)?;
            let (m, n, kk) = (t.m as usize, t.n as usize, t.k as usize);
            let kb = kk / mx8::BLOCK;

            // Activations whose block maxima span 2^9, so neighbouring blocks have different scales.
            let mut x = self.rng.bf16(m * kk);
            for (b, block) in x.chunks_mut(mx8::BLOCK).enumerate() {
                let f = 2f32.powi((b % 9 + b / kb % 5) as i32 - 6);
                for v in block { *v = crate::reference::f2bf(bf2f(*v) * f); }
            }
            let dx = s.memcpy_stod(&x)?;
            // One sentinel row past M on each output.
            let (mut dq, mut ds) = (s.memcpy_stod(&vec![0xa5u8; (m + 1) * kk])?, s.memcpy_stod(&vec![0xa5u8; (m + 1) * kb])?);
            mx8_quantize(&s, &gm, &dx.slice(..), &mut dq.slice_mut(..), &mut ds.slice_mut(..), m)?;
            let (q, sc) = (s.memcpy_dtov(&dq)?, s.memcpy_dtov(&ds)?);
            let mut wrong = q[m * kk..].iter().chain(&sc[m * kb..]).filter(|&&v| v != 0xa5).count();
            let same = |q: &[u8], sc: &[u8], x: &[u16]| x.chunks(mx8::BLOCK).enumerate().filter(|(b, x)| {
                let (e, codes) = mx8::quantize_block(x);
                sc[*b] != e || q[b * mx8::BLOCK..][..mx8::BLOCK] != codes[..]
            }).count();
            let sampled: Vec<usize> = (0..64.min(m)).map(|i| i * (m - 1) / 63.min(m - 1).max(1)).collect();
            for &r in &sampled {
                wrong += same(&q[r * kk..(r + 1) * kk], &sc[r * kb..(r + 1) * kb], &x[r * kk..(r + 1) * kk]);
            }
            let edges = mx8::edge_activations(kk);
            let (mut eq, mut es) = (s.alloc_zeros::<u8>(edges.len())?, s.alloc_zeros::<u8>(edges.len() / mx8::BLOCK)?);
            mx8_quantize(&s, &gm, &s.memcpy_stod(&edges)?.slice(..), &mut eq.slice_mut(..), &mut es.slice_mut(..), edges.len() / kk)?;
            wrong += same(&s.memcpy_dtov(&eq)?, &s.memcpy_dtov(&es)?, &edges);
            let us = match self.ev {
                Some(ev) => Some(time_us_cold(&s, ev, || mx8_quantize(&s, &gm, &dx.slice(..), &mut dq.slice_mut(..), &mut ds.slice_mut(..), m))?),
                None => None,
            };
            let spread = us.map_or(String::new(), |t| format!(", {t}"));
            self.push("quant_mx8_rows", format!("{m}x{kk}: {wrong} blocks differ from the host{spread}"), if wrong == 0 { 0.0 } else { f64::INFINITY }, us.map(|t| t.median), (m * (3 * kk + kb)) as f64);

            let w = mx8::Operands::random(n, kk, &mut crate::fp4::Rng(self.rng.next_u64() | 1))?;
            let (dw, dsw) = (s.memcpy_stod(&w.w)?, s.memcpy_stod(&w.s)?);
            let (va, vw) = (mx8::decode_rows(&q[..m * kk], &sc[..m * kb]), mx8::decode_rows(&w.w, &w.s));
            let dot = |r: usize, j: usize| -> f64 { va[r * kk..][..kk].iter().zip(&vw[j * kk..][..kk]).map(|(&a, &b)| a as f64 * b as f64).sum() };
            let a = Mx8View { values: dq.slice(..), scales: ds.slice(..) };
            let wv = Mx8View { values: dw.slice(..), scales: dsw.slice(..) };
            // Rows to the end of the last tile and at least one past M, so a store that ignores M
            // lands in sentinels and not outside the allocation.
            let rows_c = (m + 1).next_multiple_of(t.bm as usize);
            let (mut err, mut untouched) = (0f64, true);
            for (mr, manifest_grid) in [(m, false), (m.saturating_sub(37).max(1), false), ((m / 2).max(1), true)] {
                let mut dc = s.memcpy_stod(&vec![0xffffu16; rows_c * n])?;
                if manifest_grid {
                    crate::prefill::mx8_gemm_grid(&s, &gm, &a, &wv, &mut dc.slice_mut(..), mr, k.grid)?;
                } else {
                    mx8_gemm(&s, &gm, &a, &wv, &mut dc.slice_mut(..), mr)?;
                }
                let c = s.memcpy_dtov(&dc)?;
                untouched &= c[mr * n..].iter().all(|&v| v == 0xffff);
                let (rows, cols) = (mx8::samples(mr, t.bm as usize), mx8::samples(n, t.bn as usize));
                for &r in &rows {
                    err = err.max(max_err(&to_f32(&c[r * n..(r + 1) * n]), &par_map(n, |j| dot(r, j))));
                }
                for &j in &cols {
                    let got: Vec<f32> = (0..mr).map(|r| bf2f(c[r * n + j])).collect();
                    err = err.max(max_err(&got, &par_map(mr, |r| dot(r, j))));
                }
            }
            // One row of A 8 bytes past an aligned base is refused by its alignment check, and so are
            // either side's scales half a copy past: 8 bytes, which 4-byte copies would take, or 2.
            let refused = {
                let mut dc = s.alloc_zeros::<u16>(t.bm as usize * n)?;
                let half = t.scale_bytes as usize / 2;
                let shifted = s.alloc_zeros::<u8>(n * kb + half)?;
                let by = |v: usize, sc: usize, wsc: usize, what: &str, dc: &mut CudaSlice<u16>| {
                    let a = Mx8View { values: dq.slice(v..), scales: ds.slice(sc..) };
                    let w = Mx8View { values: dw.slice(..), scales: shifted.slice(wsc..wsc + n * kb) };
                    mx8_gemm(&s, &gm, &a, &w, &mut dc.slice_mut(..), 1).is_err_and(|e| e.to_string().starts_with(what) && e.to_string().contains("aligned"))
                };
                by(8, 0, 0, "A at ", &mut dc) && by(0, half, 0, "A's scales at ", &mut dc) && by(0, 0, half, "W's scales at ", &mut dc)
            };
            // As for the BF16 GEMMs: a copy on a second stream must wait for the held GEMM's output.
            let tracked = if largest.as_deref() == Some(t.linear.as_str()) {
                unsafe { self.e.ctx().enable_event_tracking() };
                let r = (|| -> Result<bool> {
                    let (s1, s2) = (self.e.ctx().new_stream()?, self.e.ctx().new_stream()?);
                    let mut tc = s1.memcpy_stod(&vec![0xffffu16; rows_c * n])?;
                    let mut copy = s2.alloc_zeros::<u16>(rows_c * n)?;
                    let tq = s1.memcpy_stod(&q)?;
                    let ta = Mx8View { values: tq.slice(..), scales: ds.slice(..) };
                    s1.synchronize()?;
                    s2.synchronize()?;
                    let gate = HostGate::close(&s1)?;
                    mx8_gemm(&s1, &gm, &ta, &wv, &mut tc.slice_mut(..), m)?;
                    s2.memcpy_dtod(&tc, &mut copy)?;
                    let copied = s2.record_event(None)?;
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    let raced = copied.is_complete();
                    drop(gate);
                    s1.synchronize()?;
                    s2.synchronize()?;
                    let (early, late) = (s2.memcpy_dtov(&copy)?, s1.memcpy_dtov(&tc)?);
                    Ok(!raced && early == late && late.iter().any(|&v| v != 0xffff))
                })();
                unsafe { self.e.ctx().disable_event_tracking() };
                Some(r?)
            } else { None };
            if !untouched || !refused || tracked == Some(false) {
                err = f64::INFINITY;
            }
            let us = match self.ev {
                Some(ev) => {
                    let mut dc = s.alloc_zeros::<u16>(rows_c * n)?;
                    Some(time_us_cold(&s, ev, || mx8_gemm(&s, &gm, &a, &wv, &mut dc.slice_mut(..), m))?)
                }
                None => None,
            };
            let tf = us.map_or(String::new(), |t| format!(", {:.1} TFLOP/s, {t}", 2.0 * (m * n * kk) as f64 / t.median / 1e6));
            let case = format!("{m}x{n}x{kk} MXFP8{}{}{}{tf}", if untouched { "" } else { ", ROWS PAST M WRITTEN" },
                if refused { "" } else { ", MISALIGNED OPERAND NOT REFUSED BY ITS CHECK" },
                match tracked { None => "", Some(true) => ", 2nd stream waits", Some(false) => ", 2ND STREAM READ STALE OUTPUT" });
            self.push(&entry, case, err, us.map(|t| t.median), ((m + n) * (kk + kb) + 2 * m * n) as f64);
        }
        Ok(())
    }

    /// The QSA indexer (gpu-verification): `qsa_index_prep` against the CPU reference (`qsa`) over up
    /// to two groups from position 0 and up to two ending at the last position (fewer when the cache
    /// holds fewer groups), group 0's keys cancelling in one coordinate (1, 2^-24, -1, 0) with every
    /// other coordinate 0 so the representative must equal the reference exactly; and
    /// `qsa_index_select` at contexts 1, 5, 2051, 32K and the model's maximum. Scores are compared
    /// with f64 (`max_err_scaled`); the selection must equal, exactly, the reference selection of the
    /// scores the GPU computed. Each context with more groups than the budget has exact ties planted
    /// (identical keys score bitwise the same), placed by the GPU's own scores of the keys from one
    /// launch: at the top, and a three-way tie at the cutoff that the selection can only take part
    /// of, checked again on the final scores, so the lower-id rule decides which tied groups get the
    /// slots. The counter must be 0 after every launch, and a second launch over an output filled
    /// with a sentinel must write the same selection. With `--bench`, microseconds per launch,
    /// rotating through copies of the keys and per-launch output slots that don't fit in L2, with L2
    /// evicted after setup and each launch (the warm-ups counted) reading the next key copy; after
    /// timing the counter must be 0 and every launch's slot the selection. Without memory for the
    /// eviction buffer the launches and checks still run, and the row reports no time.
    fn qsa_indexer(&mut self) -> Result<()> {
        use crate::qsa;
        let Some(qi) = self.p.qsa_indexer.clone() else { return Ok(()) };
        let (Some((kp, fp)), Some((ks, fs))) = (kernel(self.g, self.e, "qsa_index_prep"), kernel(self.g, self.e, "qsa_index_select")) else { return Ok(()) };
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let (d, h, r, gb, width, max_groups) = (qi.head_dim as usize, qi.heads as usize, qi.compress_ratio as usize, qi.group_budget as usize, qi.width as usize, qi.max_groups as usize);
        let max_pos = max_groups * r;
        let eps = m.rms_eps;
        let inv = qsa::inv_freq(m.rope_theta, qi.rotary_dim);
        let to_f64 = |v: &[u16]| v.iter().map(|&x| bf2f(x) as f64).collect::<Vec<_>>();
        let (qw, kw) = (self.rng.bf16(d), self.rng.bf16(d));
        let (dqw, dkw) = (s.memcpy_stod(&qw)?, s.memcpy_stod(&kw)?);
        let mut ring = s.alloc_zeros::<u16>(crate::codegen::qsa_ring_slots(self.p, &qi) as usize * d)?;
        let mut comp = s.alloc_zeros::<u16>(max_groups * d)?;
        let mut q_out = s.alloc_zeros::<u16>(h * d)?;
        let mut dpos = s.alloc_zeros::<i32>(1)?;
        let mut didx = s.alloc_zeros::<u16>((h + 1) * d)?;
        // --- prep: up to two groups from position 0 and up to two ending at max_pos, within the
        // groups the cache holds. Group 0's keys cancel in coordinate 0 (1, 2^-24, -1, 0, then 0)
        // and are 0 elsewhere: the f32 mean is exactly 0, so the representative is exactly 0.
        let n = max_groups.min(2);
        let mut starts = vec![0usize, max_pos - n * r];
        starts.dedup();
        let cancel = [1.0f32, 2f32.powi(-24), -1.0];
        let (mut err_q, mut err_k, mut groups, mut cancel_ok) = (0f64, 0f64, 0usize, true);
        for start in starts {
            let mut raws: Vec<Vec<u16>> = vec![];
            for pos in start..start + n * r {
                let mut row = self.rng.bf16((h + 1) * d);
                if pos < r {
                    row[h * d..].fill(0);
                    row[h * d] = crate::reference::f2bf(cancel.get(pos).copied().unwrap_or(0.0));
                }
                s.memcpy_htod(&row, &mut didx)?;
                s.memcpy_htod(&[pos as i32], &mut dpos)?;
                unsafe {
                    s.launch_builder(fp).arg(&didx).arg(&dqw).arg(&dkw).arg(&mut ring).arg(&mut comp).arg(&dpos).arg(&mut q_out)
                        .launch(cfg(kp.grid, kp.block, 0))?
                };
                let want = qsa::prepare_query(&row[..h * d], d, &qw, eps, pos, &inv);
                err_q = err_q.max(max_err_scaled(&to_f32(&s.memcpy_dtov(&q_out)?), &to_f64(&want)));
                raws.push(row[h * d..].to_vec());
                if (pos + 1) % r == 0 {
                    let g = pos / r;
                    let got = s.memcpy_dtov(&comp.slice(g * d..(g + 1) * d))?;
                    let refs: Vec<&[u16]> = raws[raws.len() - r..].iter().map(|v| v.as_slice()).collect();
                    let want = qsa::compress(&refs, &kw, eps, pos + 1 - r, &inv);
                    if g == 0 {
                        cancel_ok &= to_f32(&got) == to_f32(&want);
                    }
                    err_k = err_k.max(max_err_scaled(&to_f32(&got), &to_f64(&want)));
                    groups += 1;
                }
            }
        }
        let us = if self.o.bench {
            // A launch that completes a group, the last of the first four the cache holds.
            s.memcpy_htod(&[(max_groups.min(4) * r - 1) as i32], &mut dpos)?;
            Some(time_us(&s, 200, |_| {
                unsafe {
                    s.launch_builder(fp).arg(&didx).arg(&dqw).arg(&dkw).arg(&mut ring).arg(&mut comp).arg(&dpos).arg(&mut q_out)
                        .launch(cfg(kp.grid, kp.block, 0))?
                };
                Ok(())
            })?)
        } else { None };
        let cancel_what = if r < 3 { "" } else if cancel_ok { ", cancelling group exact" } else { ", CANCELLING GROUP DIFFERS" };
        self.push("qsa_index_prep", format!("{h} q heads, {groups} groups (to pos {}), q {err_q:.1e} k {err_k:.1e}{cancel_what}", max_pos - 1),
            if cancel_ok { err_q.max(err_k) } else { f64::INFINITY }, us, ((h + 1) * d * 2 + 2 * r * d * 2) as f64);
        // --- score and select.
        let q = self.rng.bf16(h * d);
        let dq = s.memcpy_stod(&q)?;
        let mut dscores = s.alloc_zeros::<f32>(max_groups)?;
        let mut counter = s.alloc_zeros::<u32>(1)?;
        let mut dsel = s.alloc_zeros::<i32>(width)?;
        let flush = if self.o.bench { Some(read_flush(self.e, &self.o.cuda_include)?) } else { None };
        let mut contexts = vec![1usize, 5, 2051, 32768, max_pos];
        contexts.retain(|&c| c <= max_pos);
        contexts.dedup();
        for ctx in contexts {
            let pos = ctx - 1;
            let e = qsa::eligible(pos, r, max_groups);
            let mut keys = self.rng.bf16(e * d);
            let mut planted = String::new();
            s.memcpy_htod(&[pos as i32], &mut dpos)?;
            // The planted cutoff tie: (the threshold group, its tied copies).
            let mut cutoff: Option<(usize, Vec<usize>)> = None;
            if e > gb {
                // Place the ties by the GPU's own scores of these keys, measured in one launch: a
                // group whose f32 score lands on the other side of the cutoff from its f64 score
                // can't move the cutoff then. A group's score depends only on its key, so a copied
                // key takes its source's score exactly.
                s.memcpy_htod(&keys, &mut comp.slice_mut(..e * d))?;
                unsafe {
                    s.launch_builder(fs).arg(&dq).arg(&comp).arg(&dpos).arg(&mut dscores).arg(&mut counter).arg(&mut dsel)
                        .launch(cfg(ks.grid, ks.block, 0))?
                };
                let mut sc: Vec<u32> = s.memcpy_dtov(&dscores.slice(..e))?.iter().map(|&x| qsa::score_order(x)).collect();
                let rank = |sc: &[u32]| {
                    let mut ids: Vec<usize> = (0..e).collect();
                    ids.sort_by(|&a, &b| sc[b].cmp(&sc[a]).then(a.cmp(&b)));
                    ids
                };
                // First the top tie (only with room for both copies above the cutoff tie): the top
                // key copied into the last group, or the one before it if the last is the top.
                let mut top = None;
                if gb >= 3 {
                    let ids = rank(&sc);
                    let (t0, dst) = (ids[0], if ids[0] == e - 1 { e - 2 } else { e - 1 });
                    let k0 = keys[t0 * d..(t0 + 1) * d].to_vec();
                    keys[dst * d..(dst + 1) * d].copy_from_slice(&k0);
                    sc[dst] = sc[t0];
                    top = Some(t0);
                }
                // Then the cutoff tie, on the ranking with the top tie in place: the key at rank
                // gb - 1 copied into the nearest groups by id below and above it that rank below the
                // cutoff, so one slot is left for three equal keys.
                let ids = rank(&sc);
                let t = ids[gb - 1];
                let below_cut: Vec<bool> = {
                    let mut v = vec![false; e];
                    for &u in &ids[gb..] { v[u] = true; }
                    v
                };
                let lower = (0..t).rev().find(|&u| below_cut[u]);
                let upper = (t + 1..e).find(|&u| below_cut[u]);
                let mut copies: Vec<usize> = lower.into_iter().chain(upper).collect();
                if copies.len() < 2 {
                    // All on one side: take the two nearest there.
                    copies = (0..e).filter(|&u| below_cut[u]).min_by_key(|&u| u.abs_diff(t)).into_iter().collect();
                    if let Some(u2) = (0..e).filter(|&u| below_cut[u] && !copies.contains(&u)).min_by_key(|&u| u.abs_diff(t)) { copies.push(u2); }
                }
                let src = keys[t * d..(t + 1) * d].to_vec();
                for &u in &copies {
                    keys[u * d..(u + 1) * d].copy_from_slice(&src);
                    sc[u] = sc[t];
                }
                planted = match top {
                    Some(t0) => format!(", ties at group {t} (x{}) and {t0}", copies.len() + 1),
                    None => format!(", tie at group {t} (x{})", copies.len() + 1),
                };
                cutoff = Some((t, copies));
            }
            if e > 0 {
                s.memcpy_htod(&keys, &mut comp.slice_mut(..e * d))?;
            }
            let launch = |dscores: &mut cudarc::driver::CudaSlice<f32>, counter: &mut cudarc::driver::CudaSlice<u32>, dsel: &mut cudarc::driver::CudaSlice<i32>| -> Result<()> {
                unsafe {
                    s.launch_builder(fs).arg(&dq).arg(&comp).arg(&dpos).arg(&mut *dscores).arg(&mut *counter).arg(&mut *dsel)
                        .launch(cfg(ks.grid, ks.block, 0))?
                };
                Ok(())
            };
            launch(&mut dscores, &mut counter, &mut dsel)?;
            let first = s.memcpy_dtov(&dsel)?;
            let reset1 = s.memcpy_dtov(&counter)?[0] == 0;
            // The repeat launch writes over a sentinel, so a launch that selects nothing can't pass
            // by leaving the first launch's output in place.
            s.memcpy_htod(&vec![i32::MIN + 7; width], &mut dsel)?;
            launch(&mut dscores, &mut counter, &mut dsel)?;
            let sel = s.memcpy_dtov(&dsel)?;
            let reset2 = s.memcpy_dtov(&counter)?[0] == 0;
            let gscores = if e > 0 { s.memcpy_dtov(&dscores.slice(..e))? } else { vec![] };
            let want = qsa::select(&gscores, pos, r, gb, width);
            // The cutoff tie must straddle the cutoff on the GPU's scores: fewer than gb groups above
            // the tied score, and more than gb at or above it, so only some of the tied groups fit.
            let straddles = cutoff.as_ref().is_none_or(|(t, copies)| {
                let v = qsa::score_order(gscores[*t]);
                let above = gscores.iter().filter(|&&x| qsa::score_order(x) > v).count();
                let tied = gscores.iter().filter(|&&x| qsa::score_order(x) == v).count();
                copies.iter().all(|&u| qsa::score_order(gscores[u]) == v) && above < gb && above + tied > gb
            });
            let exact = sel == want && first == sel && reset1 && reset2 && straddles;
            let reference = qsa::scores(&q, &keys, d);
            let err = if e > 0 { max_err_scaled(&gscores, &reference) } else { 0.0 };
            // Timed with the keys read from DRAM, as decode reads every layer's cache. Every launch,
            // the three warm-up launches included, writes its own output slot, each a sentinel first,
            // so the bytes one launch touches are its keys and its slot, and there are enough key
            // copies that those bytes rotate 3 x L2. When the keys are small against a slot (one
            // group is 256 B, a slot 8,204 B), the copies together fit in L2, and setup has just
            // written them; so L2 is evicted after setup (3 x L2 of other bytes read), and launch
            // n, counting the warm-ups, reads copy n mod copies. Each key read is then either its
            // copy's first since the eviction or follows a full rotation. After timing (outside the
            // timed region) the counter must be 0, and every slot the selection: a launch that
            // skips its write leaves its sentinel, and a timed launch that leaves the counter dirty
            // makes every later one skip the selection. If there is no memory for the eviction
            // buffer next to the copies and slots, the same launches still run, untimed (no CUDA
            // events, so no timing error can skip the checks), and every slot is still checked, but
            // the row reports no time: one over keys setup may have left in L2 is not the DRAM read
            // the bench models.
            let (mut us, mut timed_ok, mut wrong, mut evicted) = (None, true, None, true);
            if self.o.bench {
                let bytes = e * d * 2;
                let copies = if e > 0 { (3 * self.p.target.l2_bytes as usize).div_ceil(bytes + width * 4).max(1) } else { 1 };
                let iters = 20.max(copies);
                let mut outs = s.memcpy_stod(&vec![i32::MIN + 7; (iters + WARMUPS as usize) * width])?;
                let big = if e > 0 {
                    let mut big = s.alloc_zeros::<u16>(copies * e * d)?;
                    for c in 0..copies {
                        s.memcpy_dtod(&comp.slice(..e * d), &mut big.slice_mut(c * e * d..(c + 1) * e * d))?;
                    }
                    Some(big)
                } else { None };
                if e > 0 {
                    let flush = flush.as_ref().context("the select bench has no eviction kernel")?;
                    evicted = evict_l2(&s, flush, 3 * self.p.target.l2_bytes as usize)?;
                }
                // Launch n (the warm-ups counted) reads key copy n mod copies into slot n.
                let mut n = 0usize;
                let mut next = || -> Result<()> {
                    let c = n % copies;
                    let keys_c = match &big { Some(b) => b.slice(c * e * d..(c + 1) * e * d), None => comp.slice(..) };
                    let mut out = outs.slice_mut(n * width..(n + 1) * width);
                    n += 1;
                    unsafe {
                        s.launch_builder(fs).arg(&dq).arg(&keys_c).arg(&dpos).arg(&mut dscores).arg(&mut counter).arg(&mut out)
                            .launch(cfg(ks.grid, ks.block, 0))?
                    };
                    Ok(())
                };
                us = if evicted {
                    Some(time_us(&s, iters as u32, |_| next())?)
                } else {
                    for _ in 0..iters + WARMUPS as usize {
                        next()?;
                    }
                    None
                };
                wrong = s.memcpy_dtov(&outs)?.chunks(width).position(|o| o != want.as_slice());
                timed_ok = s.memcpy_dtov(&counter)?[0] == 0 && wrong.is_none();
            }
            let exact = exact && timed_ok;
            let k = gb.min(e);
            let what = if exact { "selection exact" } else if !(reset1 && reset2) { "COUNTER NOT RESET" } else if !straddles { "CUTOFF TIE DOESN'T STRADDLE" }
                else if first != sel { "SECOND LAUNCH DIFFERS" } else if sel != want { "SELECTION DIFFERS" } else if wrong.is_some() { "A TIMED LAUNCH LEFT ITS OUTPUT UNWRITTEN OR WRONG" }
                else { "TIMED LAUNCHES LEFT THE COUNTER SET" };
            let launches = match wrong { Some(w) => format!(" (launch {w}, counting the three warm-ups)"), None if self.o.bench => ", every launch's output checked".to_string(), None => String::new() };
            let launches = match (self.o.bench && e > 0, evicted) {
                (true, true) => format!("{launches}, keys from DRAM (L2 evicted by reading after setup)"),
                (true, false) => format!("{launches}, untimed: no memory for the 3 x L2 eviction buffer, so the keys could come from L2"),
                (false, _) => launches,
            };
            self.push("qsa_index_select", format!("ctx {ctx}: {e} groups, {k} selected{planted}, {what}{launches}"), if exact { err } else { f64::INFINITY }, us, (e * d * 2) as f64);
        }
        Ok(())
    }

    /// The gated QSA sparse attention (`qsa_sparse_attention`) against `qsa::sparse_attention` in
    /// f64: random BF16 queries and gates, random E4M3 keys and values of magnitude at most 2 (so the
    /// softmax is not one-hot), at context 1, context 5, the full selection width with some
    /// selected positions past the query's, the full width cut short by a -1 in the middle (the
    /// list ends at its first -1), and the full width again with K and V one byte past an aligned
    /// base, which takes the kernel's byte path (codex-review fp:91209686e711). With `--bench`,
    /// microseconds at the full width, K/V warm in L2. The tensor-core form (SHA-1315) also runs
    /// its multi-row entry, `qsa_sparse_attention_rows`, when generated, as a row of its own: each
    /// row against the reference, and bit for bit against the one-row kernel on the same row.
    fn qsa_attention(&mut self) -> Result<()> {
        use crate::qsa;
        let Some(qi) = self.p.qsa_indexer.clone() else { return Ok(()) };
        let Some((k, f)) = kernel(self.g, self.e, "qsa_sparse_attention") else { return Ok(()) };
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let (h, kv, d, width) = (m.heads as usize, m.kv_heads as usize, m.head_dim as usize, qi.width as usize);
        let positions = 2 * width;
        let small = |n: usize, rng: &mut Rng| -> Vec<u8> {
            (0..n).map(|_| loop {
                let b = rng.next_u64() as u8;
                if crate::fp4::e4m3(b).abs() <= 2.0 { break b; }
            }).collect()
        };
        let mut rng = Rng(self.rng.next_u64() | 1);
        let (keys, values) = (small(positions * kv * d, &mut rng), small(positions * kv * d, &mut rng));
        let q = self.rng.bf16(h * d);
        let projection = self.rng.bf16((2 * h + 2 * kv) * d);
        let (dk, dv, dq, dp) = (s.memcpy_stod(&keys)?, s.memcpy_stod(&values)?, s.memcpy_stod(&q)?, s.memcpy_stod(&projection)?);
        let mut dsel = s.alloc_zeros::<i32>(width)?;
        let mut dpos = s.alloc_zeros::<i32>(1)?;
        let mut dout = s.alloc_zeros::<u16>(h * d)?;
        // The tensor-core form's split partials and counters, for its largest launch.
        let tc = k.args == crate::codegen::QSA_TC_ARGS;
        let (rows_max, extra) = crate::codegen::qsa_tc_scratch_rows(self.p);
        let part_bytes = crate::codegen::qsa_tc_partial_bytes(rows_max, kv as u32, h as u32, d as u32, qi.width + extra);
        let mut dpart = s.alloc_zeros::<u8>(part_bytes as usize)?;
        let mut dcnt = s.alloc_zeros::<u32>(rows_max as usize * kv)?;
        // Distinct positions in [0, positions), in random order.
        let mut shuffled: Vec<i32> = (0..positions as i32).collect();
        for i in (1..shuffled.len()).rev() {
            shuffled.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        let pad = |mut v: Vec<i32>| { v.resize(width, -1); v };
        let full = shuffled[..width].to_vec();
        let mut cut = full.clone();
        cut[width / 2] = -1;
        // The same K/V one byte past the start of their own allocations.
        let n = keys.len();
        let (mut ok, mut ov) = (s.alloc_zeros::<u8>(n + 1)?, s.alloc_zeros::<u8>(n + 1)?);
        s.memcpy_htod(&keys, &mut ok.slice_mut(1..))?;
        s.memcpy_htod(&values, &mut ov.slice_mut(1..))?;
        let cases: Vec<(&str, usize, Vec<i32>, bool)> = vec![
            ("ctx 1", 0, pad(vec![0]), false),
            ("ctx 5", 4, pad(vec![0, 1, 2, 3, 4]), false),
            ("full width, some past pos", positions - 1 - positions / 8, full.clone(), false),
            ("cut at width/2", positions - 1, cut, false),
            ("full width, K/V at +1 byte", positions - 1 - positions / 8, full.clone(), true),
        ];
        let mut err = 0f64;
        let mut what = vec![];
        for (name, pos, selected, offset) in &cases {
            s.memcpy_htod(selected, &mut dsel)?;
            s.memcpy_htod(&[*pos as i32], &mut dpos)?;
            let (kview, vview) = (ok.slice(1..), ov.slice(1..));
            let mut b = s.launch_builder(f);
            b.arg(&dq).arg(&dp).arg(&dsel).arg(&dpos);
            if *offset { b.arg(&kview).arg(&vview); } else { b.arg(&dk).arg(&dv); }
            b.arg(&mut dout);
            if tc { b.arg(&mut dpart).arg(&mut dcnt); }
            unsafe { b.launch(cfg(k.grid, k.block, k.dyn_smem))? };
            let want = qsa::sparse_attention(&q, &projection, selected, *pos, &keys, &values, h, kv, d);
            let e = max_err_scaled(&to_f32(&s.memcpy_dtov(&dout)?), &want);
            let live = selected.iter().take_while(|&&x| x >= 0).filter(|&&x| x as usize <= *pos).count();
            what.push(format!("{name} ({live}) {e:.1e}"));
            err = err.max(e);
        }
        // Timed at the full width with every selected position causal.
        let us = if self.o.bench {
            s.memcpy_htod(&full, &mut dsel)?;
            s.memcpy_htod(&[positions as i32 - 1], &mut dpos)?;
            Some(time_us(&s, 200, |_| {
                let mut b = s.launch_builder(f);
                b.arg(&dq).arg(&dp).arg(&dsel).arg(&dpos).arg(&dk).arg(&dv).arg(&mut dout);
                if tc { b.arg(&mut dpart).arg(&mut dcnt); }
                unsafe { b.launch(cfg(k.grid, k.block, k.dyn_smem))? };
                Ok(())
            })?)
        } else { None };
        // Bytes: each KV head's selected K and V rows once, queries, gates, output, selection.
        self.push("qsa_sparse_attention", format!("{h} q / {kv} kv heads x {d}: {}", what.join(", ")), err, us,
            (width * kv * d * 2 + h * d * 2 * 3 + width * 4) as f64);
        // The verify pass's rows in one launch: rows at consecutive positions, each with its own
        // selection, laid out at the strides the kernel was generated for. With `--bench`, the
        // launch against as many one-row launches, K/V warm in L2.
        if let Some((kr, fr)) = kernel(self.g, self.e, "qsa_sparse_attention_rows") {
            let [qrow, prow, srow, posrow] = crate::codegen::qsa_tc_row_strides(self.p)
                .context("qsa_sparse_attention_rows without row strides")?.map(|x| x as usize);
            let rows = kr.grid[2] as usize;
            let qs = self.rng.bf16(rows * qrow);
            let ps = self.rng.bf16(rows * prow);
            let (mut sels, mut poss) = (vec![-1i32; rows * srow], vec![0i32; rows * posrow]);
            for r in 0..rows {
                let pos = positions - rows + r;
                let mut all: Vec<i32> = (0..=pos as i32).collect();
                for i in (1..all.len()).rev() {
                    all.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
                }
                sels[r * srow..r * srow + width].copy_from_slice(&all[..width]);
                poss[r * posrow] = pos as i32;
            }
            let (dqs, dps, dsels, dposs) = (s.memcpy_stod(&qs)?, s.memcpy_stod(&ps)?, s.memcpy_stod(&sels)?, s.memcpy_stod(&poss)?);
            let mut dall = s.alloc_zeros::<u16>(rows * qrow)?;
            let mut b = s.launch_builder(fr);
            b.arg(&dqs).arg(&dps).arg(&dsels).arg(&dposs).arg(&dk).arg(&dv).arg(&mut dall).arg(&mut dpart).arg(&mut dcnt);
            unsafe { b.launch(cfg(kr.grid, kr.block, kr.dyn_smem))? };
            let all = s.memcpy_dtov(&dall)?;
            let (mut same, mut e_rows) = (true, 0f64);
            for r in 0..rows {
                let (qv, pv, sv) = (dqs.slice(r * qrow..), dps.slice(r * prow..), dsels.slice(r * srow..));
                let pp = dposs.slice(r * posrow..);
                let mut b = s.launch_builder(f);
                b.arg(&qv).arg(&pv).arg(&sv).arg(&pp).arg(&dk).arg(&dv).arg(&mut dout);
                if tc { b.arg(&mut dpart).arg(&mut dcnt); }
                unsafe { b.launch(cfg(k.grid, k.block, k.dyn_smem))? };
                let one = s.memcpy_dtov(&dout)?;
                let got = &all[r * qrow..r * qrow + h * d];
                same &= one.as_slice() == got;
                let want = qsa::sparse_attention(&qs[r * qrow..r * qrow + h * d], &ps[r * prow..(r + 1) * prow],
                    &sels[r * srow..r * srow + width], positions - rows + r, &keys, &values, h, kv, d);
                e_rows = e_rows.max(max_err_scaled(&to_f32(got), &want));
            }
            let mut case = format!("{rows} rows at positions {}..{}, each its own selection: {e_rows:.1e}, {}", positions - rows, positions - 1,
                if same { "bit for bit as one-row launches" } else { "DIFFERS FROM one-row launches" });
            let us = if self.o.bench {
                let one = time_us(&s, 200, |_| {
                    for r in 0..rows {
                        let (qv, pv, sv) = (dqs.slice(r * qrow..), dps.slice(r * prow..), dsels.slice(r * srow..));
                        let pp = dposs.slice(r * posrow..);
                        let mut b = s.launch_builder(f);
                        b.arg(&qv).arg(&pv).arg(&sv).arg(&pp).arg(&dk).arg(&dv).arg(&mut dout);
                        if tc { b.arg(&mut dpart).arg(&mut dcnt); }
                        unsafe { b.launch(cfg(k.grid, k.block, k.dyn_smem))? };
                    }
                    Ok(())
                })?;
                let all = time_us(&s, 200, |_| {
                    let mut b = s.launch_builder(fr);
                    b.arg(&dqs).arg(&dps).arg(&dsels).arg(&dposs).arg(&dk).arg(&dv).arg(&mut dall).arg(&mut dpart).arg(&mut dcnt);
                    unsafe { b.launch(cfg(kr.grid, kr.block, kr.dyn_smem))? };
                    Ok(())
                })?;
                case += &format!("; {rows} one-row launches {one:.1} us");
                Some(all)
            } else { None };
            self.push("qsa_sparse_attention_rows", case, if same { e_rows } else { f64::INFINITY }, us,
                (rows * (width * kv * d * 2 + h * d * 2 * 3 + width * 4)) as f64);
        }
        Ok(())
    }

    /// `qsa_qk_norm_rope_kv_append` against `qsa::qk_norm_rope`: random BF16 projections and norm
    /// weights at positions 0, 7 and 131071 (large rotary angles). Queries are compared with the f64
    /// reference; each value byte must equal the E4M3 encoding of its BF16 projection; each key byte
    /// may differ from the encoding of the reference key by at most one code (the GPU's f32 norm sum
    /// can land the BF16 key on the other side of an E4M3 rounding boundary); other cache rows stay 0.
    fn qsa_append(&mut self) -> Result<()> {
        use crate::fp4::{e4m3_encode, e4m3};
        use crate::qsa;
        let (Some(hy), Some((k, f))) = (self.p.model.hybrid.clone(), kernel(self.g, self.e, "qsa_qk_norm_rope_kv_append")) else { return Ok(()) };
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let (h, kv, d) = (m.heads as usize, m.kv_heads as usize, m.head_dim as usize);
        let rot = hy.mrope.rotary_dim(m.head_dim);
        let inv = qsa::inv_freq(m.rope_theta, rot);
        let (qw, kw) = (self.rng.bf16_scaled(d, 0.5), self.rng.bf16_scaled(d, 0.5));
        let (dqw, dkw) = (s.memcpy_stod(&qw)?, s.memcpy_stod(&kw)?);
        let mut dpos = s.alloc_zeros::<i32>(1)?;
        let mut dq = s.alloc_zeros::<u16>(h * d)?;
        let (mut err, mut key_off, mut key_far, mut value_off, mut stray) = (0f64, 0usize, 0usize, 0usize, 0usize);
        let positions = [0usize, 7, 131071];
        for &pos in &positions {
            let rows = pos + 2;
            let mut dk = s.alloc_zeros::<u8>(rows * kv * d)?;
            let mut dv = s.alloc_zeros::<u8>(rows * kv * d)?;
            let projection = self.rng.bf16((2 * h + 2 * kv) * d);
            let dp = s.memcpy_stod(&projection)?;
            s.memcpy_htod(&[pos as i32], &mut dpos)?;
            unsafe {
                s.launch_builder(f).arg(&dp).arg(&dqw).arg(&dkw).arg(&dpos).arg(&mut dq).arg(&mut dk).arg(&mut dv)
                    .launch(cfg(k.grid, k.block, k.dyn_smem))?
            };
            let want_q: Vec<f64> = (0..h).flat_map(|head| qsa::qk_norm_rope(&projection[2 * head * d..(2 * head + 1) * d], &qw, m.rms_eps, pos, &inv))
                .map(|x| bf2f(x) as f64).collect();
            err = err.max(max_err_scaled(&to_f32(&s.memcpy_dtov(&dq)?), &want_q));
            let (keys, values) = (s.memcpy_dtov(&dk)?, s.memcpy_dtov(&dv)?);
            for head in 0..kv {
                let want_k = qsa::qk_norm_rope(&projection[(2 * h + head) * d..(2 * h + head + 1) * d], &kw, m.rms_eps, pos, &inv);
                for c in 0..d {
                    let i = (pos * kv + head) * d + c;
                    let (got, want) = (keys[i], e4m3_encode(bf2f(want_k[c])));
                    if got != want {
                        // Adjacent codes of one sign differ by one; across zero, both must be zero.
                        let near = (got ^ want) & 0x80 == 0 && got.abs_diff(want) == 1 || e4m3(got) == 0.0 && e4m3(want) == 0.0;
                        if near { key_off += 1 } else { key_far += 1 }
                    }
                    if values[i] != e4m3_encode(bf2f(projection[(2 * h + kv + head) * d + c])) {
                        value_off += 1;
                    }
                }
            }
            stray += keys.iter().chain(&values).enumerate()
                .filter(|&(i, &b)| b != 0 && (i % (rows * kv * d)) / (kv * d) != pos).count();
        }
        let exact = key_far == 0 && value_off == 0 && stray == 0;
        self.push("qsa_qk_norm_rope_kv_append",
            format!("{h} q + {kv} kv heads x {d}, rotary {rot}, pos {positions:?}: q {err:.1e}, keys {key_off} one code off, {key_far} further, values {value_off} off, {stray} stray bytes"),
            if exact { err } else { f64::INFINITY }, None, 0.0);
        Ok(())
    }

    /// `ple_ngram_gather` against `ple::ngram_gather`: one random packed NVFP4 row (every nibble,
    /// finite E4M3 block scales of magnitude at most 4) and a random positive global scale.
    fn ple_gather(&mut self) -> Result<()> {
        let (Some(hy), Some((k, f))) = (self.p.model.hybrid.clone(), kernel(self.g, self.e, "ple_ngram_gather")) else { return Ok(()) };
        let s = self.e.stream().clone();
        let emb = hy.ple.embed_dim as usize;
        let mut rng = Rng(self.rng.next_u64() | 1);
        let mut row: Vec<u8> = (0..emb / 2).map(|_| rng.next_u64() as u8).collect();
        row.extend((0..emb / 16).map(|_| loop {
            let b = rng.next_u64() as u8;
            if crate::fp4::e4m3(b).abs() <= 4.0 { break b; }
        }));
        let global = 0.5 + rng.unif().abs();
        let (drow, dglobal) = (s.memcpy_stod(&row)?, s.memcpy_stod(&[global])?);
        let mut demb = s.alloc_zeros::<u16>(emb)?;
        unsafe { s.launch_builder(f).arg(&drow).arg(&dglobal).arg(&mut demb).launch(cfg(k.grid, k.block, k.dyn_smem))? };
        let err = max_err_scaled(&to_f32(&s.memcpy_dtov(&demb)?), &crate::ple::ngram_gather(&row, global, emb));
        self.push("ple_ngram_gather", format!("{emb} elements, global scale {global:.3}"), err, None, 0.0);
        Ok(())
    }

    /// `ple_conv_norm_apply` against `ple::conv_norm_apply`: random operands, once with a pending
    /// block output at position 1 (early taps before position 0) and once without one at a position
    /// past a full history ring (every tap live, the ring wrapped). The output and the history row
    /// written are compared with f64; every other history row must be unchanged.
    fn ple_conv(&mut self) -> Result<()> {
        let (Some(hy), Some((k, f))) = (self.p.model.hybrid.clone(), kernel(self.g, self.e, "ple_conv_norm_apply")) else { return Ok(()) };
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let (h, st, taps, dil) = (m.hidden as usize, hy.hc.streams as usize, hy.ple.conv_kernel as usize, hy.ple.ngram_size as usize);
        let (ring, wide) = ((taps - 1) * dil, st * h);
        let mut rng = Rng(self.rng.next_u64() | 1);
        let mut norm = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.unif() * 0.5).collect() };
        let (qn, kn, cn) = (norm(wide), norm(wide), norm(wide));
        let (dqn, dkn, dcn) = (s.memcpy_stod(&qn)?, s.memcpy_stod(&kn)?, s.memcpy_stod(&cn)?);
        let null = 0u64;
        let mut dpos = s.alloc_zeros::<i32>(1)?;
        let mut dout = s.alloc_zeros::<u16>(wide)?;
        let (mut err, mut stray, mut what) = (0f64, 0usize, vec![]);
        for (with_block, pos) in [(true, 1usize), (false, ring + 5)] {
            let state = self.rng.bf16(wide);
            let block = self.rng.bf16(h);
            let injection = self.rng.bf16(st);
            let key = self.rng.bf16(wide);
            let value = self.rng.bf16(h);
            let filter = self.rng.bf16_scaled(wide * taps, 0.5);
            let history = self.rng.bf16(ring * wide);
            let (dstate, dblock, dinj, dkey, dval, dfilt) = (s.memcpy_stod(&state)?, s.memcpy_stod(&block)?, s.memcpy_stod(&injection)?,
                s.memcpy_stod(&key)?, s.memcpy_stod(&value)?, s.memcpy_stod(&filter)?);
            let mut dhist = s.memcpy_stod(&history)?;
            s.memcpy_htod(&[pos as i32], &mut dpos)?;
            unsafe {
                let mut b = s.launch_builder(f);
                b.arg(&dstate);
                if with_block { b.arg(&dblock); } else { b.arg(&null); }
                b.arg(&dinj).arg(&dkey).arg(&dval).arg(&dqn).arg(&dkn).arg(&dcn).arg(&dfilt).arg(&dpos).arg(&mut dhist).arg(&mut dout)
                    .launch(cfg(k.grid, k.block, k.dyn_smem))?
            };
            let inputs = crate::ple::ConvInputs { state: &state, block: with_block.then_some(block.as_slice()), injection: &injection,
                key: &key, value: &value, query_norm: &qn, key_norm: &kn, conv_norm: &cn, filter: &filter, history: &history };
            let (want, want_row) = crate::ple::conv_norm_apply(&inputs, st, h, taps, dil, m.rms_eps, pos);
            let e_out = max_err_scaled(&to_f32(&s.memcpy_dtov(&dout)?), &want);
            let got_hist = s.memcpy_dtov(&dhist)?;
            let slot = pos % ring;
            let want_row: Vec<f64> = want_row.iter().map(|&x| bf2f(x) as f64).collect();
            let e_row = max_err_scaled(&to_f32(&got_hist[slot * wide..(slot + 1) * wide]), &want_row);
            stray += (0..ring).filter(|&r| r != slot).map(|r| (0..wide).filter(|&c| got_hist[r * wide + c] != history[r * wide + c]).count()).sum::<usize>();
            what.push(format!("{} block, pos {pos}: out {e_out:.1e} history {e_row:.1e}", if with_block { "with" } else { "no" }));
            err = err.max(e_out).max(e_row);
        }
        self.push("ple_conv_norm_apply", format!("{st} streams x {h}, {taps} taps {dil} apart: {}, {stray} stray history values", what.join(", ")),
            if stray == 0 { err } else { f64::INFINITY }, None, 0.0);
        Ok(())
    }

    /// The MoE router (gpu-verification): random BF16 router weights and input, with exact ties
    /// planted at the top-k boundary (the boundary expert's row copied into its neighbours by id) and
    /// at the top. The logits are compared with f64 (`max_err_scaled`), the ids must equal, exactly,
    /// the reference ranking of the logits the GPU computed, and the weights must match the
    /// reference softmax of those logits; a second launch must agree (the last CTA resets the
    /// counter). The other normalization (renormalized or not) is compiled in a second engine and
    /// checked the same way. With `--bench`, microseconds with copies of the checked weights rotated out of L2.
    fn moe_router(&mut self) -> Result<()> {
        use crate::moe;
        let Some(r) = self.p.moe_router.clone() else { return Ok(()) };
        let Some((k, f)) = kernel(self.g, self.e, "moe_router") else { return Ok(()) };
        let (e, h, topk) = (r.experts as usize, r.hidden as usize, r.topk as usize);
        let mut w = self.rng.bf16(e * h);
        let x = self.rng.bf16(h);
        let xf: Vec<f64> = x.iter().map(|&v| bf2f(v) as f64).collect();
        let row_logit = |w: &[u16], i: usize| -> f64 { w[i * h..(i + 1) * h].iter().zip(&xf).map(|(&a, b)| bf2f(a) as f64 * b).sum() };
        // Rank by f64, then plant the ties.
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| row_logit(&w, b).total_cmp(&row_logit(&w, a)));
        let (t, top) = (order[topk - 1], order[0]);
        let boundary = w[t * h..(t + 1) * h].to_vec();
        for u in [t.wrapping_sub(1), t + 1] {
            if u < e {
                w[u * h..(u + 1) * h].copy_from_slice(&boundary);
            }
        }
        let top_row = w[top * h..(top + 1) * h].to_vec();
        w[(e - 1) * h..e * h].copy_from_slice(&top_row);
        let want_logits: Vec<f64> = (0..e).map(|i| row_logit(&w, i)).collect();
        // Two launches with the counter carried over: the first routes x, the second -x, which
        // reverses the logit order and so selects other experts (unless the planted ties make every
        // row the same, as with 4 experts and top 1). Logits, ids and weights are set to sentinels
        // before each launch, so if the first launch's last CTA does not reset the counter, the second
        // writes nothing and fails against its own reference whatever it would have selected.
        let xn: Vec<u16> = x.iter().map(|&v| v ^ 0x8000).collect();
        let want_neg: Vec<f64> = want_logits.iter().map(|&v| -v).collect();
        // (ids exact in both launches, counter 0 after each, the two selections differ, worst error)
        let check = |s: &Arc<CudaStream>, f: &CudaFunction, k: &KernelEntry, renorm: bool| -> Result<(bool, bool, bool, f64)> {
            let dw = s.memcpy_stod(&w)?;
            let mut logits = s.alloc_zeros::<f32>(e)?;
            let mut counter = s.alloc_zeros::<u32>(1)?;
            let mut ids = s.alloc_zeros::<i32>(topk)?;
            let mut weights = s.alloc_zeros::<f32>(topk)?;
            let (mut exact, mut clear, mut err, mut picks) = (true, true, 0f64, vec![]);
            for (xv, want) in [(&x, &want_logits), (&xn, &want_neg)] {
                let dx = s.memcpy_stod(xv)?;
                s.memcpy_htod(&vec![f32::NAN; e], &mut logits)?;
                s.memcpy_htod(&vec![-1i32; topk], &mut ids)?;
                s.memcpy_htod(&vec![f32::NAN; topk], &mut weights)?;
                unsafe {
                    s.launch_builder(f).arg(&dw).arg(&dx).arg(&mut logits).arg(&mut counter).arg(&mut ids).arg(&mut weights)
                        .launch(cfg(k.grid, k.block, k.dyn_smem))?
                };
                let (gl, gi, gw) = (s.memcpy_dtov(&logits)?, s.memcpy_dtov(&ids)?, s.memcpy_dtov(&weights)?);
                clear &= s.memcpy_dtov(&counter)?[0] == 0;
                let (want_ids, want_w) = moe::route(&gl, topk, renorm);
                exact &= gi.iter().map(|&v| v as u32).collect::<Vec<_>>() == want_ids;
                err = err.max(max_err_scaled(&gl, want)).max(max_err(&gw, &want_w));
                picks.push(want_ids);
            }
            Ok((exact, clear, picks[0] != picks[1], err))
        };
        let s = self.e.stream().clone();
        let (exact, clear, differ, err) = check(&s, f, k, r.renormalize)?;
        // The other normalization, compiled in its own engine.
        let mut other = self.p.clone();
        other.moe_router.as_mut().expect("checked").renormalize = !r.renormalize;
        let og = crate::codegen::generate(&other);
        let oe = Engine::load(&og, &self.o.cuda_include).context("compiling the other router normalization")?;
        let (ok2, of) = (og.kernels.iter().find(|k| k.entry == "moe_router").expect("generated"), oe.func("moe_router").expect("loaded"));
        let (exact2, clear2, _, err2) = check(oe.stream(), of, ok2, !r.renormalize)?;
        let us = if self.o.bench {
            let bytes = e * h * 2;
            let copies = crate::mx8::bench_copies(bytes, self.p.target.l2_bytes as usize);
            let big = copies_of(&s, &w, copies)?;
            let dx = s.memcpy_stod(&x)?;
            let mut logits = s.alloc_zeros::<f32>(e)?;
            let mut counter = s.alloc_zeros::<u32>(1)?;
            let mut ids = s.alloc_zeros::<i32>(topk)?;
            let mut weights = s.alloc_zeros::<f32>(topk)?;
            Some(time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                let c = i as usize % copies;
                let wc = big.slice(c * e * h..(c + 1) * e * h);
                unsafe {
                    s.launch_builder(f).arg(&wc).arg(&dx).arg(&mut logits).arg(&mut counter).arg(&mut ids).arg(&mut weights)
                        .launch(cfg(k.grid, k.block, k.dyn_smem))?
                };
                Ok(())
            })?)
        } else { None };
        let ok = exact && exact2 && clear && clear2;
        let what = if !(clear && clear2) { "COUNTER NOT RESET".to_string() }
            else if ok { format!("ids exact in both launches ({}), counter reset", if differ { "different experts" } else { "the same experts: every row tied" }) }
            else { format!("IDS DIFFER (renormalized {}, other {})", if r.renormalize { exact } else { exact2 }, if r.renormalize { exact2 } else { exact }) };
        self.push("moe_router", format!("{e} experts x {h}, top {topk}, ties at {t} and {top}, both normalizations, x then -x, {what}"), if ok { err.max(err2) } else { f64::INFINITY }, us, (e * h * 2) as f64);
        drop(oe);
        Ok(())
    }

    /// The width routers (design D5). Random router weights with exact ties planted (two experts
    /// copied from others) and M distinct rows, row 1 the negation of row 0. Each row's ids and
    /// weights must have the bits of `moe_router` run on that row alone, with distinct rows and
    /// with every row equal to row 0; its logits must match f64; `groups` (filled with a sentinel
    /// first) must hold U, the distinct experts in ascending id with each row's slot, and -1 past
    /// U; and the last CTA must reset the counter. With `--bench`, timed over rotated weight
    /// copies beside `moe_router`'s time in this run.
    fn router_widths(&mut self) -> Result<()> {
        let Some(r) = self.p.moe_router.clone() else { return Ok(()) };
        // With no width requested, draw nothing: every later check keeps the inputs it gets
        // without --verify-rows.
        if self.p.router_widths().is_empty() { return Ok(()); }
        let Some((k1, f1)) = kernel(self.g, self.e, "moe_router") else { return Ok(()) };
        let s = self.e.stream().clone();
        let (e, h, topk) = (r.experts as usize, r.hidden as usize, r.topk as usize);
        let mut w = self.rng.bf16(e * h);
        // Ties: expert e - 1 copies expert 0 and expert 1 copies expert e - 2, for every row.
        let row0 = w[..h].to_vec();
        w[(e - 1) * h..].copy_from_slice(&row0);
        let row = w[(e - 2) * h..(e - 1) * h].to_vec();
        w[h..2 * h].copy_from_slice(&row);
        let dw = s.memcpy_stod(&w)?;
        for wr in self.p.router_widths() {
            let entry = format!("moe_router_m{}", wr.rows);
            let Some((k, f)) = kernel(self.g, self.e, &entry) else { continue };
            let (m, umax) = (wr.rows as usize, wr.u_max as usize);
            let mut x = self.rng.bf16(m * h);
            if m > 1 {
                let neg: Vec<u16> = x[..h].iter().map(|&v| v ^ 0x8000).collect();
                x[h..2 * h].copy_from_slice(&neg);
            }
            // The router on rows `xs`: (logits, ids, weights, groups, counter after).
            let run = |f: &CudaFunction, k: &KernelEntry, rows: usize, xs: &[u16], groups: usize| -> Result<RouterOut> {
                let dx = s.memcpy_stod(xs)?;
                let mut logits = s.memcpy_stod(&vec![f32::NAN; rows * e])?;
                let mut counter = s.alloc_zeros::<u32>(1)?;
                let mut ids = s.memcpy_stod(&vec![-7i32; rows * topk])?;
                let mut weights = s.memcpy_stod(&vec![f32::NAN; rows * topk])?;
                let mut g = s.memcpy_stod(&vec![0x7eadbeefi32; groups.max(1)])?;
                unsafe {
                    let mut b = s.launch_builder(f);
                    b.arg(&dw).arg(&dx).arg(&mut logits).arg(&mut counter).arg(&mut ids).arg(&mut weights);
                    if groups > 0 { b.arg(&mut g); }
                    b.launch(cfg(k.grid, k.block, k.dyn_smem))?;
                }
                Ok((s.memcpy_dtov(&logits)?, s.memcpy_dtov(&ids)?, s.memcpy_dtov(&weights)?, s.memcpy_dtov(&g)?, s.memcpy_dtov(&counter)?[0]))
            };
            let one: Vec<(Vec<i32>, Vec<u32>)> = (0..m).map(|i| run(f1, k1, 1, &x[i * h..(i + 1) * h], 0)
                .map(|o| (o.1, o.2.iter().map(|v| v.to_bits()).collect()))).collect::<Result<_>>()?;
            // The expected groups for per-row ids `ids`.
            let want_groups = |ids: &[&[i32]]| -> Vec<i32> {
                let mut uniq: Vec<i32> = ids.iter().flat_map(|r| r.iter().copied()).collect();
                uniq.sort_unstable();
                uniq.dedup();
                let mut g = vec![-1i32; 1 + umax * (1 + m)];
                g[0] = uniq.len() as i32;
                for (u, &ex) in uniq.iter().enumerate() {
                    g[1 + u * (1 + m)] = ex;
                    for (row, r) in ids.iter().enumerate() {
                        if let Some(slot) = r.iter().position(|&v| v == ex) { g[1 + u * (1 + m) + 1 + row] = slot as i32; }
                    }
                }
                g
            };
            let mut bad: Vec<String> = vec![];
            let mut err = 0f64;
            let mut us_seen = vec![];
            for (label, xs, want) in [("distinct", x.clone(), (0..m).collect::<Vec<_>>()), ("equal", x[..h].repeat(m), vec![0; m])] {
                let (logits, ids, weights, groups, counter) = run(f, k, m, &xs, wr.groups_len as usize)?;
                let rows: Vec<usize> = (0..m).filter(|&i| ids[i * topk..(i + 1) * topk] != one[want[i]].0[..]
                    || weights[i * topk..(i + 1) * topk].iter().map(|v| v.to_bits()).collect::<Vec<_>>() != one[want[i]].1).collect();
                if !rows.is_empty() { bad.push(format!("ROWS {rows:?} DIFFER FROM M = 1 ({label} rows)")); }
                let per_row: Vec<&[i32]> = (0..m).map(|i| &one[want[i]].0[..]).collect();
                if groups != want_groups(&per_row) { bad.push(format!("GROUPS WRONG ({label} rows)")); }
                if counter != 0 { bad.push(format!("COUNTER NOT RESET ({label} rows)")); }
                us_seen.push(groups[0]);
                if label == "distinct" {
                    let errs: Vec<f64> = (0..m).map(|i| {
                        let xf: Vec<f64> = xs[i * h..(i + 1) * h].iter().map(|&v| bf2f(v) as f64).collect();
                        let want: Vec<f64> = (0..e).map(|ex| w[ex * h..(ex + 1) * h].iter().zip(&xf).map(|(&a, b)| bf2f(a) as f64 * b).sum()).collect();
                        max_err_scaled(&logits[i * e..(i + 1) * e], &want)
                    }).collect();
                    let (worst, off) = crate::estimate::rows_off_reference(&errs, TOL);
                    err = worst;
                    bad.extend(crate::estimate::rows_off_note("ROWS", &off, m));
                }
            }
            let mut case = format!("M {m}, {e} experts x {h}, top {topk}, U {} with distinct rows and {} with rows equal (U_max {umax}), ", us_seen[0], us_seen[1]);
            case += &if bad.is_empty() { "every row's ids and weights have the M = 1 bits, groups exact over sentinels, counter reset".to_string() } else { bad.join("; ") };
            let bytes = e * h * 2;
            let us = if self.o.bench {
                let copies = crate::mx8::bench_copies(bytes, self.p.target.l2_bytes as usize);
                let big = copies_of(&s, &w, copies)?;
                let dx = s.memcpy_stod(&x)?;
                let mut logits = s.alloc_zeros::<f32>(m * e)?;
                let mut counter = s.alloc_zeros::<u32>(1)?;
                let mut ids = s.alloc_zeros::<i32>(m * topk)?;
                let mut weights = s.alloc_zeros::<f32>(m * topk)?;
                let mut g = s.alloc_zeros::<i32>(wr.groups_len as usize)?;
                let t = time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                    let c = i as usize % copies;
                    let wc = big.slice(c * e * h..(c + 1) * e * h);
                    unsafe {
                        s.launch_builder(f).arg(&wc).arg(&dx).arg(&mut logits).arg(&mut counter).arg(&mut ids).arg(&mut weights).arg(&mut g)
                            .launch(cfg(k.grid, k.block, k.dyn_smem))?
                    };
                    Ok(())
                })?;
                case += &match self.rows.us("moe_router") {
                    Some(one) => format!(", {t:.1} us = {:.2} x moe_router's {one:.1} us in this run", t / one),
                    None => format!(", {t:.1} us (moe_router untimed)"),
                };
                Some(t)
            } else { None };
            self.push(&entry, case, if bad.is_empty() { err } else { f64::INFINITY }, us, bytes as f64);
        }
        Ok(())
    }

    /// The width F9 layer (`moe_mixed_gate_up_m<M>` then `moe_mixed_down_m<M>`, design D5;
    /// gpu-verification "The verify MoE layer is checked across its distinct-expert range"). Routes
    /// are given, not computed (the width router has its own check): `groups` is built on the host
    /// from each row's ids, as `moe_router_m<M>` writes it. Three routings per width: every row the
    /// same experts (U = top-k), no expert shared (U = U_max), and M consecutive recorded Flash Next
    /// decode positions (`moe::RECORDED_ROUTES`). Each row's activations, shared gate and output must
    /// have the bits of the M = 1 layer run on that row alone, over sentinels; the gate/up counters
    /// of groups at or past U hold a sentinel that must survive (idle warps touch nothing), and
    /// every other counter must be back at 0. With `--bench`, the recorded and U_max routings are
    /// timed against M back-to-back M = 1 layers on the same routes.
    fn moe_mixed_widths(&mut self) -> Result<()> {
        if let (Some(r), Some(l)) = (self.p.moe_router.clone(), self.p.moe_layer.clone()) {
            let widths = self.p.moe_mixed_widths.clone();
            self.f9_widths(r, l, widths, "")?;
        }
        if let Some((Some(r), Some(l), widths)) = self.p.mtp.as_ref().map(|m| (m.moe_router.clone(), m.moe_layer.clone(), m.moe_mixed_widths.clone())) {
            self.f9_widths(r, l, widths, "mtp_")?;
        }
        Ok(())
    }

    /// The width F9 kernels of one F9 layer (`prefix` "" for the main layers, "mtp_" for the MTP
    /// layer's, design D10) against its M = 1 kernels row by row, bit for bit, and every row against
    /// an f64 reference, with the layer's shared-expert format (MXFP8, or BF16 without scales).
    fn f9_widths(&mut self, r: crate::plan::MoeRouterPlan, l: crate::plan::MoeLayerPlan, widths: Vec<crate::plan::MoeMixedWidth>, prefix: &str) -> Result<()> {
        use crate::{fp4, mx8};
        let Some(f) = l.mixed.clone() else { return Ok(()) };
        if widths.is_empty() { return Ok(()); }
        let (Some((ka, fa)), Some((kb, fb))) = (kernel(self.g, self.e, &format!("{prefix}moe_mixed_gate_up")), kernel(self.g, self.e, &format!("{prefix}moe_mixed_down")))
        else { return Ok(()) };
        let s = self.e.stream().clone();
        let (e, h, topk, inter) = (r.experts as usize, l.hidden as usize, l.topk as usize, l.inter as usize);
        let slots = topk + 1;
        const SENTINEL: u32 = 0x7ead_beef;
        let to_f64 = |v: &[u16]| v.iter().map(|&x| bf2f(x) as f64).collect::<Vec<_>>();
        // g * u * sigmoid(g) in its stable form, as the M = 1 layer check computes it.
        let silu = |g: f64, u: f64| { let e = (-g.abs()).exp(); if g >= 0.0 { g * u / (1.0 + e) } else { g * u * e / (1.0 + e) } };
        // Each routing of each width, as per-row ids.
        let mut routings: Vec<(u32, &str, Vec<Vec<i32>>)> = vec![];
        for w in &widths {
            let m = w.rows as usize;
            // Flash Next's routes (top 10 of 512); another model's experts keep them only while each
            // row's ids stay distinct.
            let rec: Vec<Vec<i32>> = crate::moe::RECORDED_ROUTES.iter().take(m).map(|r| r.iter().map(|&v| v % e as i32).take(topk).collect()).collect();
            let recorded = rec.len() == m && rec.iter().all(|r| r.len() == topk && r.iter().collect::<std::collections::BTreeSet<_>>().len() == topk);
            // Distinct ids 5k mod E (5 is odd, so k -> 5k is one-to-one mod a power of two, and
            // distinct for any E above 5 x U_max), each row's in descending order.
            let disjoint: Vec<Vec<i32>> = (0..m).map(|row| (0..topk).rev().map(|j| ((5 * (row * topk + j)) % e) as i32).collect()).collect();
            // "identical": every row is row 0 (its activations, ids and router weights), so U is the
            // experts per token and every group holds M copies of one row. "same": the same ids,
            // each row with its own activations and weights.
            let first = if recorded { rec[0].clone() } else { disjoint[0].clone() };
            routings.push((w.rows, "identical", vec![first.clone(); m]));
            if recorded {
                routings.push((w.rows, "same", vec![first; m]));
            }
            routings.push((w.rows, "disjoint", disjoint));
            if recorded { routings.push((w.rows, "recorded", rec)); }
        }
        // One distinct random expert for every id any routing uses.
        let mut used: Vec<i32> = routings.iter().flat_map(|r| r.2.iter().flatten().copied()).collect();
        used.sort_unstable();
        used.dedup();
        let fp = |n: &str| self.p.decode_gemvs().find(|g| g.linear == format!("{prefix}{n}")).and_then(|g| g.fp4.clone()).expect("planned");
        let (f1, f2) = (fp("expert_gate_up"), fp("expert_down"));
        let mut frng = fp4::Rng(self.rng.next_u64() | 1);
        let o1 = fp4::Operands::random(&f1, 2 * inter, h, used.len(), &mut frng);
        let o2 = fp4::Operands::random(&f2, h, inter, used.len(), &mut frng);
        let mut mrng = fp4::Rng(self.rng.next_u64() | 1);
        let m1 = mx8::Operands::random(2 * inter, h, &mut mrng)?;
        let m2 = mx8::Operands::random(h, inter, &mut mrng)?;
        // A BF16 shared expert's rows (design D10): random BF16 at a sixteenth of the generator's
        // range, so its activations stay near 1. The MXFP8 operands above go unused then.
        let bf16_shared = if l.shared_bf16 {
            let mut q = |n: usize| self.rng.bf16(n).iter().map(|&v| f2bf(bf2f(v) / 16.0)).collect::<Vec<u16>>();
            Some((q(2 * inter * h), q(h * inter)))
        } else { None };
        let bf = bf16_shared.is_some();
        // The shared expert's gate/up (which 0, K = h) or down (which 1, K = inter) rows in f64.
        let shared_ref = |which: usize, x: &[f64]| -> Result<Vec<f64>> {
            match &bf16_shared {
                Some((gu, dn)) => {
                    let (w, k) = if which == 0 { (gu, h) } else { (dn, inter) };
                    Ok(w.chunks(k).map(|row| row.iter().zip(x).map(|(&a, b)| f64::from(bf2f(a)) * b).sum()).collect())
                }
                None => if which == 0 { m1.reference(x) } else { m2.reference(x) },
            }
        };
        let place = |o: &fp4::Operands, g: &crate::plan::Fp4Gemv| -> Result<(CudaSlice<u8>, CudaSlice<u8>, CudaSlice<f32>)> {
            let (w, sf) = o.packed()?;
            let (cb, sb, gst) = (o.n * o.k / 2, o.n * o.k / 16, g.gscale_stride as usize);
            let mut dw = s.alloc_zeros::<u8>(e * cb)?;
            let mut dsf = s.alloc_zeros::<u8>(e * sb)?;
            let mut dgs = s.alloc_zeros::<f32>(e * gst.max(1))?;
            for (j, &ex) in used.iter().enumerate() {
                let ex = ex as usize;
                s.memcpy_htod(&w[j * cb..(j + 1) * cb], &mut dw.slice_mut(ex * cb..(ex + 1) * cb))?;
                s.memcpy_htod(&sf[j * sb..(j + 1) * sb], &mut dsf.slice_mut(ex * sb..(ex + 1) * sb))?;
                s.memcpy_htod(&o.gscale[j * gst..(j + 1) * gst], &mut dgs.slice_mut(ex * gst..(ex + 1) * gst))?;
            }
            Ok((dw, dsf, dgs))
        };
        let (w1, sf1, gs1) = place(&o1, &f1)?;
        let (w2, sf2, gs2) = place(&o2, &f2)?;
        let le = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (mw1, mw2) = match &bf16_shared {
            Some((gu, dn)) => (s.memcpy_stod(&le(gu))?, s.memcpy_stod(&le(dn))?),
            None => (s.memcpy_stod(&m1.w)?, s.memcpy_stod(&m2.w)?),
        };
        let (ms1, ms2) = (s.memcpy_stod(&m1.s)?, s.memcpy_stod(&m2.s)?);
        let gate: Vec<u16> = self.rng.bf16(h).iter().map(|&v| f2bf(bf2f(v) / 32.0)).collect();
        let dgate = s.memcpy_stod(&gate)?;
        let words = |bytes: u64| (bytes as usize / 4).max(1);
        // The M = 1 layer's workspaces, shared by every M = 1 run (each run leaves its counters at 0).
        let (mut p1, mut c1) = (s.alloc_zeros::<u8>((f.gu_workspace_bytes as usize).max(4))?, s.alloc_zeros::<u32>(words(f.gu_counter_bytes))?);
        let (mut p2, mut c2) = (s.alloc_zeros::<u8>((f.dn_workspace_bytes as usize).max(4))?, s.alloc_zeros::<u32>(words(f.dn_counter_bytes))?);
        // The M = 1 layer on one row: (act [slots][inter], gate bits, out [h]).
        let mut m1_layer = |x: &CudaSlice<u16>, ids: &CudaSlice<i32>, wts: &CudaSlice<f32>, act: &mut CudaSlice<u16>, sg: &mut CudaSlice<f32>, out: &mut CudaSlice<u16>| -> Result<()> {
            // A BF16 shared expert's kernels take no scales (`Ss`).
            unsafe {
                let mut b = s.launch_builder(fa);
                b.arg(&w1).arg(&sf1).arg(&gs1).arg(ids).arg(x).arg(&mw1);
                if !bf { b.arg(&ms1); }
                b.arg(&dgate).arg(&mut *act).arg(&mut *sg).arg(&mut p1).arg(&mut c1).launch(cfg(ka.grid, ka.block, ka.dyn_smem))?;
                let mut b = s.launch_builder(fb);
                b.arg(&w2).arg(&sf2).arg(&gs2).arg(ids).arg(wts).arg(&*act).arg(&mw2);
                if !bf { b.arg(&ms2); }
                b.arg(&*sg).arg(&mut *out).arg(&mut p2).arg(&mut c2).launch(cfg(kb.grid, kb.block, kb.dyn_smem))?;
            }
            Ok(())
        };
        // The M = 1 kernels' worst row against the f64 reference, over every width's rows.
        // (gate/up: activations and gate; down: output).
        let (mut m1_worst, mut m1_rows) = ((0f64, 0f64), 0usize);
        // One M = 1 layer's time (gate/up then down) and bytes, from the width rows' M = 1 series:
        // recorded routes when a width has them, else the first timed routing.
        let mut m1_recorded: Option<(f64, f64)> = None;
        let mut m1_first: Option<(f64, f64)> = None;
        for w in widths.clone() {
            let (gu_e, dn_e) = (format!("{prefix}moe_mixed_gate_up_m{}", w.rows), format!("{prefix}moe_mixed_down_m{}", w.rows));
            let (Some((kwa, bwa)), Some((kwb, bwb))) = (bound(self.g, self.e, &gu_e), bound(self.g, self.e, &dn_e)) else { continue };
            // One shared row covers both kernels, on the evidence of their recorded launches.
            let log = self.rows;
            let row_case = log.case(&[&gu_e, &dn_e], &gu_e, &format!("M {}", w.rows));
            let (m, umax, pairs) = (w.rows as usize, w.u_max as usize, inter / 64);
            let x_all = self.rng.bf16(m * h);
            // Router weights: positive, distinct per row and slot.
            let wts_all: Vec<f32> = self.rng.bf16(m * topk).iter().map(|&v| bf2f(v).abs() + 0.01).collect();
            let (mut pw1, mut pw2) = (s.alloc_zeros::<u8>((w.gu_workspace_bytes as usize).max(4))?, s.alloc_zeros::<u8>((w.dn_workspace_bytes as usize).max(4))?);
            let mut cw1 = s.alloc_zeros::<u32>(words(w.gu_counter_bytes))?;
            let mut cw2 = s.alloc_zeros::<u32>(words(w.dn_counter_bytes))?;
            let groups_of = |ids: &[Vec<i32>]| -> Vec<i32> {
                let mut uniq: Vec<i32> = ids.iter().flatten().copied().collect();
                uniq.sort_unstable();
                uniq.dedup();
                let mut g = vec![-1i32; 1 + umax * (1 + m)];
                g[0] = uniq.len() as i32;
                for (u, &ex) in uniq.iter().enumerate() {
                    g[1 + u * (1 + m)] = ex;
                    for (row, r) in ids.iter().enumerate() {
                        if let Some(slot) = r.iter().position(|&v| v == ex) { g[1 + u * (1 + m) + 1 + row] = slot as i32; }
                    }
                }
                g
            };
            let mut bad: Vec<String> = vec![];
            let mut summary: Vec<String> = vec![];
            let mut timing: Vec<String> = vec![];
            let mut last_us = None;
            let mut last_bytes = 0f64;
            let mut worst = (0f64, String::new());
            for (_, label, ids) in routings.iter().filter(|r| r.0 == w.rows) {
                // This routing's rows: row 0 repeated for "identical", else each row its own.
                let (x, wts): (Vec<u16>, Vec<f32>) = if *label == "identical" {
                    (x_all[..h].repeat(m), wts_all[..topk].repeat(m))
                } else { (x_all.clone(), wts_all.clone()) };
                let dx = s.memcpy_stod(&x)?;
                let dxs: Vec<CudaSlice<u16>> = (0..m).map(|i| Ok(s.memcpy_stod(&x[i * h..(i + 1) * h])?)).collect::<Result<_>>()?;
                let dwts = s.memcpy_stod(&wts)?;
                let dwrows: Vec<CudaSlice<f32>> = (0..m).map(|i| Ok(s.memcpy_stod(&wts[i * topk..(i + 1) * topk])?)).collect::<Result<_>>()?;
                let groups = groups_of(ids);
                let u = groups[0] as usize;
                let dgroups = s.memcpy_stod(&groups)?;
                // The M = 1 layer, row by row.
                let mut want: Vec<(Vec<u16>, u32, Vec<u16>)> = vec![];
                let dids: Vec<CudaSlice<i32>> = ids.iter().map(|r| Ok(s.memcpy_stod(r)?)).collect::<Result<_>>()?;
                for i in 0..m {
                    let mut act = s.memcpy_stod(&vec![0xffffu16; slots * inter])?;
                    let mut sg = s.memcpy_stod(&[f32::from_bits(u32::MAX)])?;
                    let mut out = s.memcpy_stod(&vec![0xffffu16; h])?;
                    m1_layer(&dxs[i], &dids[i], &dwrows[i], &mut act, &mut sg, &mut out)?;
                    want.push((s.memcpy_dtov(&act)?, s.memcpy_dtov(&sg)?[0].to_bits(), s.memcpy_dtov(&out)?));
                }
                // The width layer over sentinels, idle groups' gate/up counters set to SENTINEL.
                let mut cnt1 = vec![0u32; words(w.gu_counter_bytes)];
                if w.gu_counter_bytes > 0 { for c in cnt1[u * pairs..umax * pairs].iter_mut() { *c = SENTINEL; } }
                s.memcpy_htod(&cnt1, &mut cw1)?;
                let mut act = s.memcpy_stod(&vec![0xffffu16; m * slots * inter])?;
                let mut sg = s.memcpy_stod(&vec![f32::from_bits(u32::MAX); m])?;
                let mut out = s.memcpy_stod(&vec![0xffffu16; m * h])?;
                let mut layer = |act: &mut CudaSlice<u16>, sg: &mut CudaSlice<f32>, out: &mut CudaSlice<u16>, cw1: &mut CudaSlice<u32>, cw2: &mut CudaSlice<u32>| -> Result<()> {
                    unsafe {
                        launched(log, &bwa, |f| {
                            let mut b = s.launch_builder(f);
                            b.arg(&w1).arg(&sf1).arg(&gs1).arg(&dgroups).arg(&dx).arg(&mw1);
                            if !bf { b.arg(&ms1); }
                            b.arg(&dgate).arg(&mut *act).arg(&mut *sg).arg(&mut pw1).arg(&mut *cw1).launch(cfg(kwa.grid, kwa.block, kwa.dyn_smem))
                        })?;
                        launched(log, &bwb, |f| {
                            let mut b = s.launch_builder(f);
                            b.arg(&w2).arg(&sf2).arg(&gs2).arg(&dgroups).arg(&dwts).arg(&*act).arg(&mw2);
                            if !bf { b.arg(&ms2); }
                            b.arg(&*sg).arg(&mut *out).arg(&mut pw2).arg(&mut *cw2).launch(cfg(kwb.grid, kwb.block, kwb.dyn_smem))
                        })?;
                    }
                    Ok(())
                };
                layer(&mut act, &mut sg, &mut out, &mut cw1, &mut cw2)?;
                let (gact, gsg, gout) = (s.memcpy_dtov(&act)?, s.memcpy_dtov(&sg)?, s.memcpy_dtov(&out)?);
                let rows: Vec<usize> = (0..m).filter(|&i| gact[i * slots * inter..(i + 1) * slots * inter] != want[i].0[..]
                    || gsg[i].to_bits() != want[i].1 || gout[i * h..(i + 1) * h] != want[i].2[..]).collect();
                if !rows.is_empty() { bad.push(format!("ROWS {rows:?} DIFFER FROM M = 1 ({label}, U {u})")); }
                // An f64 reference of every row, independent of the M = 1 kernels, staged as the
                // M = 1 layer check stages it: activations from f64 gate/up sums of the row's x, the
                // output from f64 down rows of the GPU's activations, and the shared expert's gate.
                // Routed and shared activations are scored apart (the shared ones are far larger).
                for i in 0..m {
                    let xf = to_f64(&x[i * h..(i + 1) * h]);
                    let local: Vec<u32> = ids[i].iter().map(|v| used.binary_search(v).expect("every routed id has operands") as u32).collect();
                    let mut gu_ref = o1.reference(&f1, &local, &xf)?;
                    gu_ref.extend(shared_ref(0, &xf)?);
                    let act_ref: Vec<f64> = (0..slots).flat_map(|si| { let g = &gu_ref; (0..inter).map(move |rr| silu(g[si * 2 * inter + rr], g[si * 2 * inter + inter + rr])) }).collect();
                    let sig = crate::moe::sigmoid(xf.iter().zip(&gate).map(|(a, &b)| a * bf2f(b) as f64).sum());
                    let rw = &wts[i * topk..(i + 1) * topk];
                    // One row's errors (activations, output, gate): the output's reference is built
                    // from that row's own activations.
                    let score = |ra: &[u16], sgv: f32, orow: &[u16]| -> Result<(f64, f64, f64)> {
                        let ga = to_f64(ra);
                        let mut dn_ref = o2.reference(&f2, &local, &ga[..topk * inter])?;
                        dn_ref.extend(shared_ref(1, &ga[topk * inter..])?);
                        let out_ref: Vec<f64> = (0..h).map(|hh| (0..topk).map(|si| rw[si] as f64 * dn_ref[si * h + hh]).sum::<f64>() + sig * dn_ref[topk * h + hh]).collect();
                        let (sa, ta) = (to_f32(ra), topk * inter);
                        let ea = max_err_scaled(&sa[..ta], &act_ref[..ta]).max(max_err_scaled(&sa[ta..], &act_ref[ta..]));
                        Ok((ea, max_err_scaled(&to_f32(orow), &out_ref), (sgv as f64 - sig).abs() / sig.abs().max(1e-30)))
                    };
                    let (ea, eo, es) = score(&gact[i * slots * inter..(i + 1) * slots * inter], gsg[i], &gout[i * h..(i + 1) * h])?;
                    let ei = ea.max(eo).max(es);
                    // The M = 1 layer's own output for the row, against the same reference.
                    let (ma, mo, ms) = score(&want[i].0, f32::from_bits(want[i].1), &want[i].2)?;
                    let nan_inf = |e: f64| if e.is_nan() { f64::INFINITY } else { e };
                    m1_worst = (m1_worst.0.max(nan_inf(ma.max(ms))), m1_worst.1.max(nan_inf(mo)));
                    m1_rows += 1;
                    // NaN (a sentinel the kernel never wrote) counts as the worst error.
                    let ei = if ei.is_nan() { f64::INFINITY } else { ei };
                    if ei >= TOL { bad.push(format!("ROW {i} OFF THE f64 REFERENCE ({label}, U {u}): act {ea:.1e}, out {eo:.1e}, gate {es:.1e}")); }
                    if ei > worst.0 || worst.1.is_empty() { worst = (ei, format!("{label} row {i}")); }
                }
                let got1 = s.memcpy_dtov(&cw1)?;
                if got1 != cnt1 { bad.push(format!("GATE/UP COUNTERS WRONG ({label}: idle groups must keep the sentinel, live ones end at 0)")); }
                if s.memcpy_dtov(&cw2)?.iter().any(|&c| c != 0) { bad.push(format!("DOWN COUNTERS NOT RESET ({label})")); }
                summary.push(format!("{label} U {u}"));
                if self.o.bench && *label != "same" && *label != "identical" {
                    // Every timed launch starts with the idle counters at 0, as a decode graph's do.
                    s.memcpy_htod(&vec![0u32; words(w.gu_counter_bytes)], &mut cw1)?;
                    let tw = time_us(&s, 30, |_| layer(&mut act, &mut sg, &mut out, &mut cw1, &mut cw2))?;
                    let (mut a1, mut sg1, mut o1b) = (s.alloc_zeros::<u16>(slots * inter)?, s.alloc_zeros::<f32>(1)?, s.alloc_zeros::<u16>(h)?);
                    let t1 = time_us(&s, 30, |_| { for i in 0..m { m1_layer(&dxs[i], &dids[i], &dwrows[i], &mut a1, &mut sg1, &mut o1b)?; } Ok(()) })?;
                    let bytes = u as f64 * w.expert_bytes as f64 + w.shared_bytes as f64;
                    timing.push(format!("{label}: {tw:.1} us ({:.0} GB/s over U x {:.2} MB + shared {:.2} MB) vs {t1:.1} us for {m} M = 1 layers ({:.2}x)",
                        bytes / (tw * 1e3), w.expert_bytes as f64 / 1e6, w.shared_bytes as f64 / 1e6, t1 / tw));
                    if *label == "recorded" { last_us = Some(tw); last_bytes = bytes; }
                    let m1 = (t1 / m as f64, l.topk as f64 * w.expert_bytes as f64 + w.shared_bytes as f64);
                    if *label == "recorded" && m1_recorded.is_none() { m1_recorded = Some(m1); }
                    if m1_first.is_none() { m1_first = Some(m1); }
                    // Leave no stale state for a later case.
                    if s.memcpy_dtov(&cw2)?.iter().any(|&c| c != 0) || s.memcpy_dtov(&cw1)?.iter().any(|&c| c != 0) { bad.push(format!("COUNTERS NOT RESET AFTER TIMING ({label})")); }
                }
            }
            let mut case = format!("M {m}, top {topk} of {e}, U_max {umax}, {}: ", summary.join(", "));
            case += &if bad.is_empty() {
                format!("every row's activations, gate and output have the M = 1 bits over sentinels and are within the f64 reference (worst {:.1e}, {}); \
                         idle groups touched nothing; counters reset", worst.0, worst.1)
            } else { bad.join("; ") };
            if !timing.is_empty() { case += &format!("; {}", timing.join("; ")); }
            let err = if bad.is_empty() { worst.0 } else { f64::INFINITY };
            self.push_case(row_case, case, err, last_us, last_bytes);
        }
        // The main layers' M = 1 F9 has its own layer check (`moe_layer`); another F9 layer's M = 1
        // kernels are checked here, on the rows above.
        if !prefix.is_empty() && m1_rows > 0 {
            let what = format!("{} shared expert, top {} of {}, {m1_rows} rows of every width's routings, one row at a time", if l.shared_bf16 { "BF16" } else { "MXFP8" },
                l.topk, r.experts);
            let err = |e: f64| if e < TOL { e } else { f64::INFINITY };
            let timed = m1_recorded.or(m1_first);
            let note = match (timed, m1_recorded) {
                (None, _) => "",
                (Some(_), Some(_)) => "; timed: one M = 1 layer (gate/up then down) over recorded routes",
                (Some(_), None) => "; timed: one M = 1 layer (gate/up then down) over disjoint routes",
            };
            self.push(&format!("{prefix}moe_mixed_gate_up"), format!("{what}: activations and gate within the f64 reference (worst {:.1e}){note}", m1_worst.0),
                err(m1_worst.0), timed.map(|t| t.0), timed.map_or(0.0, |t| t.1));
            self.push(&format!("{prefix}moe_mixed_down"), format!("{what}: output from the row's activations within the f64 reference (worst {:.1e}){}", m1_worst.1,
                if timed.is_some() { "; timed with gate/up on its row" } else { "" }), err(m1_worst.1), None, 0.0);
        }
        Ok(())
    }

    /// A complete MoE decode layer (gpu-verification): `moe_router` on random router weights picks
    /// the experts, random weights fill only those experts' slots of full-size expert buffers, and
    /// every later stage runs as the layer runs it. Each stage is compared (`max_err_scaled`) with
    /// an f64 reference computed from the GPU's output of the stage before it, so a one-ulp
    /// difference upstream can't hide or fake an error downstream. BF16 fused: `moe_gate_up`
    /// (activations from x) and `moe_down` (the combined output from the activations). Composed:
    /// the routed NVFP4 and shared MXFP8 gate/up, `silu_mul` over every slot, the routed and shared
    /// down, and `moe_combine` with the shared expert's sigmoid gate. With `--bench`, microseconds
    /// for the whole layer, router included.
    fn moe_layer(&mut self) -> Result<()> {
        use crate::{moe, plan::MoePath};
        let (Some(r), Some(l)) = (self.p.moe_router.clone(), self.p.moe_layer.clone()) else { return Ok(()) };
        let Some((kr, fr)) = kernel(self.g, self.e, "moe_router") else { return Ok(()) };
        let (s, log) = (self.e.stream().clone(), self.rows);
        let (e, h, topk, inter, slots) = (r.experts as usize, l.hidden as usize, l.topk as usize, l.inter as usize, l.slots as usize);
        let to_f64 = |v: &[u16]| v.iter().map(|&x| bf2f(x) as f64).collect::<Vec<_>>();
        let x = self.rng.bf16(h);
        let xf = to_f64(&x);
        let mut wr = self.rng.bf16(e * h);
        let (dx, mut dwr) = (s.memcpy_stod(&x)?, s.memcpy_stod(&wr)?);
        let mut logits = s.alloc_zeros::<f32>(e)?;
        let mut counter = s.alloc_zeros::<u32>(1)?;
        let mut ids = s.alloc_zeros::<i32>(topk)?;
        let mut weights = s.alloc_zeros::<f32>(topk)?;
        let route = |rw: &cudarc::driver::CudaSlice<u16>, logits: &mut cudarc::driver::CudaSlice<f32>, counter: &mut cudarc::driver::CudaSlice<u32>, ids: &mut cudarc::driver::CudaSlice<i32>, weights: &mut cudarc::driver::CudaSlice<f32>| -> Result<()> {
            unsafe {
                s.launch_builder(fr).arg(rw).arg(&dx).arg(&mut *logits).arg(&mut *counter).arg(&mut *ids).arg(&mut *weights)
                    .launch(cfg(kr.grid, kr.block, kr.dyn_smem))?
            };
            Ok(())
        };
        route(&dwr, &mut logits, &mut counter, &mut ids, &mut weights)?;
        let mut gids: Vec<u32> = s.memcpy_dtov(&ids)?.into_iter().map(|v| v as u32).collect();
        // A tie at the routing cutoff would defeat the bench rotation below: swapping two tied rows
        // changes nothing, and the lower-id tie-break keeps the original expert. So a tie is planted
        // (the first unselected expert gets a copy of the last selected row), and every expert tied
        // at the cutoff then gets a row whose logit is below every other (`moe::low_row`); the
        // selection is read again after each step.
        let mut lowered = Vec::new();
        if let Some(j) = (0..e as u32).find(|i| !gids.contains(i)) {
            let c = gids[topk - 1] as usize;
            wr.copy_within(c * h..(c + 1) * h, j as usize * h);
            s.memcpy_htod(&wr, &mut dwr)?;
            route(&dwr, &mut logits, &mut counter, &mut ids, &mut weights)?;
            let sel: Vec<u32> = s.memcpy_dtov(&ids)?.into_iter().map(|v| v as u32).collect();
            lowered = moe::cutoff_ties(&s.memcpy_dtov(&logits)?, &sel);
            anyhow::ensure!(!lowered.is_empty(), "the router did not tie the copy of expert {c}'s row at expert {j}");
            let bound = (0..e).map(|r| wr[r * h..(r + 1) * h].iter().zip(&xf).map(|(&w, v)| (bf2f(w) as f64 * v).abs()).sum::<f64>()).fold(0.0, f64::max);
            let low = moe::low_row(&x, bound)?;
            for &t in &lowered { wr[t * h..(t + 1) * h].copy_from_slice(&low); }
            s.memcpy_htod(&wr, &mut dwr)?;
            route(&dwr, &mut logits, &mut counter, &mut ids, &mut weights)?;
            gids = s.memcpy_dtov(&ids)?.into_iter().map(|v| v as u32).collect();
            let left = moe::cutoff_ties(&s.memcpy_dtov(&logits)?, &gids);
            anyhow::ensure!(left.is_empty(), "experts {left:?} still tie at the routing cutoff after lowering {lowered:?}");
        }
        let tie = if lowered.is_empty() { String::new() } else { format!(" (cutoff tie at {lowered:?} lowered)") };
        let (gsel, gids): (Vec<u32>, Vec<usize>) = (gids.clone(), gids.into_iter().map(|v| v as usize).collect());
        let gw32 = s.memcpy_dtov(&weights)?;
        // Set 0's logits and weights, as bits. Set c's router is set 0's with rows gids[s] and
        // sets[c][s] swapped, and each logit is its own row's dot product, so set c's logits are
        // set 0's with the same entries swapped, bitwise.
        let glogits: Vec<u32> = s.memcpy_dtov(&logits)?.iter().map(|v| v.to_bits()).collect();
        let gw_bits: Vec<u32> = gw32.iter().map(|v| v.to_bits()).collect();
        let gw: Vec<f64> = gw32.iter().map(|&v| v as f64).collect();
        // With --bench the layer is timed over rotating expert sets, so it reads its weights from
        // DRAM rather than L2. Copy c routes to its own experts sets[c], disjoint from the others: its
        // router is copy 0's with rows gids[s] and sets[c][s] swapped, so it picks the same slots in
        // the same order with the same weights, and the experts' bytes are placed at sets[c] as well
        // (each path also copies the shared expert per set). Given the bytes one layer launch reads,
        // there are at least 16 copies, and enough to rotate 3 x L2, when the experts allow it (copies x
        // top-k <= experts). Under 3 x L2 the timing is reported as L2-resident and not used in the
        // estimate; from there up to 16 copies the row says that part of the weights may stay in L2.
        // No expert ties the cutoff (above), so each copy's selection is its own set.
        // Returns the sets, a router per set, and whether the rotation reaches 3 x L2.
        let l2 = self.p.target.l2_bytes as usize;
        let bench = self.o.bench;
        let rotation = |ws: usize| -> Result<(Vec<Vec<usize>>, Vec<cudarc::driver::CudaSlice<u16>>, bool)> {
            let copies = if bench { moe::bench_set_count(ws, l2) } else { 1 };
            let sets = moe::bench_sets(&gsel, e, copies);
            let routers = sets.iter().map(|set| Ok(s.memcpy_stod(&moe::swap_rows(&wr, h, &gids, set))?)).collect::<Result<Vec<_>>>()?;
            let (mut lg, mut cn, mut id, mut wt) = (s.alloc_zeros::<f32>(e)?, s.alloc_zeros::<u32>(1)?, s.alloc_zeros::<i32>(topk)?, s.alloc_zeros::<f32>(topk)?);
            for (c, (set, rw)) in sets.iter().zip(&routers).enumerate() {
                route(rw, &mut lg, &mut cn, &mut id, &mut wt)?;
                let got: Vec<usize> = s.memcpy_dtov(&id)?.into_iter().map(|v| v as usize).collect();
                anyhow::ensure!(&got == set && s.memcpy_dtov(&wt)? == gw32, "bench rotation: copy {c} routes to {got:?}, not {set:?} with copy 0's weights");
            }
            let dram = sets.len() * ws >= 3 * l2;
            Ok((sets, routers, dram))
        };
        // The bench note for a layer row.
        let rotated = |copies: usize, ws: usize, dram: bool| format!(", timed over {copies} expert sets of {:.1} MB{}", ws as f64 / 1e6,
            if !dram { " (L2-resident: not a DRAM figure, not used in the estimate)" }
            else if copies < moe::BENCH_MIN_SETS { " (too few experts for 16 sets: some weights may stay in L2)" } else { "" });
        // The bench note on rerunning each set over sentinels (outside the timed region): the first
        // set whose outputs or counters were wrong, if any.
        let rerun = |bad: Option<usize>| match bad {
            None => ", each set rerun over sentinels: routed and bitwise, counters clear".to_string(),
            Some(c) => format!(", BENCH SET {c} LEFT AN OUTPUT OR COUNTER WRONG"),
        };
        // The bench note on the timed batch: every output is set to sentinels before timing, and
        // after it (before any rerun seeds a buffer) the final timed launch's outputs must be set
        // 0's bitwise and every counter 0, so a fault in the last launch cannot be written over.
        // `last_timed` is the final timed launch's index, counting the warm-ups.
        let timed_iters = |sets: usize| 30.max(sets as u32);
        let last_timed = |sets: usize| WARMUPS + timed_iters(sets) - 1;
        let last_set = |sets: usize| last_timed(sets) as usize % sets;
        let timed = |sets: usize, ok: bool| if ok { format!(", final timed launch (set {}, own buffers) routed and bitwise, counters clear", last_set(sets)) }
            else { format!(", FINAL TIMED LAUNCH (SET {}) LEFT AN OUTPUT OR COUNTER WRONG", last_set(sets)) };
        // The final timed launch writes storage of its own, set to sentinels before timing, which
        // no earlier launch writes: otherwise a write it skipped would leave the previous launch's
        // values, which are the bits the check expects (every set's outputs are set 0's). That
        // includes the router's logits, ids and weights: the experts' bytes are the same in every
        // set, so stale ids would read the same weights. Only host-side buffer choices change in
        // the timed region.
        // Router outputs over sentinels (NaN logits and weights, ids -1).
        let seed_route = |lg: &mut cudarc::driver::CudaSlice<f32>, id: &mut cudarc::driver::CudaSlice<i32>, wt: &mut cudarc::driver::CudaSlice<f32>| -> Result<()> {
            s.memcpy_htod(&vec![f32::from_bits(u32::MAX); e], lg)?;
            s.memcpy_htod(&vec![-1i32; topk], id)?;
            s.memcpy_htod(&vec![f32::from_bits(u32::MAX); topk], wt)?;
            Ok(())
        };
        // Fresh router outputs over sentinels.
        let fresh_route = || -> Result<(cudarc::driver::CudaSlice<f32>, cudarc::driver::CudaSlice<i32>, cudarc::driver::CudaSlice<f32>)> {
            let (mut lg, mut id, mut wt) = (s.alloc_zeros::<f32>(e)?, s.alloc_zeros::<i32>(topk)?, s.alloc_zeros::<f32>(topk)?);
            seed_route(&mut lg, &mut id, &mut wt)?;
            Ok((lg, id, wt))
        };
        // Whether the router wrote set `set`'s outputs: set 0's logits with set's rows swapped in,
        // the set's ids in order, and set 0's weights, all bitwise.
        let routed = |set: &[usize], lg: &cudarc::driver::CudaSlice<f32>, id: &cudarc::driver::CudaSlice<i32>, wt: &cudarc::driver::CudaSlice<f32>| -> Result<bool> {
            let got_l: Vec<u32> = s.memcpy_dtov(lg)?.iter().map(|v| v.to_bits()).collect();
            let got_i: Vec<i64> = s.memcpy_dtov(id)?.iter().map(|&v| v as i64).collect();
            let got_w: Vec<u32> = s.memcpy_dtov(wt)?.iter().map(|v| v.to_bits()).collect();
            Ok(got_l == moe::swap_rows(&glogits, 1, &gids, set) && got_i == set.iter().map(|&v| v as i64).collect::<Vec<_>>() && got_w == gw_bits)
        };
        // g * u * sigmoid(g) with the sigmoid in its stable form (exp(-|g|) never overflows).
        let silu = |g: f64, u: f64| { let e = (-g.abs()).exp(); if g >= 0.0 { g * u / (1.0 + e) } else { g * u * e / (1.0 + e) } };
        match l.path {
            MoePath::Bf16Fused => {
                let (Some((kg, bg)), Some((kd, bd))) = (bound(self.g, self.e, "moe_gate_up"), bound(self.g, self.e, "moe_down")) else { return Ok(()) };
                let row_case = log.case(&["moe_gate_up", "moe_down"], "moe layer", "BF16 fused");
                let (gu_len, d_len) = (2 * inter * h, h * inter);
                let ws = topk * (gu_len + d_len) * 2 + e * h * 2;
                let (sets, routers, dram) = rotation(ws)?;
                let mut wgu = s.alloc_zeros::<u16>(e * gu_len)?;
                let mut wd = s.alloc_zeros::<u16>(e * d_len)?;
                let (hgu, hd): (Vec<_>, Vec<_>) = (0..topk).map(|_| (self.rng.bf16(gu_len), self.rng.bf16(d_len))).unzip();
                for set in &sets {
                    for (j, &ex) in set.iter().enumerate() {
                        s.memcpy_htod(&hgu[j], &mut wgu.slice_mut(ex * gu_len..(ex + 1) * gu_len))?;
                        s.memcpy_htod(&hd[j], &mut wd.slice_mut(ex * d_len..(ex + 1) * d_len))?;
                    }
                }
                let mut act = s.alloc_zeros::<u16>(topk * inter)?;
                let mut y = s.alloc_zeros::<u16>(h)?;
                let layer = |c: usize, logits: &mut cudarc::driver::CudaSlice<f32>, counter: &mut cudarc::driver::CudaSlice<u32>, ids: &mut cudarc::driver::CudaSlice<i32>,
                                 weights: &mut cudarc::driver::CudaSlice<f32>, act: &mut cudarc::driver::CudaSlice<u16>, y: &mut cudarc::driver::CudaSlice<u16>| -> Result<()> {
                    route(&routers[c], logits, counter, ids, weights)?;
                    unsafe {
                        launched(log, &bg, |f| s.launch_builder(f).arg(&wgu).arg(&*ids).arg(&dx).arg(&mut *act).launch(cfg(kg.grid, kg.block, kg.dyn_smem)))?;
                        launched(log, &bd, |f| s.launch_builder(f).arg(&wd).arg(&*ids).arg(&*weights).arg(&*act).arg(&mut *y).launch(cfg(kd.grid, kd.block, kd.dyn_smem)))?;
                    }
                    Ok(())
                };
                layer(0, &mut logits, &mut counter, &mut ids, &mut weights, &mut act, &mut y)?;
                let (gact, gy) = (s.memcpy_dtov(&act)?, s.memcpy_dtov(&y)?);
                let dot = |w: &[u16], v: &[f64]| -> f64 { w.iter().zip(v).map(|(&a, b)| bf2f(a) as f64 * b).sum() };
                let act_ref: Vec<f64> = (0..topk).flat_map(|si| { let w = &hgu[si]; let xf = &xf;
                    (0..inter).map(move |rr| silu(dot(&w[rr * h..(rr + 1) * h], xf), dot(&w[(inter + rr) * h..(inter + rr + 1) * h], xf))) }).collect();
                let ga = to_f64(&gact);
                let y_ref: Vec<f64> = (0..h).map(|hh| (0..topk).map(|si| gw[si] * dot(&hd[si][hh * inter..(hh + 1) * inter], &ga[si * inter..(si + 1) * inter])).sum()).collect();
                let (ea, ey) = (max_err_scaled(&to_f32(&gact), &act_ref), max_err_scaled(&to_f32(&gy), &y_ref));
                let (mut us, mut note, mut bad, mut timed_ok) = (None, String::new(), None, true);
                if self.o.bench {
                    let n = sets.len();
                    seed_route(&mut logits, &mut ids, &mut weights)?;
                    s.memcpy_htod(&vec![0xffffu16; topk * inter], &mut act)?;
                    s.memcpy_htod(&vec![0xffffu16; h], &mut y)?;
                    // The final timed launch's own storage (the router's counter is shared state).
                    let (mut fl, mut fi, mut fw) = fresh_route()?;
                    let (mut fa, mut fy) = (s.memcpy_stod(&vec![0xffffu16; topk * inter])?, s.memcpy_stod(&vec![0xffffu16; h])?);
                    let t = time_us_rotated(&s, self.ev()?, timed_iters(n), |i| if i == last_timed(n) {
                        layer(i as usize % n, &mut fl, &mut counter, &mut fi, &mut fw, &mut fa, &mut fy)
                    } else {
                        layer(i as usize % n, &mut logits, &mut counter, &mut ids, &mut weights, &mut act, &mut y)
                    })?;
                    note = rotated(n, ws, dram);
                    if dram { us = Some(t) } else { note += &format!(" {t:.1} us") }
                    timed_ok = routed(&sets[last_set(n)], &fl, &fi, &fw)? && s.memcpy_dtov(&fa)? == gact && s.memcpy_dtov(&fy)? == gy && s.memcpy_dtov(&counter)?[0] == 0;
                    note += &timed(n, timed_ok);
                    // Each set once more over sentinels: its routing, and the same activations and
                    // output bitwise (the same bytes and weights), and the router's counter back at 0.
                    for (c, set) in sets.iter().enumerate() {
                        seed_route(&mut logits, &mut ids, &mut weights)?;
                        s.memcpy_htod(&vec![0xffffu16; topk * inter], &mut act)?;
                        s.memcpy_htod(&vec![0xffffu16; h], &mut y)?;
                        layer(c, &mut logits, &mut counter, &mut ids, &mut weights, &mut act, &mut y)?;
                        if !routed(set, &logits, &ids, &weights)? || s.memcpy_dtov(&act)? != gact || s.memcpy_dtov(&y)? != gy || s.memcpy_dtov(&counter)?[0] != 0 { bad = Some(c); break; }
                    }
                    note += &rerun(bad);
                }
                // Reduce order: slot 0's lane partials of +-2^30 cancel exactly, and slot 1 adds 1/8.
                // Summing lane partials across slots before the warp reduce rounds the 1/8 away. It
                // needs two slots and 16 activations per slot.
                let order_ok = topk < 2 || inter < 16 || {
                    let mut tw = vec![0u16; 2 * d_len];
                    (tw[0], tw[8], tw[d_len]) = (f2bf(32768.0), f2bf(-32768.0), f2bf(0.125));
                    let mut ta = vec![0u16; topk * inter];
                    (ta[0], ta[8], ta[inter]) = (f2bf(32768.0), f2bf(32768.0), f2bf(1.0));
                    let mut tids = vec![1i32; topk];
                    tids[0] = 0;
                    let mut tw8 = vec![0f32; topk];
                    (tw8[0], tw8[1]) = (1.0, 1.0);
                    let (dtw, dta, dti, dtw8) = (s.memcpy_stod(&tw)?, s.memcpy_stod(&ta)?, s.memcpy_stod(&tids)?, s.memcpy_stod(&tw8)?);
                    let mut ty = s.memcpy_stod(&vec![0xffffu16; h])?;
                    unsafe { launched(log, &bd, |f| s.launch_builder(f).arg(&dtw).arg(&dti).arg(&dtw8).arg(&dta).arg(&mut ty).launch(cfg(kd.grid, kd.block, kd.dyn_smem)))? };
                    let ty = s.memcpy_dtov(&ty)?;
                    ty[0] == f2bf(0.125) && ty[1..].iter().all(|&v| v == 0)
                };
                let flag = if topk < 2 || inter < 16 { "slot order not checked (one slot)" } else if order_ok { "slot dots reduced before the combine" } else { "SLOT PARTIALS MIXED BEFORE THE WARP REDUCE" };
                self.push_case(row_case, format!("BF16 fused, experts {gids:?}{tie}: act {ea:.1e}, out {ey:.1e}, {flag}, 3 launches{note}"), if order_ok && bad.is_none() && timed_ok { ea.max(ey) } else { f64::INFINITY }, us, ws as f64);
            }
            MoePath::Composed | MoePath::MixedFused => {
                use crate::{fp4, mx8};
                let names: &[&str] = if l.path == MoePath::Composed {
                    &["gemv_expert_gate_up", "gemv_expert_down", "gemv_shared_gate_up", "gemv_shared_down", "silu_mul", "moe_combine"]
                } else {
                    &["moe_mixed_gate_up", "moe_mixed_down"]
                };
                let found: Vec<_> = names.iter().map(|n| bound(self.g, self.e, n)).collect();
                if found.iter().any(|k| k.is_none()) { return Ok(()); }
                let k: Vec<_> = found.into_iter().map(|k| k.expect("checked")).collect();
                let row_case = log.case(names, "moe layer", if l.path == MoePath::Composed { "composed" } else { "F9 mixed" });
                let fp = |n: &str| self.p.gemv.iter().find(|g| g.linear == n).and_then(|g| g.fp4.clone()).expect("planned");
                let (f1, f2) = (fp("expert_gate_up"), fp("expert_down"));
                let mut frng = fp4::Rng(self.rng.next_u64() | 1);
                let o1 = fp4::Operands::random(&f1, 2 * inter, h, topk, &mut frng);
                let o2 = fp4::Operands::random(&f2, h, inter, topk, &mut frng);
                let mut mrng = fp4::Rng(self.rng.next_u64() | 1);
                let m1 = mx8::Operands::random(2 * inter, h, &mut mrng)?;
                let m2 = mx8::Operands::random(h, inter, &mut mrng)?;
                // Bytes one layer launch reads: the routed experts, the shared expert and the router.
                let ws = topk * (o1.n * o1.k * 9 / 16 + o2.n * o2.k * 9 / 16) + m1.w.len() + m1.s.len() + m2.w.len() + m2.s.len() + e * h * 2;
                let (sets, routers, dram) = rotation(ws)?;
                // Full-size expert buffers with the routed experts' packed bytes at their ids, in every
                // bench set.
                let place = |o: &fp4::Operands, f: &crate::plan::Fp4Gemv| -> Result<(cudarc::driver::CudaSlice<u8>, cudarc::driver::CudaSlice<u8>, cudarc::driver::CudaSlice<f32>)> {
                    let (w, sf) = o.packed()?;
                    let (cb, sb, gst) = (o.n * o.k / 2, o.n * o.k / 16, f.gscale_stride as usize);
                    let mut dw = s.alloc_zeros::<u8>(e * cb)?;
                    let mut dsf = s.alloc_zeros::<u8>(e * sb)?;
                    let mut dgs = s.alloc_zeros::<f32>(e * gst.max(1))?;
                    for (j, &ex) in sets.iter().flat_map(|set| set.iter().enumerate()) {
                        s.memcpy_htod(&w[j * cb..(j + 1) * cb], &mut dw.slice_mut(ex * cb..(ex + 1) * cb))?;
                        s.memcpy_htod(&sf[j * sb..(j + 1) * sb], &mut dsf.slice_mut(ex * sb..(ex + 1) * sb))?;
                        s.memcpy_htod(&o.gscale[j * gst..(j + 1) * gst], &mut dgs.slice_mut(ex * gst..(ex + 1) * gst))?;
                    }
                    Ok((dw, dsf, dgs))
                };
                let (w1, sf1, gs1) = place(&o1, &f1)?;
                let (w2, sf2, gs2) = place(&o2, &f2)?;
                let (mw1, ms1, mw2, ms2) = (s.memcpy_stod(&m1.w)?, s.memcpy_stod(&m1.s)?, s.memcpy_stod(&m2.w)?, s.memcpy_stod(&m2.s)?);
                // The shared expert's gate/up and down weights and scales for each further bench set
                // (set 0 uses mw1, ms1, mw2 and ms2).
                let extra = (1..sets.len()).map(|_| Ok([s.memcpy_stod(&m1.w)?, s.memcpy_stod(&m1.s)?, s.memcpy_stod(&m2.w)?, s.memcpy_stod(&m2.s)?])).collect::<Result<Vec<_>>>()?;
                let shared = |c: usize| if c == 0 { [&mw1, &ms1, &mw2, &ms2] } else { let x = &extra[c - 1]; [&x[0], &x[1], &x[2], &x[3]] };
                // The shared expert's gate, scaled so the sigmoid stays off its rails.
                let gate: Vec<u16> = self.rng.bf16(h).iter().map(|&v| f2bf(bf2f(v) / 32.0)).collect();
                let dgate = s.memcpy_stod(&gate)?;
                use cudarc::driver::CudaSlice;
                if l.path == MoePath::MixedFused {
                    let f = l.mixed.clone().expect("a MixedFused layer carries its F9 geometry");
                    struct Mixed { logits: CudaSlice<f32>, counter: CudaSlice<u32>, ids: CudaSlice<i32>, weights: CudaSlice<f32>, act: CudaSlice<u16>, sg: CudaSlice<f32>,
                        out: CudaSlice<u16>, part1: CudaSlice<u8>, cnt1: CudaSlice<u32>, part2: CudaSlice<u8>, cnt2: CudaSlice<u32> }
                    let words = |bytes: u64| (bytes as usize / 4).max(1);
                    let mut b = Mixed { logits, counter, ids, weights, act: s.alloc_zeros(slots * inter)?, sg: s.alloc_zeros(1)?, out: s.alloc_zeros(h)?,
                        part1: s.alloc_zeros((f.gu_workspace_bytes as usize).max(4))?, cnt1: s.alloc_zeros(words(f.gu_counter_bytes))?,
                        part2: s.alloc_zeros((f.dn_workspace_bytes as usize).max(4))?, cnt2: s.alloc_zeros(words(f.dn_counter_bytes))? };
                    // With these operands the shared expert's output is far larger than the routed
                    // experts', so a whole-tensor error would hide routed mistakes: activations are
                    // scored per slot group, and the output is also checked from a down launch whose
                    // shared gate is an explicit 0 (its own `sg` buffer), where it is the routed sum
                    // alone whatever x is.
                    type Routed<'a> = (&'a CudaSlice<u8>, &'a CudaSlice<u8>, &'a CudaSlice<f32>);
                    type Shared<'a> = (&'a CudaSlice<u8>, &'a CudaSlice<u8>);
                    let gate_up = |r: Routed, ids: &CudaSlice<i32>, x: &CudaSlice<u16>, sh: Shared, act: &mut CudaSlice<u16>, sg: &mut CudaSlice<f32>,
                                   part: &mut CudaSlice<u8>, cnt: &mut CudaSlice<u32>| -> Result<()> {
                        let ka = &k[0];
                        unsafe {
                            launched(log, &ka.1, |f| s.launch_builder(f).arg(r.0).arg(r.1).arg(r.2).arg(ids).arg(x).arg(sh.0).arg(sh.1).arg(&dgate).arg(&mut *act).arg(&mut *sg)
                                .arg(&mut *part).arg(&mut *cnt).launch(cfg(ka.0.grid, ka.0.block, ka.0.dyn_smem)))?;
                        }
                        Ok(())
                    };
                    let down = |r: Routed, ids: &CudaSlice<i32>, weights: &CudaSlice<f32>, act: &CudaSlice<u16>, sh: Shared, sg: &CudaSlice<f32>,
                                out: &mut CudaSlice<u16>, part: &mut CudaSlice<u8>, cnt: &mut CudaSlice<u32>| -> Result<()> {
                        let kb = &k[1];
                        unsafe {
                            launched(log, &kb.1, |f| s.launch_builder(f).arg(r.0).arg(r.1).arg(r.2).arg(ids).arg(weights).arg(act).arg(sh.0).arg(sh.1).arg(sg)
                                .arg(&mut *out).arg(&mut *part).arg(&mut *cnt).launch(cfg(kb.0.grid, kb.0.block, kb.0.dyn_smem)))?;
                        }
                        Ok(())
                    };
                    let layer = |b: &mut Mixed, c: usize| -> Result<()> {
                        let [a1, s1, a2, s2] = shared(c);
                        route(&routers[c], &mut b.logits, &mut b.counter, &mut b.ids, &mut b.weights)?;
                        gate_up((&w1, &sf1, &gs1), &b.ids, &dx, (a1, s1), &mut b.act, &mut b.sg, &mut b.part1, &mut b.cnt1)?;
                        down((&w2, &sf2, &gs2), &b.ids, &b.weights, &b.act, (a2, s2), &b.sg, &mut b.out, &mut b.part2, &mut b.cnt2)
                    };
                    // Every counter must be back at 0 after a launch: the last arrival of each tile
                    // (or tile pair) resets its own, so a skipped reset shows here and in the next launch.
                    let counters_clear = |b: &Mixed| -> Result<bool> {
                        Ok(s.memcpy_dtov(&b.cnt1)?.iter().chain(s.memcpy_dtov(&b.cnt2)?.iter()).all(|&c| c == 0))
                    };
                    // Sentinels (NaN) over every output the layer writes, the shared gate included:
                    // the down stage reads `sg` from its own buffer, so a set whose gate/up skipped
                    // the `sg` write would otherwise read the previous set's gate.
                    let seed = |b: &mut Mixed| -> Result<()> {
                        seed_route(&mut b.logits, &mut b.ids, &mut b.weights)?;
                        s.memcpy_htod(&vec![0xffffu16; slots * inter], &mut b.act)?;
                        s.memcpy_htod(&vec![0xffffu16; h], &mut b.out)?;
                        s.memcpy_htod(&[f32::from_bits(u32::MAX)], &mut b.sg)?;
                        Ok(())
                    };
                    // The outputs to compare bitwise: the activations, the output and the gate's bits.
                    let outputs = |b: &Mixed| -> Result<(Vec<u16>, Vec<u16>, u32)> { Ok((s.memcpy_dtov(&b.act)?, s.memcpy_dtov(&b.out)?, s.memcpy_dtov(&b.sg)?[0].to_bits())) };
                    layer(&mut b, 0)?;
                    let first = outputs(&b)?;
                    let (raw_act, raw_out, gsg) = (first.0.clone(), first.1.clone(), f32::from_bits(first.2) as f64);
                    let mut clear = counters_clear(&b)?;
                    // The repeat launch writes over sentinels (NaN): it must write every activation,
                    // output and the gate again, bitwise the same (every reduce sums in a fixed order).
                    seed(&mut b)?;
                    layer(&mut b, 0)?;
                    let repeat = outputs(&b)? == first && routed(&sets[0], &b.logits, &b.ids, &b.weights)?;
                    clear &= counters_clear(&b)?;
                    let (gact, gout) = (to_f64(&raw_act), raw_out.clone());
                    let local: Vec<u32> = (0..topk as u32).collect();
                    // Activations from f64 gate/up sums of x (the f32 sums are not rounded on the GPU).
                    let mut gu_ref = o1.reference(&f1, &local, &xf)?;
                    gu_ref.extend(m1.reference(&xf)?);
                    let act_ref: Vec<f64> = (0..slots).flat_map(|si| { let g = &gu_ref; (0..inter).map(move |rr| silu(g[si * 2 * inter + rr], g[si * 2 * inter + inter + rr])) }).collect();
                    // The output from f64 down rows of the GPU's activations.
                    let mut dn_ref = o2.reference(&f2, &local, &gact[..topk * inter])?;
                    dn_ref.extend(m2.reference(&gact[topk * inter..])?);
                    let gdot: f64 = xf.iter().zip(&gate).map(|(a, &b)| a * bf2f(b) as f64).sum();
                    let sig = moe::sigmoid(gdot);
                    let out_ref: Vec<f64> = (0..h).map(|hh| (0..topk).map(|si| gw[si] * dn_ref[si * h + hh]).sum::<f64>() + sig * dn_ref[topk * h + hh]).collect();
                    let (ra, sa) = (topk * inter, &to_f32(&raw_act));
                    let ea = max_err_scaled(&sa[..ra], &act_ref[..ra]).max(max_err_scaled(&sa[ra..], &act_ref[ra..]));
                    let (eo, es) = (max_err_scaled(&to_f32(&gout), &out_ref), (gsg - sig).abs() / sig.abs().max(1e-30));
                    // With --bench, the outputs are set to sentinels before timing, and the final timed
                    // launch's must be set 0's bitwise with every counter clear before anything is
                    // seeded again. Then (outside the timed region) each set runs once more over
                    // sentinels: its activations, output and gate must be set 0's bitwise (the same
                    // bytes and weights) and every counter clear, so a set that leaves an output or
                    // the gate unwritten cannot pass on an earlier set's values.
                    let (mut bad, mut us, mut note, mut timed_ok) = (None, None, String::new(), true);
                    // The PDL-chained timing: microseconds per layer, layers in the graph, whether the
                    // timed replay's final layer checked, and the every-layer replay's first failure: its
                    // run and the layer whose routing or outputs did not check (`np` for a counter).
                    let mut pdl: Option<(f64, u32, bool, Option<(&str, u32)>)> = None;
                    if self.o.bench {
                        let n = sets.len();
                        seed(&mut b)?;
                        // The final timed launch's own storage, swapped in (host side) just before it:
                        // the router's outputs, the activations, the gate and the output. The
                        // counters and split workspaces are shared state.
                        let (mut fl, mut fi, mut fw) = fresh_route()?;
                        let (mut fa, mut fo) = (s.memcpy_stod(&vec![0xffffu16; slots * inter])?, s.memcpy_stod(&vec![0xffffu16; h])?);
                        let mut fsg = s.memcpy_stod(&[f32::from_bits(u32::MAX)])?;
                        let t = time_us_rotated(&s, self.ev()?, timed_iters(n), |i| {
                            if i == last_timed(n) {
                                std::mem::swap(&mut b.logits, &mut fl);
                                std::mem::swap(&mut b.ids, &mut fi);
                                std::mem::swap(&mut b.weights, &mut fw);
                                std::mem::swap(&mut b.act, &mut fa);
                                std::mem::swap(&mut b.sg, &mut fsg);
                                std::mem::swap(&mut b.out, &mut fo);
                            }
                            layer(&mut b, i as usize % n)
                        })?;
                        note = rotated(n, ws, dram);
                        if dram { us = Some(t) } else { note += &format!(" {t:.1} us") }
                        timed_ok = routed(&sets[last_set(n)], &b.logits, &b.ids, &b.weights)? && outputs(&b)? == first && counters_clear(&b)? && s.memcpy_dtov(&b.counter)?[0] == 0;
                        note += &timed(n, timed_ok);
                        for (c, set) in sets.iter().enumerate() {
                            seed(&mut b)?;
                            layer(&mut b, c)?;
                            if !routed(set, &b.logits, &b.ids, &b.weights)? || outputs(&b)? != first || !counters_clear(&b)? || s.memcpy_dtov(&b.counter)?[0] != 0 {
                                bad = Some(c);
                                break;
                            }
                        }
                        note += &rerun(bad);
                        // The same layers PDL-chained, as the decode graph runs them: router, gate/up
                        // and down behind programmatic edges, so down's CTAs can prefetch while gate/up
                        // runs. Every layer shares the router's outputs (down reads `ids` before its
                        // wait), but the final layer writes its activations, gate and output to storage
                        // of its own, set to sentinels before each replay, so a final layer that skips a
                        // store cannot pass on an earlier layer's (identical) values. Its routing must be
                        // its set's and its outputs set 0's bitwise, with every counter clear.
                        if let (Some(fg), Some(fd)) = (self.e.func(&k[0].0.entry), self.e.func(&k[1].0.entry)) {
                            seed(&mut b)?;
                            let np = pdl_iters(n);
                            let sentinels = |act: &mut CudaSlice<u16>, sg: &mut CudaSlice<f32>, out: &mut CudaSlice<u16>| -> Result<()> {
                                s.memcpy_htod(&vec![0xffffu16; slots * inter], act)?;
                                s.memcpy_htod(&[f32::from_bits(u32::MAX)], sg)?;
                                s.memcpy_htod(&vec![0xffffu16; h], out)?;
                                s.synchronize()?;
                                Ok(())
                            };
                            let fin = std::cell::RefCell::new((s.alloc_zeros::<u16>(slots * inter)?, s.alloc_zeros::<f32>(1)?, s.alloc_zeros::<u16>(h)?));
                            { let f = &mut *fin.borrow_mut(); sentinels(&mut f.0, &mut f.1, &mut f.2)?; }
                            let t = time_us_pdl_reset(self.e, np, |i, ch| {
                                let c = i as usize % n;
                                let [a1, s1, a2, s2] = shared(c);
                                let (ka, kb) = (k[0].0, k[1].0);
                                let mut own = fin.borrow_mut();
                                let (act, sg, out) = if i + 1 == np { let f = &mut *own; (&mut f.0, &mut f.1, &mut f.2) } else { (&mut b.act, &mut b.sg, &mut b.out) };
                                unsafe {
                                    ch.launch(fr)?.arg(&routers[c]).arg(&dx).arg(&mut b.logits).arg(&mut b.counter).arg(&mut b.ids).arg(&mut b.weights)
                                        .launch(cfg(kr.grid, kr.block, kr.dyn_smem))?;
                                    ch.launch(fg)?.arg(&w1).arg(&sf1).arg(&gs1).arg(&b.ids).arg(&dx).arg(a1).arg(s1).arg(&dgate).arg(&mut *act).arg(&mut *sg)
                                        .arg(&mut b.part1).arg(&mut b.cnt1).launch(cfg(ka.grid, ka.block, ka.dyn_smem))?;
                                    ch.launch(fd)?.arg(&w2).arg(&sf2).arg(&gs2).arg(&b.ids).arg(&b.weights).arg(&*act).arg(a2).arg(s2).arg(&*sg)
                                        .arg(&mut *out).arg(&mut b.part2).arg(&mut b.cnt2).launch(cfg(kb.grid, kb.block, kb.dyn_smem))?;
                                }
                                Ok(())
                            }, || { let f = &mut *fin.borrow_mut(); sentinels(&mut f.0, &mut f.1, &mut f.2) })?;
                            let (fa, fsg, fo) = fin.into_inner();
                            let final_out = (s.memcpy_dtov(&fa)?, s.memcpy_dtov(&fo)?, s.memcpy_dtov(&fsg)?[0].to_bits());
                            let ok = routed(&sets[(np as usize - 1) % n], &b.logits, &b.ids, &b.weights)? && final_out == first && counters_clear(&b)? && s.memcpy_dtov(&b.counter)?[0] == 0;
                            // Then every layer, in a replay that is not timed: the same PDL-chained graph,
                            // but each layer writes everything it writes (its router's logits, ids and
                            // weights, and its activations, gate and output) to storage of its own, so no
                            // layer's outputs are overwritten before they are checked. The graph runs twice
                            // (`time_us_pdl_reset`; the time is not used):
                            //  1. over sentinels (NaN, ids -1), so a skipped store leaves a sentinel;
                            //  2. over poison, each layer's expected values with bit 0 flipped (ids a valid
                            //     but wrong expert), so a store skipped only when its destination already
                            //     holds a non-sentinel value leaves a wrong value as well.
                            // After each run every layer must be its set's routing and set 0's outputs
                            // bitwise, and every shared counter clear (checked before the next run can
                            // clear a counter the run left set). The scratch the timed replay reuses
                            // (`b.act`, `b.sg`, `b.out`) is not touched here.
                            type Own = (CudaSlice<f32>, CudaSlice<i32>, CudaSlice<f32>, CudaSlice<u16>, CudaSlice<f32>, CudaSlice<u16>);
                            let own: Vec<Own> = (0..np).map(|_| Ok((s.alloc_zeros::<f32>(e)?, s.alloc_zeros::<i32>(topk)?, s.alloc_zeros::<f32>(topk)?,
                                s.alloc_zeros::<u16>(slots * inter)?, s.alloc_zeros::<f32>(1)?, s.alloc_zeros::<u16>(h)?))).collect::<Result<_>>()?;
                            let own = std::cell::RefCell::new(own);
                            let set_of = |l: usize| &sets[l % n];
                            let fill = |own: &mut Vec<Own>, poison: bool| -> Result<()> {
                                let flip16 = |v: &[u16]| v.iter().map(|x| x ^ 1).collect::<Vec<u16>>();
                                let (pa, po, psg) = (flip16(&first.0), flip16(&first.1), [f32::from_bits(first.2 ^ 1)]);
                                let pw: Vec<f32> = gw_bits.iter().map(|w| f32::from_bits(w ^ 1)).collect();
                                for (l, (lg, id, wt, act, sg, out)) in own.iter_mut().enumerate() {
                                    if poison {
                                        let set = set_of(l);
                                        let pl: Vec<f32> = moe::swap_rows(&glogits, 1, &gids, set).iter().map(|v| f32::from_bits(v ^ 1)).collect();
                                        let pi: Vec<i32> = set.iter().map(|&x| ((x + 1) % e) as i32).collect();
                                        s.memcpy_htod(&pl, lg)?;
                                        s.memcpy_htod(&pi, id)?;
                                        s.memcpy_htod(&pw, wt)?;
                                        s.memcpy_htod(&pa, act)?;
                                        s.memcpy_htod(&psg, sg)?;
                                        s.memcpy_htod(&po, out)?;
                                    } else {
                                        seed_route(lg, id, wt)?;
                                        s.memcpy_htod(&vec![0xffffu16; slots * inter], act)?;
                                        s.memcpy_htod(&[f32::from_bits(u32::MAX)], sg)?;
                                        s.memcpy_htod(&vec![0xffffu16; h], out)?;
                                    }
                                }
                                s.synchronize()?;
                                Ok(())
                            };
                            // The launches and the checks between runs both reach `b` (its counters and
                            // split workspaces), so it is shared through a RefCell for this replay.
                            let bc = std::cell::RefCell::new(&mut b);
                            // The first layer whose routing or outputs are wrong, or `np` when a shared
                            // counter is not clear.
                            let check = |own: &Vec<Own>| -> Result<Option<u32>> {
                                for (l, (lg, id, wt, act, sg, out)) in own.iter().enumerate() {
                                    if !routed(set_of(l), lg, id, wt)? || (s.memcpy_dtov(act)?, s.memcpy_dtov(out)?, s.memcpy_dtov(sg)?[0].to_bits()) != first {
                                        return Ok(Some(l as u32));
                                    }
                                }
                                let b = bc.borrow();
                                Ok((!(counters_clear(&**b)? && s.memcpy_dtov(&b.counter)?[0] == 0)).then_some(np))
                            };
                            fill(&mut own.borrow_mut(), false)?;
                            let over_sentinels = std::cell::Cell::new(None);
                            time_us_pdl_reset(self.e, np, |i, ch| {
                                let c = i as usize % n;
                                let [a1, s1, a2, s2] = shared(c);
                                let (ka, kb) = (k[0].0, k[1].0);
                                let mut own = own.borrow_mut();
                                let (lg, id, wt, act, sg, out) = { let f = &mut own[i as usize]; (&mut f.0, &mut f.1, &mut f.2, &mut f.3, &mut f.4, &mut f.5) };
                                let mut bm = bc.borrow_mut();
                                let b = &mut **bm;
                                unsafe {
                                    ch.launch(fr)?.arg(&routers[c]).arg(&dx).arg(&mut *lg).arg(&mut b.counter).arg(&mut *id).arg(&mut *wt)
                                        .launch(cfg(kr.grid, kr.block, kr.dyn_smem))?;
                                    ch.launch(fg)?.arg(&w1).arg(&sf1).arg(&gs1).arg(&*id).arg(&dx).arg(a1).arg(s1).arg(&dgate).arg(&mut *act).arg(&mut *sg)
                                        .arg(&mut b.part1).arg(&mut b.cnt1).launch(cfg(ka.grid, ka.block, ka.dyn_smem))?;
                                    ch.launch(fd)?.arg(&w2).arg(&sf2).arg(&gs2).arg(&*id).arg(&*wt).arg(&*act).arg(a2).arg(s2).arg(&*sg)
                                        .arg(&mut *out).arg(&mut b.part2).arg(&mut b.cnt2).launch(cfg(kb.grid, kb.block, kb.dyn_smem))?;
                                }
                                Ok(())
                            }, || {
                                over_sentinels.set(check(&own.borrow())?);
                                fill(&mut own.borrow_mut(), true)
                            })?;
                            let over_poison = check(&own.borrow())?;
                            let every = over_sentinels.get().map(|l| ("over sentinels", l)).or(over_poison.map(|l| ("over poison", l)));
                            pdl = Some((t, np, ok, every));
                        }
                    }
                    // Routed only: the down launch alone over the same activations (raw_act, loaded here
                    // rather than left from whichever launch ran last), with sg = 0 in its own buffer,
                    // writing over sentinels (NaN) so a launch that leaves the output alone cannot pass
                    // on the earlier launch's values.
                    s.memcpy_htod(&raw_act, &mut b.act)?;
                    let sg_off = s.alloc_zeros::<f32>(1)?;
                    s.memcpy_htod(&vec![0xffffu16; h], &mut b.out)?;
                    down((&w2, &sf2, &gs2), &b.ids, &b.weights, &b.act, (&mw2, &ms2), &sg_off, &mut b.out, &mut b.part2, &mut b.cnt2)?;
                    let off_out = s.memcpy_dtov(&b.out)?;
                    let off_written = off_out.iter().all(|&v| v != 0xffff);
                    clear &= counters_clear(&b)?;
                    let routed_ref: Vec<f64> = (0..h).map(|hh| (0..topk).map(|si| gw[si] * dn_ref[si * h + hh]).sum::<f64>()).collect();
                    let er = max_err_scaled(&to_f32(&off_out), &routed_ref);
                    // Tails, against f64, from fixtures of one expert: every routed slot reads expert 0
                    // (ids all 0), and the host copies hold expert 0 alone (`Operands::expert`), so
                    // neither the device nor the host holds a second routed bank. x is 1 at K 0, 2^-23
                    // at K 1 and 2^50 at K 2, inside one 64-wide hidden tile; every other weight of the
                    // rows named here is 0.
                    //  - Gate/up, routed: expert 0's gate row 0 sums to -96 (code -6 at K 0, block scale
                    //    16, global scale 1) and its up row 0 to 2^20 (code +4, block scale 256, global
                    //    scale 1024), so each slot's act[s][0] must be bf16(silu(-96) x 2^20), about
                    //    -2.0e-34 (an f32 exp(96) makes it -0).
                    //  - Gate/up, shared: rows 0 and I likewise (E4M3 -6 at scale 2^4, 4 at 2^18); rows
                    //    1 and I + 1 sum to 2^-150 (1 at K 1, scale 2^-127) and 2^90 (1 at K 2, scale
                    //    2^40), rows 2 and I + 2 to 2^80 (1 at K 2, scale 2^30) and 2^-151 (0.5 at K 1,
                    //    scale 2^-127), each row's block 0 scale set for its one weight. act[TOPK][1] must be BF16 2^-61 and act[TOPK][2] 2^-71: an f32
                    //    gate or up makes either 0. The scale-2^-127 blocks take `mx8_dot`'s f64 path,
                    //    so the sums arrive exact.
                    //  - Down, gate 0.5: shared row 0 sums to 2^128 (E4M3 4 at scale 2^126, act 1), past
                    //    f32, and must give the finite BF16 2^127. Rows 1 and 2 sum to 1 + 2^-25 and
                    //    2 + 2^-24 (1 and 2 at K 0, scale 1; 1 at K 32, scales 2^-127 and 2^-126, act
                    //    2^102) against routed sums -0.5 and -1 (codes -0.5 and -1 at K 0 of expert 0,
                    //    routing weight 1, the other slots 0), and must give the residuals 2^-26 and
                    //    2^-25: an f32 shared row rounds both to 0. Every other row is 0.
                    //  - Down, gate 0: the same with an infinite shared activation at K 0, so every
                    //    shared row is inf or NaN: the output must be the routed sums alone.
                    let (want, silu_tail, shared_small, tout, zout) = {
                        // F9 tiles are 64 wide, so x has K 2 and the activation K 32 (the down rows'
                        // second scale block).
                        anyhow::ensure!(h >= 64 && inter >= 64, "the tail fixtures need K 2 of x and K 32 of the activation");
                        let one = |o: &fp4::Operands| -> Result<(CudaSlice<u8>, CudaSlice<u8>, CudaSlice<f32>)> {
                            let (w, sf) = o.packed()?;
                            Ok((s.memcpy_stod(&w)?, s.memcpy_stod(&sf)?, s.memcpy_stod(&o.gscale)?))
                        };
                        let mut t1 = o1.expert(&f1, 0);
                        for (row, code, scale) in [(0, 0x0fu8, 0x58u8), (inter, 0x06, 0x78)] {
                            t1.codes[row * (h / 2)..(row + 1) * (h / 2)].fill(0);
                            t1.codes[row * (h / 2)] = code;
                            t1.scales[row * (h / 16)] = scale;
                        }
                        t1.gscale[0] = 1.0;
                        t1.gscale[1] = 1024.0;
                        let mut tm1 = m1.clone();
                        let kb = h / 32;
                        for (row, k0, byte, scale) in [(0, 0, 0xccu8, 131u8), (inter, 0, 0x48, 145), (1, 1, 0x38, 0), (inter + 1, 2, 0x38, 167),
                                                        (2, 2, 0x38, 157), (inter + 2, 1, 0x30, 0)] {
                            tm1.w[row * h..(row + 1) * h].fill(0);
                            tm1.w[row * h + k0] = byte;
                            tm1.s[row * kb + k0 / 32] = scale;
                        }
                        let mut xt = vec![0u16; h];
                        (xt[0], xt[1], xt[2]) = (f2bf(1.0), f2bf(2f32.powi(-23)), f2bf(2f32.powi(50)));
                        let xtf = to_f64(&xt);
                        let tail_gu = t1.reference(&f1, &[0], &xtf)?;
                        let sh = tm1.reference(&xtf)?;
                        anyhow::ensure!(tail_gu[0] == -96.0 && tail_gu[inter] == 1048576.0 && sh[0] == -96.0 && sh[inter] == 1048576.0
                            && sh[1] == 2f64.powi(-150) && sh[inter + 1] == 2f64.powi(90) && sh[2] == 2f64.powi(80) && sh[inter + 2] == 2f64.powi(-151), "tail fixture sums");
                        let want = silu(-96.0, 1048576.0);
                        let (tw1, tsf1, tgs1) = one(&t1)?;
                        let ids0 = s.memcpy_stod(&vec![0i32; topk])?;
                        let (tmw1, tms1, dxt) = (s.memcpy_stod(&tm1.w)?, s.memcpy_stod(&tm1.s)?, s.memcpy_stod(&xt)?);
                        let (mut tact, mut tsg) = (s.alloc_zeros::<u16>(slots * inter)?, s.alloc_zeros::<f32>(1)?);
                        gate_up((&tw1, &tsf1, &tgs1), &ids0, &dxt, (&tmw1, &tms1), &mut tact, &mut tsg, &mut b.part1, &mut b.cnt1)?;
                        let tact = s.memcpy_dtov(&tact)?;
                        let silu_tail: Vec<f64> = (0..slots).map(|si| bf2f(tact[si * inter]) as f64).collect();
                        let shared_small = [(tact[topk * inter + 1], silu(sh[1], sh[inter + 1])), (tact[topk * inter + 2], silu(sh[2], sh[inter + 2]))];
                        // Down: one routed expert and the shared rows above.
                        let mut t2 = o2.expert(&f2, 0);
                        let (kh, ks) = (inter / 2, inter / 16);
                        t2.codes[..h * kh].fill(0);
                        for (row, code) in [(1, 0x09u8), (2, 0x0a)] {
                            t2.codes[row * kh] = code;
                            t2.scales[row * ks] = 0x38;
                        }
                        t2.gscale.fill(1.0);
                        let mut tm2 = m2.clone();
                        let kb = inter / 32;
                        tm2.w.fill(0);
                        for (row, k0, byte, scale) in [(0, 0, 0x48u8, 253u8), (1, 0, 0x38, 127), (1, 32, 0x38, 0), (2, 0, 0x40, 127), (2, 32, 0x38, 1)] {
                            tm2.w[row * inter + k0] = byte;
                            tm2.s[row * kb + k0 / 32] = scale;
                        }
                        let mut ta = vec![0u16; slots * inter];
                        (ta[0], ta[topk * inter], ta[topk * inter + 32]) = (f2bf(1.0), f2bf(1.0), f2bf(2f32.powi(102)));
                        let taf = to_f64(&ta);
                        let routed = t2.reference(&f2, &[0], &taf[..inter])?;
                        let shd = tm2.reference(&taf[topk * inter..])?;
                        anyhow::ensure!(routed[..3] == [0.0, -0.5, -1.0] && routed[3..].iter().all(|&v| v == 0.0)
                            && shd[..3] == [2f64.powi(128), 1.0 + 2f64.powi(-25), 2.0 + 2f64.powi(-24)] && shd[3..].iter().all(|&v| v == 0.0), "tail fixture rows");
                        let (tw2, tsf2, tgs2) = one(&t2)?;
                        let mut w0 = vec![0f32; topk];
                        w0[0] = 1.0;
                        let (tmw2, tms2, dta, half, dw0) = (s.memcpy_stod(&tm2.w)?, s.memcpy_stod(&tm2.s)?, s.memcpy_stod(&ta)?, s.memcpy_stod(&[0.5f32])?, s.memcpy_stod(&w0)?);
                        let mut tout = s.memcpy_stod(&vec![0xffffu16; h])?;
                        down((&tw2, &tsf2, &tgs2), &ids0, &dw0, &dta, (&tmw2, &tms2), &half, &mut tout, &mut b.part2, &mut b.cnt2)?;
                        let tout = s.memcpy_dtov(&tout)?;
                        ta[topk * inter] = 0x7f80;
                        let dza = s.memcpy_stod(&ta)?;
                        let mut zout = s.memcpy_stod(&vec![0xffffu16; h])?;
                        down((&tw2, &tsf2, &tgs2), &ids0, &dw0, &dza, (&tmw2, &tms2), &sg_off, &mut zout, &mut b.part2, &mut b.cnt2)?;
                        let zout = s.memcpy_dtov(&zout)?;
                        clear &= counters_clear(&b)?;
                        (want, silu_tail, shared_small, tout, zout)
                    };
                    let silu_ok = silu_tail.iter().all(|&v| v != 0.0 && ((v - want) / want).abs() <= 1.0 / 256.0);
                    let small_ok = shared_small.iter().all(|&(g, w)| g == f2bf(w as f32));
                    let range_ok = tout[0] == 0x7f00;
                    let cancel_ok = tout[1] == f2bf(2f32.powi(-26)) && tout[2] == f2bf(2f32.powi(-25)) && tout[3..].iter().all(|&v| v & 0x7fff == 0);
                    let zero_ok = zout[..3] == [0, f2bf(-0.5), f2bf(-1.0)] && zout[3..].iter().all(|&v| v == 0);
                    let tails = silu_ok && small_ok && range_ok && cancel_ok && zero_ok;
                    // The slot furthest from f64, for the report.
                    let silu_worst = silu_tail.iter().copied().max_by(|a, b| (a - want).abs().total_cmp(&(b - want).abs())).unwrap_or(f64::NAN);
                    let ok = repeat && clear && timed_ok && bad.is_none() && off_written && tails;
                    let flags = if !repeat { "REPEAT LAUNCH DIFFERS" } else if !clear { "COUNTER NOT RESET" } else if !timed_ok { "TIMED OUTPUT WRONG" } else if bad.is_some() { "BENCH SET WRONG" }
                        else if !off_written { "ROUTED-ONLY OUTPUT NOT WRITTEN" } else if !silu_ok { "SILU TAIL LOST" } else if !small_ok { "SHARED SILU OPERAND NARROWED" }
                        else if !range_ok { "SHARED ROW RANGE LOST" } else if !cancel_ok { "SHARED ROW PRECISION LOST" } else if !zero_ok { "ZERO GATE READ THE SHARED ROW" }
                        else { "repeat bitwise, counters reset" };
                    self.push_case(row_case, format!("F9 mixed, experts {gids:?}{tie}: act {ea:.1e} (routed and shared each), out {eo:.1e}, routed-only out {er:.1e}, gate {gsg:.3} ({es:.1e}), \
                        tails silu(-96) x 2^20 {:.3e} (f64 {want:.3e}), shared silu {:e} {:e}, 0.5 x 2^128 -> {:e}, residuals {:e} {:e}, gate 0 x inf -> {:e} {:e}, {flags}, 3 launches \
                        (gate/up {} + {} CTAs, {} splits; down {} + {} CTAs, {} splits){note}", silu_worst, bf2f(shared_small[0].0), bf2f(shared_small[1].0), bf2f(tout[0]), bf2f(tout[1]), bf2f(tout[2]),
                        bf2f(zout[1]), bf2f(zout[2]), f.gu_routed_ctas, f.gu_shared_ctas, f.gu_splits, f.dn_routed_ctas, f.dn_shared_ctas, f.dn_splits),
                        if ok { ea.max(eo).max(es).max(er) } else { f64::INFINITY }, us, ws as f64);
                    if let Some((t, np, timed_ok, every)) = pdl {
                        // The row above's error when it, the timed replay's final layer and every layer of
                        // the every-layer replay check, so this row fails whenever any does.
                        let err = if ok && timed_ok && every.is_none() { ea.max(eo).max(es).max(er) } else { f64::INFINITY };
                        let flag = match (timed_ok, every) {
                            (false, _) => "CHAINED OUTPUT WRONG (timed replay, final layer)".to_string(),
                            (true, None) => "timed: final layer routed and bitwise in its own storage; every layer in its own storage over sentinels, then over poison: routed and bitwise; counters clear".to_string(),
                            (true, Some((run, l))) if l == np => format!("CHAINED COUNTERS NOT CLEAR (every-layer replay {run})"),
                            (true, Some((run, l))) => format!("CHAINED LAYER {l} OF {np} WRONG (every-layer replay {run})"),
                        };
                        self.push_covering("moe layer pdl", &["moe_router", "moe_mixed_gate_up", "moe_mixed_down"],
                            format!("the same layers, PDL-chained graph of {np} layers ({} launches), {flag}{}", 3 * np, if dram { "" } else { "; expert sets fit L2, timing not comparable" }),
                            err, dram.then_some(t), ws as f64);
                    }
                    return Ok(());
                }
                struct Bufs { logits: CudaSlice<f32>, counter: CudaSlice<u32>, ids: CudaSlice<i32>, weights: CudaSlice<f32>, gu: CudaSlice<u16>, act: CudaSlice<u16>,
                    dn: CudaSlice<u16>, out: CudaSlice<u16>, part1: CudaSlice<u8>, cnt1: CudaSlice<u8>, part2: CudaSlice<u8>, cnt2: CudaSlice<u8> }
                let mut b = Bufs { logits, counter, ids, weights, gu: s.alloc_zeros(slots * 2 * inter)?, act: s.alloc_zeros(slots * inter)?, dn: s.alloc_zeros(slots * h)?,
                    out: s.alloc_zeros(h)?, part1: s.alloc_zeros((f1.workspace_bytes as usize).max(4))?, cnt1: s.alloc_zeros((f1.counter_bytes as usize).max(4))?,
                    part2: s.alloc_zeros((f2.workspace_bytes as usize).max(4))?, cnt2: s.alloc_zeros((f2.counter_bytes as usize).max(4))? };
                let layer = |b: &mut Bufs, c: usize| -> Result<()> {
                    let [mw1, ms1, mw2, ms2] = shared(c);
                    route(&routers[c], &mut b.logits, &mut b.counter, &mut b.ids, &mut b.weights)?;
                    let (kg, kd, ksg, ksd, ks, kc) = (&k[0], &k[1], &k[2], &k[3], &k[4], &k[5]);
                    unsafe {
                        launched(log, &kg.1, |f| s.launch_builder(f).arg(&w1).arg(&sf1).arg(&gs1).arg(&b.ids).arg(&dx).arg(&mut b.gu).arg(&mut b.part1).arg(&mut b.cnt1)
                            .launch(cfg(kg.0.grid, kg.0.block, kg.0.dyn_smem)))?;
                        {
                            let mut shared_gu = b.gu.slice_mut(topk * 2 * inter..);
                            launched(log, &ksg.1, |f| s.launch_builder(f).arg(mw1).arg(ms1).arg(&dx).arg(&mut shared_gu).launch(cfg(ksg.0.grid, ksg.0.block, ksg.0.dyn_smem)))?;
                        }
                        launched(log, &ks.1, |f| s.launch_builder(f).arg(&b.gu).arg(&mut b.act).launch(cfg(ks.0.grid, ks.0.block, 0)))?;
                        launched(log, &kd.1, |f| s.launch_builder(f).arg(&w2).arg(&sf2).arg(&gs2).arg(&b.ids).arg(&b.act).arg(&mut b.dn).arg(&mut b.part2).arg(&mut b.cnt2)
                            .launch(cfg(kd.0.grid, kd.0.block, kd.0.dyn_smem)))?;
                        {
                            let shared_act = b.act.slice(topk * inter..);
                            let mut shared_dn = b.dn.slice_mut(topk * h..);
                            launched(log, &ksd.1, |f| s.launch_builder(f).arg(mw2).arg(ms2).arg(&shared_act).arg(&mut shared_dn).launch(cfg(ksd.0.grid, ksd.0.block, ksd.0.dyn_smem)))?;
                        }
                        launched(log, &kc.1, |f| s.launch_builder(f).arg(&b.dn).arg(&b.weights).arg(&dx).arg(&dgate).arg(&mut b.out).launch(cfg(kc.0.grid, kc.0.block, 0)))?;
                    }
                    Ok(())
                };
                layer(&mut b, 0)?;
                let raw = [s.memcpy_dtov(&b.gu)?, s.memcpy_dtov(&b.act)?, s.memcpy_dtov(&b.dn)?, s.memcpy_dtov(&b.out)?];
                let (ggu, gact, gdn, gout) = (to_f64(&raw[0]), to_f64(&raw[1]), to_f64(&raw[2]), raw[3].clone());
                let local: Vec<u32> = (0..topk as u32).collect();
                let mut gu_ref = o1.reference(&f1, &local, &xf)?;
                gu_ref.extend(m1.reference(&xf)?);
                let act_ref: Vec<f64> = (0..slots).flat_map(|si| { let g = &ggu; (0..inter).map(move |rr| silu(g[si * 2 * inter + rr], g[si * 2 * inter + inter + rr])) }).collect();
                let mut dn_ref = o2.reference(&f2, &local, &gact[..topk * inter])?;
                dn_ref.extend(m2.reference(&gact[topk * inter..])?);
                let gdot: f64 = xf.iter().zip(&gate).map(|(a, &b)| a * bf2f(b) as f64).sum();
                let sig = moe::sigmoid(gdot);
                let out_ref: Vec<f64> = (0..h).map(|hh| (0..topk).map(|si| gw[si] * gdn[si * h + hh]).sum::<f64>() + sig * gdn[topk * h + hh]).collect();
                let f32v = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
                let (eg, ea, ed, eo) = (max_err_scaled(&f32v(&ggu), &gu_ref), max_err_scaled(&f32v(&gact), &act_ref), max_err_scaled(&f32v(&gdn), &dn_ref), max_err_scaled(&to_f32(&gout), &out_ref));
                let (mut us, mut note, mut bad, mut timed_ok) = (None, String::new(), None, true);
                if self.o.bench {
                    let n = sets.len();
                    let seed = |b: &mut Bufs| -> Result<()> {
                        seed_route(&mut b.logits, &mut b.ids, &mut b.weights)?;
                        for v in [&mut b.gu, &mut b.act, &mut b.dn, &mut b.out] { let n = v.len(); s.memcpy_htod(&vec![0xffffu16; n], v)?; }
                        Ok(())
                    };
                    // Set c's routing, every stage's output set 0's bitwise, and the router's and the
                    // split-K counters back at 0.
                    let matches = |b: &Bufs, c: usize| -> Result<bool> {
                        let got = [s.memcpy_dtov(&b.gu)?, s.memcpy_dtov(&b.act)?, s.memcpy_dtov(&b.dn)?, s.memcpy_dtov(&b.out)?];
                        let zero = s.memcpy_dtov(&b.cnt1)?.iter().chain(&s.memcpy_dtov(&b.cnt2)?).all(|&v| v == 0) && s.memcpy_dtov(&b.counter)?[0] == 0;
                        Ok(routed(&sets[c], &b.logits, &b.ids, &b.weights)? && got == raw && zero)
                    };
                    seed(&mut b)?;
                    // The final timed launch's own storage, swapped in (host side) just before it:
                    // the router's outputs and every stage's output. The counters and split
                    // workspaces are shared state.
                    let (mut fl, mut fi, mut fw) = fresh_route()?;
                    let fresh = |len: usize| s.memcpy_stod(&vec![0xffffu16; len]);
                    let (mut fgu, mut fa, mut fdn, mut fo) = (fresh(b.gu.len())?, fresh(b.act.len())?, fresh(b.dn.len())?, fresh(b.out.len())?);
                    let t = time_us_rotated(&s, self.ev()?, timed_iters(n), |i| {
                        if i == last_timed(n) {
                            std::mem::swap(&mut b.logits, &mut fl);
                            std::mem::swap(&mut b.ids, &mut fi);
                            std::mem::swap(&mut b.weights, &mut fw);
                            std::mem::swap(&mut b.gu, &mut fgu);
                            std::mem::swap(&mut b.act, &mut fa);
                            std::mem::swap(&mut b.dn, &mut fdn);
                            std::mem::swap(&mut b.out, &mut fo);
                        }
                        layer(&mut b, i as usize % n)
                    })?;
                    note = rotated(n, ws, dram);
                    if dram { us = Some(t) } else { note += &format!(" {t:.1} us") }
                    // The final timed launch's outputs, before any rerun seeds a buffer.
                    timed_ok = matches(&b, last_set(n))?;
                    note += &timed(n, timed_ok);
                    // Each set once more over sentinels.
                    for c in 0..n {
                        seed(&mut b)?;
                        layer(&mut b, c)?;
                        if !matches(&b, c)? { bad = Some(c); break; }
                    }
                    note += &rerun(bad);
                }
                self.push_case(row_case, format!("composed, experts {gids:?}{tie}: gate/up {eg:.1e}, act {ea:.1e}, down {ed:.1e}, out {eo:.1e} (gate {sig:.2}), 7 launches{note}"),
                    if bad.is_none() && timed_ok { eg.max(ea).max(ed).max(eo) } else { f64::INFINITY }, us, ws as f64);
            }
        }
        Ok(())
    }

    /// The 12-bit GEMV of a packed linear (gpu-verification "The 12-bit GEMV is checked bitwise
    /// against the BF16 GEMV"). Random BF16 weights with planted escapes (`bf12::plant_escapes`: a
    /// zero in the first column and a subnormal in the last of the first and last rows, and row 1
    /// at the per-row limit of zeros, negative zeros and subnormals, or at what the escape table
    /// of a very small matrix has room for) are packed by the loader's packer and run through
    /// the kernel; the BF16 GEMV of the same launch shape, compiled in an engine of its own since
    /// this plan's source has none, runs on the unpacked weights. The row passes only if every
    /// output has the BF16 GEMV's bits, the outputs are within tolerance of the f64 reference,
    /// one row's base moved by one in the row table changes that row's output and no other, and
    /// so does the flipped sign of the last normal-valued escape of the row at the limit.
    /// With `--bench`, both kernels are timed in this run on these same weights, each on its own
    /// bytes; a matrix under 3 x L2 rotates through copies of them, and the outputs of the last
    /// timed launches must still be the checked ones.
    fn bf12_gemv(&mut self, entry: &str, gp: &crate::plan::GemvPlan, k: &KernelEntry, f: &CudaFunction) -> Result<()> {
        use crate::bf12;
        let s = self.e.stream().clone();
        let (n, kk) = (gp.n as usize, gp.k as usize);
        let mut w = self.rng.bf16(n * kk);
        let mut x = self.rng.bf16(kk);
        let planted = bf12::plant_escapes(&mut w, n, kk);
        let packed = bf12::pack(entry, &w, n, kk)?;
        // The limit row's last normal-valued escape (2^10 or more by construction), and an
        // activation of at least 0.5 at its column, so its value shows in the row's output.
        let last_escape = planted.limit_row.and_then(|row| {
            let first = packed.table[2 * row] as usize;
            let at = packed.row(row).1.iter().rposition(|e| (e >> 7) & 0xff >= 137)?;
            Some((row, first + at))
        });
        if let Some((_, at)) = last_escape {
            let col = (packed.escapes[at] >> 16) as usize;
            x[col] = (x[col] & 0x807f) | (126 << 7);
        }
        anyhow::ensure!(planted.limit_row.is_none_or(|r| packed.row(r).1.len() == planted.limit),
            "the planted row holds {} escapes, not the {} planted", packed.row(1).1.len(), planted.limit);
        anyhow::ensure!(packed.escape_count() > 0 || bf12::escape_slots(n, kk) == 0, "the planted escapes are missing");
        let launch_cfg = cfg(k.grid, k.block, k.dyn_smem);
        let (dp, dt, de, dx) = (s.memcpy_stod(&packed.rows)?, s.memcpy_stod(&packed.table)?, s.memcpy_stod(&packed.escapes)?, s.memcpy_stod(&x)?);
        let mut dy = s.alloc_zeros::<u16>(n)?;
        unsafe { s.launch_builder(f).arg(&dp).arg(&dt).arg(&de).arg(&dx).arg(&mut dy).launch(launch_cfg)? };
        let got = s.memcpy_dtov(&dy)?;
        // One row's base off by one: that row's output must change, and no other row's.
        let probe = bf12::probe_row(n, &planted);
        let mut wrong = packed.table.clone();
        let base = &mut wrong[2 * probe + 1];
        *base = if *base >> 23 < 200 { *base + (1 << 23) } else { *base - (1 << 23) };
        let dwrong = s.memcpy_stod(&wrong)?;
        let mut dbad = s.alloc_zeros::<u16>(n)?;
        unsafe { s.launch_builder(f).arg(&dp).arg(&dwrong).arg(&de).arg(&dx).arg(&mut dbad).launch(launch_cfg)? };
        let bad = s.memcpy_dtov(&dbad)?;
        drop((dwrong, dbad));
        // That escape's sign flipped in the escape table: its row's output must change, and no other's.
        let bad_escape = match last_escape {
            Some((row, at)) => {
                let mut wrong = packed.escapes.clone();
                wrong[at] ^= 0x8000;
                let dwrong = s.memcpy_stod(&wrong)?;
                let mut dbad = s.alloc_zeros::<u16>(n)?;
                unsafe { s.launch_builder(f).arg(&dp).arg(&dt).arg(&dwrong).arg(&dx).arg(&mut dbad).launch(launch_cfg)? };
                Some((row, s.memcpy_dtov(&dbad)?))
            }
            None => None,
        };
        // The BF16 GEMV at this plan's launch shape, on the weights before packing.
        let mut other = self.p.clone();
        other.gemv.iter_mut().find(|g| g.linear == gp.linear).context("the packed linear's plan")?.bf12 = false;
        let og = crate::codegen::generate(&other);
        let ok = og.kernels.iter().find(|k| k.entry == entry && k.status == "generated" && k.args == ["W", "x", "y"])
            .with_context(|| format!("the plan without 12-bit storage generates no BF16 GEMV for {entry}"))?;
        anyhow::ensure!((ok.grid, ok.block, ok.dyn_smem) == (k.grid, k.block, k.dyn_smem), "the BF16 GEMV of {entry} has another launch shape");
        let oe = Engine::load(&og, &self.o.cuda_include).context("compiling the BF16 GEMV of the same shape")?;
        let (os, of) = (oe.stream().clone(), oe.func(entry).context("the BF16 GEMV is loaded")?);
        let (ow, ox) = (os.memcpy_stod(&w)?, os.memcpy_stod(&x)?);
        let mut oy = os.alloc_zeros::<u16>(n)?;
        unsafe { os.launch_builder(of).arg(&ow).arg(&ox).arg(&mut oy).launch(launch_cfg)? };
        let want = os.memcpy_dtov(&oy)?;
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        let only = |bad: &[u16], row: usize| bad[row] != want[row] && bad.iter().zip(&want).enumerate().all(|(r, (a, b))| r == row || a == b);
        let caught = only(&bad, probe);
        let escape_caught = bad_escape.as_ref().map(|(row, bad)| only(bad, *row));
        let xf: Vec<f64> = x.iter().map(|&v| bf2f(v) as f64).collect();
        let mut r = vec![0f64; n];
        let chunk = n.div_ceil(16);
        std::thread::scope(|sc| {
            for (ci, out) in r.chunks_mut(chunk).enumerate() {
                let (w, xf) = (&w, &xf);
                sc.spawn(move || {
                    for (j, o) in out.iter_mut().enumerate() {
                        let row = (ci * chunk + j) * kk;
                        *o = (0..kk).map(|c| bf2f(w[row + c]) as f64 * xf[c]).sum();
                    }
                });
            }
        });
        let err = max_err(&to_f32(&got), &r);
        let (bytes12, bytes16) = (bf12::decode_bytes(n, kk) as usize, n * kk * 2);
        let mut bench_ok = true;
        let mut timing = String::new();
        let us = if self.o.bench {
            // Each kernel on its own bytes, both on the weights checked above. A matrix under
            // 3 x L2 rotates through copies of them (its rows in each kernel's form; the 12-bit
            // copies share the one row table and escape table), so no copy stays in L2.
            let l2 = self.p.target.l2_bytes as usize;
            let copies = |bytes: usize| if bytes < 3 * l2 { (3 * l2).div_ceil(bytes) } else { 1 };
            let (c16, c12) = (copies(bytes16), copies(packed.rows.len()));
            let big16 = if c16 > 1 { Some(os.memcpy_stod(&w.repeat(c16))?) } else { None };
            let us16 = time_us_rotated(&os, self.ev()?, 30.max(c16 as u32), |i| {
                let off = (i as usize % c16) * n * kk;
                let v = big16.as_ref().unwrap_or(&ow).slice(off..off + n * kk);
                unsafe { os.launch_builder(of).arg(&v).arg(&ox).arg(&mut oy).launch(launch_cfg)? };
                Ok(())
            })?;
            drop(big16);
            let big12 = if c12 > 1 { Some(s.memcpy_stod(&packed.rows.repeat(c12))?) } else { None };
            let us12 = time_us_rotated(&s, self.ev()?, 30.max(c12 as u32), |i| {
                let off = (i as usize % c12) * packed.rows.len();
                let v = big12.as_ref().unwrap_or(&dp).slice(off..off + packed.rows.len());
                unsafe { s.launch_builder(f).arg(&v).arg(&dt).arg(&de).arg(&dx).arg(&mut dy).launch(launch_cfg)? };
                Ok(())
            })?;
            // The last timed launch of each kernel wrote these: the timed copies are the checked weights.
            bench_ok = s.memcpy_dtov(&dy)? == got && os.memcpy_dtov(&oy)? == want;
            timing = format!("; BF16 GEMV of this shape {us16:.1} us, {:.0} GB/s on {:.1} MB, time ratio {:.3}", bytes16 as f64 / (us16 * 1e3), bytes16 as f64 / 1e6, us12 / us16);
            Some(us12)
        } else { None };
        drop(w);
        drop(oe);
        let bitwise = if differ == 0 { "every output has the BF16 GEMV's bits".to_string() } else { format!("{differ} OF {n} OUTPUTS DIFFER FROM THE BF16 GEMV") };
        let case = format!("N {n} K {kk}, rpw {}, 12-bit rows with {} escapes ({} in one row), {bitwise}, a wrong base is {}{timing}",
            gp.rows_per_warp, packed.escape_count(), (0..n).map(|r| packed.row(r).1.len()).max().unwrap_or(0), if caught { "caught" } else { "NOT CAUGHT" });
        let case = match escape_caught {
            Some(true) => format!("{case}, a wrong last escape of the full row is caught"),
            Some(false) => format!("{case}, A WRONG LAST ESCAPE OF THE FULL ROW IS NOT CAUGHT"),
            None => format!("{case}, no normal-valued escape fits this matrix"),
        };
        let caught = caught && escape_caught != Some(false);
        let case = if bench_ok { case } else { format!("{case}; THE TIMED COPIES GAVE OTHER OUTPUTS") };
        self.push(entry, case, if differ == 0 && caught && bench_ok { err } else { f64::INFINITY }, us, bytes12 as f64);
        Ok(())
    }

    fn gemvs(&mut self) -> Result<()> {
        let s = self.e.stream().clone();
        let l2 = self.p.target.l2_bytes as usize;
        for gp in self.p.decode_gemvs().cloned().collect::<Vec<_>>() {
            let entry = format!("gemv_{}", gp.linear);
            let Some((k, f)) = kernel(self.g, self.e, &entry) else { continue };
            if let Some(fp) = &gp.fp4 {
                self.fp4_gemv(&entry, &gp, fp, k, f)?;
                continue;
            }
            if gp.mxfp8 {
                self.mx8_gemv(&entry, &gp, k, f)?;
                if let Some(d) = self.p.gdn.clone().filter(|_| gp.linear == "gdn_in_proj") {
                    self.gdn_conv(&entry, &gp, &d, k, f)?;
                }
                continue;
            }
            if let Some(hc) = &gp.hc {
                self.hc_gemv(&entry, &gp, hc, k, f)?;
                continue;
            }
            if gp.bf12 {
                self.bf12_gemv(&entry, &gp, k, f)?;
                continue;
            }
            let (n, kk) = (gp.n as usize, gp.k as usize);
            let w = self.rng.bf16(n * kk);
            let x = self.rng.bf16(kk);
            let (dw, dx) = (s.memcpy_stod(&w)?, s.memcpy_stod(&x)?);
            let mut dy = s.alloc_zeros::<u16>(n)?;
            unsafe { s.launch_builder(f).arg(&dw).arg(&dx).arg(&mut dy).launch(cfg(k.grid, k.block, k.dyn_smem))? };
            let got = to_f32(&s.memcpy_dtov(&dy)?);
            let xf: Vec<f64> = x.iter().map(|&v| bf2f(v) as f64).collect();
            let mut r = vec![0f64; n];
            let chunk = n.div_ceil(16);
            std::thread::scope(|sc| {
                for (ci, out) in r.chunks_mut(chunk).enumerate() {
                    let (w, xf) = (&w, &xf);
                    sc.spawn(move || {
                        for (j, o) in out.iter_mut().enumerate() {
                            let row = (ci * chunk + j) * kk;
                            *o = (0..kk).map(|c| bf2f(w[row + c]) as f64 * xf[c]).sum();
                        }
                    });
                }
            });
            drop(w);
            drop(dw);
            let err = max_err(&got, &r);
            let bytes = n * kk * 2;
            let us = if self.o.bench {
                // Rotate through enough copies that the weights cannot stay resident in the 24 MB L2.
                let copies = if bytes < 3 * l2 { (3 * l2).div_ceil(bytes) } else { 1 };
                let big = s.alloc_zeros::<u16>(copies * n * kk)?;
                Some(time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                    let off = (i as usize % copies) * n * kk;
                    let v = big.slice(off..off + n * kk);
                    unsafe { s.launch_builder(f).arg(&v).arg(&dx).arg(&mut dy).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                    Ok(())
                })?)
            } else { None };
            self.push(&entry, format!("N {n} K {kk}, rpw {}", gp.rows_per_warp), err, us, bytes as f64);
        }
        if self.o.bench {
            self.hc_mixer_time()?;
        }
        Ok(())
    }
}

impl Ctx<'_> {
    /// The width variants of the HyperConnection kernels (design D2). Each token gets its own
    /// state, block output and injection logits (down) or down outputs and normalized streams
    /// (up). Every token's outputs, the combined state and normalized streams included, must have
    /// the bits of the M = 1 kernel run on that token alone, with distinct tokens and with every
    /// token equal to token 0, the down kernels with and without a pending combine; and be within
    /// tolerance of the f64 `GatedResidual` reference. With `--bench`, each is timed over rotated
    /// weight copies beside the M = 1 kernel's GB/s from this run.
    fn hc_widths(&mut self) -> Result<()> {
        use crate::hc::{bf2f as hbf, f2bf, Operands};
        let s = self.e.stream().clone();
        let eps = self.p.model.rms_eps;
        let ys = crate::codegen::hc_down_stride(self.p) as usize;
        let null = 0u64;
        // `hc_down_pre_m<M>`'s row, by width: both downs launch it, each on its own inputs, so its row
        // is reported after both, with the failures and the worst error of either.
        let mut pre_rows = std::collections::BTreeMap::<u32, HcPreRow>::new();
        // The target's widths, then the MTP layer's mixers' (`gemv_mtp_hc_*_m<M>`).
        for wp in self.p.decode_gemv_widths().cloned().collect::<Vec<_>>() {
            let Some(hc) = wp.hc.clone() else { continue };
            let base = format!("gemv_{}", wp.linear);
            let entry = format!("{base}_m{}", wp.rows);
            let (Some((k1, f1)), Some((k, f))) = (kernel(self.g, self.e, &base), kernel(self.g, self.e, &entry)) else { continue };
            // A width down is two launches: the kernel that combines and normalizes, then the rows.
            let pre = if hc.kind == "down" {
                let name = crate::codegen::hc_down_pre_entry(wp.rows);
                Some(kernel(self.g, self.e, &name).with_context(|| format!("{entry} needs {name}, which was not generated"))?)
            } else { None };
            let (sn, h, l, inj) = (hc.streams as usize, hc.hidden as usize, hc.lowrank as usize, hc.inject as usize);
            let (r, n, m) = (sn * h, wp.n as usize, wp.rows as usize);
            let mut rng = crate::fp4::Rng(self.rng.next_u64() | 1);
            let mut ops = Operands::random(sn, h, l, inj, &mut rng)?;
            let packed = if hc.kind == "down" && wp.bf12 { Some(WidthPacked::plant(&mut ops, &entry, l, inj, r, sn)?) } else { None };
            let mut tokens = vec![ops.clone()];
            for _ in 1..m {
                let x = Operands::random(sn, h, l, inj, &mut rng)?;
                let mut o = ops.clone();
                (o.state, o.block, o.injection) = (x.state, x.block, x.injection);
                tokens.push(o);
            }
            // Every token's state is 4 at the large escapes' columns, so each escape shows in its row.
            if let Some(p) = &packed {
                for o in &mut tokens {
                    for &col in &p.cols {
                        o.state[col] = f2bf(4.0);
                    }
                }
            }
            let to_f64 = |v: &[u16]| v.iter().map(|&x| hbf(x)).collect::<Vec<f64>>();
            // Lays each token's `part` out at `stride` in one buffer of `m` tokens.
            let strided = |part: &dyn Fn(&Operands) -> Vec<u16>, toks: &[Operands], stride: usize| -> Vec<u16> {
                let mut v = vec![0u16; toks.len() * stride];
                for (t, o) in toks.iter().enumerate() {
                    let x = part(o);
                    v[t * stride..t * stride + x.len()].copy_from_slice(&x);
                }
                v
            };
            // Each token's worst error against f64, over both combine modes and every output.
            let mut tok_err = vec![0f64; m];
            let mut bad: Vec<String> = vec![];
            // The same for the two outputs `hc_down_pre_m<M>` writes.
            let (mut pre_err, mut pre_bad) = (0f64, Vec::<String>::new());
            if let Some((kp, fp)) = pre {
                use cudarc::driver::DevicePtr;
                // The packed rows for a 12-bit linear: the M = 1 reference is then the 12-bit M = 1 kernel.
                let weights = match &packed {
                    Some(p) => DownWeights::bf12(&s, &p.pd, p.pi.as_ref(), &p.pd.table, &p.pd.escapes)?,
                    None => DownWeights::Bf16(s.memcpy_stod(&ops.w_down)?, s.memcpy_stod(&if inj > 0 { ops.w_inject.clone() } else { vec![0u16; 8] })?),
                };
                let large: &[usize] = packed.as_ref().map_or(&[], |p| p.large.as_slice());
                let dnw = s.memcpy_stod(&ops.norm)?;
                // One launch of `f` on `toks` (one token for the M = 1 kernel): y at `stride` per
                // token, then the combined state and the normalized streams.
                let launch = |f: &CudaFunction, k: &KernelEntry, toks: &[Operands], stride: usize, combine: bool| -> Result<[Vec<u16>; 3]> {
                    let t = toks.len();
                    let st = s.memcpy_stod(&toks.iter().flat_map(|o| o.state.clone()).collect::<Vec<u16>>())?;
                    let blk = s.memcpy_stod(&toks.iter().flat_map(|o| o.block.clone()).collect::<Vec<u16>>())?;
                    let ij = s.memcpy_stod(&strided(&|o: &Operands| o.injection.clone(), toks, stride.max(sn)))?;
                    let (mut so, mut no, mut y) = (s.alloc_zeros::<u16>(t * r)?, s.alloc_zeros::<u16>(t * r)?, s.alloc_zeros::<u16>(t * stride)?);
                    unsafe {
                        let mut b = s.launch_builder(f);
                        weights.push(&mut b, &null);
                        b.arg(&st);
                        if combine { b.arg(&blk); } else { b.arg(&null); }
                        b.arg(&ij).arg(&dnw).arg(&mut so).arg(&mut no).arg(&mut y);
                        b.launch(cfg(k.grid, k.block, k.dyn_smem))?;
                    }
                    Ok([s.memcpy_dtov(&y)?, s.memcpy_dtov(&so)?, s.memcpy_dtov(&no)?])
                };
                // `pairs` width launch pairs on `toks`, each into its own zeroed outputs: plain, or
                // PDL-chained in one graph as the decode graph runs them, with the outputs zeroed again
                // before the replay that is read. A kernel that reads its input before its wait then
                // reads zeros the kernel before it has yet to overwrite.
                let launch_width = |toks: &[Operands], combine: bool, pairs: usize, chained: bool| -> Result<Vec<[Vec<u16>; 3]>> {
                    let st = s.memcpy_stod(&toks.iter().flat_map(|o| o.state.clone()).collect::<Vec<u16>>())?;
                    let blk = s.memcpy_stod(&toks.iter().flat_map(|o| o.block.clone()).collect::<Vec<u16>>())?;
                    let ij = s.memcpy_stod(&strided(&|o: &Operands| o.injection.clone(), toks, ys))?;
                    let zeroed = |len: usize| -> Result<Vec<CudaSlice<u16>>> { (0..pairs).map(|_| Ok(s.alloc_zeros::<u16>(len)?)).collect() };
                    let (so, no, y) = (zeroed(m * r)?, zeroed(m * r)?, zeroed(m * ys)?);
                    let first = |i: usize, b: cudarc::driver::LaunchArgs<'_>| -> Result<()> {
                        // Shortened to this call, so the builder can take the slices made here.
                        let mut b: cudarc::driver::LaunchArgs<'_> = b;
                        b.arg(&st);
                        if combine { b.arg(&blk); } else { b.arg(&null); }
                        // SAFETY: each pair writes only its own outputs, and nothing reads them until the stream drains.
                        unsafe { b.arg(&ij).arg(&dnw).arg(&so[i]).arg(&no[i]).launch(cfg(kp.grid, kp.block, kp.dyn_smem))? };
                        Ok(())
                    };
                    let second = |i: usize, b: cudarc::driver::LaunchArgs<'_>| -> Result<()> {
                        let mut b: cudarc::driver::LaunchArgs<'_> = b;
                        weights.push(&mut b, &null);
                        unsafe { b.arg(&no[i]).arg(&y[i]).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                        Ok(())
                    };
                    if chained {
                        time_us_pdl_reset(self.e, pairs as u32, |i, ch| { first(i as usize, ch.launch(fp)?)?; second(i as usize, ch.launch(f)?) }, || {
                            for b in so.iter().chain(&no).chain(&y) {
                                // SAFETY: the untimed replay has finished, so nothing else uses the buffer.
                                unsafe { cudarc::driver::result::memset_d8_sync(b.device_ptr(&s).0, 0, b.len() * 2)? };
                            }
                            Ok(s.synchronize()?)
                        })?;
                    } else {
                        for i in 0..pairs {
                            first(i, s.launch_builder(fp))?;
                            second(i, s.launch_builder(f))?;
                        }
                    }
                    (0..pairs).map(|i| Ok([s.memcpy_dtov(&y[i])?, s.memcpy_dtov(&so[i])?, s.memcpy_dtov(&no[i])?])).collect()
                };
                // The tokens of one width result that differ from their M = 1 results: in what the first
                // kernel writes, and in any of the three outputs.
                let differ = |got: &[Vec<u16>; 3], one: &[[Vec<u16>; 3]], want: &[usize]| -> [Vec<usize>; 2] {
                    let first = |t: usize| (1..3).any(|o| got[o][t * r..(t + 1) * r] != one[want[t]][o][..]);
                    [(0..m).filter(|&t| first(t)).collect(), (0..m).filter(|&t| first(t) || got[0][t * ys..t * ys + n] != one[want[t]][0][..]).collect()]
                };
                let chain = self.waits(&kp.entry) && self.waits(&k.entry);
                for combine in [true, false] {
                    let one: Vec<[Vec<u16>; 3]> = tokens.iter().map(|o| launch(f1, k1, std::slice::from_ref(o), n, combine)).collect::<Result<_>>()?;
                    let same = vec![tokens[0].clone(); m];
                    for (label, toks, want) in [("distinct", &tokens, (0..m).collect::<Vec<_>>()), ("equal", &same, vec![0; m])] {
                        let got = launch_width(toks, combine, 1, false)?.remove(0);
                        for (rows, bad) in differ(&got, &one, &want).into_iter().zip([&mut pre_bad, &mut bad]) {
                            if !rows.is_empty() {
                                bad.push(format!("TOKENS {rows:?} DIFFER FROM M = 1 ({label} tokens, combine {combine})"));
                            }
                        }
                        if chain {
                            let pairs: Vec<[Vec<usize>; 2]> = launch_width(toks, combine, HC_CHAINED_PAIRS, true)?.iter().map(|got| differ(got, &one, &want)).collect();
                            for (o, bad) in [&mut pre_bad, &mut bad].into_iter().enumerate() {
                                let off = pairs.iter().filter(|p| !p[o].is_empty()).count();
                                let rows: Vec<usize> = (0..m).filter(|t| pairs.iter().any(|p| p[o].contains(t))).collect();
                                if off > 0 {
                                    bad.push(format!("TOKENS {rows:?} DIFFER FROM M = 1 PDL-CHAINED (in {off} of {HC_CHAINED_PAIRS} pairs, {label} tokens, combine {combine})"));
                                }
                            }
                        }
                        if label == "distinct" {
                            for (t, o) in tokens.iter().enumerate() {
                                let d = o.down(combine, eps);
                                // Rows a large planted escape dominates are compared on their own (`down_err`).
                                for e in [down_err(&got[0][t * ys..t * ys + n], &d.y, large),
                                          max_err(&to_f32(&got[1][t * r..(t + 1) * r]), &d.state_out),
                                          max_err(&to_f32(&got[2][t * r..(t + 1) * r]), &d.normalized)] {
                                    tok_err[t] = tok_err[t].max(e);
                                }
                                for (o, want) in [(1, &d.state_out), (2, &d.normalized)] {
                                    pre_err = pre_err.max(max_err(&to_f32(&got[o][t * r..(t + 1) * r]), want));
                                }
                            }
                        }
                    }
                }
            } else {
                let dwu = s.memcpy_stod(&ops.w_up)?;
                let inputs = |o: &Operands| -> (Vec<u16>, Vec<u16>) {
                    let d = o.down(true, eps);
                    (d.y.iter().map(|&v| f2bf(v)).collect(), d.normalized.iter().map(|&v| f2bf(v)).collect())
                };
                let ins: Vec<(Vec<u16>, Vec<u16>)> = tokens.iter().map(inputs).collect();
                let launch = |f: &CudaFunction, k: &KernelEntry, ins: &[&(Vec<u16>, Vec<u16>)], stride: usize| -> Result<Vec<u16>> {
                    let mut down = vec![0u16; ins.len() * stride];
                    for (t, (d, _)) in ins.iter().enumerate() { down[t * stride..t * stride + d.len()].copy_from_slice(d); }
                    let dd = s.memcpy_stod(&down)?;
                    let dn = s.memcpy_stod(&ins.iter().flat_map(|(_, nm)| nm.clone()).collect::<Vec<u16>>())?;
                    let mut out = s.alloc_zeros::<u16>(ins.len() * h)?;
                    unsafe { s.launch_builder(f).arg(&dwu).arg(&dd).arg(&dn).arg(&mut out).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                    Ok(s.memcpy_dtov(&out)?)
                };
                let one: Vec<Vec<u16>> = ins.iter().map(|i| launch(f1, k1, &[i], i.0.len())).collect::<Result<_>>()?;
                let distinct: Vec<&(Vec<u16>, Vec<u16>)> = ins.iter().collect();
                let same = vec![&ins[0]; m];
                for (label, xs, want) in [("distinct", &distinct, (0..m).collect::<Vec<_>>()), ("equal", &same, vec![0; m])] {
                    let got = launch(f, k, xs, ys)?;
                    let rows: Vec<usize> = (0..m).filter(|&t| got[t * h..(t + 1) * h] != one[want[t]][..]).collect();
                    if !rows.is_empty() {
                        bad.push(format!("TOKENS {rows:?} DIFFER FROM M = 1 ({label} tokens)"));
                    }
                    if label == "distinct" {
                        for (t, (d, nm)) in ins.iter().enumerate() {
                            tok_err[t] = tok_err[t].max(max_err(&to_f32(&got[t * h..(t + 1) * h]), &ops.up(&to_f64(d), &to_f64(nm))));
                        }
                    }
                }
            }
            let (err, off) = crate::estimate::rows_off_reference(&tok_err, TOL);
            bad.extend(crate::estimate::rows_off_note("TOKENS", &off, m));
            // A down row's registers and CTAs per SM as NVRTC compiled its row kernel (no plan
            // comparison: the HyperConnection plan assumes no residency), and the launch before it.
            let occupancy = if let Some((kp, _)) = pre {
                format!(" ({}), behind {}", crate::estimate::width_occupancy(f.num_regs()?, f.occupancy_max_active_blocks_per_multiprocessor(k.block, k.dyn_smem as usize, None)?, None), kp.entry)
            } else { String::new() };
            let mut case = format!("M {m}, {} {n} x {}, {sn} streams, token stride {ys}{occupancy}, ", hc.kind, wp.k);
            if let Some(p) = &packed {
                case += &format!("12-bit rows by thread with {} + {} escapes planted ({} in one row), ", p.pd.escape_count(),
                    p.pi.as_ref().map_or(0, |q| q.escape_count()), (0..l).map(|row| p.pd.row(row).1.len()).max().unwrap_or(0));
            }
            case += &if bad.is_empty() {
                format!("every token has the {}M = 1 bits (distinct tokens and all tokens equal{})", if packed.is_some() { "12-bit " } else { "" },
                    match pre {
                        Some((kp, _)) if self.waits(&kp.entry) && self.waits(&k.entry) => ", with and without combine, plain and PDL-chained",
                        Some(_) => ", with and without combine",
                        None => "",
                    })
            } else { bad.join("; ") };
            let bytes = if packed.is_some() { crate::bf12::decode_bytes(n, r) as usize } else { n * wp.k as usize * 2 };
            let us = if self.o.bench {
                // As `hc_time`: zero weights over rotated copies, activations fixed; packed rows as
                // `hc_mixer` times the 12-bit M = 1 kernel: zeroed rows and tables, no escape codes. A
                // down's time is of both its kernels, back to back.
                let t = if let (Some(_), Some((kp, fp))) = (&packed, pre) {
                    use crate::bf12::{escape_slots, rows_bytes, table_bytes};
                    let copies = self.hc_copies(MixerDims { sn, h, l, n }.down_bytes(true));
                    let (rd, ri) = (rows_bytes(l, r) as usize, (rows_bytes(n - l, r) as usize).max(16));
                    let (pd, pi) = (s.alloc_zeros::<u8>(copies * rd)?, s.alloc_zeros::<u8>(copies * ri)?);
                    // Each copy has its own zeroed row table, rotated with its rows. The escape tables are
                    // never read: zeroed rows hold no escape code.
                    let (tld, tli) = (table_bytes(l) as usize / 4, (table_bytes(n - l) as usize / 4).max(1));
                    let (td, ed) = (s.alloc_zeros::<u32>(copies * tld)?, s.alloc_zeros::<u32>((escape_slots(l, r) as usize).max(1))?);
                    let (ti, ei) = (s.alloc_zeros::<u32>(copies * tli)?, s.alloc_zeros::<u32>((escape_slots(n - l, r) as usize).max(1))?);
                    let (st, blk, ij) = (s.alloc_zeros::<u16>(m * r)?, s.alloc_zeros::<u16>(m * h)?, s.alloc_zeros::<u16>(m * ys)?);
                    let nw = s.alloc_zeros::<f32>(r)?;
                    let (mut so, mut no, mut y) = (s.alloc_zeros::<u16>(m * r)?, s.alloc_zeros::<u16>(m * r)?, s.alloc_zeros::<u16>(m * ys)?);
                    time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                        let c = i as usize % copies;
                        let (pa, pb) = (pd.slice(c * rd..(c + 1) * rd), pi.slice(c * ri..(c + 1) * ri));
                        let (ta, tb) = (td.slice(c * tld..(c + 1) * tld), ti.slice(c * tli..(c + 1) * tli));
                        unsafe { s.launch_builder(fp).arg(&st).arg(&blk).arg(&ij).arg(&nw).arg(&mut so).arg(&mut no).launch(cfg(kp.grid, kp.block, kp.dyn_smem))? };
                        let mut b = s.launch_builder(f);
                        b.arg(&pa).arg(&ta).arg(&ed);
                        if n > l { b.arg(&pb).arg(&tb).arg(&ei); } else { b.arg(&null).arg(&null).arg(&null); }
                        unsafe { b.arg(&no).arg(&mut y).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                        Ok(())
                    })?
                } else if let Some((kp, fp)) = pre {
                    let wb = n * r;
                    let copies = self.hc_copies(wb * 2);
                    let w = s.alloc_zeros::<u16>(copies * wb)?;
                    let (st, blk, ij) = (s.alloc_zeros::<u16>(m * r)?, s.alloc_zeros::<u16>(m * h)?, s.alloc_zeros::<u16>(m * ys)?);
                    let nw = s.alloc_zeros::<f32>(r)?;
                    let (mut so, mut no, mut y) = (s.alloc_zeros::<u16>(m * r)?, s.alloc_zeros::<u16>(m * r)?, s.alloc_zeros::<u16>(m * ys)?);
                    time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                        let c = i as usize % copies;
                        let wd = w.slice(c * wb..c * wb + l * r);
                        let wi = if n > l { w.slice(c * wb + l * r..(c + 1) * wb) } else { w.slice(c * wb..c * wb + 8) };
                        unsafe {
                            s.launch_builder(fp).arg(&st).arg(&blk).arg(&ij).arg(&nw).arg(&mut so).arg(&mut no).launch(cfg(kp.grid, kp.block, kp.dyn_smem))?;
                            s.launch_builder(f).arg(&wd).arg(&wi).arg(&no).arg(&mut y).launch(cfg(k.grid, k.block, k.dyn_smem))?
                        };
                        Ok(())
                    })?
                } else {
                    let wb = r * l;
                    let copies = self.hc_copies(wb * 2);
                    let w = s.alloc_zeros::<u16>(copies * wb)?;
                    let (d, nm) = (s.alloc_zeros::<u16>(m * ys)?, s.alloc_zeros::<u16>(m * r)?);
                    let mut out = s.alloc_zeros::<u16>(m * h)?;
                    time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                        let c = i as usize % copies;
                        let wu = w.slice(c * wb..(c + 1) * wb);
                        unsafe { s.launch_builder(f).arg(&wu).arg(&d).arg(&nm).arg(&mut out).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                        Ok(())
                    })?
                };
                let gbs = bytes as f64 / (t * 1e3);
                case += &match packed {
                    Some(_) => crate::estimate::width_share(gbs, &format!("the escape-free {base}"), self.rows.gbs(&format!("{base} escape-free"))),
                    None => crate::estimate::width_share(gbs, &base, self.rows.gbs(&base)),
                };
                Some(t)
            } else { None };
            if let Some((kp, fp)) = pre {
                if !pre_rows.contains_key(&wp.rows) {
                    // Its time alone. The down's row has the pair's, which is what a step pays.
                    let us = if self.o.bench {
                        let (st, blk, ij, nw) = (s.alloc_zeros::<u16>(m * r)?, s.alloc_zeros::<u16>(m * h)?, s.alloc_zeros::<u16>(m * ys)?, s.alloc_zeros::<f32>(r)?);
                        let (mut so, mut no) = (s.alloc_zeros::<u16>(m * r)?, s.alloc_zeros::<u16>(m * r)?);
                        Some(time_us_rotated(&s, self.ev()?, 30, |_| {
                            unsafe { s.launch_builder(fp).arg(&st).arg(&blk).arg(&ij).arg(&nw).arg(&mut so).arg(&mut no).launch(cfg(kp.grid, kp.block, kp.dyn_smem))? };
                            Ok(())
                        })?)
                    } else { None };
                    let chained = if self.waits(&kp.entry) && self.waits(&k.entry) { ", plain and PDL-chained" } else { "" };
                    // State, block output and norm weights read; they stay in L2.
                    pre_rows.insert(wp.rows, HcPreRow { entry: kp.entry.clone(), shape: format!("{sn} x {h}"), chained, downs: vec![], err: 0.0, bad: vec![],
                        us, bytes: (m * (r + h) * 2 + r * 4) as f64 });
                }
                if let Some(row) = pre_rows.get_mut(&wp.rows) {
                    row.downs.push(base.clone());
                    row.err = row.err.max(pre_err);
                    row.bad.extend(pre_bad.iter().map(|b| format!("behind {base}: {b}")));
                }
            }
            // The down's row launches both kernels, so it depends on both.
            let mut covers = vec![entry.as_str()];
            covers.extend(pre.map(|(kp, _)| kp.entry.as_str()));
            self.push_covering(&entry, &covers, case, if bad.is_empty() { err } else { f64::INFINITY }, us, bytes as f64);
        }
        for (m, row) in pre_rows {
            let case = format!("M {m}, combine and norm of {} for {}, {}", row.shape, row.downs.join(" and "), if row.bad.is_empty() {
                format!("every token has the M = 1 down's state and normalized streams (distinct tokens and all tokens equal, with and without combine{})", row.chained)
            } else { row.bad.join("; ") });
            self.push(&row.entry, case, if row.bad.is_empty() { row.err } else { f64::INFINITY }, row.us, row.bytes);
        }
        Ok(())
    }
}

/// What `hc_widths` reports for one `hc_down_pre_m<M>`, gathered over the downs that launch it.
struct HcPreRow {
    entry: String,
    shape: String,
    chained: &'static str,
    downs: Vec<String>,
    err: f64,
    bad: Vec<String>,
    us: Option<f64>,
    bytes: f64,
}

/// PDL-chained launch pairs the width-M HyperConnection down's check reads. A read before the wait
/// depends on timing, so one pair could pass by luck.
const HC_CHAINED_PAIRS: usize = 8;

/// One router launch's logits, ids, weights, groups and counter after it.
type RouterOut = (Vec<f32>, Vec<i32>, Vec<f32>, Vec<i32>, u32);

/// Expected rows of a width check: each row's output and, with the GDN conv, the state it left.
type RowsAndStates = (Vec<Vec<u16>>, Vec<Vec<u16>>);

/// The weights of one width-variant check: BF16 rows, MXFP8 bytes and scales, or BF16 rows with
/// planted escapes and their 12-bit packing.
enum WidthWeights {
    Bf16(Vec<u16>),
    Mx8(crate::mx8::Operands),
    Bf12(Vec<u16>, crate::bf12::Packed),
}

impl Ctx<'_> {
    /// Every generated dense NVFP4 width variant (gpu-verification "Width variants are checked
    /// against f64", "... match M = 1 bitwise per row", "... are timed against M = 1"), on one set
    /// of random NVFP4 weights and up to 8 activation rows:
    /// - each row against its f64 reference;
    /// - each row bit for bit against the M = 1 kernel run on that row alone, with distinct rows and
    ///   with every row equal to row 0;
    /// - with more than one split, the replay check of `fp4_gemv` at every width: 63 more launches
    ///   on the same workspace and counters, then the first input again over a NaN sentinel, which
    ///   must give the first launch's bits, with every counter back at 0;
    /// - with `--bench`, its time over dense copies rotated past 3 x L2 (as `fp4_time`), and its
    ///   GB/s against the M = 1 kernel's in this run.
    fn fp4_widths(&mut self) -> Result<()> {
        use crate::fp4::{Operands, Rng as FpRng};
        let s = self.e.stream().clone();
        let mut linears: Vec<String> = vec![];
        for g in self.p.gemv_widths.iter().filter(|g| g.fp4.is_some()) {
            if !linears.contains(&g.linear) { linears.push(g.linear.clone()); }
        }
        for lin in linears {
            let base = format!("gemv_{lin}");
            let Some(m1) = self.p.gemv.iter().find(|g| g.linear == lin).cloned() else { continue };
            let Some(f1p) = m1.fp4.clone() else { continue };
            let Some((k1, f1)) = kernel(self.g, self.e, &base) else { continue };
            let widths: Vec<crate::plan::GemvPlan> = self.p.gemv_widths.iter()
                .filter(|g| g.linear == lin && kernel(self.g, self.e, &format!("{base}_m{}", g.rows)).is_some()).cloned().collect();
            if widths.is_empty() { continue; }
            let (n, kk, splits) = (m1.n as usize, m1.k as usize, f1p.splits as usize);
            let tiles = n / crate::plan::FP4_TILE_N as usize;
            let rows = widths.iter().map(|g| g.rows as usize).max().unwrap_or(1);
            let ops = Operands::random(&f1p, n, kk, 1, &mut FpRng(self.rng.next_u64() | 1));
            let (w, sf) = ops.packed()?;
            let (dw, dsf, dgs, did) = (s.memcpy_stod(&w)?, s.memcpy_stod(&sf)?, s.memcpy_stod(&ops.gscale)?, s.memcpy_stod(&[0i32])?);
            let x = self.rng.bf16(rows * kk);
            // A launch of `f` on `m` rows `xs`, on the given workspace and counters.
            let launch = |f: &CudaFunction, k: &KernelEntry, m: usize, xs: &CudaSlice<u16>, part: &mut CudaSlice<f32>, cnt: &mut CudaSlice<u32>| -> Result<Vec<u16>> {
                let mut dy = s.memcpy_stod(&vec![0xffffu16; m * n])?;
                unsafe {
                    s.launch_builder(f).arg(&dw).arg(&dsf).arg(&dgs).arg(&did).arg(xs).arg(&mut dy).arg(&mut *part).arg(&mut *cnt)
                        .launch(cfg(k.grid, k.block, k.dyn_smem))?
                };
                Ok(s.memcpy_dtov(&dy)?)
            };
            let mut p1 = s.alloc_zeros::<f32>((splits * n).max(1))?;
            let mut c1 = s.alloc_zeros::<u32>(tiles.max(1))?;
            let one: Vec<Vec<u16>> = (0..rows).map(|m| launch(f1, k1, 1, &s.memcpy_stod(&x[m * kk..(m + 1) * kk])?, &mut p1, &mut c1)).collect::<Result<_>>()?;
            let refs: Vec<Vec<f64>> = (0..rows).map(|m| ops.reference(&f1p, &[], &x[m * kk..(m + 1) * kk].iter().map(|&v| bf2f(v) as f64).collect::<Vec<_>>())).collect::<Result<_>>()?;
            let bytes = n * kk / 2 + n * kk / 16;
            let list = |v: &[usize]| v.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", ");
            for wp in &widths {
                let entry = format!("{base}_m{}", wp.rows);
                let Some((k, f)) = kernel(self.g, self.e, &entry) else { continue };
                let m = wp.rows as usize;
                let mut part = s.alloc_zeros::<f32>((m * splits * n).max(1))?;
                let mut cnt = s.alloc_zeros::<u32>(tiles.max(1))?;
                let dxd = s.memcpy_stod(&x[..m * kk])?;
                let dxe = s.memcpy_stod(&x[..kk].repeat(m))?;
                let got = launch(f, k, m, &dxd, &mut part, &mut cnt)?;
                // Rows of `got` that differ from M = 1 on row `want(r)`.
                let differ = |got: &[u16], want: fn(usize) -> usize| -> Vec<usize> { (0..m).filter(|&r| got[r * n..(r + 1) * n] != one[want(r)][..]).collect() };
                let distinct = differ(&got, |r| r);
                let equal = differ(&launch(f, k, m, &dxe, &mut part, &mut cnt)?, |_| 0);
                let errs: Vec<f64> = (0..m).map(|r| max_err(&to_f32(&got[r * n..(r + 1) * n]), &refs[r])).collect();
                let (err, off) = crate::estimate::rows_off_reference(&errs, TOL);
                let mut ok = distinct.is_empty() && equal.is_empty();
                let mut case = format!("M {m}, N {n} K {kk}, {splits} split(s) as M = 1, ");
                case += &if ok { "every row has the M = 1 bits (distinct rows and all rows equal)".to_string() } else {
                    format!("ROWS [{}] DIFFER FROM M = 1 WITH DISTINCT ROWS, ROWS [{}] WITH ALL ROWS EQUAL", list(&distinct), list(&equal))
                };
                if let Some(note) = crate::estimate::rows_off_note("ROWS", &off, m) { case += &format!(", {note}"); }
                if splits > 1 {
                    for i in 0..63 { launch(f, k, m, if i % 2 == 0 { &dxe } else { &dxd }, &mut part, &mut cnt)?; }
                    let same = launch(f, k, m, &dxd, &mut part, &mut cnt)? == got && s.memcpy_dtov(&cnt)?.iter().all(|&c| c == 0);
                    case += if same { ", replay bitwise identical with counters reset" } else { ", REPLAY DIFFERS OR A COUNTER IS LEFT SET" };
                    ok &= same;
                }
                let us = if self.o.bench {
                    let l2 = self.p.target.l2_bytes as usize;
                    let copies = if bytes < 3 * l2 { (3 * l2).div_ceil(bytes) } else { 1 };
                    let (wb, sb) = (n * kk / 2, n * kk / 16);
                    let (bw, bs) = (s.alloc_zeros::<u8>(copies * wb)?, s.alloc_zeros::<u8>(copies * sb)?);
                    let bg = s.alloc_zeros::<f32>(f1p.segments.len().max(1) * 4)?;
                    let mut dy = s.alloc_zeros::<u16>(m * n)?;
                    let t = time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
                        let c = i as usize % copies;
                        let (w, sf) = (bw.slice(c * wb..(c + 1) * wb), bs.slice(c * sb..(c + 1) * sb));
                        unsafe {
                            s.launch_builder(f).arg(&w).arg(&sf).arg(&bg).arg(&did).arg(&dxd).arg(&mut dy).arg(&mut part).arg(&mut cnt)
                                .launch(cfg(k.grid, k.block, k.dyn_smem))?
                        };
                        Ok(())
                    })?;
                    let gbs = bytes as f64 / (t * 1e3);
                    case += &crate::estimate::width_share(gbs, &base, self.rows.gbs(&base));
                    Some(t)
                } else { None };
                self.push(&entry, case, if ok { err } else { f64::INFINITY }, us, bytes as f64);
            }
        }
        Ok(())
    }

    /// Every generated BF16 and MXFP8 width variant `gemv_<linear>_m<M>`, one linear at a time on
    /// one set of weights and up to 8 seeded activation rows (gpu-verification "Width variants are
    /// checked against f64", "... match M = 1 bitwise per row", "... are timed against M = 1"):
    /// - each row of a width-M launch against the f64 reference of that row;
    /// - each row bit for bit against the M = 1 kernel run on that row alone, once with M distinct
    ///   rows and once with every row equal to row 0;
    /// - for the first variant of width 4 or more in each class (BF16, MXFP8), a copy that reads part
    ///   of row 3 into row 2 (`codegen::leaky_width_module`) must fail the row check on row 2 alone;
    /// - with `--bench`, its time over the M = 1 kernel's rotation rule, its weight GB/s and that as
    ///   a percentage of the M = 1 kernel's GB/s in this run.
    ///
    /// The M = 1 kernel of `gemv_gdn_in_proj` writes its q, k and v projections into the conv state
    /// (`mx8_gemv`); those rows are compared from there.
    fn width_gemvs(&mut self) -> Result<()> {
        use cudarc::driver::CudaSlice;
        let s = self.e.stream().clone();
        let mut linears: Vec<String> = vec![];
        for g in self.p.decode_gemv_widths() {
            if !linears.contains(&g.linear) { linears.push(g.linear.clone()); }
        }
        // One leak control per width template: BF16, MXFP8, 12-bit.
        let mut controlled = [false; 3];
        // With --width-staging, every BF16 and MXFP8 variant again with each staging its plan did not
        // choose (task 3.2), from a module of its own under the same entry names.
        let staged: Vec<(crate::codegen::Staging, Generated, Engine)> = if self.o.width_staging {
            [crate::codegen::Staging::Whole, crate::codegen::Staging::Chunked, crate::codegen::Staging::Direct].into_iter().map(|st| {
                let sg = crate::codegen::staged_width_module(self.p, self.g, st);
                let se = Engine::load(&sg, &self.o.cuda_include).with_context(|| format!("compiling the width variants with {}", st.label()))?;
                Ok((st, sg, se))
            }).collect::<Result<_>>()?
        } else { vec![] };
        for lin in linears {
            let base = format!("gemv_{lin}");
            let widths: Vec<crate::plan::GemvPlan> = self.p.decode_gemv_widths()
                .filter(|g| g.linear == lin && kernel(self.g, self.e, &format!("{base}_m{}", g.rows)).is_some()).cloned().collect();
            let Some(m1) = self.p.decode_gemvs().find(|g| g.linear == lin).cloned() else { continue };
            // The HyperConnection kernels and dense NVFP4 GEMVs have inputs of their own
            // (`hc_widths`, `fp4_widths`).
            if m1.hc.is_some() || m1.fp4.is_some() {
                continue;
            }
            let Some((k1, f1)) = kernel(self.g, self.e, &base) else { continue };
            if widths.is_empty() {
                continue;
            }
            let (n, kk) = (m1.n as usize, m1.k as usize);
            let rows = widths.iter().map(|g| g.rows as usize).max().unwrap_or(1);
            let weights = if m1.mxfp8 {
                WidthWeights::Mx8(crate::mx8::Operands::random(n, kk, &mut crate::fp4::Rng(self.rng.next_u64() | 1))?)
            } else if m1.bf12 {
                // With planted escapes, as `bf12_gemv`, so the escape path runs at every width.
                let mut w = self.rng.bf16(n * kk);
                crate::bf12::plant_escapes(&mut w, n, kk);
                let packed = crate::bf12::pack(&base, &w, n, kk)?;
                WidthWeights::Bf12(w, packed)
            } else {
                WidthWeights::Bf16(self.rng.bf16(n * kk))
            };
            // The weight arguments: W (or the 12-bit rows P), then the MXFP8 scales or the 12-bit
            // row table and escape table.
            let (dw, ds): (CudaSlice<u8>, Option<CudaSlice<u8>>) = match &weights {
                WidthWeights::Mx8(o) => (s.memcpy_stod(&o.w)?, Some(s.memcpy_stod(&o.s)?)),
                WidthWeights::Bf16(w) => (s.memcpy_stod(&w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?, None),
                WidthWeights::Bf12(_, pk) => (s.memcpy_stod(&pk.rows)?, None),
            };
            let dte: Option<(CudaSlice<u32>, CudaSlice<u32>)> = match &weights {
                WidthWeights::Bf12(_, pk) => Some((s.memcpy_stod(&pk.table)?, s.memcpy_stod(&pk.escapes)?)),
                _ => None,
            };
            let x = self.rng.bf16(rows * kk);
            // `gemv_gdn_in_proj` runs the conv1d epilogue on its first `qkv_rows` rows (D7): with
            // random conv weights and a random starting state every conv term is live.
            let conv = self.p.gdn.as_ref().filter(|_| k1.args == crate::codegen::GDN_IN_PROJ_ARGS).map(|d| d.qkv_rows as usize);
            let cw = s.memcpy_stod(&conv.map_or(vec![0], |q| self.rng.bf16(4 * q)))?;
            let state0 = conv.map_or(vec![0], |q| self.rng.bf16(3 * q));
            // The M = 1 kernel on `count` rows of `xs`: each row alone, or with the conv as
            // consecutive decode steps from `state0`, each fed the state the one before wrote. Each
            // row's output, and with the conv the state it left.
            let m1_run = |xs: &[u16], count: usize| -> Result<RowsAndStates> {
                let (mut ys, mut states, mut state) = (vec![], vec![], state0.clone());
                for m in 0..count {
                    let dx = s.memcpy_stod(&xs[m * kk..(m + 1) * kk])?;
                    let mut dy = s.alloc_zeros::<u16>(n)?;
                    let din = s.memcpy_stod(&state)?;
                    let mut dout = s.alloc_zeros::<u16>(state.len())?;
                    unsafe {
                        let mut b = s.launch_builder(f1);
                        b.arg(&dw);
                        if let Some(ds) = &ds { b.arg(ds); }
                        if let Some((t, e)) = &dte { b.arg(t).arg(e); }
                        b.arg(&dx).arg(&mut dy);
                        if conv.is_some() { b.arg(&cw).arg(&din).arg(&mut dout); }
                        b.launch(cfg(k1.grid, k1.block, k1.dyn_smem))?;
                    }
                    ys.push(s.memcpy_dtov(&dy)?);
                    if conv.is_some() {
                        state = s.memcpy_dtov(&dout)?;
                        states.push(state.clone());
                    }
                }
                Ok((ys, states))
            };
            // Expected rows with distinct rows, and with every row equal to row 0. A chain's
            // first m rows are the chain of width m, so one chain serves every width.
            let (one, one_st) = m1_run(&x, rows)?;
            let (eq, eq_st) = if conv.is_some() { m1_run(&x[..kk].repeat(rows), rows)? } else { (vec![one[0].clone(); rows], vec![]) };
            let mut refs = vec![];
            for m in 0..rows {
                let xr = &x[m * kk..(m + 1) * kk];
                let xf: Vec<f64> = xr.iter().map(|&v| bf2f(v) as f64).collect();
                refs.push(match &weights {
                    WidthWeights::Mx8(o) => o.reference(&xf)?,
                    WidthWeights::Bf16(w) | WidthWeights::Bf12(w, _) => {
                        let mut r = vec![0f64; n];
                        let chunk = n.div_ceil(16);
                        std::thread::scope(|sc| {
                            for (ci, out) in r.chunks_mut(chunk).enumerate() {
                                let xf = &xf;
                                sc.spawn(move || {
                                    for (j, o) in out.iter_mut().enumerate() {
                                        let row = (ci * chunk + j) * kk;
                                        *o = (0..kk).map(|c| bf2f(w[row + c]) as f64 * xf[c]).sum();
                                    }
                                });
                            }
                        });
                        r
                    }
                });
            }
            // A width-M launch of `f` on `xs` (M rows of K): its M output rows and, with the conv,
            // its M state blocks (M = 1 layout each, from `state0`).
            let block = conv.map_or(0, |q| 3 * q);
            let din0 = s.memcpy_stod(&state0)?;
            let launch = |f: &CudaFunction, k: &KernelEntry, m: usize, xs: &[u16]| -> Result<(Vec<u16>, Vec<u16>)> {
                let dx = s.memcpy_stod(xs)?;
                let mut dy = s.alloc_zeros::<u16>(m * n)?;
                let mut dout = s.alloc_zeros::<u16>((m * block).max(1))?;
                unsafe {
                    let mut b = s.launch_builder(f);
                    b.arg(&dw);
                    if let Some(ds) = &ds { b.arg(ds); }
                    if let Some((t, e)) = &dte { b.arg(t).arg(e); }
                    b.arg(&dx).arg(&mut dy);
                    if conv.is_some() { b.arg(&cw).arg(&din0).arg(&mut dout); }
                    b.launch(cfg(k.grid, k.block, k.dyn_smem))?;
                }
                Ok((s.memcpy_dtov(&dy)?, if conv.is_some() { s.memcpy_dtov(&dout)? } else { vec![] }))
            };
            // Rows of a launch's outputs `got` (and state blocks) that differ from the expected
            // rows `want` (and states).
            let differing = |got: &(Vec<u16>, Vec<u16>), want: &[Vec<u16>], want_st: &[Vec<u16>], m: usize| -> Vec<usize> {
                (0..m).filter(|&r| got.0[r * n..(r + 1) * n] != want[r][..] || (block > 0 && got.1[r * block..(r + 1) * block] != want_st[r][..])).collect()
            };
            // A row's projection: with the conv, its first `qkv_rows` values are the newest
            // column of the state it left, as `mx8_gemv` reads them.
            let projection = |got: &(Vec<u16>, Vec<u16>), r: usize| -> Vec<f32> {
                let mut y = to_f32(&got.0[r * n..(r + 1) * n]);
                if let Some(q) = conv {
                    (0..q).for_each(|i| y[i] = bf2f(got.1[r * block + 3 * i + 2]));
                }
                y
            };
            let list = |v: &[usize]| v.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", ");
            // The time of one width-`m` launch of `f` over `bytes` of weights, rotated past L2 by
            // the M = 1 kernel's rule.
            let l2 = self.p.target.l2_bytes as usize;
            let ev = self.ev;
            let time_width = |f: &CudaFunction, k: &KernelEntry, m: usize, bytes: usize| -> Result<f64> {
                let dx = s.memcpy_stod(&x[..m * kk])?;
                let mut dy = s.alloc_zeros::<u16>(m * n)?;
                let mut dout = s.alloc_zeros::<u16>((m * block).max(1))?;
                Ok(match &weights {
                    WidthWeights::Mx8(_) => {
                        // As `mx8_gemv`: zero weights over `bench_copies` copies, scales on both
                        // sides of the split at 1.
                        let (wb, sb) = (n * kk, n * kk / crate::mx8::BLOCK);
                        let copies = crate::mx8::bench_copies(wb + sb, l2);
                        let bw = s.alloc_zeros::<u8>(copies * wb)?;
                        let bs = s.memcpy_stod(&crate::mx8::bench_scales(copies * sb))?;
                        time_us_rotated(&s, need_ev(ev)?, 30.max(copies as u32), |i| {
                            let c = i as usize % copies;
                            let (w, sc) = (bw.slice(c * wb..(c + 1) * wb), bs.slice(c * sb..(c + 1) * sb));
                            unsafe {
                                let mut b = s.launch_builder(f);
                                b.arg(&w).arg(&sc).arg(&dx).arg(&mut dy);
                                if conv.is_some() { b.arg(&cw).arg(&din0).arg(&mut dout); }
                                b.launch(cfg(k.grid, k.block, k.dyn_smem))?
                            };
                            Ok(())
                        })?
                    }
                    WidthWeights::Bf16(_) => {
                        // As `gemvs`: zero weights rotated until 3 x L2 is passed.
                        let copies = if bytes < 3 * l2 { (3 * l2).div_ceil(bytes) } else { 1 };
                        let big = s.alloc_zeros::<u16>(copies * n * kk)?;
                        time_us_rotated(&s, need_ev(ev)?, 30.max(copies as u32), |i| {
                            let off = (i as usize % copies) * n * kk;
                            let v = big.slice(off..off + n * kk);
                            unsafe { s.launch_builder(f).arg(&v).arg(&dx).arg(&mut dy).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                            Ok(())
                        })?
                    }
                    WidthWeights::Bf12(_, pk) => {
                        // As `bf12_gemv`: copies of the checked rows rotated until 3 x L2 is
                        // passed, sharing the one row table and escape table.
                        let (t, e) = dte.as_ref().context("12-bit tables")?;
                        let copies = if pk.rows.len() < 3 * l2 { (3 * l2).div_ceil(pk.rows.len()) } else { 1 };
                        let big = s.memcpy_stod(&pk.rows.repeat(copies))?;
                        time_us_rotated(&s, need_ev(ev)?, 30.max(copies as u32), |i| {
                            let off = (i as usize % copies) * pk.rows.len();
                            let v = big.slice(off..off + pk.rows.len());
                            unsafe { s.launch_builder(f).arg(&v).arg(t).arg(e).arg(&dx).arg(&mut dy).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                            Ok(())
                        })?
                    }
                })
            };
            for wp in &widths {
                let entry = format!("{base}_m{}", wp.rows);
                let Some((k, f)) = kernel(self.g, self.e, &entry) else { continue };
                let m = wp.rows as usize;
                let got = launch(f, k, m, &x[..m * kk])?;
                let distinct = differing(&got, &one, &one_st, m);
                let equal = differing(&launch(f, k, m, &x[..kk].repeat(m))?, &eq, &eq_st, m);
                let errs: Vec<f64> = (0..m).map(|r| max_err(&projection(&got, r), &refs[r])).collect();
                let (err, off) = crate::estimate::rows_off_reference(&errs, TOL);
                let mut ok = distinct.is_empty() && equal.is_empty();
                let threads = k.block;
                let planned = wp.bf12.then(|| crate::plan::ctas_per_sm(threads, crate::plan::bf12_width_regs(wp.rows_per_warp, wp.rows), wp.smem_bytes, &crate::target::GB10));
                let occupancy = crate::estimate::width_occupancy(f.num_regs()?, f.occupancy_max_active_blocks_per_multiprocessor(threads, k.dyn_smem as usize, None)?, planned);
                let mut case = format!("M {m}, N {n} K {kk}, rpw {} ({occupancy}){}, ", wp.rows_per_warp,
                    if wp.staging.is_whole() { String::new() } else { format!(", {}", wp.staging.label()) });
                case += &match (distinct.is_empty(), equal.is_empty()) {
                    (true, true) if conv.is_some() => "every row's output and conv state have the bits of M = 1 launches chained through the conv state (distinct rows and all rows equal)".to_string(),
                    (true, true) => "every row has the M = 1 bits (distinct rows and all rows equal)".to_string(),
                    (d, e) => format!("ROWS {} DIFFER FROM M = 1 WITH DISTINCT ROWS, ROWS {} WITH ALL ROWS EQUAL",
                        if d { "none".into() } else { list(&distinct) }, if e { "none".into() } else { list(&equal) }),
                };
                if let Some(note) = crate::estimate::rows_off_note("ROWS", &off, m) { case += &format!(", {note}"); }
                // The state check's own control: a state block changed at row 3 must fail row 3
                // alone.
                if conv.is_some() && m >= 4 && ok {
                    let mut bad = got.clone();
                    bad.1[3 * block] ^= 1;
                    let caught = differing(&bad, &one, &one_st, m);
                    let fine = caught == [3];
                    case += &if fine { ", a state block changed at row 3 fails on row 3 alone".to_string() }
                        else { format!(", A STATE BLOCK CHANGED AT ROW 3 FAILS ON ROWS [{}], NOT ROW 3 ALONE", list(&caught)) };
                    ok &= fine;
                }
                // The leak control needs rows that do not depend on each other, so a linear with the
                // conv never provides it.
                let class = if wp.mxfp8 { 1 } else if wp.bf12 { 2 } else { 0 };
                if m >= 4 && conv.is_none() && !controlled[class] && crate::codegen::leak_control_fits(self.p, wp) {
                    controlled[class] = true;
                    let leaky = crate::codegen::leaky_width_module(self.p, wp, 3, 2);
                    let le = Engine::load(&leaky, &self.o.cuda_include).with_context(|| format!("compiling the leaky copy of {entry}"))?;
                    let lf = le.func(&entry).context("the leaky copy is loaded")?;
                    let ls = le.stream().clone();
                    let (ldw, lds) = (ls.memcpy_stod(&s.memcpy_dtov(&dw)?)?, match &ds { Some(d) => Some(ls.memcpy_stod(&s.memcpy_dtov(d)?)?), None => None });
                    let ldte = match &dte { Some((t, e)) => Some((ls.memcpy_stod(&s.memcpy_dtov(t)?)?, ls.memcpy_stod(&s.memcpy_dtov(e)?)?)), None => None };
                    let ldx = ls.memcpy_stod(&x[..m * kk])?;
                    let mut ldy = ls.alloc_zeros::<u16>(m * n)?;
                    unsafe {
                        let mut b = ls.launch_builder(lf);
                        b.arg(&ldw);
                        if let Some(d) = &lds { b.arg(d); }
                        if let Some((t, e)) = &ldte { b.arg(t).arg(e); }
                        // The leaky copy stages x even where the plan reads it directly, so it
                        // launches with its own shared memory, not the planned kernel's.
                        b.arg(&ldx).arg(&mut ldy).launch(cfg(k.grid, k.block, leaky.kernels[0].dyn_smem))?;
                    }
                    let caught = differing(&(ls.memcpy_dtov(&ldy)?, vec![]), &one, &one_st, m);
                    let fine = caught == [2];
                    case += &if fine { ", a copy reading part of row 3 into row 2 fails on row 2 alone".to_string() }
                        else { format!(", A COPY READING PART OF ROW 3 INTO ROW 2 FAILS ON ROWS [{}], NOT ROW 2 ALONE", list(&caught)) };
                    ok &= fine;
                }
                let bytes = match &weights {
                    WidthWeights::Mx8(_) => n * kk + n * kk / crate::mx8::BLOCK,
                    WidthWeights::Bf16(_) => n * kk * 2,
                    WidthWeights::Bf12(..) => crate::bf12::decode_bytes(n, kk) as usize,
                };
                let us = if self.o.bench {
                    let t = time_width(f, k, m, bytes)?;
                    let gbs = bytes as f64 / (t * 1e3);
                    case += &crate::estimate::width_share(gbs, &base, self.rows.gbs(&base));
                    Some(t)
                } else { None };
                // Task 3.2: the variant with each other staging, held to the same row check and
                // timed the same way.
                for (st, sg, se) in staged.iter().filter(|(st, ..)| *st != wp.staging) {
                    let Some((sk, sf)) = kernel(sg, se, &entry) else {
                        if let Some(pk) = sg.kernels.iter().find(|k| k.entry == entry) {
                            case += &format!("; {} ({} B): above the {} B a block may use, not run", st.label(), pk.dyn_smem, self.p.target.smem_per_block_optin);
                        }
                        continue;
                    };
                    let same = differing(&launch(sf, sk, m, &x[..m * kk])?, &one, &one_st, m).is_empty()
                        && differing(&launch(sf, sk, m, &x[..kk].repeat(m))?, &eq, &eq_st, m).is_empty();
                    ok &= same;
                    let gbs = if self.o.bench { Some(bytes as f64 / (time_width(sf, sk, m, bytes)? * 1e3)) } else { None };
                    case += &crate::estimate::staging_clause(st.label(), sk.dyn_smem, gbs, self.rows.gbs(&base), same);
                }
                self.push(&entry, case, if ok { err } else { f64::INFINITY }, us, bytes as f64);
            }
        }
        Ok(())
    }
}

/// A 12-bit HyperConnection down width check's weights (task 2.1): both matrices with escapes
/// planted as `hc_down` plants them and packed by thread, the columns whose large escapes the
/// check makes visible, and the rows such an escape dominates.
struct WidthPacked {
    pd: crate::bf12::Packed,
    pi: Option<crate::bf12::Packed>,
    /// Each matrix's large stream-boundary escape column of row 0 and the down limit row's last
    /// large escape column: the state there is 4 for every token and the norm weight 0.
    cols: Vec<usize>,
    /// Rows a large planted escape dominates, compared against f64 on their own (`down_err`).
    large: Vec<usize>,
}

impl WidthPacked {
    /// Plants the escapes in `ops`'s down and injection matrices (`l` and `inj` rows of `r`, `sn`
    /// streams), packs them, and sets the state and norm weight at the large escapes' columns.
    fn plant(ops: &mut crate::hc::Operands, entry: &str, l: usize, inj: usize, r: usize, sn: usize) -> Result<WidthPacked> {
        use crate::bf12::{self, Layout};
        let planted = bf12::plant_stream_escapes(&mut ops.w_down, l, r, sn);
        let planted_i = (inj > 0).then(|| bf12::plant_stream_escapes(&mut ops.w_inject, inj, r, sn));
        let pd = bf12::pack_in(Layout::ByThread, entry, &ops.w_down, l, r)?;
        let pi = if inj > 0 { Some(bf12::pack_in(Layout::ByThread, entry, &ops.w_inject, inj, r)?) } else { None };
        // A large escape (2^10 or more by construction) of `row`, at `col` when given, else its last.
        let large_col = |p: &bf12::Packed, row: usize, col: Option<usize>| p.row(row).1.iter().rev()
            .find(|e| (*e >> 7) & 0xff >= 137 && col.is_none_or(|c| (*e >> 16) as usize == c)).map(|e| (e >> 16) as usize);
        let width = r / sn;
        let mut cols: Vec<usize> = planted.limit_row.and_then(|row| large_col(&pd, row, None)).into_iter().collect();
        cols.extend((sn > 1).then(|| large_col(&pd, 0, Some(width))).flatten());
        cols.extend((sn > 2).then(|| pi.as_ref().and_then(|p| large_col(p, 0, Some(2 * width)))).flatten());
        for &c in &cols {
            (ops.state[c], ops.norm[c]) = (crate::hc::f2bf(4.0), 0.0);
        }
        let mut large: Vec<usize> = planted.limit_row.into_iter().chain(planted_i.and_then(|p| p.limit_row).map(|row| l + row)).collect();
        if sn > 1 {
            large.push(0);
            if inj > 0 {
                large.push(l);
            }
        }
        Ok(WidthPacked { pd, pi, cols, large })
    }
}

/// The down kernel's weight arguments: the BF16 matrices, or the 12-bit rows, row table and
/// escape table of the down matrix and, when the mixer has injection rows, of the injection matrix.
enum DownWeights {
    Bf16(CudaSlice<u16>, CudaSlice<u16>),
    Bf12(Vec<(CudaSlice<u8>, CudaSlice<u32>, CudaSlice<u32>)>),
}

impl DownWeights {
    /// The 12-bit buffers of `pd` with its row table and escape table given (so a check can pass a
    /// wrong one), and of `pi` as packed.
    fn bf12(s: &Arc<CudaStream>, pd: &crate::bf12::Packed, pi: Option<&crate::bf12::Packed>, table: &[u32], escapes: &[u32]) -> Result<DownWeights> {
        let mut v = vec![(s.memcpy_stod(&pd.rows)?, s.memcpy_stod(table)?, s.memcpy_stod(escapes)?)];
        if let Some(p) = pi {
            v.push((s.memcpy_stod(&p.rows)?, s.memcpy_stod(&p.table)?, s.memcpy_stod(&p.escapes)?));
        }
        Ok(DownWeights::Bf12(v))
    }

    fn push<'a>(&'a self, b: &mut cudarc::driver::LaunchArgs<'a>, null: &'a u64) {
        match self {
            DownWeights::Bf16(d, i) => {
                b.arg(d).arg(i);
            }
            DownWeights::Bf12(m) => {
                for i in 0..2 {
                    match m.get(i) {
                        Some((p, t, e)) => { b.arg(p).arg(t).arg(e); }
                        None => { b.arg(null).arg(null).arg(null); }
                    }
                }
            }
        }
    }
}

/// One input of the down kernel on the device: the state, the pending block output (passed as null
/// without a combine) and the injection logits.
struct DownIn {
    state: CudaSlice<u16>,
    block: CudaSlice<u16>,
    injection: CudaSlice<u16>,
    combine: bool,
}

impl DownIn {
    fn new(s: &Arc<CudaStream>, o: &crate::hc::Operands, combine: bool) -> Result<DownIn> {
        Ok(DownIn { state: s.memcpy_stod(&o.state)?, block: s.memcpy_stod(&o.block)?, injection: s.memcpy_stod(&o.injection)?, combine })
    }
}

/// The down kernel's three outputs on the device.
struct DownOut {
    state: CudaSlice<u16>,
    normalized: CudaSlice<u16>,
    y: CudaSlice<u16>,
}

impl DownOut {
    fn new(s: &Arc<CudaStream>, r: usize, n: usize) -> Result<DownOut> {
        Ok(DownOut { state: s.alloc_zeros::<u16>(r)?, normalized: s.alloc_zeros::<u16>(r)?, y: s.alloc_zeros::<u16>(n)? })
    }

    /// The down rows, the combined state and the normalized streams.
    fn read(&self, s: &Arc<CudaStream>) -> Result<(Vec<u16>, Vec<u16>, Vec<u16>)> {
        Ok((s.memcpy_dtov(&self.y)?, s.memcpy_dtov(&self.state)?, s.memcpy_dtov(&self.normalized)?))
    }
}

/// The 12-bit down kernel's six weight arguments: rows `p` with tables `t` and `e`, then the
/// injection matrix's three, or three nulls for a mixer without injection rows.
fn push_packed_down<'a>(b: &mut cudarc::driver::LaunchArgs<'a>, p: &'a cudarc::driver::CudaView<'a, u8>, t: &'a CudaSlice<u32>, e: &'a CudaSlice<u32>,
                        inject: Option<(&'a cudarc::driver::CudaView<'a, u8>, &'a CudaSlice<u32>, &'a CudaSlice<u32>)>, null: &'a u64) {
    b.arg(p).arg(t).arg(e);
    match inject {
        Some((p, t, e)) => { b.arg(p).arg(t).arg(e); }
        None => { b.arg(null).arg(null).arg(null); }
    }
}

/// One launch of a down kernel (BF16 or 12-bit, as `w` says) on one input.
fn launch_down(s: &Arc<CudaStream>, f: &CudaFunction, k: &KernelEntry, w: &DownWeights, din: &DownIn, nw: &CudaSlice<f32>, out: &mut DownOut) -> Result<()> {
    let null = 0u64;
    let mut b = s.launch_builder(f);
    w.push(&mut b, &null);
    b.arg(&din.state);
    if din.combine { b.arg(&din.block); } else { b.arg(&null); }
    b.arg(&din.injection).arg(nw).arg(&mut out.state).arg(&mut out.normalized).arg(&mut out.y);
    unsafe { b.launch(cfg(k.grid, k.block, k.dyn_smem))? };
    Ok(())
}

/// The down rows' error against the reference, with each of the `large` rows (whose planted large
/// escapes dominate them) checked on its own, so they do not widen the others' tolerance.
fn down_err(y: &[u16], want: &[f64], large: &[usize]) -> f64 {
    let rest: Vec<usize> = (0..y.len()).filter(|i| !large.contains(i)).collect();
    let pick = |idx: &[usize]| (to_f32(&idx.iter().map(|&i| y[i]).collect::<Vec<_>>()), idx.iter().map(|&i| want[i]).collect::<Vec<f64>>());
    let (g, w) = pick(&rest);
    large.iter().filter(|&&i| i < y.len()).fold(max_err(&g, &w), |e, &i| {
        let (g, w) = pick(&[i]);
        e.max(max_err(&g, &w))
    })
}

/// The shape of one HyperConnection mixer: `sn` streams of `h`, `l` low-rank rows, `n` down rows
/// (`l` plus the injection rows).
struct MixerDims {
    sn: usize,
    h: usize,
    l: usize,
    n: usize,
}

impl MixerDims {
    /// Weight bytes one copy of the down matrices holds: their BF16, or their packed rows (the
    /// tables are shared by every copy). A down-only timing rotates copies of these alone.
    fn down_bytes(&self, packed: bool) -> usize {
        let r = self.sn * self.h;
        if packed { (crate::bf12::rows_bytes(self.l, r) + crate::bf12::rows_bytes(self.n - self.l, r)) as usize } else { self.n * r * 2 }
    }

    /// Weight bytes one mixer's copy holds: the down matrices' and the up matrix's BF16.
    fn weight_bytes(&self, packed: bool) -> usize {
        self.down_bytes(packed) + self.sn * self.h * self.l * 2
    }

    /// Bytes one mixer reads per token, the row's bandwidth basis.
    fn decode_bytes(&self, packed: bool) -> f64 {
        let r = self.sn * self.h;
        (if packed { crate::bf12::decode_bytes(self.n, r) as usize } else { self.n * r * 2 } + r * self.l * 2) as f64
    }
}

/// Times `copies` rotations of one mixer (`kd` then the `up` kernel, or `kd` alone without one) in
/// engine `e`, back to back and, when `chained`, PDL-chained in one graph of whole rotations. Weights and activations are zero: a
/// packed down kernel reads zeroed 12-bit rows with zero tables (no escape codes), so the time is
/// the bytes'.
fn mixer_time(e: &Engine, ev: &Evictor, (kd, fd): (&KernelEntry, &CudaFunction), up: Option<(&KernelEntry, &CudaFunction)>, chained: bool, packed: bool,
              dims: &MixerDims, copies: usize) -> Result<(f64, Option<f64>)> {
    let s = e.stream().clone();
    let MixerDims { sn, h, l, n } = *dims;
    let r = sn * h;
    let (db, ub) = (n * r, r * l);
    let iters = 30.max(copies as u32);
    let (rd, ri) = (crate::bf12::rows_bytes(l, r) as usize, crate::bf12::rows_bytes(n - l, r) as usize);
    let (wd, wu) = (s.alloc_zeros::<u16>(if packed { 8 } else { copies * db })?, s.alloc_zeros::<u16>(if up.is_some() { copies * ub } else { ub })?);
    let (pd, pi) = (s.alloc_zeros::<u8>(if packed { copies * rd } else { 16 })?, s.alloc_zeros::<u8>(if packed { copies * ri.max(16) } else { 16 })?);
    let (td, ed) = (s.alloc_zeros::<u32>(crate::bf12::table_bytes(l) as usize / 4)?, s.alloc_zeros::<u32>((crate::bf12::escape_slots(l, r) as usize).max(1))?);
    let (ti, ei) = (s.alloc_zeros::<u32>(crate::bf12::table_bytes(n - l) as usize / 4)?, s.alloc_zeros::<u32>((crate::bf12::escape_slots(n - l, r) as usize).max(1))?);
    let null = 0u64;
    let ri16 = ri.max(16);
    // Copy `c`'s down weights: the BF16 matrices, or the packed rows of both.
    let views = |c: usize| {
        if packed {
            (wd.slice(0..8), wd.slice(0..8), pd.slice(c * rd..(c + 1) * rd), pi.slice(c * ri16..(c + 1) * ri16))
        } else {
            (wd.slice(c * db..c * db + l * r), wd.slice(c * db + l * r..(c + 1) * db), pd.slice(0..16), pi.slice(0..16))
        }
    };
    let (st, blk, inj) = (s.alloc_zeros::<u16>(r)?, s.alloc_zeros::<u16>(h)?, s.alloc_zeros::<u16>(sn)?);
    let nw = s.alloc_zeros::<f32>(r)?;
    let (mut so, mut no, mut y) = (s.alloc_zeros::<u16>(r)?, s.alloc_zeros::<u16>(r)?, s.alloc_zeros::<u16>(n)?);
    let mut out = s.alloc_zeros::<u16>(h)?;
    let us = time_us_rotated(&s, ev, iters, |i| {
        let c = i as usize % copies;
        let (a, b, pa, pb) = views(c);
        let u = if up.is_some() { wu.slice(c * ub..(c + 1) * ub) } else { wu.slice(0..ub) };
        let mut bd = s.launch_builder(fd);
        if packed { push_packed_down(&mut bd, &pa, &td, &ed, (n > l).then_some((&pb, &ti, &ei)), &null); } else { bd.arg(&a).arg(&b); }
        unsafe {
            bd.arg(&st).arg(&blk).arg(&inj).arg(&nw).arg(&mut so).arg(&mut no).arg(&mut y).launch(cfg(kd.grid, kd.block, kd.dyn_smem))?;
            if let Some((ku, fu)) = up {
                s.launch_builder(fu).arg(&u).arg(&y).arg(&no).arg(&mut out).launch(cfg(ku.grid, ku.block, ku.dyn_smem))?;
            }
        }
        Ok(())
    })?;
    let pdl = if chained {
        Some(time_us_pdl(e, pdl_iters(copies), |i, ch| {
            let c = i as usize % copies;
            let (a, b, pa, pb) = views(c);
            let u = if up.is_some() { wu.slice(c * ub..(c + 1) * ub) } else { wu.slice(0..ub) };
            unsafe {
                let mut bd = ch.launch(fd)?;
                if packed { push_packed_down(&mut bd, &pa, &td, &ed, (n > l).then_some((&pb, &ti, &ei)), &null); } else { bd.arg(&a).arg(&b); }
                bd.arg(&st).arg(&blk).arg(&inj).arg(&nw).arg(&mut so).arg(&mut no).arg(&mut y).launch(cfg(kd.grid, kd.block, kd.dyn_smem))?;
                if let Some((ku, fu)) = up {
                    ch.launch(fu)?.arg(&u).arg(&y).arg(&no).arg(&mut out).launch(cfg(ku.grid, ku.block, ku.dyn_smem))?;
                }
            }
            Ok(())
        })?)
    } else { None };
    Ok((us, pdl))
}

/// Times the BF16 down kernel `f` (in its own engine `e`) over `copies` rotated copies of the
/// checked weights with the checked first input: back to back, and, when `chained` (the decode
/// graph captures it behind a programmatic edge), chained by PDL in one graph of whole rotations,
/// as the 12-bit kernel's rows are. Also says whether the last timed launch still gave the checked
/// down rows `want`.
#[allow(clippy::too_many_arguments)]
fn hc_time_bf16(e: &Engine, ev: &Evictor, f: &CudaFunction, k: &KernelEntry, chained: bool, ops: &crate::hc::Operands, inj: usize, din: &DownIn,
                nw: &CudaSlice<f32>, want: &[u16], copies: usize) -> Result<(f64, Option<f64>, bool)> {
    let s = e.stream().clone();
    let r = ops.state.len();
    let (ld, li) = (ops.w_down.len(), ops.w_inject.len());
    let bd = s.memcpy_stod(&ops.w_down.repeat(copies))?;
    let bi = s.memcpy_stod(&if inj > 0 { ops.w_inject.repeat(copies) } else { vec![0u16; 8] })?;
    let mut out = DownOut::new(&s, r, want.len())?;
    let null = 0u64;
    let launch_cfg = cfg(k.grid, k.block, k.dyn_smem);
    let mut one = |i: u32, b: cudarc::driver::LaunchArgs<'_>| -> Result<()> {
        // Shortened to this call, so the builder can take the slices made here.
        let mut b: cudarc::driver::LaunchArgs<'_> = b;
        let c = i as usize % copies;
        let vd = bd.slice(c * ld..(c + 1) * ld);
        let vi = if inj > 0 { bi.slice(c * li..(c + 1) * li) } else { bi.slice(0..8) };
        b.arg(&vd).arg(&vi).arg(&din.state);
        if din.combine { b.arg(&din.block); } else { b.arg(&null); }
        b.arg(&din.injection).arg(nw).arg(&mut out.state).arg(&mut out.normalized).arg(&mut out.y);
        unsafe { b.launch(launch_cfg)? };
        Ok(())
    };
    let plain = time_us_rotated(&s, ev, 30.max(copies as u32), |i| one(i, s.launch_builder(f)))?;
    let pdl = if chained { Some(time_us_pdl(e, pdl_iters(copies), |i, ch| one(i, ch.launch(f)?))?) } else { None };
    drop(one);
    Ok((plain, pdl, s.memcpy_dtov(&out.y)? == want))
}

unsafe extern "C" fn wait_for_gate(arg: *mut std::ffi::c_void) {
    // SAFETY: `HostGate::close` passed one strong count of this gate's flag, released here.
    let closed = unsafe { std::sync::Arc::from_raw(arg as *const std::sync::atomic::AtomicBool) };
    while closed.load(std::sync::atomic::Ordering::Acquire) {
        std::thread::yield_now();
    }
}

/// Holds a stream at a host function until dropped: work queued on the stream after `close` waits.
/// Each gate has its own flag, which the callback keeps alive until it returns.
struct HostGate(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl HostGate {
    fn close(s: &CudaStream) -> Result<Self> {
        let closed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let arg = std::sync::Arc::into_raw(closed.clone()) as *mut std::ffi::c_void;
        // SAFETY: the callback makes no CUDA call and owns the count passed in `arg`; `Drop` opens
        // the gate on every path, so the stream is released.
        let r = unsafe { cudarc::driver::result::stream::launch_host_function(s.cu_stream(), wait_for_gate, arg) };
        if r.is_err() {
            // The callback will never run: take its count back.
            drop(unsafe { std::sync::Arc::from_raw(arg as *const std::sync::atomic::AtomicBool) });
        }
        r?;
        Ok(HostGate(closed))
    }
}

impl Drop for HostGate {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// One row of `x . W^T` in f64 for row-major `W` of `n` rows, split across threads.
/// `f(0..n)` over the host's threads, in order.
fn par_map(n: usize, f: impl Fn(usize) -> f64 + Sync) -> Vec<f64> {
    let mut out = vec![0f64; n];
    let chunk = n.div_ceil(std::thread::available_parallelism().map_or(4, |t| t.get())).max(1);
    std::thread::scope(|sc| {
        for (c, o) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            sc.spawn(move || for (i, v) in o.iter_mut().enumerate() { *v = f(c * chunk + i) });
        }
    });
    out
}

fn gemm_row(x: &[u16], w: &[u16], n: usize) -> Vec<f64> {
    crate::reference::gemv(w, n, x)
}

// Scalar reference for Random123 Philox4x32-10.
fn philox_words(group: u32, step: u64, seed: u64) -> [u32; 4] {
    let mut counter = [group, 0, step as u32, (step >> 32) as u32];
    let (mut k0, mut k1) = (seed as u32, (seed >> 32) as u32);
    for _ in 0..10 {
        let a = u64::from(counter[0]) * 0xd2511f53;
        let b = u64::from(counter[2]) * 0xcd9e8d57;
        counter = [(b >> 32) as u32 ^ counter[1] ^ k0, b as u32,
                   (a >> 32) as u32 ^ counter[3] ^ k1, a as u32];
        k0 = k0.wrapping_add(0x9e3779b9);
        k1 = k1.wrapping_add(0xbb67ae85);
    }
    counter
}

fn temperature_reference(logits: &[u16], temp: f64, seed: u64, step: u64) -> usize {
    temperature_reference_excluding(logits, temp, seed, step, None)
}

/// [`temperature_reference`] over every token but `exclude`, with the same noise: the verify
/// pass's draw from a row's distribution with its rejected draft removed (design D4).
fn temperature_reference_excluding(logits: &[u16], temp: f64, seed: u64, step: u64, exclude: Option<usize>) -> usize {
    let top = logits.iter().enumerate().filter(|&(i, _)| Some(i) != exclude).map(|(_, &x)| f64::from(bf2f(x))).fold(f64::NEG_INFINITY, f64::max);
    let mut best = None;
    for (group, chunk) in logits.chunks(4).enumerate() {
        for (lane, (&raw, bits)) in chunk.iter().zip(philox_words(group as u32, step, seed)).enumerate() {
            let logit = f64::from(bf2f(raw));
            if Some(group * 4 + lane) == exclude || logit.is_nan() || (top == f64::INFINITY && logit != top) {
                continue;
            }
            let uniform = (f64::from(bits >> 9) + 0.5) / 8_388_608.0;
            let noise = -(-uniform.ln()).ln();
            let score = if top == f64::INFINITY { noise }
                else if top == f64::NEG_INFINITY { 0.0 }
                else { (logit - top) + temp * noise };
            if best.is_none_or(|(score_best, _)| score > score_best) {
                best = Some((score, group * 4 + lane));
            }
        }
    }
    best.map_or(0, |(_, token)| token)
}

#[cfg(test)]
#[test]
fn hc_timings_rotate_at_least_three_l2s_of_the_bytes_they_read() {
    // Flash Next's injecting mixer: 4 streams of 2,560, 320 low-rank rows, 324 down rows.
    let dims = MixerDims { sn: 4, h: 2560, l: 320, n: 324 };
    for l2 in [16usize << 20, 24 << 20] {
        for packed in [false, true] {
            // A down-only timing reads only the down rows; the mixer reads the up matrix as well.
            for read in [dims.down_bytes(packed), dims.weight_bytes(packed)] {
                let copies = crate::mx8::bench_copies(read, l2);
                assert!(copies * read >= 3 * l2, "L2 {l2}, packed {packed}: {copies} copies of {read} bytes");
            }
        }
    }
    // The packed down rows alone are 12-bit: three quarters of the BF16 matrices.
    assert_eq!(dims.down_bytes(true) * 4, dims.down_bytes(false) * 3);
}

#[test]
fn pdl_iters_are_whole_rotations() {
    // codex-review on PR #114: 14 copies take 42 iterations, so a replay ends on copy 13.
    assert_eq!(pdl_iters(14), 42);
    assert_eq!(pdl_iters(12), 36);
    assert_eq!(pdl_iters(8), 32);
    assert_eq!(pdl_iters(30), 30);
    assert_eq!(pdl_iters(40), 40);
    assert_eq!((pdl_iters(14) - 1) % 14, 13);
}

#[cfg(test)]
#[test]
fn a_spread_is_nearest_rank_and_ignores_launch_order() {
    let slow_first: Vec<f64> = (0..COLD_LAUNCHES).rev().map(|i| i as f64).collect();
    let t = Spread::of(slow_first);
    assert_eq!(t, Spread { median: 20.0, p10: 4.0, p90: 36.0 });
    assert_eq!(t.to_string(), "p10-p90 4.0-36.0 us");
    // A quarter of the launches at twice the time move the 90th percentile and not the median.
    let t = Spread::of((0..COLD_LAUNCHES).map(|i| if i % 4 == 0 { 200.0 } else { 100.0 }).collect());
    assert_eq!(t, Spread { median: 100.0, p10: 100.0, p90: 200.0 });
    assert_eq!(Spread::of(vec![7.0]), Spread { median: 7.0, p10: 7.0, p90: 7.0 });
    // Of seven, the 90th percentile is the seventh.
    let t = Spread::of(vec![100.0, 100.0, 200.0, 100.0, 100.0, 100.0, 100.0]);
    assert_eq!(t, Spread { median: 100.0, p10: 100.0, p90: 200.0 });
}

#[cfg(test)]
#[test]
fn philox_matches_random123_zero_vector() {
    // https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors
    assert_eq!(philox_words(0, 0, 0), [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
}

/// Runs every check; returns the result rows. Callers decide pass/fail with `TOL`.
pub fn run(p: &Plan, g: &Generated, e: &Engine, o: &Opts) -> Result<Vec<Row>> {
    crate::codegen::require_generated(g, &p.model.arch)?;
    // One stream, no cross-stream hazards: skip cudarc's per-argument event bookkeeping.
    unsafe { e.ctx().disable_event_tracking() };
    let rows = crate::estimate::Rows::default();
    let ev = if o.bench { Some(Evictor::new(e, &o.cuda_include, p.target.l2_bytes)?) } else { None };
    let mut c = Ctx { p, g, e, o, rng: Rng(o.seed | 1), rows: &rows, ev: ev.as_ref() };
    // A prefill kernel the plan schedules but the manifest lacks would otherwise be skipped silently,
    // while `generate` needs it.
    for name in crate::codegen::missing_prefill_kernels(p, g) {
        c.push(&name, "planned, but missing from the manifest".into(), f64::INFINITY, None, 0.0);
    }
    c.rmsnorm().context("rmsnorm")?;
    c.rope().context("rope_kv_append")?;
    c.attention().context("attention")?;
    c.silu().context("silu_mul")?;
    c.residual().context("residual_add")?;
    c.token_kernels().context("embed_gather and argmax_advance")?;
    c.temperature_sampler().context("temperature sampler")?;
    c.verify_rows().context("verify pass header and per-row results")?;
    c.accept().context("speculative round acceptance")?;
    c.state_select().context("speculative round rollback")?;
    c.ple_history_save().context("verify pass PLE save")?;
    c.gemvs().context("gemv")?;
    c.width_gemvs().context("gemv width variants")?;
    c.mtp_input().context("MTP input fusion")?;
    c.hc_widths().context("HyperConnection width variants")?;
    c.fp4_widths().context("NVFP4 width variants")?;
    c.router_widths().context("MoE router width variants")?;
    c.moe_mixed_widths().context("F9 MoE width variants")?;
    c.gdn_recurrence().context("gdn recurrence")?;
    c.gdn_widths().context("gdn recurrence width variants")?;
    c.qsa_indexer().context("qsa indexer")?;
    c.qsa_attention().context("qsa sparse attention")?;
    c.qsa_draft_selection().context("MTP draft selection reuse")?;
    c.qsa_attention_shared().context("qsa sparse attention over a shared draft's list")?;
    c.qsa_append().context("qsa q/k norm, rope and kv append")?;
    c.ple_gather().context("ple ngram gather")?;
    c.ple_rows().context("ple ngram rows")?;
    c.ple_conv().context("ple conv, norm and apply")?;
    c.moe_router().context("moe router")?;
    c.moe_layer().context("moe layer")?;
    c.gemms().context("prefill gemm")?;
    c.mx8_gemms().context("mxfp8 prefill gemm")?;
    c.moe_prefill().context("grouped nvfp4 prefill")?;
    c.moe_layer_prefill().context("moe prefill layer")?;
    c.input_prefill().context("embedding and PLE prefill")?;
    c.ple_prefill_rows().context("PLE prefill rows from the resident table")?;
    c.hc_prefill().context("HyperConnection mixer prefill")?;
    c.qsa_prefill().context("QSA prefill")?;
    c.gdn_prefill().context("Gated DeltaNet prefill")?;
    c.decode_step().context("decode step")?;
    c.prefill_attention().context("prefill attention")?;
    c.prefill_step().context("prefill step")?;
    // A check whose kernel lookup fails returns without a row, so a generated kernel that is not
    // loaded, or whose check no longer runs, fails here instead of dropping out of the table.
    Ok(rows.finish(g, |name| e.func(name).is_some()))
}

/// The width F9 layer's rows alone, for a test that checks a model of another shape.
pub fn moe_width_rows(p: &Plan, g: &Generated, e: &Engine, o: &Opts) -> Result<Vec<Row>> {
    let rows = crate::estimate::Rows::default();
    let mut c = Ctx { p, g, e, o, rng: Rng(o.seed | 1), rows: &rows, ev: None };
    c.moe_mixed_widths()?;
    drop(c);
    Ok(rows.take())
}

/// One `verify-weights` result row.
pub struct WeightRow {
    pub linear: String,
    pub case: String,
    pub err: Option<f64>,
    pub us: Option<f64>,
    pub gbs: Option<f64>,
}

pub struct WeightReport {
    pub rows: Vec<WeightRow>,
    pub load_secs: f64,
    pub bytes_copied: u64,
    /// `MemAvailable` that the upload's admission check read, under the lock right before allocating.
    pub mem_available_before_load: u64,
    /// `MemAvailable` sampled by `upload` while the weights were resident. The weights are freed
    /// when `verify_weights` returns, so a sample taken by the caller would overstate headroom.
    pub mem_available_after_load: Option<u64>,
}

/// GEMVs on real checkpoint weights against an f64 reference, timed across all layers. The caller
/// holds `admission` until this returns: the reference's scratch is allocated after the upload, and
/// the admission covers it (`load_overhead_bytes` with `verifying`).
pub fn verify_weights(
    p: &Plan,
    g: &Generated,
    e: &Engine,
    ck: &crate::weights::Checkpoint,
    b: &crate::weights::Binding,
    seed: u64,
    admission: &crate::weights::Admission,
) -> Result<WeightReport> {
    use crate::device_weights::upload;
    unsafe { e.ctx().disable_event_tracking() };
    let s = e.stream().clone();
    let mut rng = Rng(seed | 1);
    let last = p.model.layers.saturating_sub(1);
    let dw = upload(&s, ck, b, admission, true)?;
    let mut rep = WeightReport {
        rows: vec![],
        load_secs: dw.load_secs,
        bytes_copied: dw.bytes_copied,
        mem_available_before_load: dw.mem_available_before,
        mem_available_after_load: dw.mem_available_after,
    };
    {
        for linear in ["qkv_proj", "o_proj", "gate_up_proj", "down_proj", "lm_head"] {
            let entry = format!("gemv_{linear}");
            let (k, f) = kernel(g, e, &entry).with_context(|| format!("{entry} was not generated"))?;
            let bound: Vec<&crate::weights::BoundLinear> = b.linears.iter().filter(|l| l.linear == linear).collect();
            let (n, kk) = (bound[0].n, bound[0].k);
            let x = rng.bf16(kk);
            let xf: Vec<f64> = x.iter().map(|&v| bf2f(v) as f64).collect();
            let dx = s.memcpy_stod(&x)?;
            let mut dy = s.alloc_zeros::<u16>(n)?;
            // Correctness on the first and last layer (or lm_head).
            for bl in bound.iter().filter(|l| l.layer.is_none_or(|i| i == 0 || i == last)) {
                let w = dw.linears[&bl.key()].ptr;
                unsafe { s.launch_builder(f).arg(&w).arg(&dx).arg(&mut dy).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                let got = to_f32(&s.memcpy_dtov(&dy)?);
                // Streams the weights from the checkpoint in bounded chunks (no full f64 copy).
                let r = crate::weights::reference_gemv(ck, bl, &xf)?;
                let case = match bl.layer { Some(i) => format!("layer {i}"), None => "-".into() };
                rep.rows.push(WeightRow { linear: linear.into(), case, err: Some(max_err(&got, &r)), us: None, gbs: None });
            }
            // Timing: rotate through every layer's copy of this linear (naturally larger than L2).
            let ptrs: Vec<u64> = bound.iter().map(|l| dw.linears[&l.key()].ptr).collect();
            let bytes = (n * kk * 2) as f64;
            let iters = (ptrs.len() as u32).max(20);
            let us = time_us(&s, iters, |i| {
                let w = ptrs[i as usize % ptrs.len()];
                unsafe { s.launch_builder(f).arg(&w).arg(&dx).arg(&mut dy).launch(cfg(k.grid, k.block, k.dyn_smem))? };
                Ok(())
            })?;
            rep.rows.push(WeightRow { linear: linear.into(), case: format!("all {} copies", ptrs.len()), err: None, us: Some(us), gbs: Some(bytes / (us * 1e3)) });
        }
    }
    // Give the weights back before the caller drops the admission. cudarc frees into the stream's
    // memory pool (`cuMemFreeAsync`), which returns memory to the system only at a synchronize, so
    // without this a queued load would be admitted while `MemAvailable` still counts these weights
    // and be refused for memory that is about to be free (measured on spark-5).
    drop(dw);
    s.synchronize()?;
    Ok(rep)
}

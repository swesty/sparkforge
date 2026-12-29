//! `load-weights --draft-head` (weight-loading "The draft head can be loaded and checked alone"):
//! loads only the 4-bit copy of `lm_head` that draft kernels read, reads all of it back, and runs
//! its generated GEMV on it at one row. The scores are held to an f64 product of codes and scales
//! quantized on the host; the distance to the BF16 matrix's own product is the copy's quantization
//! error, reported and not judged. The whole model is not loaded, so it runs beside other GPU users.
use crate::config::ModelSpec;
use crate::load_plan::{self, Bf12Pass, PleMode};
use crate::plan;
use crate::reference::{bf2f, f2bf};
use crate::runtime::Engine;
use crate::weights::{self, Checkpoint};
use anyhow::{ensure, Context, Result};
use cudarc::driver::{LaunchConfig, PushKernelArg};

/// What the check found.
pub struct Report {
    pub bytes: u64,
    pub load_secs: f64,
    pub read_back: load_plan::Verified,
    /// Largest |kernel - f64 product of the copy| over the largest score.
    pub err: f64,
    /// The same of the copy's f64 product against the BF16 matrix's, and its root mean square over
    /// the scores' root mean square.
    pub quant_max: f64,
    pub quant_rms: f64,
}

impl Report {
    pub fn line(&self) -> String {
        format!("draft head: {:.1} MB quantized to NVFP4 and copied in {:.2} s; read back {} pieces of {} buffers ({:.1} MB), all as the host quantizer gives them\n\
                 gemv_lm_head_draft on the loaded copy: error {:.2e} against its f64 product (limit {:.2e})\n\
                 quantization, for a random activation: the copy's scores are off the BF16 matrix's by {:.2e} rms of their rms, at most {:.2e} of the largest",
            self.bytes as f64 / 1e6, self.load_secs, self.read_back.pieces, self.read_back.buffers, self.read_back.bytes as f64 / 1e6,
            self.err, crate::verify::TOL, self.quant_rms, self.quant_max)
    }
}

/// Loads the copy of `ck`'s `lm_head` and checks it. Fails when a byte or a score is wrong.
pub fn check(spec: &ModelSpec, ck: &Checkpoint, cuda_include: &str, seed: u64) -> Result<Report> {
    let p = plan::build(spec, &crate::target::GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![] }).with_draft_head(&[])?;
    let g = crate::codegen::draft_head_module(&p).context("the plan has a draft head")?;
    let gemv = p.draft_head().context("the plan has a draft head")?;
    let fp4 = gemv.fp4.as_ref().context("the draft head is an NVFP4 GEMV")?;
    let (n, k) = (gemv.n as usize, gemv.k as usize);

    let full = load_plan::plan(ck, spec, PleMode::Disk)?;
    let tensor = full.head_tensor().context("the checkpoint has no untied lm_head.weight")?.to_string();
    let lp = full.draft_head_only(ck)?;
    let samples = load_plan::samples_with(&lp, ck, u64::MAX, load_plan::VERIFY_EDGE_BYTES);
    let staging = lp.staging_bytes(ck, weights::STAGING_BYTES);
    // The kernel check holds the host's own copy, the BF16 matrix and the packed scratch of the GEMV.
    let scratch = load_plan::host_scratch_bytes(&lp, ck, staging, &samples) + lp.bytes + 2 * (n * k) as u64 + fp4.workspace_bytes + fp4.counter_bytes;
    let admission = weights::admit(&weights::admission_lock()?, lp.bytes, scratch, weights::mem_available, weights::ADMISSION_WAIT)?;

    let e = Engine::load(&g, cuda_include)?;
    let s = e.stream().clone();
    admission.confirm(lp.bytes, scratch, weights::mem_available)?;
    let mut gpu = crate::device_weights::Gpu(s.clone());
    let t = std::time::Instant::now();
    let bufs = load_plan::load_in(&mut gpu, ck, &lp, usize::try_from(staging)?, load_plan::PREFETCH_BYTES, &mut Bf12Pass::default())?;
    s.synchronize()?;
    let load_secs = t.elapsed().as_secs_f64();
    let read_back = load_plan::verify_samples(&mut gpu, ck, &lp, &bufs, &samples)?;

    // One activation of roughly unit normal values (the sum of 12 uniforms).
    let mut rng = crate::fp4::Rng(seed | 1);
    let x: Vec<u16> = (0..k).map(|_| f2bf((0..12).map(|_| (rng.next() >> 40) as f32 / (1u32 << 24) as f32).sum::<f32>() - 6.0)).collect();
    let xd: Vec<f64> = x.iter().map(|&v| f64::from(bf2f(v))).collect();
    let copy = load_plan::quantize_nvfp4(ck, &tensor, n, k)?;
    let ops = crate::fp4::Operands { n, k, experts: 1, codes: copy.codes, scales: copy.scales, gscale: vec![copy.gscale] };
    let want = ops.reference(fp4, &[], &xd)?;
    drop(ops);

    let entry = &g.kernels[0];
    let f = e.func(&entry.entry).with_context(|| format!("{} is not in the module", entry.entry))?;
    let (dx, ids) = (s.memcpy_stod(&x)?, s.memcpy_stod(&[0i32])?);
    let mut dy = s.memcpy_stod(&vec![0xffffu16; n])?;
    let mut part = s.alloc_zeros::<f32>((fp4.workspace_bytes as usize / 4).max(1))?;
    let mut cnt = s.alloc_zeros::<u32>((fp4.counter_bytes as usize / 4).max(1))?;
    let launch = LaunchConfig { grid_dim: (entry.grid[0], entry.grid[1], entry.grid[2]), block_dim: (entry.block, 1, 1), shared_mem_bytes: entry.dyn_smem };
    // SAFETY: the buffers have the sizes the plan gives this kernel, in its argument order (`FP4_ARGS`).
    unsafe {
        s.launch_builder(f).arg(&bufs[0]).arg(&bufs[1]).arg(&bufs[2]).arg(&ids).arg(&dx).arg(&mut dy).arg(&mut part).arg(&mut cnt).launch(launch)?
    };
    let got: Vec<f64> = s.memcpy_dtov(&dy)?.iter().map(|&v| f64::from(bf2f(v))).collect();
    let largest = |v: &[f64]| v.iter().fold(0f64, |m, x| m.max(x.abs())).max(1e-30);
    let off = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f64, |m, d| if d.is_finite() { m.max(d) } else { f64::INFINITY }) / largest(b);
    let err = off(&got, &want);
    ensure!(err <= crate::verify::TOL, "gemv_lm_head_draft on the loaded copy is off its f64 product by {err:.2e}, above {:.2e}", crate::verify::TOL);

    let exact = bf16_product(ck, &tensor, n, k, &xd)?;
    let rms = |v: &mut dyn Iterator<Item = f64>| (v.map(|d| d * d).sum::<f64>() / n as f64).sqrt();
    let quant_rms = rms(&mut want.iter().zip(&exact).map(|(a, b)| a - b)) / rms(&mut exact.iter().copied()).max(1e-30);
    drop(admission);
    Ok(Report { bytes: lp.bytes, load_secs, read_back, err, quant_max: off(&want, &exact), quant_rms })
}

/// The f64 product of BF16 tensor `tensor` (`n` x `k`) and `x`.
fn bf16_product(ck: &Checkpoint, tensor: &str, n: usize, k: usize, x: &[f64]) -> Result<Vec<f64>> {
    let mut w = vec![0u8; 2 * n * k];
    ck.read_range(&ck.tensors[tensor], 0, &mut w)?;
    let mut y = vec![0f64; n];
    let per = n.div_ceil(load_plan::FILL_THREADS);
    std::thread::scope(|sc| {
        for (rows, out) in w.chunks(per * 2 * k).zip(y.chunks_mut(per)) {
            sc.spawn(move || {
                for (row, o) in rows.chunks_exact(2 * k).zip(out) {
                    *o = row.as_chunks::<2>().0.iter().zip(x).map(|(b, x)| f64::from(bf2f(u16::from_le_bytes(*b))) * x).sum();
                }
            });
        }
    });
    Ok(y)
}

//! Make a validated checkpoint readable by the generated kernels on GB10 (`--features cuda`).
//!
//! Every linear is copied into one GPU allocation; fused linears are packed in kernel row order
//! (q|k|v, gate|up). Reading the memory-mapped file in place through ATS was measured and
//! rejected: see openspec/changes/add-weight-loading/design.md, decision 2.
use crate::weights::{bytes_to_copy, load_overhead_bytes, mem_available, Admission, Binding, BoundLinear, Checkpoint, STAGING_BYTES};
use anyhow::{Context, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

pub struct DeviceTensor {
    /// Device address kernels receive.
    pub ptr: u64,
    pub bytes: usize,
    _owned: CudaSlice<u8>,
}

pub struct DeviceWeights {
    /// Keyed by `BoundLinear::key()` (for example `layers.0.o_proj`, `lm_head`).
    pub linears: HashMap<String, DeviceTensor>,
    pub bytes_copied: u64,
    pub load_secs: f64,
    /// `MemAvailable` that `Admission::confirm` checked, under the lock right before allocating.
    pub mem_available_before: u64,
    /// `MemAvailable` sampled right after the copy, while every allocation above is live.
    pub mem_available_after: Option<u64>,
}

/// Copies every linear of `b` into GPU memory. `admission` comes from `weights::admit_load`,
/// taken before the CUDA context was created. Before allocating, `upload` confirms the admission
/// covers this binding in this mode (`verifying` adds the reference's scratch) and that CUDA
/// startup left the headroom. It only borrows the admission: the caller holds it until every
/// admitted allocation is made, including the verification scratch allocated after the copy, so a
/// concurrent load's guard sees all of this one's memory as used (codex-review round 3 on #13).
pub fn upload(stream: &Arc<CudaStream>, ck: &Checkpoint, b: &Binding, admission: &Admission, verifying: bool) -> Result<DeviceWeights> {
    let mem_available_before = admission.confirm(bytes_to_copy(ck, b), load_overhead_bytes(b, verifying), mem_available)?;
    let t0 = Instant::now();
    let mut out = DeviceWeights { linears: HashMap::new(), bytes_copied: 0, load_secs: 0.0, mem_available_before, mem_available_after: None };
    let mut buf = vec![0u8; STAGING_BYTES as usize];
    for l in &b.linears {
        let t = copy_linear(stream, ck, l, &mut buf).with_context(|| format!("copying {}", l.key()))?;
        out.bytes_copied += t.bytes as u64;
        out.linears.insert(l.key(), t);
    }
    stream.synchronize()?;
    out.load_secs = t0.elapsed().as_secs_f64();
    out.mem_available_after = mem_available();
    Ok(out)
}

/// A dense BF16 checkpoint in GPU memory for the decode runtime: every linear (fused in kernel row
/// order), every other tensor the step reads, and their addresses as the step takes them.
pub struct DenseDevice {
    _linears: DeviceWeights,
    _others: HashMap<String, DeviceTensor>,
    ptrs: crate::forward::WeightPtrs,
    pub bytes_copied: u64,
    pub load_secs: f64,
    /// `MemAvailable` that the admission check read right before allocating.
    pub mem_available_before: u64,
}

/// Copies `b` for the decode runtime. `admission` comes from `weights::admit_runtime` with the
/// same `runtime_bytes`; it is confirmed for everything this copies plus the runtime's buffers
/// before any allocation, and the caller holds it until the runtime has allocated them.
pub fn upload_dense(stream: &Arc<CudaStream>, ck: &Checkpoint, b: &Binding, m: &crate::config::ModelSpec, admission: &Admission, runtime_bytes: u64) -> Result<DenseDevice> {
    use crate::forward::{LayerPtrs, WeightPtrs};
    let mem_available_before = admission.confirm(crate::weights::dense_bytes(ck, b), STAGING_BYTES + runtime_bytes, mem_available)?;
    let t0 = Instant::now();
    let linears = upload(stream, ck, b, admission, false)?;
    let mut others = HashMap::new();
    let mut buf = vec![0u8; STAGING_BYTES as usize];
    let mut bytes = linears.bytes_copied;
    for name in &b.others {
        let t = copy_parts(stream, ck, std::slice::from_ref(name), &mut buf).with_context(|| format!("copying {name}"))?;
        bytes += t.bytes as u64;
        others.insert(name.clone(), t);
    }
    stream.synchronize()?;
    let lin = |key: String| linears.linears.get(&key).map(|t| t.ptr).with_context(|| format!("{key} was not uploaded"));
    let oth = |name: String| others.get(&name).map(|t| t.ptr).with_context(|| format!("{name} was not uploaded"));
    let layers = (0..m.layers)
        .map(|l| {
            Ok(LayerPtrs {
                attn_norm: oth(format!("model.layers.{l}.input_layernorm.weight"))?,
                qkv: lin(format!("layers.{l}.qkv_proj"))?,
                o_proj: lin(format!("layers.{l}.o_proj"))?,
                mlp_norm: oth(format!("model.layers.{l}.post_attention_layernorm.weight"))?,
                gate_up: lin(format!("layers.{l}.gate_up_proj"))?,
                down: lin(format!("layers.{l}.down_proj"))?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let ptrs = WeightPtrs {
        embed: oth("model.embed_tokens.weight".into())?,
        embed_rows: m.vocab as usize,
        final_norm: oth("model.norm.weight".into())?,
        lm_head: lin("lm_head".into())?,
        layers,
    };
    Ok(DenseDevice { _linears: linears, _others: others, ptrs, bytes_copied: bytes, load_secs: t0.elapsed().as_secs_f64(), mem_available_before })
}

impl crate::forward::DeviceWeights for DenseDevice {
    fn weight_ptrs(&self) -> &crate::forward::WeightPtrs {
        &self.ptrs
    }
}

fn copy_linear(stream: &Arc<CudaStream>, ck: &Checkpoint, l: &BoundLinear, buf: &mut [u8]) -> Result<DeviceTensor> {
    copy_parts(stream, ck, &l.parts, buf)
}

/// Copies the named tensors back to back into one GPU allocation.
fn copy_parts(stream: &Arc<CudaStream>, ck: &Checkpoint, parts: &[String], buf: &mut [u8]) -> Result<DeviceTensor> {
    let l_parts = parts;
    let total: usize = l_parts.iter().map(|p| ck.tensors.get(p).map_or(0, |t| t.len() as usize)).sum();
    anyhow::ensure!(l_parts.iter().all(|p| ck.tensors.contains_key(p)), "a tensor in {l_parts:?} is not in the checkpoint");
    let mut dst = unsafe { stream.alloc::<u8>(total)? };
    let mut off = 0;
    for p in l_parts {
        let t = &ck.tensors[p];
        let mut done = 0u64;
        while done < t.len() {
            let n = (t.len() - done).min(buf.len() as u64) as usize;
            ck.read_range(t, done, &mut buf[..n])?;
            // A copy from pageable host memory returns once the source has been staged, so `buf` can
            // be reused for the next piece immediately.
            stream.memcpy_htod(&buf[..n], &mut dst.slice_mut(off..off + n))?;
            off += n;
            done += n as u64;
        }
    }
    let ptr = {
        let (p, _sync) = dst.device_ptr(stream);
        p
    };
    Ok(DeviceTensor { ptr, bytes: total, _owned: dst })
}

/// The GPU as a `load_plan::Device`: one stream-ordered allocation per buffer.
pub struct Gpu(pub Arc<CudaStream>);

impl crate::load_plan::Device for Gpu {
    type Buf = CudaSlice<u8>;
    fn alloc(&mut self, bytes: usize) -> Result<CudaSlice<u8>> {
        Ok(unsafe { self.0.alloc::<u8>(bytes)? })
    }
    fn write(&mut self, buf: &mut CudaSlice<u8>, off: usize, src: &[u8]) -> Result<()> {
        // From pageable memory the copy returns once `src` is staged, so it can be reused at once.
        self.0.memcpy_htod(src, &mut buf.slice_mut(off..off + src.len()))?;
        Ok(())
    }
    fn read(&mut self, buf: &CudaSlice<u8>, off: usize, dst: &mut [u8]) -> Result<()> {
        self.0.memcpy_dtoh(&buf.slice(off..off + dst.len()), dst)?;
        self.0.synchronize()?;
        Ok(())
    }
}


/// A hybrid checkpoint resident in GPU memory.
pub struct HybridWeights {
    /// One allocation per `LoadPlan` buffer, in its order.
    pub buffers: Vec<CudaSlice<u8>>,
    pub load_secs: f64,
    /// `MemAvailable` that `Admission::confirm` checked, under the lock right before allocating.
    pub mem_available_before: u64,
    /// `MemAvailable` right after the copy, with every buffer live.
    pub mem_available_after: Option<u64>,
    pub verified: crate::load_plan::Verified,
    pub verify_secs: f64,
    /// Per routed-expert group (`layers.<l>.mlp.experts`), its scale bytes that are zero or
    /// subnormal E4M3 (`load_plan::Bf12Pass::nonnormal_scales`).
    pub nonnormal_scales: std::collections::BTreeMap<String, u64>,
    /// Per routed-expert group, what a grouped prefill launch checks of its scales
    /// (`load_plan::Bf12Pass::layer_scales`).
    pub layer_scales: std::collections::BTreeMap<String, crate::moe_prefill::LayerScales>,
}

/// Copies every buffer of `plan` into GPU memory, then reads samples back and compares them with
/// the checkpoint (`load_plan::verify`). `admission` must cover `plan.bytes` plus `overhead`; it is
/// confirmed against `MemAvailable` before the first allocation.
/// `staging` is the host staging size (`LoadPlan::staging_bytes`), which `overhead` must include.
pub fn load_hybrid(stream: &Arc<CudaStream>, ck: &Checkpoint, plan: &crate::load_plan::LoadPlan, admission: &Admission, overhead: u64, staging: u64) -> Result<HybridWeights> {
    let mem_available_before = admission.confirm(plan.bytes, overhead, mem_available)?;
    let mut gpu = Gpu(stream.clone());
    let t0 = Instant::now();
    let mut pass = crate::load_plan::Bf12Pass::default();
    let buffers = crate::load_plan::load_in(&mut gpu, ck, plan, usize::try_from(staging)?, crate::load_plan::PREFETCH_BYTES, &mut pass)?;
    stream.synchronize()?;
    let load_secs = t0.elapsed().as_secs_f64();
    let mem_available_after = mem_available();
    let t1 = Instant::now();
    let verified = crate::load_plan::verify(&mut gpu, ck, plan, &buffers)?;
    Ok(HybridWeights { buffers, load_secs, mem_available_before, mem_available_after, verified, verify_secs: t1.elapsed().as_secs_f64(),
        nonnormal_scales: pass.nonnormal_scales(), layer_scales: pass.layer_scales() })
}

/// One timed run of reading PLE rows from the checkpoint into pinned memory and copying them to
/// the GPU, as disk mode does per token.
pub struct GatherTiming {
    pub tokens: usize,
    pub rows: usize,
    pub bytes: usize,
    /// Reading the rows into pinned host memory.
    pub gather_secs: f64,
    /// The copy of the gathered rows to the GPU.
    pub copy_secs: f64,
}

/// Times reading `tokens` x `heads` PLE rows (one per n-gram head per token) into pinned memory and
/// copying them to the GPU.
pub fn time_ple_gather(ctx: &Arc<cudarc::driver::CudaContext>, stream: &Arc<CudaStream>, ck: &Checkpoint, table: &crate::load_plan::PleTable,
    tokens: usize, seed: u64, reader: &mut crate::load_plan::PleReader) -> Result<GatherTiming> {
    // Each token reads one row per head, from that head's own range of the table.
    let rows = table.sample_rows(tokens, seed)?;
    let bytes = usize::try_from(table.gather_size(tokens)?.1)?;
    let mut pinned = unsafe { ctx.alloc_pinned::<u8>(bytes)? };
    let mut dst = unsafe { stream.alloc::<u8>(bytes)? };
    let t0 = Instant::now();
    reader.gather(table, ck, &rows, pinned.as_mut_slice()?)?;
    let gather_secs = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    stream.memcpy_htod(&pinned, &mut dst)?;
    stream.synchronize()?;
    Ok(GatherTiming { tokens, rows: rows.len(), bytes, gather_secs, copy_secs: t1.elapsed().as_secs_f64() })
}

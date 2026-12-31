//! Host launch of a generated prefill GEMM (`gemm_<linear>`), with the checks the kernel can't
//! make itself: buffer lengths for the run-time prompt length, the operand alignment its 16-byte
//! `cp.async` copies need, and a grid sized from that prompt length rather than the manifest's
//! (which is for the planned M).
use crate::codegen::{Generated, KernelEntry, Mx8Epilogue};
use crate::plan::{GemmTile, Plan};
use crate::runtime::Engine;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, CudaView, CudaViewMut, DevicePtr, LaunchConfig, PushKernelArg, SyncOnDrop};
use std::sync::Arc;

/// Grid of a prefill GEMM for `m` prompt rows: one block per BM x BN tile.
pub fn grid(t: &GemmTile, m: usize) -> u32 {
    (m.div_ceil(t.bm as usize) * (t.n / t.bn) as usize) as u32
}

/// One generated prefill GEMM: its plan tile, its manifest entry and its loaded function, all found
/// by the one name `gemm_<linear>`, so a launch can't check one projection's shapes and run another
/// projection's kernel (which uses its own compiled N stride). Built only by `Gemm::new`.
pub struct Gemm<'a> {
    tile: &'a GemmTile,
    entry: &'a KernelEntry,
    func: &'a CudaFunction,
    ctx: &'a Arc<CudaContext>,
}

/// Fails unless `g` is exactly what `p` generates (source and manifest) and `e` compiled that
/// source, so a function found by name in `e` and an entry found by name in `g` are the ones
/// generated for `p`, with `p`'s launch metadata.
pub(crate) fn check_origin(p: &Plan, g: &Generated, e: &Engine) -> Result<()> {
    let canon = crate::codegen::require_generated_for(p, g)?;
    ensure!(e.digest() == canon, "the engine compiled other source than {}'s plan generates: its kernels were generated for another plan", p.model.arch);
    Ok(())
}

impl<'a> Gemm<'a> {
    /// The GEMM of `linear` in `p`; fails unless `g` was generated for `p`, `e` loaded from `g`, and
    /// the plan has the tile and `g`/`e` the generated kernel.
    pub fn new(p: &'a Plan, g: &'a Generated, e: &'a Engine, linear: &str) -> Result<Self> {
        check_origin(p, g, e)?;
        Self::find(p, g, e, linear)
    }

    /// `new` without the origin check, for a caller that made it once for several GEMMs.
    pub(crate) fn find(p: &'a Plan, g: &'a Generated, e: &'a Engine, linear: &str) -> Result<Self> {
        let name = format!("gemm_{linear}");
        let tile = p.bf16_gemms().find(|t| t.linear == linear).with_context(|| format!("the plan has no {name} tile"))?;
        let entry = g.kernels.iter().find(|k| k.entry == name && k.status == "generated").with_context(|| format!("{name} was not generated"))?;
        let func = e.func(&name).with_context(|| format!("{name} is not loaded"))?;
        Ok(Self { tile, entry, func, ctx: e.ctx() })
    }
    pub fn tile(&self) -> &GemmTile {
        self.tile
    }
    pub fn entry(&self) -> &KernelEntry {
        self.entry
    }

    /// The launch for `m` rows with these operand lengths and addresses, or why it would be unsafe.
    fn check(&self, s: &CudaStream, a: (u64, usize), w: (u64, usize), c: (u64, usize), m: usize) -> Result<LaunchConfig> {
        let (n, k) = (self.tile.n as usize, self.tile.k as usize);
        ensure!(Arc::ptr_eq(s.context(), self.ctx), "{} was loaded in another CUDA context than the stream's", self.entry.entry);
        ensure!((1..=i32::MAX as usize).contains(&m), "a prompt of {m} rows");
        ensure!(a.1 >= m * k, "A has {} elements, {m} rows of {k} need {}", a.1, m * k);
        ensure!(w.1 == n * k, "W has {} elements, the weights are {n} x {k}", w.1);
        ensure!(c.1 >= m * n, "C has {} elements, {m} rows of {n} need {}", c.1, m * n);
        let aligned = |p: u64, align: u64, what: &str| -> Result<()> {
            ensure!(p.is_multiple_of(align), "{what} at {p:#x} is not {align}-byte aligned (the kernel's copies need it)");
            Ok(())
        };
        aligned(a.0, 16, "A")?;
        aligned(w.0, 16, "W")?;
        aligned(c.0, 4, "C")?;
        Ok(LaunchConfig { grid_dim: (grid(self.tile, m), 1, 1), block_dim: (self.entry.block, 1, 1), shared_mem_bytes: self.entry.dyn_smem })
    }
}

/// Fails unless device address `p` is memory the stream's context can read and write: an
/// allocation made in that context, or one from a memory pool that grants the stream's device
/// read-write access. cudarc allocates from the device's default pool, whose memory names no
/// context, so the access flags of the address decide; any other address is refused before a launch
/// could fault on it. Every query here is one CUDA allows while the thread captures a graph
/// (`cuMemPoolGetAccess` is not).
pub(crate) fn check_accessible(s: &CudaStream, p: u64, what: &str) -> Result<()> {
    use cudarc::driver::sys::{cuPointerGetAttribute, cudaError_enum::CUDA_SUCCESS, CUpointer_attribute, CUDA_POINTER_ATTRIBUTE_ACCESS_FLAGS as Access};
    use std::ffi::c_void;
    let ctx = s.context();
    ctx.bind_to_thread()?;
    let mut owner: cudarc::driver::sys::CUcontext = std::ptr::null_mut();
    // SAFETY: each query writes one value of the type passed for its attribute.
    let r = unsafe { cuPointerGetAttribute(&mut owner as *mut _ as *mut c_void, CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT, p) };
    ensure!(r == CUDA_SUCCESS, "{what} at {p:#x} is not memory CUDA knows ({r:?})");
    if !owner.is_null() {
        ensure!(owner == ctx.cu_ctx(), "{what} at {p:#x} was allocated in another CUDA context than the stream's");
        return Ok(());
    }
    let mut pool: cudarc::driver::sys::CUmemoryPool = std::ptr::null_mut();
    let r = unsafe { cuPointerGetAttribute(&mut pool as *mut _ as *mut c_void, CUpointer_attribute::CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, p) };
    ensure!(r == CUDA_SUCCESS && !pool.is_null(), "{what} at {p:#x} names neither a CUDA context nor a memory pool");
    // The device of the context bound above.
    let mut flags = 0u32;
    let r = unsafe { cuPointerGetAttribute(&mut flags as *mut _ as *mut c_void, CUpointer_attribute::CU_POINTER_ATTRIBUTE_ACCESS_FLAGS, p) };
    ensure!(r == CUDA_SUCCESS && flags == Access::CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE as u32,
        "{what} at {p:#x} is in a memory pool the stream's device can't read and write ({r:?}, access flags {flags})");
    Ok(())
}

/// C[m][N] = A[m][K] . W[N][K]^T for the `m` rows of `a`. Fails before launching unless 1 <= m, `a`
/// holds at least m x K elements, `w` exactly N x K, `c` at least m x N, A and W are 16-byte
/// aligned, C is 4-byte aligned, `s` is in the context the kernel was loaded in, and every operand
/// is memory that context can use (`check_accessible`). The views are passed to the launch, so with
/// cudarc's event tracking a later reader of `c` on another stream waits for this write.
pub fn gemm(s: &Arc<CudaStream>, gm: &Gemm, a: &CudaView<u16>, w: &CudaView<u16>, c: &mut CudaViewMut<u16>, m: usize) -> Result<()> {
    // Addresses for the checks only; the launch below takes the views themselves.
    let (pa, pw, pc) = (a.device_ptr(s).0, w.device_ptr(s).0, c.device_ptr(s).0);
    let cfg = gm.check(s, (pa, a.len()), (pw, w.len()), (pc, c.len()), m)?;
    check_accessible(s, pa, "A")?;
    check_accessible(s, pw, "W")?;
    check_accessible(s, pc, "C")?;
    let m32 = m as i32;
    unsafe { s.launch_builder(gm.func).arg(a).arg(w).arg(c).arg(&m32).launch(cfg)? };
    Ok(())
}

/// A device buffer of `len` bf16 elements at `ptr`, for operands held as raw addresses (the weights
/// a `forward::Runtime` borrows).
#[derive(Clone, Copy)]
pub struct Buf {
    pub ptr: u64,
    pub len: usize,
}

/// `gemm` on raw device addresses, with the same checks; nothing tracks these buffers.
///
/// # Safety
///
/// Each `Buf` must name a live allocation of at least `len` elements in the stream's context, and
/// stay allocated until the launch has finished on `s`. Other streams that read `c` or write `a`,
/// `w` or `c` must be ordered against `s` by the caller (no event tracking covers raw addresses).
pub unsafe fn gemm_raw(s: &Arc<CudaStream>, gm: &Gemm, a: Buf, w: Buf, c: Buf, m: usize) -> Result<()> {
    let cfg = gm.check(s, (a.ptr, a.len), (w.ptr, w.len), (c.ptr, c.len), m)?;
    let m32 = m as i32;
    unsafe { s.launch_builder(gm.func).arg(&a.ptr).arg(&w.ptr).arg(&c.ptr).arg(&m32).launch(cfg)? };
    Ok(())
}

// ---- MXFP8 prefill GEMMs (kernel-codegen "MXFP8 prefill GEMMs launch through a checked host call"). ----

/// A TMA descriptor, passed to the kernel by value.
#[repr(transparent)]
struct TensorMap(cudarc::driver::sys::CUtensorMap);
// SAFETY: plain bytes, 128 of them, which the kernel takes as its 64-byte-aligned `mx8_tensor_map`.
unsafe impl cudarc::driver::DeviceRepr for TensorMap {}

/// The descriptor that copies `[box_rows][box_k]` byte boxes of the `[rows][k]` bytes at `p`,
/// 64-byte swizzled; parts of a box past the matrix arrive as zeros.
fn tensor_map(p: u64, rows: usize, k: usize, box_rows: u32, box_k: u32) -> Result<TensorMap> {
    use cudarc::driver::sys::*;
    let mut map = CUtensorMap { opaque: [0; 16] };
    let (dims, strides, bx) = ([k as u64, rows as u64], [k as u64], [box_k, box_rows]);
    // SAFETY: every pointer names a local array of the length rank 2 needs (2 dims, 1 stride, 2 box
    // sides and element strides); the call writes only `map` and does not read the matrix.
    let r = unsafe {
        cuTensorMapEncodeTiled(&mut map, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, p as *mut std::ffi::c_void, dims.as_ptr(), strides.as_ptr(),
            bx.as_ptr(), [1u32, 1].as_ptr(), CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
            CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    };
    ensure!(r == cudaError_enum::CUDA_SUCCESS, "encoding a TMA descriptor for {rows} x {k} bytes at {p:#x}: {r:?}");
    Ok(TensorMap(map))
}

/// The MXFP8 prefill GEMM of one linear, in one epilogue's form, and the quantizer of its activations,
/// found by name in an engine and manifest checked to be the plan's own.
pub struct Mx8Gemm<'a> {
    epilogue: Mx8Epilogue,
    tile: &'a crate::plan::Mx8GemmPlan,
    entry: &'a KernelEntry,
    func: &'a CudaFunction,
    quant: &'a CudaFunction,
    ctx: &'a Arc<CudaContext>,
}

/// An MXFP8 matrix: `[rows][K]` E4M3 values and `[rows][K/32]` UE8M0 scales, row-major.
pub struct Mx8View<'a> {
    pub values: CudaView<'a, u8>,
    pub scales: CudaView<'a, u8>,
}

impl<'a> Mx8Gemm<'a> {
    pub fn new(p: &'a Plan, g: &'a Generated, e: &'a Engine, linear: &str) -> Result<Self> {
        Self::with_epilogue(p, g, e, linear, Mx8Epilogue::Plain)
    }

    /// The form of `linear`'s GEMM with `epilogue`. Each launch function takes one form only.
    pub fn with_epilogue(p: &'a Plan, g: &'a Generated, e: &'a Engine, linear: &str, epilogue: Mx8Epilogue) -> Result<Self> {
        check_origin(p, g, e)?;
        let name = epilogue.entry(linear);
        let tile = p.mx8_gemm.iter().find(|t| t.linear == linear).with_context(|| format!("the plan has no MXFP8 {name}"))?;
        let entry = g.kernels.iter().find(|k| k.entry == name && k.status == "generated").with_context(|| format!("{name} was not generated"))?;
        let func = e.func(&name).with_context(|| format!("{name} is not loaded"))?;
        let quant = e.func("quant_mx8_rows").context("quant_mx8_rows is not loaded")?;
        Ok(Self { epilogue, tile, entry, func, quant, ctx: e.ctx() })
    }
    pub fn tile(&self) -> &crate::plan::Mx8GemmPlan {
        self.tile
    }

    /// The GEMM's grid for `m` rows, once the stream and `m` are ones it can take.
    fn check_rows(&self, s: &CudaStream, m: usize) -> Result<u32> {
        ensure!(Arc::ptr_eq(s.context(), self.ctx), "{} was loaded in another CUDA context than the stream's", self.entry.entry);
        self.tile.checked_grid(m).with_context(|| format!("a prompt of {m} rows"))
    }
}

/// Fails unless `len` is at least `need` (exactly `need` when `exact`), `p` is `align`-byte aligned
/// and the stream's context can use it.
fn check_operand(s: &CudaStream, what: &str, p: u64, len: usize, need: usize, exact: bool, align: u64) -> Result<()> {
    ensure!(len >= need && !(exact && len != need), "{what} has {len} elements, it needs {}{need}", if exact { "exactly " } else { "" });
    ensure!(p.is_multiple_of(align), "{what} at {p:#x} is not {align}-byte aligned (the kernel's copies need it)");
    check_accessible(s, p, what)
}

/// Quantizes the `m` BF16 rows of `x` to MXFP8 for `gm`: `[m][K]` values and `[m][K/32]` scales.
/// Fails before launching on a short, misaligned or inaccessible buffer.
pub fn mx8_quantize(s: &Arc<CudaStream>, gm: &Mx8Gemm, x: &CudaView<u16>, values: &mut CudaViewMut<u8>, scales: &mut CudaViewMut<u8>, m: usize) -> Result<()> {
    gm.check_rows(s, m)?;
    let k = gm.tile.k as usize;
    check_operand(s, "x", x.device_ptr(s).0, x.len(), m * k, false, 16)?;
    check_operand(s, "the values", values.device_ptr(s).0, values.len(), m * k, false, 8)?;
    check_operand(s, "the scales", scales.device_ptr(s).0, scales.len(), m * k / crate::mx8::BLOCK, false, 1)?;
    let cfg = LaunchConfig { grid_dim: (crate::codegen::quant_mx8_grid(m, k), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let (m32, k32) = (m as i32, k as i32);
    unsafe { s.launch_builder(gm.quant).arg(x).arg(values).arg(scales).arg(&m32).arg(&k32).launch(cfg)? };
    Ok(())
}

/// C[m][N] = A[m][K] . W[N][K]^T for the `m` rows of the quantized `a`. Fails before launching
/// unless `a` holds `m` rows, `w` exactly N, `c` at least m x N elements, the values and `c` are 16-byte
/// aligned and the scales aligned to the plan's `scale_bytes`, and every operand is memory the
/// stream's context can use.
pub fn mx8_gemm(s: &Arc<CudaStream>, gm: &Mx8Gemm, a: &Mx8View, w: &Mx8View, c: &mut CudaViewMut<u16>, m: usize) -> Result<()> {
    let grid = gm.check_rows(s, m)?;
    mx8_gemm_grid(s, gm, a, w, c, m, [grid, 1, 1])
}

/// An MXFP8 GEMM launch's descriptors and configuration, once its two inputs are checked.
struct Mx8Launch<'a> {
    a: TensorMap,
    w: TensorMap,
    cfg: LaunchConfig,
    /// The kernel reads the values through descriptors, which hold addresses: with cudarc's event
    /// tracking on, these guards make the launch wait for the values' writers and record its reads.
    _reads: [SyncOnDrop<'a>; 2],
}

fn mx8_inputs<'a>(s: &'a CudaStream, gm: &Mx8Gemm, epilogue: Mx8Epilogue, a: &'a Mx8View, w: &'a Mx8View, m: usize, grid: [u32; 3]) -> Result<Mx8Launch<'a>> {
    ensure!(gm.epilogue == epilogue, "{} is the {:?} form of its GEMM, not the {epilogue:?} one", gm.entry.entry, gm.epilogue);
    gm.check_rows(s, m)?;
    let t = gm.tile;
    let (n, k, kb) = (t.n as usize, t.k as usize, t.k as usize / crate::mx8::BLOCK);
    let ((pa, ra), (pw, rw)) = (a.values.device_ptr(s), w.values.device_ptr(s));
    check_operand(s, "A", pa, a.values.len(), m * k, false, 16)?;
    check_operand(s, "W", pw, w.values.len(), n * k, true, 16)?;
    check_operand(s, "A's scales", a.scales.device_ptr(s).0, a.scales.len(), m * kb, false, t.scale_bytes as u64)?;
    check_operand(s, "W's scales", w.scales.device_ptr(s).0, w.scales.len(), n * kb, true, t.scale_bytes as u64)?;
    Ok(Mx8Launch {
        a: tensor_map(pa, m, k, t.bm, t.bk)?, w: tensor_map(pw, n, k, epilogue.w_box(t.bn), t.bk)?,
        cfg: LaunchConfig { grid_dim: grid.into(), block_dim: (gm.entry.block, 1, 1), shared_mem_bytes: gm.entry.dyn_smem },
        _reads: [ra, rw],
    })
}

/// The folded gate·up GEMM: SiLU(gate) x up of the `m` rows of the quantized `a`, rounded to BF16 and then
/// to MXFP8 as `mx8_quantize` does: `[m][N/2]` values and `[m][N/64]` scales. `w` holds the gate rows,
/// then the up rows. Fails before launching as [`mx8_gemm`] does.
#[allow(clippy::too_many_arguments)]
pub fn mx8_gemm_act(s: &Arc<CudaStream>, gm: &Mx8Gemm, a: &Mx8View, w: &Mx8View, values: &mut CudaViewMut<u8>, scales: &mut CudaViewMut<u8>, m: usize) -> Result<()> {
    let l = mx8_inputs(s, gm, Mx8Epilogue::Activation, a, w, m, [gm.check_rows(s, m)?, 1, 1])?;
    let inter = gm.tile.n as usize / 2;
    check_operand(s, "the activation's values", values.device_ptr(s).0, values.len(), m * inter, false, 8)?;
    check_operand(s, "the activation's scales", scales.device_ptr(s).0, scales.len(), m * inter / crate::mx8::BLOCK, false, 1)?;
    let m32 = m as i32;
    unsafe { s.launch_builder(gm.func).arg(&l.a).arg(&l.w).arg(&a.scales).arg(&w.scales).arg(values).arg(scales).arg(&m32).launch(l.cfg)? };
    Ok(())
}

/// The gated GEMM: [`mx8_gemm`]'s `c`, rounded to BF16, each row then multiplied by its one of the `m`
/// f32 `gates` and rounded again. Fails before launching as [`mx8_gemm`] does.
#[allow(clippy::too_many_arguments)]
pub fn mx8_gemm_gated(s: &Arc<CudaStream>, gm: &Mx8Gemm, a: &Mx8View, w: &Mx8View, gates: &CudaView<f32>, c: &mut CudaViewMut<u16>, m: usize) -> Result<()> {
    let l = mx8_inputs(s, gm, Mx8Epilogue::Gated, a, w, m, [gm.check_rows(s, m)?, 1, 1])?;
    check_operand(s, "the gates", gates.device_ptr(s).0, gates.len(), m, false, 4)?;
    check_operand(s, "C", c.device_ptr(s).0, c.len(), m * gm.tile.n as usize, false, 16)?;
    let m32 = m as i32;
    unsafe { s.launch_builder(gm.func).arg(&l.a).arg(&l.w).arg(&a.scales).arg(&w.scales).arg(gates).arg(c).arg(&m32).launch(l.cfg)? };
    Ok(())
}

/// `mx8_gemm` with a caller's grid, for `verify`: blocks past the last tile must exit.
pub(crate) fn mx8_gemm_grid(s: &Arc<CudaStream>, gm: &Mx8Gemm, a: &Mx8View, w: &Mx8View, c: &mut CudaViewMut<u16>, m: usize, grid: [u32; 3]) -> Result<()> {
    let l = mx8_inputs(s, gm, Mx8Epilogue::Plain, a, w, m, grid)?;
    check_operand(s, "C", c.device_ptr(s).0, c.len(), m * gm.tile.n as usize, false, 16)?;
    let m32 = m as i32;
    unsafe { s.launch_builder(gm.func).arg(&l.a).arg(&l.w).arg(&a.scales).arg(&w.scales).arg(c).arg(&m32).launch(l.cfg)? };
    Ok(())
}

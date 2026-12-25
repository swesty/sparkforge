//! The shared expert's exact BF16 copy for prefill (OpenSpec change `add-moe-prefill-layer`, design
//! D4; weight-loading "The shared expert gets an exact BF16 copy for prefill"). Decode keeps reading
//! the MXFP8 bytes; the copy is made only when the MoE prefill is set up.
//!
//! The copy is exact only when every UE8M0 scale byte lies in [`SCALE_MIN`]..=[`SCALE_MAX`]:
//! nonzero E4M3 magnitudes run 2^-9 to 448 (1.75 x 2^8), so their products with 2^(s - 127) then run
//! 2^-126 (BF16's smallest normal) to 1.75 x 2^127 (below BF16's largest finite value), and E4M3's 3
//! mantissa bits fit BF16's 7.
use anyhow::{ensure, Result};

/// The smallest and largest scale byte for which every E4M3 value times the scale is a normal
/// finite BF16 value (or zero).
pub const SCALE_MIN: u8 = 10;
pub const SCALE_MAX: u8 = 246;

/// Values per UE8M0 scale.
pub const BLOCK: usize = crate::mx8::BLOCK;

/// The BF16 bits of E4M3 `code` times 2^(`scale` - 127), from the f64 product: exact for every code
/// when `scale` is in range, and the quiet NaN with the code's sign for an E4M3 NaN. Panics if the
/// product is not a BF16 value (the scale is out of range), so a wrong reference cannot pass.
pub fn bf16_bits(code: u8, scale: u8) -> u16 {
    let v = crate::mx8::e4m3(code) * crate::mx8::ue8m0(scale);
    let sign = u16::from(code & 0x80) << 8;
    if v.is_nan() {
        return sign | 0x7fc0;
    }
    let f = v as f32;
    assert!(f as f64 == v && f.to_bits() & 0xffff == 0, "E4M3 {code:#04x} x 2^({scale} - 127) = {v:e} is not a BF16 value");
    // -0 keeps its sign: the code's sign bit is the product's.
    sign | ((f.to_bits() >> 16) as u16 & 0x7fff)
}

/// The host copy of an MXFP8 matrix (`w` `[rows][k]` E4M3, `s` `[rows][k / 32]` UE8M0) as BF16 bits.
pub fn dequant(w: &[u8], s: &[u8], k: usize) -> Vec<u16> {
    w.iter().enumerate().map(|(i, &c)| bf16_bits(c, s[i / k * (k / BLOCK) + i % k / BLOCK])).collect()
}

/// Fails, naming `what` (the layer and matrix, as the caller words them), the byte's row and block
/// and its value, unless every scale byte of a matrix with `k` columns lies in
/// [`SCALE_MIN`]..=[`SCALE_MAX`] (weight-loading "A shared-expert scale outside the exact range is
/// refused").
pub fn check_scales(what: &str, s: &[u8], k: usize) -> Result<()> {
    ensure!(k > 0 && k % BLOCK == 0, "{what}: K = {k} is not a positive multiple of {BLOCK}");
    let blocks = k / BLOCK;
    if let Some(i) = s.iter().position(|b| !(SCALE_MIN..=SCALE_MAX).contains(b)) {
        anyhow::bail!("{what}: the scale byte of row {}, block {} is {}, outside {SCALE_MIN}..={SCALE_MAX}, where the BF16 copy of every E4M3 value is exact",
            i / blocks, i % blocks, s[i]);
    }
    Ok(())
}

/// Every E4M3 code, NaN codes left out: 0x00..=0x7e and 0x80..=0xfe.
pub fn finite_codes() -> Vec<u8> {
    (0..=255u8).filter(|c| c & 0x7f != 0x7f).collect()
}

/// A synthetic MXFP8 matrix of `rows` x `k` whose rows cycle through every finite E4M3 code, with the
/// scale of each block taken from `scales` in turn (gpu-verification "The BF16 shared copy is checked
/// bitwise"): returns (codes, scale bytes).
pub fn edge_matrix(rows: usize, k: usize, scales: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let codes = finite_codes();
    let w = (0..rows * k).map(|i| codes[i % codes.len()]).collect();
    let s = (0..rows * (k / BLOCK)).map(|i| scales[i % scales.len()]).collect();
    (w, s)
}

/// Bytes of the BF16 copies for `layers` layers of a shared expert of width `si` at hidden `h`:
/// gate·up (2 si x h) and down (h x si), 2 bytes a value.
pub fn copy_bytes(layers: u64, h: u64, si: u64) -> u64 {
    layers * (gate_up_bytes(h, si) + down_bytes(h, si))
}

/// Bytes of one layer's BF16 gate·up copy (2 si x h).
pub fn gate_up_bytes(h: u64, si: u64) -> u64 {
    2 * si * h * 2
}

/// Bytes of one layer's BF16 down copy (h x si).
pub fn down_bytes(h: u64, si: u64) -> u64 {
    h * si * 2
}

#[cfg(feature = "cuda")]
pub use device::{SharedBf16, SharedLayer, SharedMx8};

#[cfg(feature = "cuda")]
mod device {
    use super::{check_scales, BLOCK};
    use crate::plan::MoeLayerPrefillPlan;
    use crate::runtime::Engine;
    use anyhow::{ensure, Context, Result};
    use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

    /// One layer's MXFP8 shared expert as decode holds it: the packed gate·up (gate rows, then up
    /// rows) and the down projection, E4M3 weights `[N][K]` and UE8M0 scales `[N][K / 32]`.
    #[derive(Clone, Copy)]
    pub struct SharedMx8<'a> {
        pub gate_up_weight: &'a CudaSlice<u8>,
        pub gate_up_scale: &'a CudaSlice<u8>,
        pub down_weight: &'a CudaSlice<u8>,
        pub down_scale: &'a CudaSlice<u8>,
    }

    /// One layer's BF16 copy: gate·up `[2 si][H]` and down `[H][si]`, with the shape it was made
    /// for. Made only by [`SharedBf16::build`].
    pub struct SharedLayer {
        name: String,
        dims: (u32, u32),
        gate_up: CudaSlice<u16>,
        down: CudaSlice<u16>,
    }

    impl SharedLayer {
        /// The layer's name, as errors give it.
        pub fn name(&self) -> &str {
            &self.name
        }
        /// Hidden width and shared width the copy was made for.
        pub fn dims(&self) -> (u32, u32) {
            self.dims
        }
        pub fn gate_up(&self) -> &CudaSlice<u16> {
            &self.gate_up
        }
        pub fn down(&self) -> &CudaSlice<u16> {
            &self.down
        }
    }

    /// A layer's two matrices with their names, rows and K: gate·up (2 si x h), then down (h x si).
    #[allow(clippy::type_complexity)]
    fn mats<'a>(m: &SharedMx8<'a>, h: usize, si: usize) -> [(&'static str, &'a CudaSlice<u8>, &'a CudaSlice<u8>, usize, usize); 2] {
        [("gate_up", m.gate_up_weight, m.gate_up_scale, 2 * si, h), ("down", m.down_weight, m.down_scale, h, si)]
    }

    /// Every layer's BF16 shared-expert copy (weight-loading "The shared expert gets an exact BF16
    /// copy for prefill").
    pub struct SharedBf16 {
        pub layers: Vec<SharedLayer>,
    }

    impl SharedBf16 {
        /// Checks every layer's buffers against the plan's shapes and every scale byte against the
        /// exact range (the scales are read back to the host, about 154 KB a Flash Next layer), and
        /// only then copies each matrix with `mx8_to_bf16`. A refusal names the layer, the matrix,
        /// the byte's row and block and its value, and no copy is made.
        pub fn build(e: &Engine, l: &MoeLayerPrefillPlan, layers: &[(String, SharedMx8)]) -> Result<Self> {
            let s = e.stream();
            let (h, si) = (l.hidden as usize, l.shared_inter as usize);
            for (name, m) in layers {
                for (what, w, sc, rows, k) in mats(m, h, si) {
                    ensure!(w.len() == rows * k && sc.len() == rows * k / BLOCK,
                        "{name}: shared {what} holds {} weight and {} scale bytes; a {rows} x {k} MXFP8 matrix is {} and {}", w.len(), sc.len(), rows * k, rows * k / BLOCK);
                    let bytes = s.memcpy_dtov(sc).with_context(|| format!("{name}: reading the shared {what} scales"))?;
                    check_scales(&format!("{name}: shared {what}"), &bytes, k)?;
                }
            }
            let f = e.func("mx8_to_bf16").context("mx8_to_bf16 is not loaded: the engine was built without a MoE-layer prefill plan")?;
            let sm = u32::try_from(e.ctx().attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?;
            let mut out = Vec::with_capacity(layers.len());
            for (name, m) in layers {
                let copy = |w: &CudaSlice<u8>, sc: &CudaSlice<u8>, rows: usize, k: usize| -> Result<CudaSlice<u16>> {
                    let mut o = s.alloc_zeros::<u16>(rows * k)?;
                    let (r, kk) = (i32::try_from(rows)?, i32::try_from(k)?);
                    let cfg = LaunchConfig { grid_dim: (8 * sm, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                    // SAFETY: `w` holds rows x k bytes and `sc` rows x k / 32 (checked above), `o` rows x k
                    // values, and k is a multiple of 32; the argument order is the kernel's.
                    unsafe { s.launch_builder(f).arg(w).arg(sc).arg(&mut o).arg(&r).arg(&kk).launch(cfg)? };
                    Ok(o)
                };
                let [(_, gw, gs, gr, gk), (_, dw, ds, dr, dk)] = mats(m, h, si);
                out.push(SharedLayer { name: name.clone(), dims: (l.hidden, l.shared_inter), gate_up: copy(gw, gs, gr, gk)?, down: copy(dw, ds, dr, dk)? });
            }
            Ok(Self { layers: out })
        }

        /// Bytes the copies hold.
        pub fn bytes(&self) -> u64 {
            self.layers.iter().map(|l| (l.gate_up.len() + l.down.len()) as u64 * 2).sum()
        }
    }
}

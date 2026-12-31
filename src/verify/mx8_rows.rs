//! A stage's MXFP8 output against the host quantizer of its BF16 output (OpenSpec change
//! `fold-prefill-quantizers`, gpu-verification): the two forms of a kernel must differ only in where
//! the rounding to MXFP8 happens, so every byte is compared and nothing is allowed to differ.
use super::moe_prefill::par_map;
use crate::input_prefill::{Rows, Span};
use crate::mx8;
use crate::reference::bf2f;
use crate::runtime::Engine;
use anyhow::{Context as _, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// What every byte holds before a call: a NaN value, and a scale the quantizer never writes.
const POISON: u8 = 0xff;

/// MXFP8 rows on the device.
pub(super) struct Mx8Rows {
    width: usize,
    values: CudaSlice<u8>,
    scales: CudaSlice<u8>,
}

impl Mx8Rows {
    pub fn new(s: &Arc<CudaStream>, rows: usize, width: usize) -> Result<Self> {
        Ok(Self { width, values: s.memcpy_stod(&vec![POISON; rows * width])?, scales: s.memcpy_stod(&vec![POISON; rows * width / mx8::BLOCK])? })
    }

    pub fn reset(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        for b in [&mut self.values, &mut self.scales] {
            // SAFETY: fills exactly the allocation's bytes, on the stream that owns it.
            unsafe { cudarc::driver::result::memset_d8_async(b.device_ptr(s).0, POISON, b.len(), s.cu_stream())? };
        }
        Ok(())
    }

    /// The rows from token `at` on, as a stage's output.
    pub fn from(&self, s: &CudaStream, at: usize) -> Rows {
        let span = |b: &CudaSlice<u8>, row: usize| Span { ptr: b.device_ptr(s).0 + (at * row) as u64, bytes: (b.len() - at * row) as u64 };
        Rows::Mx8([span(&self.values, self.width), span(&self.scales, self.width / mx8::BLOCK)])
    }

    /// Bytes that are not the host quantizer's of `bf16`, the first rows, plus those written past them. The host
    /// quantizer is defined for finite values; a NaN must become one of E4M3's two NaN codes, and leaves the scale alone.
    pub fn differ(&self, s: &Arc<CudaStream>, bf16: &[u16]) -> Result<usize> {
        let (values, scales) = (s.memcpy_dtov(&self.values)?, s.memcpy_dtov(&self.scales)?);
        let (w, b) = (self.width, self.width / mx8::BLOCK);
        let rows = bf16.len() / w;
        let wrong: usize = par_map(rows, |t| {
            let x = &bf16[t * w..][..w];
            let (v, e) = mx8::quantize_rows(x);
            let wrong = values[t * w..][..w].iter().zip(&v).zip(x).filter(|((got, want), x)| if bf2f(**x).is_nan() { **got & 0x7f != 0x7f } else { got != want }).count();
            wrong + scales[t * b..][..b].iter().zip(&e).filter(|(a, b)| a != b).count()
        }).into_iter().sum();
        Ok(wrong + values[rows * w..].iter().chain(&scales[rows * b..]).filter(|&&v| v != POISON).count())
    }

    /// Bytes in which these rows differ from what `quant_mx8_rows` itself makes of the first `rows` of `bf16`, NaN signs included.
    pub fn differ_from_kernel(&self, e: &Engine, bf16: &CudaSlice<u16>, rows: usize) -> Result<usize> {
        let (s, w) = (e.stream(), self.width);
        anyhow::ensure!(bf16.len() >= rows * w && self.values.len() >= rows * w, "{rows} rows of {w} are not in the buffers");
        let mut want = Self::new(s, rows, w)?;
        let f = e.func("quant_mx8_rows").context("quant_mx8_rows is not loaded")?;
        let grid = LaunchConfig { grid_dim: (crate::codegen::quant_mx8_grid(rows, w), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (m, k) = (i32::try_from(rows)?, i32::try_from(w)?);
        // SAFETY: the input holds `rows` rows of `w` values, and `want` was allocated for as many.
        unsafe { s.launch_builder(f).arg(bf16).arg(&mut want.values).arg(&mut want.scales).arg(&m).arg(&k).launch(grid)? };
        let count = |a: &CudaSlice<u8>, b: &CudaSlice<u8>| anyhow::Ok(s.memcpy_dtov(a)?.iter().zip(&s.memcpy_dtov(b)?).filter(|(a, b)| a != b).count());
        Ok(count(&want.values, &self.values)? + count(&want.scales, &self.scales)?)
    }
}

/// The error of a check that allows no difference.
pub(super) fn exact(differ: usize) -> f64 {
    if differ == 0 { 0.0 } else { f64::INFINITY }
}

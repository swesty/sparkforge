//! A stage's MXFP8 output against the host quantizer of its BF16 output (OpenSpec change
//! `fold-prefill-quantizers`, gpu-verification): the two forms of a kernel must differ only in where
//! the rounding to MXFP8 happens, so every byte is compared and nothing is allowed to differ.
use super::moe_prefill::par_map;
use crate::input_prefill::{Rows, Span};
use crate::mx8;
use anyhow::Result;
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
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

    /// Bytes that are not the host quantizer's of `bf16`, the first rows, plus those written past them.
    pub fn differ(&self, s: &Arc<CudaStream>, bf16: &[u16]) -> Result<usize> {
        let (values, scales) = (s.memcpy_dtov(&self.values)?, s.memcpy_dtov(&self.scales)?);
        let (w, b) = (self.width, self.width / mx8::BLOCK);
        let rows = bf16.len() / w;
        let wrong: usize = par_map(rows, |t| {
            let (v, e) = mx8::quantize_rows(&bf16[t * w..][..w]);
            let count = |got: &[u8], want: &[u8]| got.iter().zip(want).filter(|(a, b)| a != b).count();
            count(&values[t * w..][..w], &v) + count(&scales[t * b..][..b], &e)
        }).into_iter().sum();
        Ok(wrong + values[rows * w..].iter().chain(&scales[rows * b..]).filter(|&&v| v != POISON).count())
    }
}

/// The error of a check that allows no difference.
pub(super) fn exact(differ: usize) -> f64 {
    if differ == 0 { 0.0 } else { f64::INFINITY }
}

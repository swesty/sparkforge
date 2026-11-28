//! Host side of the MXFP8 decode GEMV check (no CUDA): random operands in the checkpoint's format
//! and an f64 reference that decodes the E4M3 weights and UE8M0 scales with decoders of its own.
//!
//! The GEMV reads the checkpoint's layout as stored, `weight` `[N, K]` E4M3 and `weight_scale`
//! `[N, K/32]` UE8M0, both row-major, so the bytes generated here are the bytes the GPU reads.
use crate::fp4::Rng;
use anyhow::{ensure, Result};

/// Inputs per UE8M0 scale.
pub const BLOCK: usize = 32;

/// Scale bytes every check covers: 2^-127 (an f32 subnormal) and 2^-126.
pub const EDGE_SCALES: [u8; 2] = [0x00, 0x01];

/// The output row the overflow probes (`Operands::probes`) set up and compare; it exists at N = 1.
pub const PROBE_ROW: usize = 0;

/// The BF16 bits of 2^-126, the smallest normal BF16.
pub const BF16_MIN_NORMAL: u16 = 0x0080;

/// Fewest weight copies MXFP8 timing rotates through. With two copies of a 43.5 MB matrix, GB10's
/// L2 kept part of it between launches (270-280 GB/s, above the 245-251 GB/s of the BF16 GEMV);
/// with 8 or more the time settles.
pub const BENCH_MIN_COPIES: usize = 8;

/// E4M3 byte to its value (bias 7, subnormals at exponent 0, no infinity; 0x7f and 0xff are NaN).
pub fn e4m3(b: u8) -> f64 {
    crate::fp4::e4m3(b)
}

/// UE8M0 byte `e` to 2^(e - 127); 0xff is NaN.
pub fn ue8m0(e: u8) -> f64 {
    if e == 0xff { f64::NAN } else { 2f64.powi(e as i32 - 127) }
}

/// Weight copies `verify --bench` rotates through for a GEMV of `bytes_one` weight and scale bytes:
/// at least `BENCH_MIN_COPIES`, and enough to make 3 x L2.
pub fn bench_copies(bytes_one: usize, l2: usize) -> usize {
    (3 * l2).div_ceil(bytes_one.max(1)).max(BENCH_MIN_COPIES)
}

/// Random MXFP8 operands of one `n` x `k` GEMV in checkpoint format.
#[derive(Clone)]
pub struct Operands {
    pub n: usize,
    pub k: usize,
    /// `[n][k]` E4M3 bytes.
    pub w: Vec<u8>,
    /// `[n][k/32]` UE8M0 bytes.
    pub s: Vec<u8>,
}

impl Operands {
    /// Weights uniform over the 254 non-NaN E4M3 bytes; scales 2^-6..2^1 (bytes 121..=128), with
    /// `EDGE_SCALES` at flat positions 0 and the last. With one scale byte only 0x00 fits; check
    /// `edge_swapped` too.
    pub fn random(n: usize, k: usize, rng: &mut Rng) -> Result<Operands> {
        ensure!(n > 0 && k > 0 && k % BLOCK == 0, "an MXFP8 GEMV needs N > 0 and K a positive multiple of {BLOCK}, not N {n} K {k}");
        let mut w = vec![0u8; n * k];
        for b in w.iter_mut() {
            *b = loop {
                let v = (rng.next() >> 56) as u8;
                if v & 0x7f != 0x7f {
                    break v;
                }
            };
        }
        let mut s: Vec<u8> = (0..n * k / BLOCK).map(|_| 121 + (rng.next() >> 61) as u8).collect();
        let last = s.len() - 1;
        s[last] = EDGE_SCALES[1];
        s[0] = EDGE_SCALES[0];
        Ok(Operands { n, k, w, s })
    }

    /// When there is a single scale byte (N = 1, K = 32), a copy whose byte is `EDGE_SCALES[1]`, so
    /// the two edge scales are covered by two launches; `None` when `random` already placed both.
    pub fn edge_swapped(&self) -> Option<Operands> {
        (self.s.len() == 1).then(|| Operands { s: vec![EDGE_SCALES[1]], ..self.clone() })
    }

    /// Two overflow probes, each a copy of these operands and BF16 activations that are zero except
    /// at K 0, compared on row `PROBE_ROW` only (other rows may overflow legitimately):
    /// - weight 448 (0x7e) with scale 2^-120 (0x07) against `fp4::BF16_MAX` (3.39e38): the output
    ///   is about 1.1e5, but 448 x 3.39e38 does not fit in f32;
    /// - weight 4 (0x48) with scale 2^127 (0xfe) against 2^-126: the output is exactly 8, but
    ///   4 x 2^127 does not fit in f32.
    ///
    /// No single order of the two multiplies passes both.
    pub fn probes(&self) -> [(&'static str, Operands, Vec<u16>); 2] {
        let probe = |w: u8, s: u8, x0: u16| {
            let mut o = self.clone();
            o.w[PROBE_ROW * self.k] = w;
            o.s[PROBE_ROW * self.k / BLOCK] = s;
            let mut x = vec![0u16; self.k];
            x[0] = x0;
            (o, x)
        };
        let (a, xa) = probe(0x7e, 0x07, crate::fp4::BF16_MAX);
        let (b, xb) = probe(0x48, 0xfe, BF16_MIN_NORMAL);
        [("BF16-max activation x scale 2^-120", a, xa), ("scale 2^127 x activation 2^-126", b, xb)]
    }

    /// f64 reference: row r is the sum over K of e4m3(w) x ue8m0(scale of its block) x x.
    pub fn reference(&self, x: &[f64]) -> Result<Vec<f64>> {
        ensure!(x.len() == self.k, "{} activations for K {}", x.len(), self.k);
        let kb = self.k / BLOCK;
        Ok((0..self.n)
            .map(|r| {
                (0..self.k).map(|c| e4m3(self.w[r * self.k + c]) * ue8m0(self.s[r * kb + c / BLOCK]) * x[c]).sum()
            })
            .collect())
    }
}

//! Host side of the MXFP8 decode GEMV and prefill GEMM checks (no CUDA): random operands in the checkpoint's format
//! and an f64 reference that decodes the E4M3 weights and UE8M0 scales with decoders of its own.
//!
//! The GEMV reads the checkpoint's layout as stored, `weight` `[N, K]` E4M3 and `weight_scale`
//! `[N, K/32]` UE8M0, both row-major, so the bytes generated here are the bytes the GPU reads.
use crate::fp4::Rng;
use anyhow::{ensure, Result};

/// Inputs per UE8M0 scale.
pub const BLOCK: usize = 32;

/// Bytes of `rows` rows of `k` values in MXFP8: every row's values, then a scale byte per block.
pub fn rows_bytes(rows: u64, k: u64) -> u64 {
    rows * (k + k / BLOCK as u64)
}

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

/// One block of 32 dynamic activations as `quant_mx8_rows` must quantize it: the UE8M0 byte of the
/// smallest power of two, 2^-126 or more, that brings the block within +-448 (127, scale 1, when every
/// value is zero), and the nearest E4M3 codes, ties to even. Subnormal BF16 inputs count as zero.
pub fn quantize_block(x: &[u16]) -> (u8, Vec<u8>) {
    let v: Vec<f64> = x.iter().map(|&b| if b & 0x7f80 == 0 { 0f64.copysign(f64::from(crate::reference::bf2f(b))) } else { f64::from(crate::reference::bf2f(b)) }).collect();
    let amax = v.iter().fold(0f64, |a, x| a.max(x.abs()));
    let e = if amax == 0.0 { 127 } else { (1..=253u8).find(|&e| 448.0 * ue8m0(e) >= amax).unwrap_or(253) };
    (e, v.iter().map(|x| crate::fp4::e4m3_encode((x / ue8m0(e)) as f32)).collect())
}

/// Rows of `k` BF16 activations, as many as hold all seven blocks at the quantizer's edges, which
/// repeat to the end of the last row: all zero (one of them -0), all subnormal, a maximum of exactly 448 (scale 1), just above it (scale 2), the
/// smallest normal, the largest finite BF16, and E4M3 rounding ties.
pub fn edge_activations(k: usize) -> Vec<u16> {
    use crate::reference::f2bf;
    let blocks: [&[u16]; 7] = [
        &[0, 0x8000],
        &[0x0001, 0x807f],
        &[f2bf(448.0), f2bf(-1.0)],
        &[f2bf(450.0), f2bf(-448.0), f2bf(3.0)],
        &[BF16_MIN_NORMAL, 0x8000 | BF16_MIN_NORMAL],
        &[crate::fp4::BF16_MAX, f2bf(1.0), 0x8000 | crate::fp4::BF16_MAX],
        &[f2bf(256.0), f2bf(272.0), f2bf(304.0), f2bf(-17.0), f2bf(-19.0)],
    ];
    (0..(blocks.len() * BLOCK).next_multiple_of(k)).map(|i| { let b = blocks[i / BLOCK % blocks.len()]; b[i % BLOCK % b.len()] }).collect()
}

/// `[rows][k]` E4M3 values with their `[rows][k/32]` scales applied: exact in f32 for scale bytes
/// up to 0xf0 (a subnormal E4M3 at scale 2^-127 is still an f32 subnormal).
pub fn decode_rows(q: &[u8], s: &[u8]) -> Vec<f32> {
    let lut: Vec<f64> = (0..=255u8).map(e4m3).collect();
    q.chunks(BLOCK).zip(s).flat_map(|(b, &e)| { let f = ue8m0(e); b.iter().map(|&v| (lut[v as usize] * f) as f32).collect::<Vec<_>>() }).collect()
}

/// BF16 activations of whole blocks as `quant_mx8_rows` must quantize them ([`quantize_block`]): the
/// E4M3 values, and a scale byte per block.
pub fn quantize_rows(x: &[u16]) -> (Vec<u8>, Vec<u8>) {
    assert!(x.len().is_multiple_of(BLOCK), "{} values are not whole blocks of {BLOCK}", x.len());
    let (scales, values): (Vec<u8>, Vec<Vec<u8>>) = x.chunks_exact(BLOCK).map(quantize_block).unzip();
    (values.concat(), scales)
}

/// The kernel's split of UE8M0 byte `e` (`ue8m0_split` in the generated source) into a factor
/// for each weight and one for each 16-element sum; their product is 2^(e - 127). The module is
/// compiled with fast math, which flushes subnormals to zero, so every E4M3 weight times `pre`
/// stays normal (pre >= 2^-117), and `pre` is at most 1 so a large activation cannot overflow early.
pub fn scale_split(e: u8) -> (f32, f32) {
    let p2 = |x: i32| 2f32.powi(x);
    match e {
        0..=9 => (p2(-117), p2(e as i32 - 10)),
        10..=126 => (p2(e as i32 - 127), 1.0),
        127..=254 => (1.0, p2(e as i32 - 127)),
        255 => (f32::NAN, 1.0),
    }
}

/// Scale bytes `verify --bench` times with: 121..=128 repeating (2^-6..2^1), so the 16 bytes a warp
/// reads per step, and every row, hold scales on both sides of the kernel's split at 1.
pub fn bench_scales(len: usize) -> Vec<u8> {
    (0..len).map(|i| 121 + (i % 8) as u8).collect()
}

/// Most weight copies MXFP8 timing rotates through, which also bounds its launches. A GEMV whose
/// copies at this cap do not reach 3 x L2 (under about 74 KB on GB10) is launch-bound and partly
/// L2-resident, and `bench_dram` says so instead of reporting a DRAM figure.
pub const BENCH_MAX_COPIES: usize = 1024;

/// Weight copies `verify --bench` rotates through for a GEMV of `bytes_one` weight and scale bytes:
/// at least `BENCH_MIN_COPIES`, enough to make 3 x L2, and at most `BENCH_MAX_COPIES`.
pub fn bench_copies(bytes_one: usize, l2: usize) -> usize {
    (3 * l2).div_ceil(bytes_one.max(1)).clamp(BENCH_MIN_COPIES, BENCH_MAX_COPIES)
}

/// Whether `bench_copies` rotates enough bytes (3 x L2) for the timing to measure DRAM.
pub fn bench_dram(bytes_one: usize, l2: usize) -> bool {
    bench_copies(bytes_one, l2) * bytes_one >= 3 * l2
}

/// One probe of `Operands::probes`.
pub struct Probe {
    pub name: &'static str,
    /// The reference is exactly representable in BF16, so the output must equal it.
    pub exact: bool,
    /// Row `PROBE_ROW` only (`K` weight bytes, `K/32` scale bytes): the other rows keep the random
    /// operands, so a probe costs O(K) host memory whatever N is.
    pub w: Vec<u8>,
    pub s: Vec<u8>,
    pub x: Vec<u16>,
}

impl Probe {
    /// f64 reference of row `PROBE_ROW`.
    pub fn reference(&self, x: &[f64]) -> f64 {
        row_reference(&self.w, &self.s, x)
    }
}

/// f64 reference of one row: the sum over K of e4m3(w) x ue8m0(scale of its block) x x.
pub fn row_reference(w: &[u8], s: &[u8], x: &[f64]) -> f64 {
    (0..w.len()).map(|c| e4m3(w[c]) * ue8m0(s[c / BLOCK]) * x[c]).sum()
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

    /// Probes of row `PROBE_ROW` (it exists at N = 1): that row of these operands with the weights,
    /// block scales and BF16 activations it sets, and activations zero elsewhere. Other rows may overflow legitimately;
    /// compare only `PROBE_ROW`. `exact` probes have a reference that BF16 represents exactly, so
    /// the GPU must return it bit for bit:
    /// - each edge scale alone: weight 1 with scale 2^-127 (0x00) or 2^-126 (0x01) against
    ///   `fp4::BF16_MAX`: exactly 1.9921875 and 3.984375, which a decoder that flushed either
    ///   scale to zero cannot produce;
    /// - weight 448 (0x7e), scale 2^-120 (0x07), activation `fp4::BF16_MAX`: about 1.1e5, but
    ///   448 x 3.39e38 does not fit in f32;
    /// - weight 4 (0x48), scale 2^127 (0xfe), activation 2^-126: exactly 8, but 4 x 2^127 does not
    ///   fit in f32;
    /// - weights +1, +1, -1, -1 at K 0, 1, 16, 17 with scale 2^127 and activations 1 there: the two
    ///   16-element chunks scale to +2^128 and -2^128, which overflow f32, but the output is
    ///   exactly 0;
    /// - weights 1 at K 0 and 16 with scale 2^-127 (0x00) and activations 1 there: each chunk scales
    ///   to 2^-127, an f32 subnormal that fast math flushes, but the output is exactly 2^-126;
    /// - weights 2, 2, -2, -2 at K 0..=3 with scale 1 and activations 2^126 there: the f32 sum of one
    ///   chunk reaches 2^128 and overflows before the -2 terms, but the output is exactly 0;
    /// - weight 0.5 with scale 2^127 against 2^-126: the unscaled product 2^-127 is an f32
    ///   subnormal, but the output is exactly 1;
    /// - all 32 weights 1 with scale 2^-127 (0x00) against activations 1/16: exactly 2^-126;
    /// - weight 2^-9 with scale 2^127 against 2^-126: the product 2^-135 is an f32 subnormal, but
    ///   the output is exactly 2^-8;
    /// - weights +1, +1, -1 at K 0, 1, 16 with scale 2^127 against 1, 2^-25, 1: the f32 sum of the
    ///   first chunk rounds 1 + 2^-25 to 1, but the output is exactly 2^102;
    /// - when K >= 544, weights +2, -2, +2, -2 at K 0, 16, 512 and 528 with scale 1 against 2^126:
    ///   each lane's two chunks of one sign (2^127 each) would overflow its f32 sum, but the output
    ///   is exactly 0.
    pub fn probes(&self) -> Vec<Probe> {
        let (k, kb) = (self.k, self.k / BLOCK);
        // Row `PROBE_ROW` of these operands with scale `s` on every block that `wx` touches.
        let probe = |name: &'static str, exact: bool, sc: u8, wx: &[(usize, u8, u16)]| {
            let mut w = self.w[PROBE_ROW * k..(PROBE_ROW + 1) * k].to_vec();
            let mut s = self.s[PROBE_ROW * kb..(PROBE_ROW + 1) * kb].to_vec();
            let mut x = vec![0u16; k];
            for &(c, wc, xv) in wx {
                w[c] = wc;
                s[c / BLOCK] = sc;
                x[c] = xv;
            }
            Probe { name, exact, w, s, x }
        };
        const ONE: u8 = 0x38;
        const MINUS_ONE: u8 = 0xb8;
        const BF16_ONE: u16 = 0x3f80;
        const TWO: u8 = 0x40;
        const MINUS_TWO: u8 = 0xc0;
        const BF16_2P126: u16 = 0x7e80;
        const HALF: u8 = 0x30;
        const BF16_SIXTEENTH: u16 = 0x3d80;
        const BF16_2PM25: u16 = 0x3300;
        let max = crate::fp4::BF16_MAX;
        let mut v = vec![
            probe("scale 0x00 alone", true, EDGE_SCALES[0], &[(0, ONE, max)]),
            probe("scale 0x01 alone", true, EDGE_SCALES[1], &[(0, ONE, max)]),
            probe("BF16-max activation x scale 2^-120", false, 0x07, &[(0, 0x7e, max)]),
            probe("scale 2^127 x activation 2^-126", true, 0xfe, &[(0, 0x48, BF16_MIN_NORMAL)]),
            probe("chunks of +-2^128 cancel", true, 0xfe, &[(0, ONE, BF16_ONE), (1, ONE, BF16_ONE), (16, MINUS_ONE, BF16_ONE), (17, MINUS_ONE, BF16_ONE)]),
            probe("subnormal chunks sum to 2^-126", true, EDGE_SCALES[0], &[(0, ONE, BF16_ONE), (16, ONE, BF16_ONE)]),
            probe("a chunk overflowing f32 cancels", true, 0x7f, &[(0, TWO, BF16_2P126), (1, TWO, BF16_2P126), (2, MINUS_TWO, BF16_2P126), (3, MINUS_TWO, BF16_2P126)]),
            probe("subnormal product x scale 2^127", true, 0xfe, &[(0, HALF, BF16_MIN_NORMAL)]),
            probe("32 x 1/16 at scale 0x00", true, EDGE_SCALES[0], &(0..BLOCK).map(|c| (c, ONE, BF16_SIXTEENTH)).collect::<Vec<_>>()),
            probe("weight 2^-9 x activation 2^-126 x scale 2^127", true, 0xfe, &[(0, 0x01, BF16_MIN_NORMAL)]),
            probe("a large chunk keeps its f32 residual", true, 0xfe, &[(0, ONE, BF16_ONE), (1, ONE, BF16_2PM25), (16, MINUS_ONE, BF16_ONE)]),
        ];
        // Lane 0 sums chunks 0 and 32 (K 0 and 512), lane 1 chunks 1 and 33: each lane's two chunks of
        // the same sign would overflow its f32 sum. Needs two loop iterations per lane (K >= 544).
        if k >= 34 * 16 {
            v.push(probe("two chunks per lane of +-2^127 cancel", true, 0x7f,
                &[(0, TWO, BF16_2P126), (16, MINUS_TWO, BF16_2P126), (512, TWO, BF16_2P126), (528, MINUS_TWO, BF16_2P126)]));
        }
        v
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

/// The rows (or columns) of a GEMM output `len` long that `verify` compares in full, sorted and all
/// below `len`: 16 spread from end to end, the middle, the last two and both sides of the first
/// `tile` boundary.
pub fn samples(len: usize, tile: usize) -> Vec<usize> {
    let last = len - 1;
    let mut v: Vec<usize> = (0..16).map(|i| i * last / 15).chain([1, len / 2, tile - 1, tile, len.saturating_sub(tile), len.saturating_sub(2)]).collect();
    v.retain(|&i| i < len);
    v.sort();
    v.dedup();
    v
}

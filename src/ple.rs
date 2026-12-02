//! Host side of the PLE kernel checks (no CUDA): f64 references of the generated
//! `ple_ngram_gather` and `ple_conv_norm_apply`, rounding to BF16 wherever the kernels round:
//! - gather: element `i` of one packed NVFP4 row is its E2M1 nibble (low nibble first) times its
//!   block's E4M3 scale (one per 16 elements, after the `emb / 2` nibble bytes) times the global
//!   scale, rounded to BF16;
//! - conv/norm/apply, per HyperConnection stream `s` of `S`: the residual is the stream's state,
//!   plus `2 sigmoid(injection[s] / S) * block` when a block output is pending (rounded); the query
//!   (residual) and key are Gemma-RMSNormed with F32 per-element weights, their rounded products
//!   summed and scaled by `1 / sqrt(H)` to a score; `gate = sigmoid(sign(score) sqrt(|score|))`
//!   (|score| at least 1e-6, 0 for a zero score) scales the shared value; the gated value is
//!   normalized again (`conv_norm`), stored in the history ring at `pos % HISTORY`, and convolved
//!   with the `K`-tap filter over this position and the `K - 1` earlier ones `DIL` apart (taps before
//!   position 0 skipped); `out = residual + (gated + silu(conv))`.
use crate::reference::{bf2f, f64_to_bf16};

fn bf(x: f64) -> f64 {
    bf2f(f64_to_bf16(x)) as f64
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `ple_ngram_gather` for one packed row of `emb` elements.
pub fn ngram_gather(row: &[u8], global_scale: f32, emb: usize) -> Vec<f64> {
    (0..emb).map(|i| {
        let nibble = (row[i / 2] >> ((i & 1) * 4)) & 15;
        bf(crate::fp4::e2m1(nibble) * crate::fp4::e4m3(row[emb / 2 + i / 16]) * global_scale as f64)
    }).collect()
}

/// The operands of one `ple_conv_norm_apply` launch. `S x H` arrays are stream-major.
pub struct ConvInputs<'a> {
    pub state: &'a [u16],
    /// The pending block output (`H`), or none.
    pub block: Option<&'a [u16]>,
    pub injection: &'a [u16],
    pub key: &'a [u16],
    /// Shared by every stream (`H`).
    pub value: &'a [u16],
    pub query_norm: &'a [f32],
    pub key_norm: &'a [f32],
    pub conv_norm: &'a [f32],
    /// `S x H` rows of `k` taps, oldest first.
    pub filter: &'a [u16],
    /// The ring of `(k - 1) * dil` rows of `S x H` before this launch.
    pub history: &'a [u16],
}

/// `ple_conv_norm_apply` at `pos`: the output (`S x H`, unrounded beyond the kernel's own
/// roundings) and the history row the launch writes at `pos % HISTORY`.
#[allow(clippy::too_many_arguments)]
pub fn conv_norm_apply(x: &ConvInputs, s: usize, h: usize, k: usize, dil: usize, eps: f64, pos: usize) -> (Vec<f64>, Vec<u16>) {
    let (history, wide) = ((k - 1) * dil, s * h);
    let rms = |sum_sq: f64| 1.0 / (sum_sq / h as f64 + eps).sqrt();
    let mut out = vec![0f64; wide];
    let mut row = vec![0u16; wide];
    for st in 0..s {
        let inject = 2.0 * sigmoid(bf2f(x.injection[st]) as f64 / s as f64);
        let residual = |d: usize| {
            let base = bf2f(x.state[st * h + d]) as f64;
            x.block.map_or(base, |b| bf(base + inject * bf2f(b[d]) as f64))
        };
        let key = |d: usize| bf2f(x.key[st * h + d]) as f64;
        let qr = rms((0..h).map(|d| residual(d).powi(2)).sum());
        let kr = rms((0..h).map(|d| key(d).powi(2)).sum());
        let dot: f64 = (0..h).map(|d| {
            let c = st * h + d;
            let q = bf(residual(d) * qr * (1.0 + x.query_norm[c] as f64));
            let kk = bf(key(d) * kr * (1.0 + x.key_norm[c] as f64));
            bf(q * kk)
        }).sum();
        let score = bf(bf(dot) / (h as f64).sqrt());
        let signed = if score == 0.0 { 0.0 } else { score.abs().max(1e-6).sqrt().copysign(score) };
        let gate = bf(sigmoid(signed));
        let gated = |d: usize| bf(gate * bf2f(x.value[d]) as f64);
        let vr = rms((0..h).map(|d| gated(d).powi(2)).sum());
        for d in 0..h {
            let c = st * h + d;
            let v = gated(d);
            let normed = bf(v * vr * (1.0 + x.conv_norm[c] as f64));
            let mut conv = normed * bf2f(x.filter[c * k + k - 1]) as f64;
            for t in 0..k - 1 {
                let back = (k - 1 - t) * dil;
                if pos >= back {
                    conv += bf2f(x.history[((pos - back) % history) * wide + c]) as f64 * bf2f(x.filter[c * k + t]) as f64;
                }
            }
            row[c] = f64_to_bf16(normed);
            let cval = bf(conv);
            out[c] = residual(d) + bf(v + bf(cval * sigmoid(cval)));
        }
    }
    (out, row)
}

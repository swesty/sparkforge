//! CPU reference of the QSA (Qwen Sparse Attention) indexer for one decode row, after the
//! mathematical oracles in b12x 1.5.0 `attention/qsa/reference.py` (Apache-2.0):
//!
//! - the index query (one row of `heads` x `head_dim`) is Gemma-RMSNormed with one weight shared by
//!   every head, `x * rsqrt(mean(x^2) + eps) * (1 + w)`, rounded to bf16, then rotated;
//! - each raw index key goes into a ring until a group of `compress_ratio` consecutive positions
//!   completes; the group's representative is the mean of its raw keys (an f32 sum in position
//!   order, rounded to nearest with subnormals kept, divided by `compress_ratio` in f32) rounded to
//!   bf16, then Gemma-RMSNormed with the key weight, rounded to bf16, and rotated at the group's
//!   first position;
//! - RoPE is NeoX half-split on the leading `rotary_dim` dimensions (pairs `i`, `i + rotary_dim/2`),
//!   angle `pos * inv_freq` formed in f32 (as HF does) with an exact sin/cos;
//! - a group's score is `sum_h relu(q_h . k_g) / sqrt(head_dim)`, where the ReLU keeps a NaN dot
//!   product (as the kernel does), so a NaN key component times a nonzero query component makes the
//!   group's score NaN and ranks it first;
//! - the selection keeps the `min(group_budget, eligible)` best groups in stable descending order
//!   (an exact tie goes to the lower group id), expands each to its `compress_ratio` token positions,
//!   appends the trailing tokens of the incomplete group, and pads to `width` with -1.
//!
//! Scores are compared by `score_order`, which puts every NaN above every number (as torch's sort
//! does) and treats -0 and +0 as equal, so the selection depends only on score values.
use crate::fp4::e4m3_encode;
use crate::reference::{bf2f, f64_to_bf16};

/// `inv_freq[i] = 1 / theta^(2i / rotary_dim)`, as HF transformers forms it in f32:
/// `1.0 / (base ** (arange(0, dim, 2).float() / dim))`. The exponent is an f32 and `theta` is
/// converted to f32, as torch converts them; the power is correctly rounded to f32 (formed in f64),
/// and its reciprocal is taken in f32. `tests/rope_golden.rs` checks the values against
/// transformers' own: f32 `powf` is not correctly rounded on every host (macOS gives
/// `500000f32.powf(0.5)` as 707.10675; the nearest f32 is 707.1068), and torch's CPU pow on the
/// host that recorded the golden values matches a correctly rounded power everywhere it was
/// checked except one index of theta 1e6, where torch itself is 1 ulp away.
pub fn inv_freq(theta: f64, rotary_dim: u32) -> Vec<f32> {
    let t = (theta as f32) as f64;
    (0..rotary_dim / 2).map(|i| 1.0f32 / t.powf(((2 * i) as f32 / rotary_dim as f32) as f64) as f32).collect()
}

/// Gemma RMSNorm of `x` (f64 values) with weight `w`: `x * rsqrt(mean(x^2) + eps) * (1 + w)`,
/// rounded to bf16.
pub fn gemma_rmsnorm(x: &[f64], w: &[u16], eps: f64) -> Vec<u16> {
    normed(x, w, eps).into_iter().map(f64_to_bf16).collect()
}

/// [`gemma_rmsnorm`] before its rounding.
fn normed(x: &[f64], w: &[u16], eps: f64) -> Vec<f64> {
    let var = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter().zip(w).map(|(&v, &wv)| v * inv * (1.0 + bf2f(wv) as f64)).collect()
}

/// NeoX half-split RoPE of one head on its leading `inv.len() * 2` dimensions at `pos`; the rest
/// pass through. Outputs rounded to bf16.
pub fn rope(x: &[u16], pos: usize, inv: &[f32]) -> Vec<u16> {
    let half = inv.len();
    let mut out = x.to_vec();
    for i in 0..half {
        let ang = (pos as f32 * inv[i]) as f64;
        let (s, c) = ang.sin_cos();
        let (x1, x2) = (bf2f(x[i]) as f64, bf2f(x[i + half]) as f64);
        out[i] = f64_to_bf16(x1 * c - x2 * s);
        out[i + half] = f64_to_bf16(x2 * c + x1 * s);
    }
    out
}

/// One head of `qsa_qk_norm_rope_kv_append`: Gemma RMSNorm with weight `w` rounded to bf16, then
/// NeoX half-split RoPE on the leading `2 * inv.len()` dimensions at `pos`, rounded the way the
/// kernel rounds: sin and cos to bf16, each product to bf16, their sum to bf16. (The products of two
/// bf16 values are exact in f32, so only the sums and the norm can round differently on the GPU.)
pub fn qk_norm_rope(x: &[u16], w: &[u16], eps: f64, pos: usize, inv: &[f32]) -> Vec<u16> {
    let bf = |v: f64| bf2f(f64_to_bf16(v)) as f64;
    let xs: Vec<f64> = x.iter().map(|&v| bf2f(v) as f64).collect();
    let normed: Vec<f64> = gemma_rmsnorm(&xs, w, eps).iter().map(|&v| bf2f(v) as f64).collect();
    let half = inv.len();
    let mut out: Vec<u16> = normed.iter().map(|&v| f64_to_bf16(v)).collect();
    for d in 0..2 * half {
        let (s, c) = ((pos as f32 * inv[d % half]) as f64).sin_cos();
        let opposite = if d < half { -normed[d + half] } else { normed[d - half] };
        out[d] = f64_to_bf16(bf(normed[d] * bf(c)) + bf(opposite * bf(s)));
    }
    out
}

/// Relative error allowed to the GPU's f32 norm before it is rounded to bf16: 8 steps of 2^-23. A sum of 256
/// squares over 5 shuffles and 8 warps, halved by the root, is within 3.5 steps, `rsqrtf` within 2, and the
/// additions and products within 2.
const NORM_ERROR: f64 = 8.0 / (1 << 23) as f64;
/// The same for a sine or cosine, which is formed in f64 and rounded to f32 once.
const ANGLE_ERROR: f64 = 1.0 / (1 << 23) as f64;

/// The bf16 values that `v` rounds to when a device forms it within `error` of the exact value: two of
/// them if a rounding tie is that close, else the same one twice.
fn roundings(v: f64, error: f64) -> [f64; 2] {
    [v * (1.0 - error), v * (1.0 + error)].map(|v| f64::from(bf2f(f64_to_bf16(v))))
}

/// The E4M3 codes that one rotated key dimension `x * cos + opposite * sin` can get on a device that holds
/// the norms, sine and cosine in f32 before it rounds them to bf16. `x` and `opposite` are the norms before
/// that rounding. Unless one of the four is next to a rounding tie, all are the code of [`qk_norm_rope`].
/// When the two products nearly cancel, one bf16 step in a factor moves the code by several.
pub fn rotated_key_codes(x: f64, opposite: f64, sin: f64, cos: f64) -> Vec<u8> {
    let bf = |v: f64| f64::from(bf2f(f64_to_bf16(v)));
    let mut codes = vec![];
    for x in roundings(x, NORM_ERROR) {
        for c in roundings(cos, ANGLE_ERROR) {
            for y in roundings(opposite, NORM_ERROR) {
                for s in roundings(sin, ANGLE_ERROR) {
                    codes.push(e4m3_encode(bf2f(f64_to_bf16(bf(x * c) + bf(y * s)))));
                }
            }
        }
    }
    codes.sort_unstable();
    codes.dedup();
    codes
}

/// [`rotated_key_codes`] of dimension `d` of the key that [`qk_norm_rope`] gives for the same arguments.
pub fn key_codes(x: &[u16], w: &[u16], eps: f64, pos: usize, inv: &[f32], d: usize) -> Vec<u8> {
    let xs: Vec<f64> = x.iter().map(|&v| bf2f(v) as f64).collect();
    let (n, half) = (normed(&xs, w, eps), inv.len());
    if d >= 2 * half {
        return roundings(n[d], NORM_ERROR).map(|v| e4m3_encode(v as f32)).to_vec();
    }
    let (s, c) = ((pos as f32 * inv[d % half]) as f64).sin_cos();
    rotated_key_codes(n[d], if d < half { -n[d + half] } else { n[d - half] }, s, c)
}

/// The rotated index query of one row: `heads` heads of `head_dim` from `idx_q`, each normalized
/// with the shared weight `q_w` and rotated at `pos`.
pub fn prepare_query(idx_q: &[u16], head_dim: usize, q_w: &[u16], eps: f64, pos: usize, inv: &[f32]) -> Vec<u16> {
    idx_q.chunks(head_dim).flat_map(|h| {
        let x: Vec<f64> = h.iter().map(|&v| bf2f(v) as f64).collect();
        rope(&gemma_rmsnorm(&x, q_w, eps), pos, inv)
    }).collect()
}

/// The pooled raw keys of one group, as the kernel forms them: per dimension an f32 sum over the
/// keys in position order (each add rounded to nearest, subnormals kept), divided by the key count
/// in f32, rounded to bf16. Inputs that cancel (1, 2^-24, -1, 0) pool to 0, as they do in f32.
pub fn pool(raw: &[&[u16]]) -> Vec<u16> {
    let d = raw[0].len();
    (0..d).map(|i| {
        let sum = raw.iter().fold(0f32, |acc, k| acc + bf2f(k[i]));
        f64_to_bf16((sum / raw.len() as f32) as f64)
    }).collect()
}

/// The compressed representative of one group from its raw keys in position order, the first of
/// which is at `first_pos`.
pub fn compress(raw: &[&[u16]], k_w: &[u16], eps: f64, first_pos: usize, inv: &[f32]) -> Vec<u16> {
    let pooled: Vec<f64> = pool(raw).iter().map(|&v| bf2f(v) as f64).collect();
    rope(&gemma_rmsnorm(&pooled, k_w, eps), first_pos, inv)
}

/// Scores of groups `0..keys.len() / head_dim` in f64: `sum_h relu(q_h . k_g) / sqrt(head_dim)`, the
/// ReLU keeping a NaN dot product (`f64::max` would turn it into 0).
pub fn scores(q: &[u16], keys: &[u16], head_dim: usize) -> Vec<f64> {
    let qf: Vec<f64> = q.iter().map(|&v| bf2f(v) as f64).collect();
    keys.chunks(head_dim).map(|k| {
        let kf: Vec<f64> = k.iter().map(|&v| bf2f(v) as f64).collect();
        qf.chunks(head_dim).map(|qh| relu_keep_nan(qh.iter().zip(&kf).map(|(a, b)| a * b).sum::<f64>())).sum::<f64>() / (head_dim as f64).sqrt()
    }).collect()
}

/// `max(v, 0)`, except that a NaN stays NaN.
fn relu_keep_nan(v: f64) -> f64 {
    if v.is_nan() { v } else { v.max(0.0) }
}

/// An unsigned key in the order the selection ranks scores: every NaN above every number, -0 equal
/// to +0, otherwise the f32 order.
pub fn score_order(s: f32) -> u32 {
    if s.is_nan() {
        return u32::MAX;
    }
    let u = if s == 0.0 { 0 } else { s.to_bits() };
    if u & 0x8000_0000 != 0 { !u } else { u | 0x8000_0000 }
}

/// Groups eligible for a query at `pos`: the completed ones, at most `max_groups`.
pub fn eligible(pos: usize, compress_ratio: usize, max_groups: usize) -> usize {
    ((pos + 1) / compress_ratio).min(max_groups)
}

/// The selected token positions of a query at `pos` from the scores of its eligible groups
/// (`scores.len()` of them): the best `min(group_budget, eligible)` groups in stable descending
/// order, each expanded to its positions, then the trailing tokens, padded to `width` with -1.
pub fn select(scores: &[f32], pos: usize, compress_ratio: usize, group_budget: usize, width: usize) -> Vec<i32> {
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    // Stable: equal keys keep ascending id order.
    ids.sort_by(|&a, &b| score_order(scores[b]).cmp(&score_order(scores[a])));
    let mut out: Vec<i32> = ids.iter().take(group_budget.min(scores.len()))
        .flat_map(|&g| (0..compress_ratio).map(move |j| (g * compress_ratio + j) as i32)).collect();
    let tail_start = (pos + 1) / compress_ratio * compress_ratio;
    out.extend((tail_start..=pos).map(|t| t as i32));
    out.resize(width, -1);
    out
}

/// f64 reference of the gated sparse attention for one decode row (`qsa_sparse_attention`).
///
/// `q` is `[q_heads][d]` bf16. `projection` holds each query head's rows at `2 * head` (unused
/// here) and `2 * head + 1` (the output gate), `d` bf16 values each. `keys` and `values` are E4M3
/// rows `[position][kv_heads][d]`. The selected positions end at the first -1; a position past
/// `pos` is skipped. Each query head uses KV head `head / (q_heads / kv_heads)`, scores
/// `q . k / sqrt(d)`, takes the softmax-weighted mean of the values, and multiplies it by
/// `sigmoid(gate)`. No selected causal position gives zeros. Returns `[q_heads][d]`, unrounded.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention(q: &[u16], projection: &[u16], selected: &[i32], pos: usize, keys: &[u8], values: &[u8],
    q_heads: usize, kv_heads: usize, d: usize) -> Vec<f64> {
    let e4m3 = crate::fp4::e4m3;
    let scale = 1.0 / (d as f64).sqrt();
    let live: Vec<usize> = selected.iter().take_while(|&&k| k >= 0).map(|&k| k as usize).filter(|&k| k <= pos).collect();
    let mut out = vec![0f64; q_heads * d];
    for head in 0..q_heads {
        let kv = head / (q_heads / kv_heads);
        let qh: Vec<f64> = q[head * d..(head + 1) * d].iter().map(|&x| bf2f(x) as f64).collect();
        let row = |key: usize| ((key * kv_heads + kv) * d)..((key * kv_heads + kv + 1) * d);
        let scores: Vec<f64> = live.iter()
            .map(|&k| keys[row(k)].iter().zip(&qh).map(|(&b, &x)| x * e4m3(b)).sum::<f64>() * scale)
            .collect();
        let Some(top) = scores.iter().copied().reduce(f64::max) else { continue };
        let weights: Vec<f64> = scores.iter().map(|&s| (s - top).exp()).collect();
        let denom: f64 = weights.iter().sum();
        for c in 0..d {
            let mean = live.iter().zip(&weights).map(|(&k, &w)| w * e4m3(values[row(k)][c])).sum::<f64>() / denom;
            let gate = bf2f(projection[(2 * head + 1) * d + c]) as f64;
            out[head * d + c] = mean / (1.0 + (-gate).exp());
        }
    }
    out
}

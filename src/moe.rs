//! CPU reference of MoE decode routing and combine for one row, as vLLM routes Qwen3-MoE,
//! Qwen3-Next and Qwen3.8 Flash Next (`FusedMoE` with the default `scoring_func="softmax"`,
//! `routed_scaling_factor=1.0`, and `renormalize=norm_topk_prob`):
//!
//! - router logits `l = W_router . x`;
//! - the `k` experts with the largest logits, in descending order (softmax is monotonic, so this is
//!   the softmax top-k); an exact tie goes to the lower expert id, and a NaN logit ranks above every
//!   number (as torch's sort does) with -0 equal to +0;
//! - weights `exp(l_i - max)` over the sum of the selected (`renormalize`) or of all experts;
//! - the layer output `sum_i w_i * expert_i(x)`, plus `sigmoid(x . w_gate) * shared(x)` with a
//!   shared expert.

/// An unsigned key in the order the router ranks logits: every NaN above every number, -0 equal to
/// +0, otherwise the f32 order.
pub fn rank_order(l: f32) -> u32 {
    if l.is_nan() {
        return u32::MAX;
    }
    let u = if l == 0.0 { 0 } else { l.to_bits() };
    if u & 0x8000_0000 != 0 { !u } else { u | 0x8000_0000 }
}

/// The `k` selected experts in rank order and their weights, from the router logits.
pub fn route(logits: &[f32], k: usize, renormalize: bool) -> (Vec<u32>, Vec<f64>) {
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    // Stable: equal keys keep ascending id order.
    ids.sort_by(|&a, &b| rank_order(logits[b]).cmp(&rank_order(logits[a])));
    ids.truncate(k);
    let max = logits[ids[0]] as f64;
    let p = |l: f32| (l as f64 - max).exp();
    let denom: f64 = if renormalize { ids.iter().map(|&e| p(logits[e])).sum() } else { logits.iter().map(|&l| p(l)).sum() };
    let w = ids.iter().map(|&e| p(logits[e]) / denom).collect();
    (ids.into_iter().map(|e| e as u32).collect(), w)
}

/// The logistic function.
pub fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// The experts outside the selection `ids` whose logits rank level with (or above) the last selected
/// one: a tie at the routing cutoff, which only the lower-id tie-break settles.
pub fn cutoff_ties(logits: &[f32], ids: &[u32]) -> Vec<usize> {
    let Some(&last) = ids.last() else { return Vec::new() };
    let cut = rank_order(logits[last as usize]);
    (0..logits.len()).filter(|&e| !ids.contains(&(e as u32)) && rank_order(logits[e]) >= cut).collect()
}

/// Disjoint expert sets for a rotating bench: set 0 is `ids`, and each further set takes the next
/// `ids.len()` experts outside `ids` in ascending order, up to `copies` sets in all (fewer when the
/// experts run out).
pub fn bench_sets(ids: &[u32], experts: usize, copies: usize) -> Vec<Vec<usize>> {
    let first: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
    let free: Vec<usize> = (0..experts).filter(|e| !first.contains(e)).collect();
    let k = first.len().max(1);
    std::iter::once(first).chain(free.chunks_exact(k).map(<[usize]>::to_vec)).take(copies.max(1)).collect()
}

/// `rows` (`width` values per expert) with expert `from[s]`'s row and expert `to[s]`'s swapped for
/// every s: the router of a bench set that routes to `to` as the original routes to `from`.
pub fn swap_rows<T: Copy>(rows: &[T], width: usize, from: &[usize], to: &[usize]) -> Vec<T> {
    let mut out = rows.to_vec();
    for (&a, &b) in from.iter().zip(to) {
        for j in 0..width {
            out.swap(a * width + j, b * width + j);
        }
    }
    out
}

/// A BF16 router row whose logit against `x` is exact and below every logit of a row whose
/// sum of |w x| products is at most `bound`: one weight, a power of two, at x's largest entry, with
/// the opposite sign, so the logit is that one product, at most -2 x `bound`. `None` when x is all 0.
pub fn low_row(x: &[u16], bound: f64) -> Option<Vec<u16>> {
    use crate::reference::{bf2f, f2bf};
    let (m, xm) = x.iter().map(|&v| bf2f(v) as f64).enumerate().filter(|(_, v)| v.is_finite()).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?;
    if xm == 0.0 {
        return None;
    }
    let big = (2.0 * bound.max(f64::MIN_POSITIVE) / xm.abs()).log2().ceil().max(0.0).exp2();
    let mut row = vec![0u16; x.len()];
    row[m] = f2bf((-big.copysign(xm)) as f32);
    Some(row)
}

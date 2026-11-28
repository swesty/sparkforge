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

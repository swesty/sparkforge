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

/// How an expert selection `got` (a GPU's) matches the reference selection `ids_ref`, judged on
/// the reference logits: a label and whether it passes. It passes when `got` names `ids_ref.len()`
/// distinct experts that are all in range, and the two sets are equal or differ only at a near-tie:
/// every expert one set has and the other lacks has a logit within `tie` x the largest |logit| of
/// the reference's last selected logit. That bounds both the experts the GPU added and the ones it
/// dropped, so a missing highest-ranked expert fails even when its replacement sits at the cut.
pub fn routing_matches(logits: &[f64], ids_ref: &[u32], got: &[u32], tie: f64) -> (String, bool) {
    if got.len() != ids_ref.len() {
        return (format!("{} EXPERTS FOR THE TOP {}", got.len(), ids_ref.len()), false);
    }
    if let Some(&i) = got.iter().find(|&&i| i as usize >= logits.len()) {
        return (format!("EXPERT {i} PAST {}", logits.len()), false);
    }
    if let Some((n, &i)) = got.iter().enumerate().find(|&(n, i)| got[..n].contains(i)) {
        return (format!("EXPERT {i} SELECTED TWICE (slot {n})"), false);
    }
    let Some(&last) = ids_ref.last() else { return ("no experts".into(), true) };
    let (cut, scale) = (logits[last as usize], logits.iter().fold(0f64, |s, &l| s.max(l.abs())));
    let added: Vec<u32> = got.iter().copied().filter(|i| !ids_ref.contains(i)).collect();
    let dropped: Vec<u32> = ids_ref.iter().copied().filter(|i| !got.contains(i)).collect();
    if added.is_empty() {
        return ("same experts".into(), true);
    }
    let near = |i: &u32| (logits[*i as usize] - cut).abs() <= tie * scale;
    if added.iter().chain(&dropped).all(near) {
        (format!("{} expert(s) differ at a near-tie", added.len()), true)
    } else {
        (format!("{} EXPERT(S) DIFFER: added {added:?}, dropped {dropped:?}", added.len()), false)
    }
}

/// Fewest expert sets the MoE layer bench rotates over when the model has the experts for them. 3 x L2 of other
/// weights between two reads of a set does not empty GB10's L2: over 3 sets of Flash Next's experts (98 MB), gate/up and
/// down take 124.1 us, over 16 136.7 us and over 48 138.2 us.
pub const BENCH_MIN_SETS: usize = 16;

/// Expert sets the MoE layer bench asks `bench_sets` for, when a layer launch reads `bytes`: at least `BENCH_MIN_SETS`,
/// and enough to make 3 x L2.
pub fn bench_set_count(bytes: usize, l2: usize) -> usize {
    (3 * l2).div_ceil(bytes.max(1)).max(BENCH_MIN_SETS)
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
/// sum of |w x| products is at most `bound`: one weight, the smallest power of two (at least 1) whose
/// product with x's largest entry reaches 2 x `bound` in magnitude, at that entry with the opposite
/// sign, so the logit is that one product, at most -2 x `bound`. An error when x is all
/// 0 or holds a value that is not finite (a 0 weight times it is NaN), when `bound` is not a finite
/// number, or when the weight or the product would not be finite in BF16 and f32 (the guarantee
/// cannot be met).
pub fn low_row(x: &[u16], bound: f64) -> anyhow::Result<Vec<u16>> {
    use crate::reference::{bf2f, f2bf};
    anyhow::ensure!(bound.is_finite() && bound >= 0.0, "low_row: the bound {bound} is not a finite number >= 0");
    let xs: Vec<f64> = x.iter().map(|&v| bf2f(v) as f64).collect();
    if let Some(i) = xs.iter().position(|v| !v.is_finite()) {
        anyhow::bail!("low_row: x[{i}] is {}, so every 0 weight's product with it is NaN", xs[i]);
    }
    let (m, xm) = xs.iter().copied().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).filter(|&(_, v)| v != 0.0)
        .ok_or_else(|| anyhow::anyhow!("low_row: x is all 0"))?;
    // The log2 estimate can land a power of two off near a boundary (a ratio one f64 step above
    // 2^k has log2 exactly k), so it is settled with exact comparisons: a power of two times a
    // BF16 value, and 2 x bound, are exact in f64 (short of overflow, which the check below refuses).
    // No finite BF16 weight is 2^128 or more, so big stays in [1, 2^127]: both loops end even when
    // 2 x bound, the ratio, or a doubling would overflow f64, and the check below refuses a big
    // that still misses the bound. The ratio is in (0, inf] (bound >= 0 and x_m finite and not 0),
    // so its log2 is never NaN.
    const MAX: f64 = (1u128 << 127) as f64;
    let need = 2.0 * bound;
    let mut big = (need.max(f64::MIN_POSITIVE) / xm.abs()).log2().ceil().clamp(0.0, 127.0).exp2();
    while big < MAX && big * xm.abs() < need {
        big *= 2.0;
    }
    while big > 1.0 && big / 2.0 * xm.abs() >= need {
        big /= 2.0;
    }
    let mut row = vec![0u16; x.len()];
    row[m] = f2bf((-big.copysign(xm)) as f32);
    // The weight must be the power of two exactly, and its product with x[m] (exact in f32: two
    // 8-bit significands) finite and at most -2 x bound.
    let w = bf2f(row[m]) as f64;
    let logit = w * xm;
    anyhow::ensure!(w.is_finite() && w == -big.copysign(xm) && (logit as f32).is_finite() && (logit as f32) as f64 == logit && logit <= -2.0 * bound,
        "low_row: the weight -{big:e} against x[{m}] = {xm:e} is not a finite BF16 weight with a finite f32 logit at most -2 x {bound:e}");
    Ok(row)
}

/// Flash Next's routes at layer 20 for greedy decode replays 2280..2287 (rank order), from
/// sparkforge-probes `SHA-979-expert-overlap/expert-ids.tsv.gz` (spark-5, 2026-12-02): U = 33 over
/// the first 5 rows and 53 over all 8. The width F9 check's recorded routing takes the first M rows.
pub const RECORDED_ROUTES: [[i32; 10]; 8] = [
    [105, 137, 502, 483, 349, 114, 160, 230, 123, 39],
    [349, 327, 459, 488, 123, 474, 478, 170, 138, 34],
    [445, 349, 160, 218, 339, 412, 125, 478, 105, 154],
    [225, 256, 39, 142, 90, 213, 246, 349, 105, 170],
    [170, 478, 349, 474, 401, 157, 488, 385, 459, 138],
    [56, 78, 507, 335, 413, 215, 423, 170, 55, 290],
    [56, 346, 75, 138, 109, 78, 214, 55, 18, 296],
    [55, 78, 485, 248, 16, 296, 15, 109, 56, 348],
];

/// The distinct experts U of the first `rows` rows of `RECORDED_ROUTES` (33 at 5 rows, 53 at 8).
pub fn recorded_u(rows: usize) -> usize {
    let mut ids: Vec<i32> = RECORDED_ROUTES.iter().take(rows).flatten().copied().collect();
    ids.sort_unstable();
    ids.dedup();
    ids.len()
}

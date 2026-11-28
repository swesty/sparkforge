//! `qsa`: the CPU reference of the QSA indexer, against the semantics of b12x's
//! `score_select_reference` and `stream_compress_reference`.
use sparkforge::qsa::{compress, eligible, gemma_rmsnorm, inv_freq, prepare_query, rope, score_order, scores, select};
use sparkforge::reference::{bf2f, f2bf};

#[test]
fn exact_ties_go_to_the_lower_group_id_and_order_follows_the_score() {
    // Groups 0..6: scores with a three-way tie at the top-3 boundary.
    let s = [1.0f32, 5.0, 3.0, 3.0, 9.0, 3.0];
    // pos 23: 6 groups complete, no trailing tokens. Budget 3 groups of 4.
    let out = select(&s, 23, 4, 3, 15);
    assert_eq!(out, vec![16, 17, 18, 19, 4, 5, 6, 7, 8, 9, 10, 11, -1, -1, -1], "groups 4, 1, then the lowest of the tied 2, 3, 5");
    // With room for all, the order is still by score, ties by id, with no padding issue.
    assert_eq!(select(&s, 23, 4, 6, 27)[..24].chunks(4).map(|c| c[0] / 4).collect::<Vec<_>>(), vec![4, 1, 2, 3, 5, 0]);
}

#[test]
fn trailing_tokens_follow_the_groups_and_short_contexts_select_what_exists() {
    // Context 1 (pos 0): no complete group, the one trailing token.
    assert_eq!(select(&[], 0, 4, 512, 6), vec![0, -1, -1, -1, -1, -1]);
    // Context 5 (pos 4): group 0, then token 4.
    assert_eq!(select(&[2.0], 4, 4, 512, 7), vec![0, 1, 2, 3, 4, -1, -1]);
    // pos 6: group 0 complete, tokens 4..=6 trail.
    assert_eq!(select(&[2.0], 6, 4, 512, 7), vec![0, 1, 2, 3, 4, 5, 6]);
    assert_eq!((eligible(0, 4, 65536), eligible(4, 4, 65536), eligible(2050, 4, 65536), eligible(262143, 4, 65536), eligible(1 << 20, 4, 65536)), (0, 1, 512, 65536, 65536));
}

#[test]
fn nan_ranks_above_every_number_and_signed_zeros_tie() {
    assert!(score_order(f32::NAN) > score_order(f32::INFINITY));
    assert!(score_order(-f32::NAN) > score_order(f32::INFINITY));
    assert_eq!(score_order(-0.0), score_order(0.0));
    assert!(score_order(-1.0) < score_order(-0.5) && score_order(-0.5) < score_order(0.0) && score_order(0.0) < score_order(1e-30) && score_order(1e-30) < score_order(2.0));
    // -0 at group 0 and +0 at group 1 tie: the lower id wins the single slot.
    assert_eq!(select(&[-0.0, 0.0, -1.0], 11, 4, 1, 7)[..4], [0, 1, 2, 3]);
    assert_eq!(select(&[1.0, f32::NAN], 7, 4, 1, 7)[..4], [4, 5, 6, 7]);
}

#[test]
fn scores_sum_the_relu_of_each_head_over_sqrt_head_dim() {
    // Two heads of 4: head 0 dot 2, head 1 dot -3 (dropped by the ReLU).
    let q: Vec<u16> = [1.0f32, 1.0, 0.0, 0.0, -1.0, -2.0, 0.0, 0.0].iter().map(|&v| f2bf(v)).collect();
    let k: Vec<u16> = [1.0f32, 1.0, 5.0, 0.0].iter().map(|&v| f2bf(v)).collect();
    let s = scores(&q, &k, 4);
    assert_eq!(s, vec![2.0 / 2.0]);
}

#[test]
fn rmsnorm_is_zero_centered_and_rope_rotates_only_the_leading_dimensions() {
    // Gemma: weight 0 means scale 1.
    let x = [3.0f64, 4.0];
    let n = gemma_rmsnorm(&x, &[f2bf(0.0), f2bf(1.0)], 0.0);
    let r = (12.5f64).sqrt();
    assert_eq!(n, vec![f2bf((3.0 / r) as f32), f2bf((2.0 * 4.0 / r) as f32)]);
    // RoPE at position 0 is the identity; at another position, dims past rotary_dim pass through.
    let inv = inv_freq(1e7, 4);
    let v: Vec<u16> = (0..8).map(|i| f2bf(i as f32 + 1.0)).collect();
    assert_eq!(rope(&v, 0, &inv), v);
    let r5 = rope(&v, 5, &inv);
    assert_eq!(r5[4..], v[4..]);
    assert_ne!(r5[..4], v[..4]);
    // Pair (0, 2) at frequency 1: rotated by 5 radians.
    let (s, c) = 5f64.sin_cos();
    assert_eq!(r5[0], f2bf((1.0 * c - 3.0 * s) as f32));
}

#[test]
fn a_group_is_the_mean_of_its_raw_keys_normalized_and_rotated_at_its_first_position() {
    let d = 8;
    let w = vec![f2bf(0.0); d];
    let raw: Vec<Vec<u16>> = (0..4).map(|r| (0..d).map(|i| f2bf((r * d + i) as f32 / 10.0)).collect()).collect();
    let refs: Vec<&[u16]> = raw.iter().map(|v| v.as_slice()).collect();
    let inv = inv_freq(1e7, 4);
    let got = compress(&refs, &w, 1e-6, 8, &inv);
    let mean: Vec<f64> = (0..d).map(|i| bf2f(f2bf(raw.iter().map(|k| bf2f(k[i]) as f64).sum::<f64>() as f32 / 4.0)) as f64).collect();
    assert_eq!(got, rope(&gemma_rmsnorm(&mean, &w, 1e-6), 8, &inv));
    // The query: each head normalized alone with the shared weight.
    let q: Vec<u16> = (0..2 * d).map(|i| f2bf(i as f32 - 3.0)).collect();
    let p = prepare_query(&q, d, &w, 1e-6, 3, &inv);
    let h1: Vec<f64> = q[d..].iter().map(|&v| bf2f(v) as f64).collect();
    assert_eq!(p[d..], rope(&gemma_rmsnorm(&h1, &w, 1e-6), 3, &inv)[..]);
}

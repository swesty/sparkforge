//! `qsa`: the CPU reference of the QSA indexer, against the semantics of b12x's
//! `score_select_reference` and `stream_compress_reference`.
use sparkforge::qsa::{self, compress, eligible, gemma_rmsnorm, inv_freq, pool, prepare_query, rope, score_order, scores, select, sparse_attention};
use sparkforge::reference::{bf2f, f2bf};

#[test]
fn sparse_attention_stops_at_padding_skips_future_keys_and_gates_the_mean() {
    // E4M3: 0x38 = 1, 0x40 = 2, 0x48 = 4. Two query heads, two KV heads, d = 2.
    let (h, kv, d) = (2, 2, 2);
    let zero_q = vec![0u16; h * d];
    let gate0 = vec![0u16; 2 * h * d]; // sigmoid(0) = 1/2.
    // [position][kv][d]: kv 0 holds 2, 4, 4 by position; kv 1 holds 1 everywhere.
    let keys = vec![0u8; 3 * kv * d];
    let values = vec![0x40, 0x40, 0x38, 0x38, 0x48, 0x48, 0x38, 0x38, 0x48, 0x48, 0x38, 0x38];
    // Position 2 is past pos 1, and position 0 after the -1 must not count twice.
    let out = sparse_attention(&zero_q, &gate0, &[0, 2, 1, -1, 0], 1, &keys, &values, h, kv, d);
    assert_eq!(out, vec![1.5, 1.5, 0.5, 0.5], "equal scores: mean 3 and 1, halved by the gate");
    // No selected causal position gives zeros.
    assert!(sparse_attention(&zero_q, &gate0, &[2, -1], 1, &keys, &values, h, kv, d).iter().all(|&x| x == 0.0));

    // Softmax weights: head 0 queries coordinate 0 with 1; position 0's key there is 2.
    let mut q = zero_q.clone();
    q[0] = f2bf(1.0);
    let mut keys = keys;
    keys[0] = 0x40;
    let out = sparse_attention(&q, &gate0, &[0, 1], 1, &keys, &values, h, kv, d);
    let w = (2.0f64 / 2f64.sqrt()).exp();
    assert!((out[0] - 0.5 * (2.0 * w + 4.0) / (w + 1.0)).abs() < 1e-12);
    assert_eq!(out[2], 0.5, "head 1 reads KV head 1");
}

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

#[test]
fn pooling_is_the_f32_mean_in_position_order_with_subnormals_kept() {
    // One coordinate of four raw keys holds 1, 2^-24, -1, 0: in f32, 1 + 2^-24 rounds to 1 (a tie,
    // to even), so the mean is 0; an f64 sum would keep 2^-26.
    let tiny = f2bf(2f32.powi(-24));
    let keys: Vec<Vec<u16>> = [f2bf(1.0), tiny, f2bf(-1.0), f2bf(0.0)].iter().map(|&v| vec![v, f2bf(0.5)]).collect();
    let refs: Vec<&[u16]> = keys.iter().map(|k| k.as_slice()).collect();
    let pooled = pool(&refs);
    assert_eq!((bf2f(pooled[0]), bf2f(pooled[1])), (0.0, 0.5));
    // With every other coordinate and both norm weights zero, the representative is all zero (an
    // f64 mean would normalize 2^-26 into a nonzero value).
    let zeros: Vec<Vec<u16>> = [f2bf(1.0), tiny, f2bf(-1.0), f2bf(0.0)].iter().map(|&v| vec![v, 0]).collect();
    let zrefs: Vec<&[u16]> = zeros.iter().map(|k| k.as_slice()).collect();
    let rep = compress(&zrefs, &[0, 0], 1e-6, 0, &inv_freq(1e7, 2));
    assert!(rep.iter().all(|&v| bf2f(v) == 0.0), "{rep:?}");
    // A subnormal key survives: bf16 0x0008 is 2^-130, and 2^-130 / 4 = 2^-132 is bf16 0x0002, still a
    // subnormal (fast-math would flush it to 0). Exact bits on both sides, so no float expression can
    // turn the fixture into zeros.
    let sub: Vec<Vec<u16>> = [0x0008u16, 0, 0, 0].iter().map(|&v| vec![v]).collect();
    let srefs: Vec<&[u16]> = sub.iter().map(|k| k.as_slice()).collect();
    assert_eq!(bf2f(0x0008), f32::from_bits(1 << 19), "0x0008 is a nonzero subnormal");
    assert_eq!(pool(&srefs)[0], 0x0002);
}

#[test]
fn a_nan_key_component_scores_nan_and_wins_the_selection() {
    // One head of 4; group 0 scores 2 / sqrt(4) = 1, group 1 has a NaN where the query is nonzero.
    let q = [f2bf(2.0), f2bf(0.0), f2bf(0.0), f2bf(0.0)];
    let keys = [f2bf(1.0), 0, 0, 0, f2bf(f32::NAN), 0, 0, 0];
    let s = scores(&q, &keys, 4);
    assert!(s[0] == 1.0 && s[1].is_nan(), "{s:?}");
    let s32: Vec<f32> = s.iter().map(|&v| v as f32).collect();
    // pos 7: both groups complete; a budget of 1 keeps the NaN group.
    assert_eq!(select(&s32, 7, 4, 1, 7)[..4], [4, 5, 6, 7]);
}

/// Three key codes that `verify` once refused on spark-5 (sparkforge-probes
/// SHA-778-gdn-prefill/verify/qsa-prep-on-main.out): the norms before rounding, cosine and sine, the GPU's
/// code and the reference's. One factor of each is within half an f32 step of a BF16 tie.
#[test]
fn a_key_code_from_either_side_of_a_rounding_tie_is_accepted() {
    let cases = [
        (1.2971013400067395, 1.7304687242812102, 0.7975459190498583, -0.6032582423862246, 0x88u8, 0x84u8),
        (-0.6817832745177363, -1.5351562993335606, 0.9184122345888591, -0.3956247810204746, 0x8c, 0x8a),
        (-1.0044663869400028, -0.5246543181784836, 0.4805758820095532, -0.876953146770533, 0x8e, 0x8c),
    ];
    for (x, opposite, cos, sin, got, want) in cases {
        let codes = qsa::rotated_key_codes(x, opposite, sin, cos);
        assert!(codes.contains(&got) && codes.contains(&want), "{got:#x} and {want:#x} in {codes:x?}");
        // Nothing else within reach of the check's one step is let through by the tie.
        assert!(!codes.contains(&(got + 2)), "{codes:x?}");
    }
    // Away from every tie only the reference's own code is left.
    assert_eq!(qsa::rotated_key_codes(1.2968, 1.7345, -0.6031, 0.7970).len(), 1);
}

/// `key_codes` always has the reference's code, and is wider than it for few dimensions only.
#[test]
fn key_codes_hold_the_references_code_and_rarely_another() {
    let (d, inv) = (256, qsa::inv_freq(1e6, 64));
    let mut state = 1407u32;
    let mut uniform = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    let (mut wide, mut all) = (0, 0);
    for pos in 0..200 {
        let x: Vec<u16> = (0..d).map(|_| f2bf(uniform() * 4.0)).collect();
        let w: Vec<u16> = (0..d).map(|_| f2bf(uniform() * 0.5)).collect();
        let want = qsa::qk_norm_rope(&x, &w, 1e-6, pos, &inv);
        for c in 0..d {
            let mut codes = qsa::key_codes(&x, &w, 1e-6, pos, &inv, c);
            codes.dedup();
            assert!(codes.contains(&sparkforge::fp4::e4m3_encode(bf2f(want[c]))), "pos {pos} dim {c}");
            wide += usize::from(codes.len() > 1);
            all += 1;
        }
    }
    assert!(wide * 500 < all, "{wide} of {all} dimensions have more than one code");
}

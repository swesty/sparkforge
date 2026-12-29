//! `moe`: the CPU reference of MoE routing.
use sparkforge::moe::{bench_set_count, bench_sets, cutoff_ties, low_row, rank_order, route, routing_matches, sigmoid, swap_rows};
use sparkforge::reference::{bf2f, f2bf};

#[test]
fn the_largest_logits_win_in_order_and_exact_ties_go_to_the_lower_expert() {
    let l = [0.5f32, 2.0, 1.0, 2.0, -1.0, 1.0];
    let (ids, _) = route(&l, 3, true);
    assert_eq!(ids, vec![1, 3, 2], "1 and 3 tie at the top, then the lower of the tied 2 and 5");
    let (ids, _) = route(&l, 6, true);
    assert_eq!(ids, vec![1, 3, 2, 5, 0, 4]);
}

#[test]
fn weights_are_the_softmax_renormalized_over_the_selection_or_over_all() {
    let l = [0.0f32, (2.0f64).ln() as f32, (4.0f64).ln() as f32];
    let (ids, w) = route(&l, 2, true);
    assert_eq!(ids, vec![2, 1]);
    assert!((w[0] - 4.0 / 6.0).abs() < 1e-6 && (w[1] - 2.0 / 6.0).abs() < 1e-6, "{w:?}");
    let (_, w) = route(&l, 2, false);
    assert!((w[0] - 4.0 / 7.0).abs() < 1e-6 && (w[1] - 2.0 / 7.0).abs() < 1e-6, "{w:?}");
    assert!((w.iter().sum::<f64>() - 6.0 / 7.0).abs() < 1e-6);
}

#[test]
fn nan_ranks_first_and_signed_zeros_tie() {
    assert!(rank_order(f32::NAN) > rank_order(f32::INFINITY));
    assert_eq!(rank_order(-0.0), rank_order(0.0));
    assert_eq!(route(&[-0.0, 0.0, -1.0], 1, true).0, vec![0]);
    assert_eq!(route(&[1.0, f32::NAN], 1, true).0, vec![1]);
    assert!((sigmoid(0.0) - 0.5).abs() < 1e-15);
}

/// Routes every bench set's swapped logits; true when each set selects its own experts in slot
/// order with set 0's weights.
fn every_set_routes(logits: &[f32], k: usize, copies: usize) -> bool {
    let (ids, w) = route(logits, k, true);
    let sets = bench_sets(&ids, logits.len(), copies);
    sets.iter().all(|set| {
        let (got, gw) = route(&swap_rows(logits, 1, &sets[0], set), k, true);
        got.iter().map(|&i| i as usize).eq(set.iter().copied()) && gw == w
    })
}

#[test]
fn a_tie_at_the_routing_cutoff_breaks_the_bench_rotation_until_the_tied_rows_are_lowered() {
    // Top 1 over [1, 1, 0, 0]: expert 0 wins on the tie-break, and swapping it with the tied expert 1
    // changes nothing, so set 1 still routes to 0.
    let mut l = vec![1.0f32, 1.0, 0.0, 0.0];
    let (ids, _) = route(&l, 1, true);
    assert_eq!(ids, vec![0]);
    assert_eq!(cutoff_ties(&l, &ids), vec![1]);
    assert_eq!(bench_sets(&ids, 4, 4), vec![vec![0], vec![1], vec![2], vec![3]]);
    assert!(!every_set_routes(&l, 1, 4), "the tie must break set 1");
    // Lowering the tied expert's logit below every other leaves no tie, and every set routes.
    l[1] = -10.0;
    assert!(cutoff_ties(&l, &route(&l, 1, true).0).is_empty());
    assert!(every_set_routes(&l, 1, 4));
    // Top 2 with signed zeros tied at the cutoff: set 1 = [2, 3] gets expert 3 at +0 against expert
    // 1's -0, and the tie-break takes 1.
    let mut l = vec![3.0f32, 0.0, -1.0, -0.0, -2.0];
    let (ids, _) = route(&l, 2, true);
    assert_eq!((ids.clone(), cutoff_ties(&l, &ids)), (vec![0, 1], vec![3]));
    assert!(!every_set_routes(&l, 2, 2));
    l[3] = -10.0;
    assert!(every_set_routes(&l, 2, 2));
    // Separated logits have no cutoff tie.
    assert!(cutoff_ties(&[2.0, 1.0, 0.5], &[0]).is_empty());
}

#[test]
fn bench_sets_are_disjoint_and_stop_when_the_experts_run_out() {
    let sets = bench_sets(&[5, 1], 8, 10);
    assert_eq!(sets, vec![vec![5, 1], vec![0, 2], vec![3, 4], vec![6, 7]]);
    assert_eq!(bench_sets(&[5, 1], 8, 2).len(), 2);
    assert_eq!(bench_sets(&[2], 3, 1), vec![vec![2]]);
}

#[test]
fn the_low_row_logit_is_exact_and_below_every_bounded_row() {
    let x: Vec<u16> = [0.25f32, -0.75, 0.5, 0.0].iter().map(|&v| f2bf(v)).collect();
    let bound = 3.0; // e.g. rows of |w| <= 2 against sum |x| = 1.5
    let row = low_row(&x, bound).expect("x is not all 0 and the row fits BF16");
    let nonzero: Vec<usize> = (0..4).filter(|&i| row[i] != 0).collect();
    assert_eq!(nonzero, vec![1], "one weight, at x's largest entry");
    let logit: f64 = row.iter().zip(&x).map(|(&w, &v)| bf2f(w) as f64 * bf2f(v) as f64).sum();
    assert_eq!(logit, -8.0 * 0.75, "a power of two (8 >= 2 x 3 / 0.75) times -|x|, exact");
    assert!(logit <= -2.0 * bound);
    assert!(low_row(&[0, 0x8000], 1.0).is_err(), "x all 0 (+0 and -0)");
}

#[test]
fn the_low_row_is_refused_when_it_would_not_be_finite() {
    // x = [1.0] with bound 2^127 needs a weight of 2^128, past BF16 (and f32): an error, not an
    // infinite row.
    let err = low_row(&[0x3f80], 2f64.powi(127)).expect_err("2^128 is not a finite BF16 weight");
    assert!(err.to_string().contains("not a finite BF16 weight"), "{err}");
    // The largest bound that still fits: 2^126 needs 2^127, finite in BF16 and f32.
    let row = low_row(&[0x3f80], 2f64.powi(126)).expect("2^127 fits");
    assert_eq!(bf2f(row[0]) as f64, -(2f64.powi(127)));
    // x = [2^-126] (the smallest normal) with bound 1 needs the weight 2^127, which fits (logit
    // -2); with bound 2 it needs 2^128, which does not.
    assert!(low_row(&[f2bf(2f32.powi(-126))], 1.0).is_ok());
    assert!(low_row(&[f2bf(2f32.powi(-126))], 2.0).is_err());
    // A value of x that is not finite makes every 0 weight's product NaN, and a bound that is not
    // a finite number has no row below it.
    assert!(low_row(&[0x3f80, 0x7f80], 1.0).is_err());
    assert!(low_row(&[0x3f80, 0x7fc0], 1.0).is_err());
    assert!(low_row(&[0x3f80], f64::INFINITY).is_err());
    assert!(low_row(&[0x3f80], f64::NAN).is_err());
}

/// Runs `low_row` on its own thread; `None` if it has not returned within 10 s (the thread is
/// left spinning, so a hang fails the test instead of stalling the suite).
fn low_row_within_10s(x: Vec<u16>, bound: f64) -> Option<anyhow::Result<Vec<u16>>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(low_row(&x, bound)));
    rx.recv_timeout(std::time::Duration::from_secs(10)).ok()
}

#[test]
fn the_low_row_refuses_a_power_of_two_past_f64_promptly() {
    // Each bound is finite, but the power of two its log2 estimate or the step up reaches is not:
    // - x = [1.0], bound f64::MAX: 2 x bound overflows, so the estimate is infinite;
    // - x = [0.5], bound 2^1022: 2 x bound = 2^1023 is finite, but 2^1023 / 0.5 overflows;
    // - x = [1.0], bound 2^1022 (1 + 2^-52): the log2 of 2 x bound rounds to exactly 1023, so the
    //   estimate is a finite 2^1023, which misses the bound and is doubled to infinity.
    // No finite BF16 weight meets any of them, so each is an error, returned promptly.
    for (x, bound) in [(0x3f80, f64::MAX), (0x3f00, 2f64.powi(1022)), (0x3f80, 2f64.powi(1022) * (1.0 + f64::EPSILON))] {
        let got = low_row_within_10s(vec![x], bound).unwrap_or_else(|| panic!("x [{x:#06x}], bound {bound:e}: no return within 10 s"));
        let err = got.expect_err("no finite BF16 weight meets the bound");
        assert!(err.to_string().contains("not a finite BF16 weight"), "x [{x:#06x}], bound {bound:e}: {err}");
    }
}

#[test]
fn the_low_row_weight_is_the_smallest_power_of_two_that_meets_the_bound() {
    // A ratio one f64 step above 2^11 has log2 exactly 11: x = [1.0, 2^-42] with bound
    // 1024 + 2^-42 (a router row [1024, 1]) needs 4096, not 2048, and gets it.
    let bound = 1024.0 + 2f64.powi(-42);
    let x = [0x3f80, f2bf(2f32.powi(-42))];
    let row = low_row(&x, bound).expect("4096 fits");
    assert_eq!((bf2f(row[0]) as f64, row[1]), (-4096.0, 0));
    assert!(bf2f(row[0]) as f64 <= -2.0 * bound);
    // Exactly at a power of two the smaller weight is enough: bound 1024 needs 2048.
    assert_eq!(bf2f(low_row(&x, 1024.0).expect("2048 fits")[0]), -2048.0);
    // Every bound from 2^-3 to 2^20 gets the smallest power of two that meets it.
    for k in -3..=20 {
        for b in [2f64.powi(k), 2f64.powi(k) * (1.0 + f64::EPSILON), 2f64.powi(k) * (1.0 - f64::EPSILON / 2.0), 0.75 * 2f64.powi(k)] {
            let w = -(bf2f(low_row(&[0x3f80], b).expect("fits")[0]) as f64);
            assert!(w >= 1.0 && w >= 2.0 * b && (w == 1.0 || w / 2.0 < 2.0 * b), "bound {b:e}: weight {w:e}");
        }
    }
}

#[test]
fn the_layer_bench_rotates_at_least_sixteen_sets_and_three_l2() {
    const L2: usize = 24 << 20;
    // Flash Next: 35.3 MB a layer launch. 3 x L2 alone would be 3 sets, which L2 partly holds.
    assert_eq!(bench_set_count(35_340_288, L2), 16);
    // Qwen3-30B-A3B, top 8 of 128: the experts allow exactly 16 disjoint sets.
    let ids: Vec<u32> = (0..8).collect();
    assert_eq!(bench_sets(&ids, 128, bench_set_count(76_000_000, L2)).len(), 16);
    // Small layers still need 3 x L2 bytes, and too few experts give fewer sets.
    assert_eq!(bench_set_count(1 << 20, L2), 72);
    assert_eq!(bench_sets(&[0], 4, bench_set_count(10_000_000, L2)).len(), 4);
}

#[test]
fn a_routing_check_bounds_both_the_added_and_the_dropped_experts() {
    // Top 2 of 4: experts 0 (logit 10) and 1 (5); 2 sits 0.001 under the cut, 3 far below.
    let logits = [10.0, 5.0, 4.999, -3.0];
    let ids = [0, 1];
    let ok = |got: &[u32]| routing_matches(&logits, &ids, got, 1e-3);
    assert_eq!(ok(&[1, 0]), ("same experts".to_string(), true));
    // A legitimate near-tie exchange at the cut: 2 for 1, both within 1e-3 x 10 of 5.
    assert_eq!(ok(&[0, 2]), ("1 expert(s) differ at a near-tie".to_string(), true));
    // The highest-ranked expert missing, its replacement at the cut: the added one is near the
    // cut, the dropped one is not, so it fails.
    let (label, pass) = ok(&[2, 1]);
    assert!(!pass && label.contains("dropped [0]"), "{label}");
    // An expert far below the cut.
    assert!(!ok(&[0, 3]).1);
    // A duplicate, an id past the experts, and the wrong count.
    let (label, pass) = ok(&[1, 1]);
    assert!(!pass && label.contains("SELECTED TWICE"), "{label}");
    assert!(!ok(&[0, 4]).1);
    assert!(!ok(&[0]).1);
}

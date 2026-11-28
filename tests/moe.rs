//! `moe`: the CPU reference of MoE routing.
use sparkforge::moe::{rank_order, route, sigmoid};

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

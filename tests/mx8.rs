//! Host side of the MXFP8 decode GEMV check: decoders, operands, the reference and the timing copy
//! count. The GPU half runs in `sparkforge verify` on a GB10.
use sparkforge::fp4::{Rng, BF16_MAX};
use sparkforge::mx8::{bench_copies, e4m3, ue8m0, Operands, BENCH_MIN_COPIES, BF16_MIN_NORMAL, BLOCK, EDGE_SCALES, PROBE_ROW};

fn bf2f(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

#[test]
fn every_ue8m0_byte_is_a_power_of_two_and_0xff_is_nan() {
    for e in 0..=254u8 {
        assert_eq!(ue8m0(e), 2f64.powi(e as i32 - 127), "{e:#04x}");
    }
    assert!(ue8m0(0xff).is_nan());
    // What the kernel builds from bits: e << 23, with 0 as the subnormal 2^-127.
    assert_eq!(f32::from_bits(0x0040_0000) as f64, ue8m0(0));
    assert_eq!(f32::from_bits(127 << 23) as f64, 1.0);
}

#[test]
fn random_operands_avoid_nan_weights_and_carry_the_edge_scales() {
    let o = Operands::random(5, 96, &mut Rng(7)).unwrap();
    assert_eq!((o.w.len(), o.s.len()), (5 * 96, 5 * 96 / BLOCK));
    assert!(o.w.iter().all(|&b| b & 0x7f != 0x7f), "no NaN weights");
    assert_eq!((o.s[0], o.s[o.s.len() - 1]), (EDGE_SCALES[0], EDGE_SCALES[1]));
    assert!(o.s[1..o.s.len() - 1].iter().all(|&s| (121..=128).contains(&s)));
    assert!(Operands::random(4, 48, &mut Rng(7)).is_err(), "K must be whole 32-element blocks");
}

#[test]
fn the_reference_is_dequantize_then_dot() {
    let o = Operands::random(3, 64, &mut Rng(11)).unwrap();
    let x: Vec<f64> = (0..64).map(|i| (i as f64 - 31.5) / 16.0).collect();
    let r = o.reference(&x).unwrap();
    for (row, &got) in r.iter().enumerate() {
        let deq: Vec<f64> = (0..64).map(|c| e4m3(o.w[row * 64 + c]) * 2f64.powi(o.s[row * 2 + c / 32] as i32 - 127)).collect();
        let want: f64 = deq.iter().zip(&x).map(|(w, x)| w * x).sum();
        assert_eq!(got, want, "row {row}");
    }
    assert!(o.reference(&x[..32]).is_err());
}

#[test]
fn the_two_overflow_probes_need_the_scale_on_opposite_sides_of_the_activation() {
    let o = Operands::random(4, 64, &mut Rng(3)).unwrap();
    let [(_, a, xa), (_, b, xb)] = o.probes();
    let at = |o: &Operands, x: &[u16]| o.reference(&x.iter().map(|&v| bf2f(v) as f64).collect::<Vec<_>>()).unwrap()[PROBE_ROW];
    // 448 x 2^-120 x 3.39e38 (about 1.1e5) and 4 x 2^127 x 2^-126 = 8: both finite.
    let want_a = 448.0 * 2f64.powi(-120) * bf2f(BF16_MAX) as f64;
    assert!((at(&a, &xa) - want_a).abs() < 1e-6 * want_a);
    assert_eq!(at(&b, &xb), 8.0);
    assert_eq!(bf2f(BF16_MIN_NORMAL), 2f32.powi(-126));
    // In f32 the scale must come before a huge activation and after a tiny one; the kernel picks by
    // scale (below 1: before; 1 or more: after the chunk's sum).
    let (big_x, small_s) = (bf2f(BF16_MAX), 2f32.powi(-120));
    assert!((448.0 * small_s * big_x).is_finite() && (448.0 * big_x * small_s).is_infinite());
    let (tiny_x, big_s) = (2f32.powi(-126), 2f32.powi(127));
    assert!((4.0 * tiny_x * big_s) == 8.0 && (4.0 * big_s * tiny_x).is_infinite());
}

#[test]
fn a_one_block_gemv_covers_both_edge_scales_in_two_launches() {
    let o = Operands::random(1, 32, &mut Rng(5)).unwrap();
    assert_eq!(o.s, [EDGE_SCALES[0]]);
    assert_eq!(o.edge_swapped().unwrap().s, [EDGE_SCALES[1]]);
    assert!(Operands::random(1, 64, &mut Rng(5)).unwrap().edge_swapped().is_none(), "two bytes hold both");
    // Both probes set up row 0, which exists at N = 1.
    for (_, p, x) in o.probes() {
        assert!(p.reference(&x.iter().map(|&v| bf2f(v) as f64).collect::<Vec<_>>()).unwrap()[PROBE_ROW].is_finite());
    }
}

#[test]
fn timing_rotates_at_least_eight_copies_and_three_l2s() {
    let l2 = 24 << 20;
    // gdn_in_proj: 16,480 x 2560 weights plus scales, 43.5 MB: 2 copies make 3 x L2, so the floor wins.
    assert_eq!(bench_copies(16480 * 2560 * 33 / 32, l2), BENCH_MIN_COPIES);
    // shared_down: 2560 x 640, 1.69 MB: 3 x L2 needs 45 copies.
    assert_eq!(bench_copies(2560 * 640 * 33 / 32, l2), 45);
}

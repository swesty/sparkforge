//! Host side of the MXFP8 decode GEMV check: decoders, operands, the reference and the timing copy
//! count. The GPU half runs in `sparkforge verify` on a GB10.
use sparkforge::fp4::{Rng, BF16_MAX};
use sparkforge::mx8::{bench_copies, bench_dram, bench_scales, BENCH_MAX_COPIES, e4m3, scale_split, ue8m0, Operands, BENCH_MIN_COPIES, BF16_MIN_NORMAL, BLOCK, EDGE_SCALES};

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
fn the_kernel_scale_split_keeps_every_weight_product_normal() {
    let smallest_weight = 2f64.powi(-9); // E4M3 0x01
    for e in 0..=254u8 {
        let (pre, after) = scale_split(e);
        assert_eq!(pre as f64 * after as f64, ue8m0(e), "{e:#04x}: the factors multiply to the scale");
        assert!(smallest_weight * pre as f64 >= 2f64.powi(-126), "{e:#04x}: weight x pre is normal under flush-to-zero");
        assert!(pre <= 1.0 && pre.is_normal() && after.is_normal(), "{e:#04x}");
    }
    assert!(scale_split(0xff).0.is_nan());
    // The two edge scales are the ones a flush-to-zero decoder loses: 2^-127 is an f32 subnormal.
    assert!(!(ue8m0(0) as f32).is_normal() && (ue8m0(1) as f32).is_normal());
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
fn the_probes_have_the_references_the_kernel_must_return() {
    let o = Operands::random(4, 64, &mut Rng(3)).unwrap();
    let want: Vec<(&str, bool, f64)> = o.probes().iter()
        .map(|p| (p.name, p.exact, p.reference(&p.x.iter().map(|&v| bf2f(v) as f64).collect::<Vec<_>>())))
        .collect();
    // Each edge scale alone against BF16 max: (2 - 2^-7) x 2^127 x 2^-127 and x 2^-126.
    assert_eq!((want[0].2, want[1].2), (1.9921875, 3.984375));
    assert!((want[2].2 - 448.0 * 2f64.powi(-120) * bf2f(BF16_MAX) as f64).abs() < 1e-6 * want[2].2);
    assert_eq!((want[3].2, want[4].2, want[5].2, want[6].2), (8.0, 0.0, 2f64.powi(-126), 0.0));
    assert_eq!((want[7].2, want[8].2, want[9].2, want[10].2), (1.0, 2f64.powi(-126), 2f64.powi(-8), 2f64.powi(102)));
    assert_eq!(want.len(), 11, "K 64 has no room for the two-chunks-per-lane probe");
    assert_eq!(want.iter().map(|w| w.1).collect::<Vec<_>>(), [true, true, false, true, true, true, true, true, true, true, true]);
    assert_eq!(((1f32 + 2f32.powi(-25)) - 1.0, bf2f(0x3300)), (0.0, 2f32.powi(-25)), "f32 drops the residual");
    assert_eq!((e4m3(0x30), bf2f(0x3d80)), (0.5, 0.0625));
    for (name, exact, v) in &want {
        if *exact {
            assert_eq!(*v as f32 as f64, *v, "{name}: exactly representable");
        }
    }
    assert_eq!(bf2f(BF16_MIN_NORMAL), 2f32.powi(-126));
    // Why the kernel needs its scale order and the f64 fallback, in f32 arithmetic.
    let (big_x, small_s) = (bf2f(BF16_MAX), 2f32.powi(-120));
    assert!((448.0 * small_s * big_x).is_finite() && (448.0 * big_x * small_s).is_infinite());
    let (tiny_x, big_s) = (2f32.powi(-126), 2f32.powi(127));
    assert!((4.0 * tiny_x * big_s) == 8.0 && (4.0 * big_s * tiny_x).is_infinite());
    // One chunk's f32 sum overflowing before its terms cancel, and 2^-127 flushed under fast math.
    let x126 = 2f32.powi(126);
    assert!((2.0 * x126 + 2.0 * x126).is_infinite() && (2f64 * 2f64.powi(126)) * 2.0 - (2f64 * 2f64.powi(126)) * 2.0 == 0.0);
    assert!(!(2f32.powi(-127)).is_normal());
    let chunk = 2f32 * big_s;
    assert!(chunk.is_infinite() && (chunk + -chunk).is_nan() && (2f64 * 2f64.powi(127)) - (2f64 * 2f64.powi(127)) == 0.0);
}

#[test]
fn a_one_block_gemv_covers_both_edge_scales_and_every_probe() {
    let o = Operands::random(1, 32, &mut Rng(5)).unwrap();
    assert_eq!(o.s, [EDGE_SCALES[0]]);
    assert_eq!(o.edge_swapped().unwrap().s, [EDGE_SCALES[1]]);
    assert!(Operands::random(1, 64, &mut Rng(5)).unwrap().edge_swapped().is_none(), "two bytes hold both");
    // Every probe sets up row 0 and fits in one 32-element block, so all run at N = 1, K = 32.
    for p in o.probes() {
        assert_eq!((p.w.len(), p.s.len(), p.x.len()), (32, 1, 32), "{}: row 0 only", p.name);
        assert!(p.reference(&p.x.iter().map(|&v| bf2f(v) as f64).collect::<Vec<_>>()).is_finite(), "{}", p.name);
    }
}

#[test]
fn probes_carry_one_row_and_the_two_chunks_per_lane_probe_needs_k_544() {
    // A probe is O(K) host memory whatever N is (codex-review fp:e2ea265d712e): a tied 128,256 x
    // 4,096 head would otherwise clone 525 MB per probe.
    let o = Operands::random(3, 640, &mut Rng(9)).unwrap();
    let ps = o.probes();
    assert_eq!(ps.len(), 12);
    assert!(ps.iter().all(|p| p.w.len() == 640 && p.s.len() == 20 && p.x.len() == 640));
    let last = ps.last().unwrap();
    assert_eq!(last.name, "two chunks per lane of +-2^127 cancel");
    assert_eq!(last.reference(&last.x.iter().map(|&v| bf2f(v) as f64).collect::<Vec<_>>()), 0.0);
    // Each lane's two chunks of one sign: 2^127 + 2^127 overflows f32.
    assert!((2f32.powi(127) + 2f32.powi(127)).is_infinite());
    // Row 0 starts from the random operands; untouched columns keep their bytes.
    assert_eq!(last.w[100], o.w[100]);
    assert!(Operands::random(1, 512, &mut Rng(9)).unwrap().probes().len() == 11, "K 512: one iteration per lane");
}

#[test]
fn timed_scales_take_both_sides_of_the_split_in_every_warp_step() {
    let s = bench_scales(4096);
    for step in s.chunks(16) {
        assert!(step.iter().any(|&e| e < 127) && step.iter().any(|&e| e >= 127), "{step:?}");
        assert!(step.iter().all(|&e| (121..=128).contains(&e)), "real-checkpoint scales, never the tiny-scale path");
    }
}

#[test]
fn timing_rotates_at_least_eight_copies_and_three_l2s() {
    let l2 = 24 << 20;
    // gdn_in_proj: 16,480 x 2560 weights plus scales, 43.5 MB: 2 copies make 3 x L2, so the floor wins.
    assert_eq!(bench_copies(16480 * 2560 * 33 / 32, l2), BENCH_MIN_COPIES);
    // shared_down: 2560 x 640, 1.69 MB: 3 x L2 needs 45 copies.
    assert_eq!(bench_copies(2560 * 640 * 33 / 32, l2), 45);
    assert!(bench_dram(2560 * 640 * 33 / 32, l2) && bench_dram(16480 * 2560 * 33 / 32, l2));
    // N = 1, K = 32 (33 bytes; codex-review fp:2dac087dead1): 3 x L2 would be 2,287,803 copies and
    // launches. The cap bounds both, and the timing is marked launch-bound.
    assert_eq!(bench_copies(33, l2), BENCH_MAX_COPIES);
    assert!(!bench_dram(33, l2));
}

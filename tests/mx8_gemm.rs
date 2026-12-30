//! MXFP8 prefill GEMMs: planning, generated source and manifest, and the host quantizer (no GPU).
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, plan_gemm_mx8, Linear, Mx8GemmPlan, Plan};
use sparkforge::target::GB10;
use sparkforge::{codegen, fp4, mx8, reference::f2bf};

fn flash_next(tokens: u32) -> Plan {
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap(), None).unwrap();
    plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: tokens, ctx: 4096, verify_rows: vec![], mtp: None })
}

fn linear(p: &Plan, name: &str) -> Linear {
    p.linears.iter().find(|l| l.name == name).unwrap().clone()
}

#[test]
fn flash_next_plans_one_tile_for_all_six_mxfp8_linears() {
    let p = flash_next(16_384);
    let got: Vec<_> = p.mx8_gemm.iter().map(|t| (t.linear.as_str(), t.n, t.k, t.group_n)).collect();
    assert_eq!(got, [("gdn_in_proj", 16_480, 2_560, 35), ("gdn_out_proj", 2_560, 6_144, 8), ("qsa_in_proj", 13_952, 2_560, 35),
        ("qsa_o_proj", 2_560, 6_144, 8), ("shared_gate_up", 1_280, 2_560, 10), ("shared_down", 2_560, 640, 20)]);
    for t in &p.mx8_gemm {
        assert_eq!((t.bm, t.bn, t.bk, t.stages, t.warps, t.ctas_per_sm), (128, 128, 64, 2, 8, 2), "{}", t.linear);
        // A 640-value row has 20 scale bytes, not whole 16-byte copies.
        assert_eq!((t.scale_bytes, t.smem_bytes), if t.k == 640 { (4, 34_832) } else { (16, 40_976) }, "{}", t.linear);
    }
}

#[test]
fn an_n_no_tile_divides_gets_one_more_column_of_blocks() {
    // 16,480 = 128 x 128.75.
    let p = flash_next(16_384);
    let t: &Mx8GemmPlan = &p.mx8_gemm[0];
    assert_eq!((t.grid(16_384), t.grid(1), t.grid(129)), (128 * 129, 129, 2 * 129));
}

#[test]
fn a_row_count_the_kernel_cannot_hold_has_no_grid() {
    // Each count is refused without the overflow panic a debug build's u32 product would raise.
    let p = flash_next(16_384);
    let t = &p.mx8_gemm[0];
    let most = i32::MAX as usize / 2_560;
    assert_eq!((t.checked_grid(16_384), t.checked_grid(most)), (Some(t.grid(16_384)), Some(t.grid(most as u32))));
    for bad in [0, most + 1, u32::MAX as usize, usize::MAX] {
        assert_eq!(t.checked_grid(bad), None, "{bad}");
    }
    // 2^23 rows of 128 values fit, but not the 2^16 x 2^15 blocks.
    assert_eq!(Mx8GemmPlan { n: 1 << 22, k: 128, ..t.clone() }.checked_grid(1 << 23), None);
}

#[test]
fn every_quantizer_edge_block_is_in_whole_rows_at_every_width() {
    let all = mx8::edge_activations(7 * 32);
    for k in [128, 640, 2_560, 6_144] {
        let e = mx8::edge_activations(k);
        assert!(e.len() % k == 0 && e.len() >= all.len() && e[..all.len()] == all[..], "K = {k}");
    }
    assert_eq!(mx8::edge_activations(128).len(), 256);
    let distinct: std::collections::HashSet<_> = all.chunks(32).collect();
    assert_eq!(distinct.len(), 7);
}

#[test]
fn shapes_and_targets_the_tile_cannot_cover_are_refused() {
    let l = linear(&flash_next(2_048), "gdn_in_proj");
    assert!(plan_gemm_mx8(&l, 2_048, &GB10).is_some());
    for bad in [Linear { k: 2_592, ..l.clone() }, Linear { n: 16_484, ..l.clone() }, Linear { copies: 4, ..l.clone() },
        Linear { format: sparkforge::config::WeightFormat::Bf16, ..l.clone() }] {
        assert!(plan_gemm_mx8(&bad, 2_048, &GB10).is_none(), "{bad:?}");
    }
    let mut small = GB10.clone();
    small.smem_per_block_optin = 40_975;
    assert!(plan_gemm_mx8(&l, 2_048, &small).is_none());
    // Half of L2 holds 38.4 tiles of 128 x 2,560 values. With two CTAs per SM a group of 35 leaves
    // room for its wave's 3 A tiles; with one, a group of 36 for its 2.
    let mut half = GB10.clone();
    half.smem_per_sm = 51_200;
    let t = plan_gemm_mx8(&l, 2_048, &half).unwrap();
    assert_eq!((t.ctas_per_sm, t.group_n), (1, 36));
}

#[test]
fn a_model_whose_mxfp8_linear_has_no_tile_says_so() {
    let p = flash_next(2_048);
    assert!(!p.notes.iter().any(|n| n.starts_with("MXFP8 prefill GEMM for")), "{:?}", p.notes);
    let mut t = GB10.clone();
    t.smem_per_block_optin = 20_000;
    let p = plan::build(&p.model, &t, &plan::PlanOpts { prefill_tokens: 2_048, ctx: 4096, verify_rows: vec![], mtp: None });
    assert!(p.mx8_gemm.is_empty());
    assert!(p.notes.iter().any(|n| n.starts_with("MXFP8 prefill GEMM for gdn_in_proj is not planned")), "{:?}", p.notes);
}

#[test]
fn the_source_pins_each_shape_and_the_manifest_matches_the_plan() {
    let p = flash_next(4_096);
    let g = codegen::generate(&p);
    let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    assert_eq!(src.matches("\nquant_mx8_rows(").count(), 1, "the GEMMs share one quantizer");
    for t in &p.mx8_gemm {
        let e = g.kernels.iter().find(|k| k.entry == format!("gemm_{}", t.linear)).unwrap();
        assert_eq!((e.status, e.grid, e.block, e.dyn_smem), ("generated", [t.grid(4_096), 1, 1], 256, t.smem_bytes), "{}", t.linear);
        assert_eq!(e.args, codegen::GEMM_MX8_ARGS);
        assert!(src.contains(&format!("constexpr int N = {}, K = {}, BM = 128, BN = 128, BK = 64, STAGES = 2, GROUP_N = {}, SCALE_BYTES = {};", t.n, t.k, t.group_n, t.scale_bytes)), "{}", t.linear);
        let body = codegen::kernel_body(src, &e.entry).unwrap();
        assert!(body.contains("mx8_mma<0>") && body.contains("mx8_mma<1>"), "{}", t.linear);
    }
    let q = g.kernels.iter().find(|k| k.entry == "quant_mx8_rows").unwrap();
    assert_eq!((q.grid, q.block), ([4_096 * 6_144 / 2_048, 1, 1], 256), "the widest K sizes the manifest grid");
}

/// The source of `gemm_<linear>` in `src`: its namespace and its kernel.
fn gemm_text<'a>(src: &'a str, linear: &str) -> &'a str {
    let at = src.find(&format!("namespace gemm_{linear}_ns {{")).unwrap_or_else(|| panic!("no gemm_{linear}"));
    // Both blocks end with the first brace in column 0.
    let end = src[at..].match_indices("\n}\n").nth(1).unwrap().0;
    &src[at..at + end + 3]
}

#[test]
fn the_plain_gemms_do_not_depend_on_the_folded_ones() {
    // The folded shared-expert kernels are epilogues of the same template (SHA-1429). The digest is of
    // the six plain GEMMs' source before the template took an epilogue (`7e08b07`).
    use sha2::Digest;
    let with = flash_next(16_384);
    assert!(with.moe_layer_prefill.is_some());
    let mut without = with.clone();
    without.moe_layer_prefill = None;
    let [a, b] = [&with, &without].map(|p| codegen::generate(p).files.into_iter().find(|(n, _)| n == "model.cu").unwrap().1);
    let mut all = String::new();
    for t in &with.mx8_gemm {
        assert_eq!(gemm_text(&a, &t.linear), gemm_text(&b, &t.linear), "{}", t.linear);
        all += gemm_text(&a, &t.linear);
    }
    let digest: String = sha2::Sha256::digest(all.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect();
    assert_eq!(digest, "46f6b41be6919220");
}

#[test]
fn a_model_without_mxfp8_linears_generates_neither_kernel() {
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2_048, ctx: 4096, verify_rows: vec![], mtp: None });
    assert!(p.mx8_gemm.is_empty() && !serde_json::to_string(&p).unwrap().contains("mx8_gemm"));
    assert!(!codegen::generate(&p).files[0].1.contains("mxf8f6f4"));
}

/// A block of 32 with these leading values and zeros after.
fn block(v: &[u16]) -> Vec<u16> {
    let mut b = v.to_vec();
    b.resize(32, 0);
    b
}

#[test]
fn the_quantizer_picks_the_smallest_power_of_two_that_fits() {
    let q = |v: &[u16]| { let (e, c) = mx8::quantize_block(&block(v)); (e, c[0], c[1]) };
    assert_eq!(q(&[0, 0x8000]), (127, 0x00, 0x80), "all zero: scale 1, signs kept");
    assert_eq!(q(&[0x0001, 0x807f]), (127, 0x00, 0x80), "subnormals count as zero");
    assert_eq!(q(&[f2bf(448.0), f2bf(-1.0)]), (127, 0x7e, 0xb8), "448 is E4M3's maximum");
    assert_eq!(q(&[f2bf(450.0), f2bf(-448.0)]), (128, 0x76, 0xf6), "past 448 the scale doubles and 225 rounds to 224");
    assert_eq!(q(&[f2bf(1.75), 0]).0, 127 - 8);
    assert_eq!(q(&[mx8::BF16_MIN_NORMAL, 0]).0, 1, "the scale stops at 2^-126");
    assert_eq!(q(&[fp4::BF16_MAX, 0]).0, 127 + 120);
}

#[test]
fn decoded_rows_are_the_values_times_their_block_scale() {
    let q: Vec<u8> = (0..64).map(|i| if i < 32 { 0x38 } else { 0x01 }).collect(); // 1, then 2^-9
    let v = mx8::decode_rows(&q, &[128, 0]);
    assert_eq!((v[0], v[31]), (2.0, 2.0));
    assert_eq!(v[32] as f64, 2f64.powi(-136), "the smallest product is an f32 subnormal, not zero");
}

#[test]
fn verify_samples_stay_inside_narrow_and_ragged_outputs() {
    for len in [1, 2, 8, 64, 127, 128, 129, 136, 16_480] {
        let v = mx8::samples(len, 128);
        assert!(v.windows(2).all(|w| w[0] < w[1]) && *v.last().unwrap() == len - 1 && v[0] == 0, "{len}: {v:?}");
        assert_eq!(v.contains(&128), len > 128, "{len}: the second tile's first column");
        assert_eq!(v.contains(&127), len > 127, "{len}: the first tile's last column");
    }
}

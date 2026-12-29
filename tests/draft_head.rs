//! The 4-bit copy of `lm_head` for draft kernels (`--draft-head`): what the planner adds and leaves
//! alone, the kernels it gets, and the copy the loader quantizes from the checkpoint's BF16 matrix.
use anyhow::Result;
use sparkforge::config::ModelSpec;
use sparkforge::engine::program::DecodeProgram;
use sparkforge::load_plan::{self, load, plan as load_plan_of, samples_with, verify_samples, Buffer, Device, LoadPlan, Piece, PleMode};
use sparkforge::plan::{self, Bf16Storage, Plan, PlanOpts, DRAFT_HEAD};
use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
use sparkforge::{codegen, draft_head, fp4, repack, target::GB10};

mod common;

/// The copy's bytes for Flash Next: 9/16 of a byte for each of 248,320 x 2,560 weights.
const COPY_BYTES: f64 = 248_320.0 * 2_560.0 * 9.0 / 16.0;

fn flash_next() -> ModelSpec {
    ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap(), None).unwrap()
}

fn planned(s: &ModelSpec, rows: &[u32]) -> Plan {
    plan::build_stored(s, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: rows.to_vec(), mtp: None }, Bf16Storage::Auto).unwrap()
}

#[test]
fn the_copy_joins_the_plan_and_every_other_kernel_keeps_its_plan() {
    let s = flash_next();
    let (plain, with) = (planned(&s, &[5, 8]), planned(&s, &[5, 8]).with_draft_head(&[5, 8]).unwrap());
    let g = with.draft_head().unwrap();
    assert_eq!((g.n, g.k, g.rows, g.smem_bytes, g.bf12, g.mxfp8), (248_320, 2_560, 1, 0, false, false));
    let f = g.fp4.as_ref().unwrap();
    // One warp per 64 rows, 8 warps a block, one global scale; the whole K in one split.
    assert_eq!((f.grid, f.splits, f.experts, f.slots, f.segments.len()), ([485, 1, 1], 1, 0, 1, 1));
    assert!((g.est_us - COPY_BYTES / (GB10.dram_bw_effective_gbs * 1e3)).abs() < 0.1, "{}", g.est_us);
    let widths: Vec<u32> = with.gemv_widths.iter().filter(|g| g.linear == DRAFT_HEAD).map(|g| g.rows).collect();
    assert_eq!(widths, [5, 8]);
    assert!(with.gemv_widths.windows(2).all(|w| w[0].rows <= w[1].rows), "the widths stay in order");

    // Take the copy out again: the rest is the plan without the option, `lm_head`'s 12-bit storage included.
    let strip = |p: &Plan| {
        let mut p = p.clone();
        p.gemv.retain(|g| g.linear != DRAFT_HEAD);
        p.gemv_widths.retain(|g| g.linear != DRAFT_HEAD);
        p.notes.retain(|n| !n.starts_with("draft head:"));
        let mut v = serde_json::to_value(&p).unwrap();
        v.as_object_mut().unwrap().remove("budget");
        v
    };
    assert_eq!(strip(&with), strip(&plain));
    assert!(with.gemv.iter().any(|g| g.linear == "lm_head" && g.bf12));
}

#[test]
fn the_copy_counts_as_memory_and_not_as_decode_bytes() {
    let s = flash_next();
    let (a, b) = (planned(&s, &[]), planned(&s, &[]).with_draft_head(&[]).unwrap());
    let gib = (1u64 << 30) as f64;
    assert!(((b.budget.weight_gib - a.budget.weight_gib) * gib - COPY_BYTES).abs() < 1e4);
    assert_eq!((b.budget.decode_bytes_per_token_gb, b.budget.decode_tok_s_ceiling), (a.budget.decode_bytes_per_token_gb, a.budget.decode_tok_s_ceiling));
    // The free memory it takes is worth that many positions of KV cache, give or take a rounding.
    assert_eq!(b.budget.fits, a.budget.fits);
    let kv = |ctx| plan::build(&s, &GB10, &PlanOpts { prefill_tokens: 2048, ctx, verify_rows: vec![], mtp: None }).budget.kv_gib_at_ctx * gib;
    let per_position = (kv(8192) - kv(4096)) / 4096.0;
    let lost = (a.budget.max_ctx_that_fits - b.budget.max_ctx_that_fits) as f64;
    assert!((lost - COPY_BYTES / per_position).abs() <= 1.5, "{lost} positions at {per_position} B each");
    assert_eq!(b.notes.iter().filter(|n| n.starts_with("draft head:") && n.contains("357.6 MB")).count(), 1, "{:?}", b.notes);
    // Bytes per token by group come from the decode ops, which the copy is not one of.
    assert!(b.ops.iter().all(|o| o.name != DRAFT_HEAD));
}

#[test]
fn a_model_without_an_untied_bf16_head_is_refused() {
    let refused = |p: Plan| p.with_draft_head(&[]).unwrap_err().to_string();
    let llama = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    assert!(refused(planned(&llama, &[])).contains("hybrid models only"));
    let mut v = common::raw();
    v["tie_word_embeddings"] = serde_json::json!(true);
    v["text_config"]["tie_word_embeddings"] = serde_json::json!(true);
    assert!(refused(planned(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &[])).contains("ties it to the embedding"));
    let mut v = common::raw();
    v["quantization_config"]["quantized_layers"]["lm_head"] = serde_json::json!({"quant_algo": "MXFP8", "group_size": 32});
    let e = refused(planned(&ModelSpec::from_json(&v.to_string(), None).unwrap(), &[]));
    assert!(e.contains("BF16 lm_head") && e.contains("Mxfp8"), "{e}");
    let mut s = flash_next();
    s.vocab += 8;
    assert!(refused(planned(&s, &[])).contains("a multiple of 64"));
    // A width outside 2..=8, and asking twice.
    assert!(planned(&flash_next(), &[]).with_draft_head(&[9]).unwrap_err().to_string().contains("width 9"));
    assert!(refused(planned(&flash_next(), &[]).with_draft_head(&[]).unwrap()).contains("already"));
}

#[test]
fn the_manifest_gains_exactly_the_copys_kernels_and_decode_never_uses_them() {
    let s = flash_next();
    let (plain, with) = (planned(&s, &[2, 8]), planned(&s, &[2, 8]).with_draft_head(&[2, 8]).unwrap());
    let (g0, g1) = (codegen::generate(&plain), codegen::generate(&with));
    let ours = ["gemv_lm_head_draft", "gemv_lm_head_draft_m2", "gemv_lm_head_draft_m8"];
    let added: Vec<_> = g1.kernels.iter().filter(|k| !g0.kernels.iter().any(|o| o.entry == k.entry)).collect();
    assert_eq!(added.iter().map(|k| k.entry.as_str()).collect::<Vec<_>>(), ours);
    assert!(added.iter().all(|k| k.status == "generated" && k.args == codegen::FP4_ARGS && k.grid == [485, 1, 1] && k.block == 256 && k.dyn_smem == 0));
    let others = |g: &codegen::Generated| serde_json::to_value(g.kernels.iter().filter(|k| !ours.contains(&k.entry.as_str())).collect::<Vec<_>>()).unwrap();
    assert_eq!(others(&g1), others(&g0));
    let src = |g: &codegen::Generated| g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1.clone();
    let (s0, s1) = (src(&g0), src(&g1));
    for k in g0.kernels.iter().filter(|k| k.status == "generated") {
        assert_eq!(codegen::kernel_body(&s1, &k.entry), codegen::kernel_body(&s0, &k.entry), "{}", k.entry);
    }
    // Decode scores with the full head, launch for launch what it did without the copy.
    let (p0, p1) = (DecodeProgram::build(&plain, 1).unwrap(), DecodeProgram::build(&with, 1).unwrap());
    let (b0, b1) = (p0.bind(&g0).unwrap(), p1.bind(&g1).unwrap());
    let launches = |b: &sparkforge::engine::binding::BoundDecode<'_>| b.launches.iter().map(|l| (l.kernel.entry.clone(), format!("{:?}", l.args))).collect::<Vec<_>>();
    assert_eq!(launches(&b1), launches(&b0));
    assert!(launches(&b1).iter().all(|(e, a)| !e.contains(DRAFT_HEAD) && !a.contains("nvfp4")));

    // The copy's own module holds the same kernels and nothing else.
    let own = codegen::draft_head_module(&with).unwrap();
    assert_eq!(own.kernels.iter().map(|k| k.entry.as_str()).collect::<Vec<_>>(), ours);
    for e in ours {
        assert_eq!(codegen::kernel_body(&src(&own), e), codegen::kernel_body(&s1, e), "{e}");
    }
    assert!(codegen::draft_head_module(&plain).is_none());
}

/// GPU memory as host vectors.
struct Host;

impl Device for Host {
    type Buf = Vec<u8>;
    fn alloc(&mut self, bytes: usize) -> Result<Vec<u8>> {
        Ok(vec![0xee; bytes])
    }
    fn write(&mut self, buf: &mut Vec<u8>, off: usize, src: &[u8]) -> Result<()> {
        buf[off..off + src.len()].copy_from_slice(src);
        Ok(())
    }
    fn read(&mut self, buf: &Vec<u8>, off: usize, dst: &mut [u8]) -> Result<()> {
        dst.copy_from_slice(&buf[off..off + dst.len()]);
        Ok(())
    }
}

const N: usize = 128;
const K: usize = 64;

/// The tiny hybrid checkpoint with `head` as its `lm_head`, and the load plan of the copy alone.
fn with_head(name: &str, head: &[u16]) -> (Checkpoint, LoadPlan) {
    use std::io::{Seek, SeekFrom, Write};
    assert_eq!(head.len(), N * K);
    let s = ModelSpec::from_json(&common::tiny_config().to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&s, "layers.1.ple", common::TINY_TABLE_ROWS);
    let d = common::write_hybrid(name, &common::tiny_config(), &ts, &common::TINY_VOCAB_SIZES);
    let dir = resolve_checkpoint_dir(&d).unwrap();
    let (path, start) = {
        let ck = Checkpoint::open_dir(&dir).unwrap();
        let t = &ck.tensors["lm_head.weight"];
        assert_eq!((t.dtype.as_str(), t.shape.as_slice()), ("BF16", &[N, K][..]));
        (ck.shards[t.shard].path.clone(), t.start)
    };
    let mut f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    f.seek(SeekFrom::Start(start)).unwrap();
    f.write_all(&head.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    drop(f);
    let ck = Checkpoint::open_dir(&dir).unwrap();
    let lp = load_plan_of(&ck, &spec_from_checkpoint(&dir, None, None).unwrap(), PleMode::Disk).unwrap().draft_head_only(&ck).unwrap();
    (ck, lp)
}

/// Values of many magnitudes and both signs, with a zero block and one block far below the rest.
fn values() -> Vec<u16> {
    let mut rng = fp4::Rng(0x781);
    let mut w: Vec<u16> = (0..N * K).map(|_| {
        let r = rng.next();
        // Exponents 2^-9 to 2^-2, any sign and mantissa.
        ((r >> 63) as u16) << 15 | (118 + (r >> 40) as u16 % 8) << 7 | (r >> 20) as u16 & 0x7f
    }).collect();
    w[16..32].fill(0);
    w[32..48].fill(0x1080); // 2^-94
    w
}

/// One piece per K tile, as a matrix with many rows gets.
fn split_by_tile(b: &Buffer) -> Buffer {
    let pieces: Vec<Piece> = b.pieces.iter().flat_map(|p| match p.clone() {
        Piece::Nvfp4Tiles { tensor, n, k, first, tiles } => (first..first + tiles).map(|first| Piece::Nvfp4Tiles { tensor: tensor.clone(), n, k, first, tiles: 1 }).collect(),
        Piece::Nvfp4Scales { tensor, n, k, first, tiles } => (first..first + tiles).map(|first| Piece::Nvfp4Scales { tensor: tensor.clone(), n, k, first, tiles: 1 }).collect(),
        other => vec![other],
    }).collect();
    let each = b.bytes / pieces.len() as u64;
    Buffer { offsets: (0..pieces.len() as u64).map(|i| i * each).collect(), pieces, ..b.clone() }
}

#[test]
fn the_loaded_copy_holds_what_the_block_quantizer_gives() {
    let w = values();
    let (ck, lp) = with_head("draft-head-load", &w);
    assert_eq!(lp.buffers.iter().map(|b| (b.name.as_str(), b.bytes as usize)).collect::<Vec<_>>(),
        [("lm_head.weight.nvfp4", N * K / 2), ("lm_head.weight.nvfp4_scale", N * K / 16), ("lm_head.weight.nvfp4_gscale", 4)]);
    assert_eq!(lp.bytes as usize, N * K * 9 / 16 + 4);
    // The expected copy, block by block, straight from the definition.
    let x: Vec<f32> = w.iter().map(|&b| f32::from_bits(u32::from(b) << 16)).collect();
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let g = 6.0 * 448.0 / amax;
    let (mut codes, mut scales) = (vec![], vec![]);
    for b in x.chunks(16) {
        let (s, c) = fp4::quantize_weight_block(b.try_into().unwrap(), g);
        codes.extend(c);
        scales.push(s);
    }
    assert_eq!((scales[1], scales[2]), (0, 0), "a zero block and one that rounds to zero");

    let (ck2, mut split) = with_head("draft-head-load-split", &w);
    split.buffers = split.buffers.iter().map(split_by_tile).collect();
    for (ck, p, staging) in [(&ck, &lp, lp.staging_bytes(&ck, 1)), (&ck, &lp, 1 << 20), (&ck2, &split, split.staging_bytes(&ck2, 1)), (&ck2, &split, 3000), (&ck2, &split, 1 << 20)] {
        let bufs = load(&mut Host, ck, p, staging as usize).unwrap();
        assert_eq!(bufs.iter().map(|b| b.len() as u64).sum::<u64>(), p.bytes);
        let mut got = vec![0u8; N * K / 2];
        repack::unpack_fp4(&bufs[0], N, K, &mut got).unwrap();
        assert!(got == codes, "staging {staging}: codes");
        for (i, &s) in scales.iter().enumerate() {
            assert_eq!(bufs[1][i % (K / 16) * N + i / (K / 16)], repack::e4m3_to_s0e5m3(s).unwrap(), "staging {staging}: scale {i}");
        }
        assert_eq!(f32::from_le_bytes(bufs[2][..].try_into().unwrap()), 1.0 / g);
        let every = samples_with(p, ck, u64::MAX, 1);
        let v = verify_samples(&mut Host, ck, p, &bufs, &every).unwrap();
        assert_eq!((v.buffers, v.bytes), (3, p.bytes));
        // A wrong byte in any buffer, first or last, is found and named.
        for (i, at) in [(0, 0), (0, N * K / 2 - 1), (1, 7), (2, 3)] {
            let mut bad = bufs.clone();
            bad[i][at] ^= 0x11;
            let e = verify_samples(&mut Host, ck, p, &bad, &every).unwrap_err().to_string();
            assert!(e.starts_with(&format!("{} piece", p.buffers[i].name)), "{e}");
        }
    }
    // The dequantized copy is near the matrix: within half the widest E2M1 step (1 of 6) of each
    // block's largest value, and the E4M3 rounding of its scale (1/16).
    for (i, b) in x.chunks(16).enumerate() {
        let big = b.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
        for (j, &v) in b.iter().enumerate() {
            let c = codes[(i * 16 + j) / 2] >> (4 * (j % 2)) & 0xf;
            let q = fp4::e2m1(c) * fp4::e4m3(scales[i]) / g as f64;
            assert!((q - v as f64).abs() <= big * (1.0 / 6.0 + 1.0 / 16.0) + 1e-9, "block {i} value {j}: {q} for {v}");
        }
    }
}

#[test]
fn a_value_that_is_not_finite_fails_the_load_by_name_and_zeros_load() {
    for bad in [0x7f80u16, 0xff80, 0x7fc0] {
        let mut w = values();
        w[N * K - 5] = bad;
        let (ck, lp) = with_head("draft-head-inf", &w);
        let e = format!("{:#}", load(&mut Host, &ck, &lp, 1 << 20).unwrap_err());
        assert!(e.contains("lm_head.weight") && e.contains("row 127") && e.contains("not finite"), "{e}");
    }
    // Zeros of both signs: no largest value to scale by.
    let (ck, lp) = with_head("draft-head-zero", &[[0u16; N * K / 2], [0x8000; N * K / 2]].concat());
    let bufs = load(&mut Host, &ck, &lp, 1 << 20).unwrap();
    assert!(bufs[0].iter().chain(&bufs[1]).all(|&b| b == 0));
    assert_eq!(f32::from_le_bytes(bufs[2][..].try_into().unwrap()), 1.0);
    load_plan::verify(&mut Host, &ck, &lp, &bufs).unwrap();
}

#[test]
fn admission_counts_the_quantized_copy_the_host_holds() {
    let (ck, lp) = with_head("draft-head-scratch", &values());
    let largest = (N * K / 2) as u64;
    let copy = (N * K * 9 / 16) as u64;
    assert_eq!(load_plan::host_scratch_bytes(&lp, &ck, 1 << 20, &[]), (1 << 20) + load_plan::FILL_THREADS as u64 * largest + copy);
}

#[test]
fn a_blocks_scale_has_the_least_error_of_the_eight_tried() {
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng >> 40) as f32 / (1u64 << 24) as f32 };
    let (mut below, mut above) = (0, 0);
    for case in 0..4000 {
        // A bell-like spread, with every eighth block holding one outlier.
        let mut x = [0f32; 16].map(|_| (next() + next() + next() - 1.5) * 0.1);
        if case % 8 == 0 { x[case / 8 % 16] = 0.4; }
        let g = fp4::weight_global_scale(0.42);
        let (first, _) = fp4::quantize_block(&x, g);
        // Squared error at scale byte `e`, each value at its nearest E2M1 multiple of the scale.
        let error = |e: u8| {
            let s = fp4::e4m3(e) / f64::from(g);
            x.iter().map(|&v| (0..8).map(|c| (fp4::e2m1(c) * s - f64::from(v).abs()).powi(2)).fold(f64::MAX, f64::min)).sum::<f64>()
        };
        let least = (first - 6..=(first + 1).min(0x7e)).map(error).fold(f64::MAX, f64::min);
        let (e, codes) = fp4::quantize_weight_block(&x, g);
        let s = fp4::e4m3(e) / f64::from(g);
        let got: f64 = (0..16).map(|i| (fp4::e2m1(codes[i / 2] >> (4 * (i % 2)) & 15) * s - f64::from(x[i])).powi(2)).sum();
        assert!(got <= least * (1.0 + 1e-4), "case {case}: scale {e:#x} has error {got:e}, the best of the eight {least:e}");
        if e < first { below += 1 } else if e > first { above += 1 }
    }
    assert!(below > 1000 && above > 0, "the search moves scales both ways: {below} below, {above} above");
    // Equal magnitudes that the first scale holds exactly keep it.
    let flat = [0.42f32; 16];
    let g = fp4::weight_global_scale(0.42);
    assert_eq!(fp4::quantize_weight_block(&flat, g), fp4::quantize_block(&flat, g));
    assert_eq!(fp4::quantize_weight_block(&[0.0; 16], g), (0, [0; 8]));
}

/// A block whose own scale rounds to 0 takes the smallest one when that loses less than zeros do.
#[test]
fn a_block_far_below_the_largest_weight_keeps_its_values_where_a_scale_can_hold_them() {
    let g = fp4::weight_global_scale(1.0);
    for (v, scale, code) in [(2f32.powi(-20), 1, 0x33), (2f32.powi(-23), 0, 0)] {
        let x = [v; 16];
        assert_eq!(fp4::quantize_block(&x, g).0, 0, "{v:e} is too small for its own scale");
        assert_eq!(fp4::quantize_weight_block(&x, g), (scale, [code; 8]), "{v:e}");
    }
    let error = |e: u8, c: u8| (fp4::e2m1(c) * fp4::e4m3(e) / f64::from(g) - 2f64.powi(-20)).abs();
    assert!(error(1, 3) < error(0, 0) / 6.0);
}

/// Two scales with equal squared error: the largest value's own wins, in either order of the weights.
#[test]
fn the_first_scale_wins_an_exact_tie() {
    let g = fp4::weight_global_scale(1.3125);
    assert_eq!(g, 2048.0);
    let mut x = [0f32; 16];
    for (x, v) in x.iter_mut().zip([6.0, 2f32.powi(-14), 2f32.powi(-14), 2f32.powi(-14), 5.625]) { *x = v / 2048.0; }
    for _ in 0..2 {
        assert_eq!(fp4::e4m3(fp4::quantize_weight_block(&x, g).0), 1.0);
        x.reverse();
    }
}

/// A global scale so large that dividing it by a block's scale overflows still gives each weight its nearest code.
#[test]
fn a_tiny_matrix_keeps_its_codes() {
    let g = fp4::weight_global_scale(1.3125 * 2f32.powi(-113));
    assert_eq!(g, 2f32.powi(124));
    let small = 2f32.powi(-126);
    let mut x = [1.3125 * small; 16];
    (x[14], x[15]) = (1.125 * small, small);
    let (scale, codes) = fp4::quantize_weight_block(&x, g);
    assert_eq!(fp4::e4m3(scale), 7.0 / 128.0);
    assert_eq!((fp4::e2m1(codes[7] & 15), fp4::e2m1(codes[7] >> 4)), (6.0, 4.0));
}

/// The check of the real copy counts its phases' largest, not their sum, and stays under the 2 GB its help gives.
#[test]
fn the_check_of_flash_next_s_copy_needs_under_2_gb() {
    let (n, k) = (248_320u64, 2_560u64);
    let copy = n * k * 9 / 16 + 4;
    let load = copy + (64 << 20) + 8 * (4 << 20);
    let scratch = draft_head::scratch_bytes(load, copy, n, k);
    assert!(scratch > 2 * n * k && copy + scratch < 1_700_000_000, "{copy} + {scratch}");
    assert_eq!(draft_head::scratch_bytes(5_000_000_000, copy, n, k), 5_000_000_000);
}

/// The scores' error is relative to the largest score, however small, and nothing is close to all zeros.
#[test]
fn a_tiny_score_has_no_slack() {
    let tiny = 2.9e-34;
    assert_eq!(draft_head::relative_error(&[0.0, 0.0], &[tiny, 0.0]), 1.0);
    assert_eq!(draft_head::relative_error(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
    assert_eq!(draft_head::relative_error(&[tiny, 0.0], &[0.0, 0.0]), f64::INFINITY);
    assert_eq!(draft_head::relative_error(&[f64::NAN], &[1.0]), f64::INFINITY);
}

/// Quantizing speed on one core, for the load-time estimate: `cargo test --release --test draft_head -- --ignored --nocapture`.
#[test]
#[ignore = "a timing, not a check"]
fn quantizing_speed() {
    let w: Vec<u16> = values().into_iter().cycle().take(2560 * 4096).collect();
    let (mut codes, mut scales) = (vec![0; w.len() / 2], vec![0; w.len() / 16]);
    let t = std::time::Instant::now();
    fp4::quantize_weight_rows(&w, 2560, 100.0, &mut codes, &mut scales);
    eprintln!("{:.0} M weights/s", w.len() as f64 / t.elapsed().as_secs_f64() / 1e6);
}

#[test]
fn e4m3_encoding_takes_the_nearest_value_with_ties_to_even() {
    // Against a scan of every code, over every BF16 value and the f32s next to each midpoint.
    let nearest = |x: f32| -> u8 {
        let a = (x as f64).abs();
        let c = (0u8..0x7f).min_by(|&p, &q| {
            let d = |c| (fp4::e4m3(c) - a).abs();
            d(p).total_cmp(&d(q)).then((p & 1).cmp(&(q & 1)))
        }).unwrap();
        c | if x.is_sign_negative() { 0x80 } else { 0 }
    };
    let bf16 = (0..=0xffffu32).filter(|b| b & 0x7f80 != 0x7f80).map(|b| f32::from_bits(b << 16));
    let mids = (0u8..0x7e).flat_map(|c| {
        let m = ((fp4::e4m3(c) + fp4::e4m3(c + 1)) / 2.0) as f32;
        [m, m.next_up(), m.next_down()]
    });
    for x in bf16.chain(mids) {
        // Far above 448 the scan's differences round to one f64; there the code is the largest.
        let want = if x.abs() > 1e6 { 0x7e | if x < 0.0 { 0x80 } else { 0 } } else { nearest(x) };
        assert_eq!(fp4::e4m3_encode(x), want, "{x:e}");
    }
}

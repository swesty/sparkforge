//! Grouped NVFP4 W4A4 prefill of the routed experts (OpenSpec change `add-nvfp4-prefill-gemm`):
//! the plan (kernel-planning), the host numerics and route table (kernel-codegen), and the checked
//! launch's refusals.
mod common;

use serde_json::{json, Value};
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, MoePrefillPlan};
use sparkforge::target::{Target, GB10};

const CFG: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(CFG).unwrap()).unwrap()
}

fn spec_of(v: &Value) -> ModelSpec {
    ModelSpec::from_json(&v.to_string(), None).unwrap()
}

fn plan_at(v: &Value, tokens: u32, t: &Target) -> plan::Plan {
    plan::build(&spec_of(v), t, &plan::PlanOpts { prefill_tokens: tokens, ctx: 4096, verify_rows: vec![], mtp: None })
}

fn grouped(tokens: u32) -> MoePrefillPlan {
    plan_at(&raw(), tokens, &GB10).moe_prefill.expect("Flash Next has a grouped prefill plan")
}

fn note_with<'a>(p: &'a plan::Plan, needle: &str) -> Option<&'a String> {
    p.notes.iter().find(|n| n.contains(needle))
}

#[test]
fn flash_next_gets_a_grouped_prefill_plan_with_its_expert_shapes() {
    let g = grouped(16_384);
    assert_eq!((g.experts, g.topk, g.hidden, g.inter), (512, 10, 2560, 640));
    assert_eq!((g.bn, g.bk, g.warps), (128, 128, 8));
    // gate_up is N = 2I = 1,280 by K = 2,560; down N = 2,560 by K = 640.
    assert_eq!((2 * g.inter, g.hidden), (1280, 2560));
}

#[test]
fn weight_only_experts_get_no_grouped_plan_and_a_note() {
    let mut v = raw();
    let ql = v["quantization_config"]["quantized_layers"].as_object_mut().unwrap();
    for (k, e) in ql.iter_mut() {
        if k.ends_with("mlp.experts") {
            *e = json!({"quant_algo": "W4A16_NVFP4", "group_size": 16});
        }
    }
    let p = plan_at(&v, 16_384, &GB10);
    assert!(p.moe_prefill.is_none());
    assert!(note_with(&p, "no activation scale for W4A4 prefill").is_some(), "{:#?}", p.notes);
}

#[test]
fn an_expert_width_that_does_not_tile_gets_no_grouped_plan_and_a_note() {
    let mut v = raw();
    v["text_config"]["moe_intermediate_size"] = json!(704);
    v["text_config"]["shared_expert_intermediate_size"] = json!(704);
    let p = plan_at(&v, 16_384, &GB10);
    assert!(p.moe_prefill.is_none());
    let n = note_with(&p, "expert width").expect("a note names the expert width");
    assert!(n.contains("704") && n.contains("multiple of 128"), "{n}");
}

#[test]
fn block_rows_follow_the_average_rows_per_expert() {
    // 16,384 x 10 / 512 = 320 rows per expert: BM = 128. 4,096 x 10 / 512 = 80: BM = 64.
    assert_eq!(grouped(16_384).bm, 128);
    assert_eq!(grouped(4_096).bm, 64);
    // The threshold itself: 13,108 x 10 / 512 = 256.02, 13,107 x 10 / 512 = 255.99.
    assert_eq!(grouped(13_108).bm, 128);
    assert_eq!(grouped(13_107).bm, 64);
}

#[test]
fn stages_are_the_most_that_fit_two_blocks_on_a_gb10_sm() {
    // Half of an SM's 102,400 B, less the 1,024 B the driver reserves for each block.
    assert_eq!(plan::smem_for_blocks_per_sm(2, &GB10), 50_176);
    assert_eq!(plan::smem_for_blocks_per_sm(1, &GB10), GB10.smem_per_block_optin);
    // gate_up takes two 64-column gate/up pairs a block, one block an SM (SHA-1588). BM = 128: a stage is 128 x 80 (A)
    // + 128 x 8 (A scales) + 2 x (16 x 544 (packed tiles) + 8 x 128 (weight scales)) = 30,720 B; 3 stages plus 128 x 8 B
    // of row tokens and weights = 93,184 B, over the epilogue floor of 2 x 128 x 68 f32 (69,632 B). 4 (123,904 B) do not fit.
    let g = grouped(16_384);
    assert_eq!((g.gate_up_pairs, g.gate_up_stages, g.gate_up_smem), (2, 3, 93_184));
    assert_eq!((g.gate_up_threads(), g.gate_up_grid(1_792)), (512, [5, 1_792, 1]));
    // down keeps 64 rows' whole activations, 64 x (320 + 16 code + 40 scale bytes + a 4 B weight) = 24,320 B,
    // beside 2 weight stages of 8,704 + 1,024 = 9,728 B.
    assert_eq!((g.down_stationary, g.down_rows(), g.down_stages, g.down_smem), (true, 64, 2, 43_776));
    // BM = 64 keeps one pair in an 8-warp block, two on an SM: 5,120 + 512 + 8,704 + 1,024 = 15,360 B a stage; 3 of
    // them plus 512 = 46,592 B.
    let g4 = grouped(4_096);
    assert_eq!((g4.gate_up_pairs, g4.gate_up_stages, g4.gate_up_smem), (1, 3, 46_592));
    assert_eq!((g4.down_stationary, g4.down_rows(), g4.down_stages, g4.down_smem), (true, 64, 2, 43_776));
    // With the 128 registers a thread `__launch_bounds__` holds the kernels to, two 256-thread blocks fit; with 136 one.
    // One 512-thread `gate_up` block fits at 128 registers, none at 136.
    for smem in [g.down_smem, g4.gate_up_smem, g4.down_smem] {
        assert_eq!(plan::ctas_per_sm(256, 128, smem, &GB10), 2);
        assert_eq!(plan::ctas_per_sm(256, 136, smem, &GB10), 1);
    }
    for smem in [g.gate_up_smem] {
        assert_eq!(plan::ctas_per_sm(512, 128, smem, &GB10), 1);
        assert_eq!(plan::ctas_per_sm(512, 136, smem, &GB10), 0);
    }
}

#[test]
fn a_40960_byte_target_gets_no_grouped_plan_and_a_note() {
    // Two stages of 20,992 B plus 1,024 B of row tokens and weights: 43,008 B > 40,960.
    let small = Target { smem_per_block_optin: 40_960, ..GB10 };
    let p = plan_at(&raw(), 16_384, &small);
    assert!(p.moe_prefill.is_none());
    let n = note_with(&p, "grouped W4A4 prefill GEMMs need 43008 B").expect("a note names the shared memory");
    assert!(n.contains("above the 40960 B a block may take with 2 on an SM"), "{n}");
    // At 4,096 tokens (BM = 64) gate_up takes one pair a block: 2 stages of 15,360 B plus 512 fit, 3 (46,592 B) do not,
    // and neither do
    // down's stationary activations (43,776 B), so it streams its rows, a block per N-tile.
    let g = plan_at(&raw(), 4_096, &small).moe_prefill.expect("BM = 64 fits 40,960 B");
    assert_eq!((g.gate_up_pairs, g.gate_up_stages, g.gate_up_smem, g.down_stages, g.down_smem), (1, 2, 31_232, 2, 31_232));
    assert_eq!((g.down_stationary, g.down_rows(), g.down_group, g.down_grid(7)), (false, 64, 10, [10, 7, 1]));
}

/// Inkling 2 mini's experts are 1,152 wide: 64 rows' activations and 2 weight stages take 64 x (576 + 16 + 72 + 4)
/// + 2 x 9,728 = 62,208 B, so two blocks do not fit and its `down` streams its rows as before SHA-1455.
#[test]
fn experts_too_wide_for_stationary_activations_stream_their_rows() {
    assert_eq!(plan::moe_prefill_down_smem(1_152, 2), 62_208);
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/inkling-2-mini.json").unwrap(), None).unwrap();
    let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 16_384, ctx: 4096, verify_rows: vec![], mtp: None });
    let g = p.moe_prefill.as_ref().expect("Inkling 2 mini keeps its grouped plan");
    assert_eq!((g.inter, g.down_stationary, g.down_rows(), g.down_stages, g.down_smem), (1_152, false, 128, 2, 43_008));
    // Half the L2, as before: 3 of 18 N-tiles are 12 MiB at 16,384 tokens.
    assert_eq!((g.down_group, g.down_grid(5)), (3, [3, 5, 1]));
    let out = codegen::generate(&p);
    let src = &out.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    assert!(src.contains("mp_k_loop<DN_STAGES>(dn_smem") && !src.contains("DBM"), "down gathers its rows for each k-block");
    assert!(!src.contains("@DOWN@"));
    down_reads_tokens_first(src);
}

#[test]
fn a_target_that_cannot_hold_two_stages_gets_a_note() {
    // At 4,096 tokens (BM = 64), 2 stages need max(30,720, 17,408 epilogue) + 512 = 31,232 B.
    let tiny = Target { smem_per_block_optin: 30_000, ..GB10 };
    let p = plan_at(&raw(), 4_096, &tiny);
    assert!(p.moe_prefill.is_none());
    let n = note_with(&p, "grouped W4A4 prefill GEMMs need 31232 B").expect("a note names the shared memory");
    assert!(n.contains("above the 30000 B a block may take with 2 on an SM"), "{n}");
    // The SM's memory decides on its own: 49,152 / 2 - 1,024 = 23,552 B a block, under GB10's per-block limit.
    let small_sm = Target { smem_per_sm: 49_152, ..GB10 };
    let p = plan_at(&raw(), 4_096, &small_sm);
    assert!(p.moe_prefill.is_none());
    let n = note_with(&p, "grouped W4A4 prefill GEMMs need 31232 B").expect("a note names the shared memory");
    assert!(n.contains("above the 23552 B a block may take with 2 on an SM"), "{n}");
}

#[test]
fn a_target_without_the_a_architecture_gets_no_grouped_plan() {
    let plain = Target { arch: "sm_121", ..GB10 };
    let p = plan_at(&raw(), 16_384, &plain);
    assert!(p.moe_prefill.is_none());
    assert!(note_with(&p, "only the `a` architecture has").is_some(), "{:#?}", p.notes);
}

#[test]
fn the_grid_bounds_m_tiles_without_the_route_table() {
    // floor(16,384 x 10 / 128) + min(512, 163,840) = 1,280 + 512.
    assert_eq!(grouped(16_384).max_tiles, 1_792);
    // floor(40,960 / 64) + 512 = 1,152.
    assert_eq!(grouped(4_096).max_tiles, 1_152);
}

#[test]
fn the_down_group_keeps_the_bf16_accumulator_slice_in_a_third_of_the_l2_and_walks_at_most_5_tiles() {
    // 20 N-tiles. 16,384 x 128 x 2 B = 4 MiB per tile: G = 2 is 8 MiB, exactly a third of 24 MiB.
    assert_eq!(grouped(16_384).down_group, 2);
    // 8,192 tokens: 2 MiB per tile, G = 4 is 8 MiB.
    assert_eq!(grouped(8_192).down_group, 4);
    // 4,096 tokens: 1 MiB per tile, G = 5 is 5 MiB; the next divisor, 10, is 10 MiB.
    assert_eq!(grouped(4_096).down_group, 5);
    // 2,048 tokens: 0.5 MiB per tile, so 10 tiles (5 MiB) would fit, but a block walks at most 5.
    assert_eq!(grouped(2_048).down_group, 5);
    // One block walks the group: the grid's x is the 64-row halves of an M-tile, not the N-tiles.
    assert_eq!((grouped(16_384).down_grid(9), grouped(4_096).down_grid(9)), ([2, 9, 1], [1, 9, 1]));
}

#[test]
fn sparkforge_plan_prints_both_grouped_kernels() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).args(["plan", CFG]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    // `plan` sizes for 2,048-token chunks: 40 rows per expert, so BM = 64; 2,048 x 128 x 2 B of BF16
    // accumulator = 0.5 MiB per N-tile, and a block walks at most 5 of the 20 (G = 5).
    let line = |k: &str| text.lines().find(|l| l.trim_start().starts_with(k)).unwrap_or_else(|| panic!("no {k} line in:\n{text}"));
    let gu = line("gemm_moe_gate_up_fp4");
    assert!(gu.contains("tile 64x128x128") && gu.contains("stages 3") && gu.contains("warps 8") && gu.contains("smem  46592"), "{gu}");
    let dn = line("gemm_moe_down_fp4");
    assert!(dn.contains("tile 64x128x128") && dn.contains("stages 2") && dn.contains("smem  43776") && dn.contains("G=5 ")
        && dn.contains("activations stationary"), "{dn}");
    assert!(gu.contains("blocks/SM 2 (smem <= 50176)") && dn.contains("blocks/SM 2 (smem <= 50176)"), "{gu}\n{dn}");
}

#[test]
fn sparkforge_plan_prints_one_wide_gate_up_block_an_sm_at_16k() {
    // 16,384-token chunks: BM = 128, so `gate_up` takes two gate/up pairs in one 512-thread block (93,184 B), one block an
    // SM with up to 101,376 B, while `down` keeps two 256-thread blocks an SM under 50,176 B each.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).args(["plan", CFG, "--prefill-tokens", "16384"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    let line = |k: &str| text.lines().find(|l| l.trim_start().starts_with(k)).unwrap_or_else(|| panic!("no {k} line in:\n{text}"));
    let gu = line("gemm_moe_gate_up_fp4");
    assert!(gu.contains("tile 128x256x128") && gu.contains("warps 16") && gu.contains("smem  93184") && gu.contains("blocks/SM 1 (smem <= 101376)"), "{gu}");
    let dn = line("gemm_moe_down_fp4");
    assert!(dn.contains("blocks/SM 2 (smem <= 50176)"), "{dn}");
}

// ---- host quantizer (task 4.1) ----

use sparkforge::fp4::{self, e2m1_encode, quant_row_bytes, quantize_block, quantize_rows, quantize_rows_f32, unpermute_rows, K_ORDER};

#[test]
fn a_zero_block_gets_scale_zero_and_zero_codes() {
    assert_eq!(quantize_block(&[0.0; 16], 135.1), (0x00, [0; 8]));
    // Values too small for the smallest E4M3 step (2^-9) also give e = 0, so zero codes.
    let tiny = [1e-6f32; 16];
    assert_eq!(quantize_block(&tiny, 1.0), (0x00, [0; 8]));
}

#[test]
fn a_saturated_block_gets_scale_448_and_saturated_codes() {
    // amax x g / 6 = 1,666.7 > 448: e = 448 (0x7e), and 10,000 / 448 = 22.3 saturates to 6 (code 7).
    let (e, codes) = quantize_block(&[10_000.0; 16], 1.0);
    assert_eq!(e, 0x7e);
    assert_eq!(codes, [0x77; 8]);
    let (_, neg) = quantize_block(&[-10_000.0; 16], 1.0);
    assert_eq!(neg, [0xff; 8]);
}

#[test]
fn e2m1_rounds_to_nearest_even_and_saturates() {
    // Midpoints go to the even code: 0.25 -> 0, 0.75 -> 1.0 (2), 1.25 -> 1.0 (2), 1.75 -> 2 (4),
    // 2.5 -> 2 (4), 3.5 -> 4 (6), 5 -> 4 (6); past them, the next code.
    let ties = [(0.25, 0), (0.75, 2), (1.25, 2), (1.75, 4), (2.5, 4), (3.5, 6), (5.0, 6)];
    for (v, code) in ties {
        assert_eq!(e2m1_encode(v), code, "{v}");
        assert_eq!(e2m1_encode(-v), if code == 0 { 0 } else { code | 8 }, "-{v}: a negative zero code is never written");
    }
    for (v, code) in [(0.2501f32, 1), (0.7501, 2), (1.2501, 3), (1.7501, 4), (2.5001, 5), (3.5001, 6), (5.0001, 7), (6.0, 7), (1e9, 7)] {
        assert_eq!(e2m1_encode(v), code, "{v}");
    }
    // Every code's own value encodes to itself.
    for code in 0u8..16 {
        if code != 8 {
            assert_eq!(e2m1_encode(fp4::e2m1(code) as f32), code);
        }
    }
}

#[test]
fn a_block_rounds_its_codes_and_scale_to_nearest_even() {
    // amax 6 at g = 1: 6 x (1/6 in f32) = 1.0000000298 -> E4M3 1.0 (0x38), so each code is E2M1(x).
    let x = [6.0f32, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.75, -5.0, 0.2, 0.3, 0.0, -0.0, 4.0, 1.0];
    let (e, codes) = quantize_block(&x, 1.0);
    assert_eq!(e, 0x38);
    let want: Vec<u8> = x.iter().map(|&v| e2m1_encode(v)).collect();
    for i in 0..8 {
        assert_eq!(codes[i], want[2 * i] | (want[2 * i + 1] << 4), "byte {i}");
    }
    // E4M3 tie inside a block: the f32 amax whose amax x (1/6) is exactly 1.0625, halfway between
    // 1.0 (0x38) and 1.125 (0x39), rounds to the even 0x38; the next f32 up rounds to 0x39.
    let mut a = 6.375f32;
    while a * fp4::INV6 > 1.0625 {
        a = f32::from_bits(a.to_bits() - 1);
    }
    assert_eq!(a * fp4::INV6, 1.0625, "an f32 amax gives the exact midpoint");
    let mut blk = [0f32; 16];
    blk[3] = a;
    assert_eq!(quantize_block(&blk, 1.0).0, 0x38);
    blk[3] = f32::from_bits(a.to_bits() + 1);
    assert_eq!(quantize_block(&blk, 1.0).0, 0x39);
}

#[test]
fn stored_rows_are_k_ordered_padded_and_round_trip() {
    // 2,560 values: 1,280 code bytes + 160 scale bytes = 1,440, already a multiple of 16. 640 values:
    // 320 + 40 = 360, padded to 368.
    assert_eq!((quant_row_bytes(2560), quant_row_bytes(640)), (1440, 368));
    let (rows, k, g) = (3usize, 640usize, 1.0 / 0.0074f32);
    let mut rng = fp4::Rng(42);
    let bf16: Vec<u16> = (0..rows * k).map(|_| {
        let v = ((rng.next() % 2001) as f32 - 1000.0) / 400.0;
        (v.to_bits() >> 16) as u16
    }).collect();
    let stored = quantize_rows(&bf16, k, g);
    assert_eq!(stored.len(), rows * 368);
    let (codes, scales) = unpermute_rows(&stored, k);
    for r in 0..rows {
        let row = &stored[r * 368..(r + 1) * 368];
        assert!(row[360..].iter().all(|&b| b == 0), "row {r}: padding is zero");
        for b in 0..k / 16 {
            let x: Vec<f32> = bf16[r * k + b * 16..][..16].iter().map(|&h| f32::from_bits(u32::from(h) << 16)).collect();
            let (e, nat) = quantize_block(&x, g);
            assert_eq!(scales[r * k / 16 + b], e);
            assert_eq!(&codes[(r * k + b * 16) / 2..][..8], &nat[..], "row {r} block {b}");
            for (i, &n) in K_ORDER.iter().enumerate() {
                assert_eq!(row[b * 8 + i], nat[n], "row {r} block {b}: stored byte {i} is natural byte {n}");
            }
        }
    }
    // The BF16 entry point is the f32 one on exactly widened values.
    let wide: Vec<f32> = bf16.iter().map(|&h| f32::from_bits(u32::from(h) << 16)).collect();
    assert_eq!(quantize_rows_f32(&wide, k, g), stored);
}

// ---- route table (task 4.2) ----

use sparkforge::moe_prefill::{max_tiles, RouteTable};

/// `tokens` tokens' top-k: k distinct experts each, skewed toward low ids, and weights that sum to 1.
fn synthetic_routes(tokens: usize, k: usize, experts: u32, seed: u64) -> (Vec<i32>, Vec<f32>) {
    let mut rng = fp4::Rng(seed);
    let (mut ids, mut w) = (vec![], vec![]);
    for _ in 0..tokens {
        let mut pick: Vec<i32> = vec![];
        while pick.len() < k {
            // The square of a uniform skews toward expert 0, as real routes are skewed.
            let u = (rng.next() % 10_000) as f64 / 10_000.0;
            let e = ((u * u) * experts as f64) as i32;
            if !pick.contains(&e) {
                pick.push(e);
            }
        }
        let raw: Vec<f32> = (0..k).map(|_| 1.0 + (rng.next() % 100) as f32).collect();
        let sum: f32 = raw.iter().sum();
        ids.extend(pick);
        w.extend(raw.iter().map(|r| r / sum));
    }
    (ids, w)
}

#[test]
fn a_4096_token_table_sorts_rows_by_expert_then_token() {
    let (t, k, e, bm) = (4096usize, 10usize, 512u32, 64u32);
    let (ids, w) = synthetic_routes(t, k, e, 7);
    let rt = RouteTable::build(&ids, &w, t as u32, k as u32, e, bm).unwrap();
    assert_eq!(rt.rows(), 40_960);
    // Every token's slots point back to rows holding that token, its expert's range and its weight.
    for tok in 0..t {
        for s in 0..k {
            let r = rt.slot_row[tok * k + s] as usize;
            assert_eq!(rt.row_token[r] as usize, tok);
            assert_eq!(rt.row_weight[r], w[tok * k + s]);
        }
    }
    // Tiles cover the rows once, in order; one expert per tile, at most BM rows, the expert's rows
    // contiguous and in token order.
    let mut next = 0u32;
    let mut seen = std::collections::HashSet::new();
    for (i, &[ex, first, n]) in rt.tiles.iter().enumerate() {
        assert_eq!(first, next, "tile {i} starts where the previous one ended");
        assert!((1..=bm).contains(&n), "tile {i} has {n} rows");
        let prev_same = i > 0 && rt.tiles[i - 1][0] == ex;
        assert!(prev_same || seen.insert(ex), "expert {ex}'s tiles are contiguous");
        for r in first..first + n {
            let (tok, slot) = (rt.row_token[r as usize] as usize, (0..k).find(|&s| rt.slot_row[rt.row_token[r as usize] as usize * k + s] == r).unwrap());
            assert_eq!(ids[tok * k + slot], ex as i32, "row {r} belongs to expert {ex}");
            if r > first {
                assert!(rt.row_token[r as usize - 1] < rt.row_token[r as usize], "rows of expert {ex} in token order");
            }
        }
        next = first + n;
    }
    assert_eq!(next as usize, rt.rows());
    assert!(rt.tiles.len() as u64 <= max_tiles(t as u32, k as u32, e, bm));
}

#[test]
fn an_expert_with_37_rows_is_one_ragged_tile() {
    // 40 tokens of top-2: tokens 0..37 pick expert 3, every token also picks expert 9.
    let (t, k) = (40usize, 2usize);
    let ids: Vec<i32> = (0..t).flat_map(|tok| [if tok < 37 { 3 } else { 5 }, 9]).collect();
    let w = vec![0.5f32; t * k];
    let rt = RouteTable::build(&ids, &w, t as u32, k as u32, 16, 128).unwrap();
    assert_eq!(rt.tiles, vec![[3, 0, 37], [5, 37, 3], [9, 40, 40]]);
    // At BM = 16, expert 3's 37 rows are tiles of 16, 16 and 5.
    let rt = RouteTable::build(&ids, &w, t as u32, k as u32, 16, 16).unwrap();
    assert_eq!(&rt.tiles[..3], &[[3, 0, 16], [3, 16, 16], [3, 32, 5]]);
}

#[test]
fn a_bad_expert_id_names_the_token_slot_and_id() {
    let (mut ids, w) = synthetic_routes(8, 10, 512, 3);
    ids[5 * 10 + 7] = 512;
    let err = RouteTable::build(&ids, &w, 8, 10, 512, 64).unwrap_err().to_string();
    assert!(err.contains("token 5, slot 7: expert id 512"), "{err}");
    ids[5 * 10 + 7] = -1;
    let err = RouteTable::build(&ids, &w, 8, 10, 512, 64).unwrap_err().to_string();
    assert!(err.contains("token 5, slot 7: expert id -1"), "{err}");
}

// ---- staged f64 references (task 4.3) ----

use sparkforge::moe_prefill::ExpertBank;

/// Byte of two E2M1 codes (value 2i low, 2i + 1 high).
fn pair(lo: u8, hi: u8) -> u8 {
    lo | (hi << 4)
}

#[test]
fn the_staged_references_match_values_worked_by_hand() {
    // Hidden H = 64, width I = 64, 2 experts. Every 16-value block of the activation is
    // [6, 1 x 15]: amax 6 at g = 1 gives block scale 6 x (1/6) -> E4M3 1.0, so the codes are
    // exactly 6 and 1, and each block sums to 21; a row of 4 blocks sums to 84.
    let (h, i) = (64usize, 64usize);
    let x: Vec<f32> = (0..h).map(|j| if j % 16 == 0 { 6.0 } else { 1.0 }).collect();
    let row = quantize_rows_f32(&x, h, 1.0);
    // gate_up weights, all block scales 1.0 (0x38): expert 0 gate +1 (code 2), up +0.5 (code 1);
    // expert 1 gate -0.5 (code 9), up +0.5.
    let mut gu_codes = vec![0u8; 2 * 2 * i * h / 2];
    for e in 0..2 {
        for r in 0..2 * i {
            let code = match (e, r < i) { (0, true) => 2, (1, true) => 9, _ => 1 };
            gu_codes[(e * 2 * i + r) * h / 2..][..h / 2].fill(pair(code, code));
        }
    }
    let gu_scales = vec![0x38u8; 2 * 2 * i * h / 16];
    // down weights: expert 0 all +1 (code 2), expert 1 all +2 (code 4), block scales 1.0.
    let mut dn_codes = vec![pair(2, 2); 2 * h * i / 2];
    dn_codes[h * i / 2..].fill(pair(4, 4));
    let dn_scales = vec![0x38u8; 2 * h * i / 16];
    // weight_scale_2 (gate, up, down) and input_scale (gate, up, down) per expert.
    let ws2 = [2.0f32, 0.5, 1.0, 0.0625, 1.0, 4.0];
    let input_scale = [0.25f32, 0.25, 0.5, 0.25, 0.25, 0.125];
    let bank = ExpertBank { experts: 2, hidden: h, inter: i, gu_codes: &gu_codes, gu_scales: &gu_scales, dn_codes: &dn_codes,
        dn_scales: &dn_scales, ws2: &ws2, input_scale: &input_scale };

    // Expert 0: gate = 84 x 1 x 0.25 x 2 = 42, up = 84 x 0.5 x 0.25 x 0.5 = 5.25; SiLU(42) = 42 to
    // 1e-18, so 220.5 in every column.
    let h0 = bank.gate_up(&row, 0, &[0, 31, 63]).unwrap();
    assert!(h0.iter().all(|&v| (v - 220.5).abs() < 1e-12), "{h0:?}");
    // Expert 1: gate = 84 x -0.5 x 0.25 x 1/16 = -0.65625 (every factor exact in f32), up = 84 x 0.5
    // x 0.25 x 1 = 10.5; SiLU(-0.65625) x 10.5 = -0.65625 / (1 + e^0.65625) x 10.5 = -2.353717...
    let h1 = bank.gate_up(&row, 1, &[7]).unwrap();
    let want = -0.65625 / (1.0 + 0.65625f64.exp()) * 10.5;
    assert!((h1[0] - want).abs() < 1e-12 && (want + 2.353_717).abs() < 1e-6, "{h1:?} vs {want}");

    // down: one token routed to experts 0 and 1 with weights 0.75 and 0.25, both intermediate rows
    // the same [6, 1 x 15] pattern (dot 84 against all-ones weights). Expert 0: 0.75 x 0.5 x 1.0 x 84
    // = 31.5; expert 1: 0.25 x 0.125 x 4.0 x (84 x 2) = 21. Sum 52.5 in every column.
    let rt = RouteTable::build(&[0, 1], &[0.75, 0.25], 1, 2, 2, 64).unwrap();
    let inter: Vec<u8> = quantize_rows_f32(&x, i, 1.0).repeat(2);
    let out = bank.down(&rt, &inter, 0, &[0, 40, 63]).unwrap();
    assert!(out.iter().all(|&v| (v - 52.5).abs() < 1e-12), "{out:?}");
}

// ---- generated kernels (tasks 5.1-5.3) ----

use sparkforge::codegen::{self, MOE_PREFILL_KERNELS};

/// Whether `mp_down`'s one read of the token indices sits before the whole statement of its body that adds
/// (`mp_down_out`, inside the walk over the N group where a block does one), and nothing from there on reads
/// them again.
fn indices_read_before_the_adds(body: &str) -> bool {
    let open = body.find(") {\n").expect("mp_down's body") + 2;
    let add = body.find("mp_down_out<").expect("mp_down adds through mp_down_out");
    let (mut depth, mut stmt) = (0, open);
    for (i, c) in body[..add].char_indices().skip_while(|&(i, _)| i < open) {
        match c {
            '{' | '(' => depth += 1,
            '}' | ')' => depth -= 1,
            _ => {}
        }
        if depth == 1 && matches!(c, ';' | '}') {
            stmt = i;
        }
    }
    body[open..stmt].matches("row_token[").count() == 1 && !body[stmt..].contains("row_token")
}

/// `src`'s `mp_down`, checked to read its token indices first and to add without a returning atomic.
fn down_reads_tokens_first(src: &str) -> &str {
    let part = |from: &str, to: &str| {
        let i = src.find(from).unwrap_or_else(|| panic!("{from}"));
        &src[i..i + src[i..].find(to).unwrap_or_else(|| panic!("{to} after {from}"))]
    };
    let body = part("__forceinline__ void mp_down(", "\nextern \"C\"");
    assert!(indices_read_before_the_adds(body), "the token indices are read once, before the adds");
    let out = part("__forceinline__ void mp_down_out(", "\n}\n");
    assert!(out.contains("mp_red_bf16x2(") && !out.contains("row_token"), "mp_down_out adds at indices it is given");
    assert!(!body.contains("atomicAdd") && !out.contains("atomicAdd"), "no returning atomic");
    assert!(src.contains("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;"));
    body
}

/// `mp_down`'s adds (SHA-1314: 43% of `down`'s samples waited on a token index read again before each
/// atomic): every index is read before the loop that adds, and the add is a global reduction that
/// returns nothing, not `atomicAdd`, which compiles to `ATOM`.
#[test]
fn down_reads_its_token_indices_before_the_first_add_and_adds_with_red() {
    let g = codegen::generate(&plan_at(&raw(), 16_384, &GB10));
    let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    let body = down_reads_tokens_first(src);
    // The same read moved into the walk over N-tiles, just before the adds, is still one read ahead of them in the text.
    let read = body.find("tok[mi][hf] = row_token[").expect("the cached read");
    let end = read + body[read..].find(';').unwrap();
    let inside = format!("{};{}", &body[..read], &body[end + 1..])
        .replace("mp_down_out<", "tok[0][0] = row_token[first];\n    mp_down_out<");
    assert_eq!(inside.matches("row_token[").count(), 1);
    assert!(!indices_read_before_the_adds(&inside), "a read inside the walk is caught");
    // The rows' activations are copied before the walk over the N group, which loads only weights.
    let (copies, walk) = body.split_once("float acc[DMI][4][4] = {};").expect("the walk over the N group");
    assert_eq!(copies.matches(", inter + ").count(), 2, "codes and scales, one copy loop each");
    // A block with fewer than 64 rows copies only those: no slot past the last row reads that row again.
    assert!(copies.lines().filter(|l| l.contains(", inter + ")).all(|l| l.trim_start().starts_with("if (r < rows) ") && l.contains("(first + r) * QI")),
        "each copy is of a row the block has");
    // The products read all 64 slots, so the others are zeroed, codes and scales.
    assert_eq!(copies.matches("    else *reinterpret_cast<uint").count(), 2, "the unused slots are zeroed");
    assert!(copies.contains("make_uint4(0u, 0u, 0u, 0u)") && copies.contains("make_uint2(0u, 0u)"));
    assert!(!walk.contains("inter") && walk.contains("load(f"), "the walk gathers no activations");
}

#[test]
fn flash_next_generates_the_five_grouped_prefill_kernels_with_planned_shapes() {
    let p = plan_at(&raw(), 16_384, &GB10);
    let g = codegen::generate(&p);
    let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    for k in MOE_PREFILL_KERNELS {
        let e = g.kernels.iter().find(|e| e.entry == k).unwrap_or_else(|| panic!("{k} not in the manifest"));
        assert_eq!(e.status, "generated", "{k}");
        assert!(codegen::kernel_body(src, k).is_some(), "{k} has a body in model.cu");
    }
    let entry = |k: &str| g.kernels.iter().find(|e| e.entry == k).unwrap();
    // gate_up: I/128 = 5 blocks of two 64-column pairs by the 1,792 M-tile bound, 512 threads, the plan's shared memory.
    let gu = entry("gemm_moe_gate_up_fp4");
    assert_eq!((gu.grid, gu.block, gu.dyn_smem), ([5, 1792, 1], 512, 93_184));
    // down: two 64-row blocks per M-tile, each walking one N group (G = 2) per launch.
    assert_eq!((entry("gemm_moe_down_fp4").grid, entry("gemm_moe_down_fp4_ordered").dyn_smem), ([2, 1792, 1], 43_776));
    // Every shape is a constexpr from the plan; QH = 1,280 + 160, QI = 320 + 40 padded to 368.
    for line in ["constexpr int E = 512, TOPK = 10, H = 2560, I = 640, TOKENS = 16384;",
        "constexpr int BM = 128, BN = 128, BK = 128, THREADS = 256, GROUP = 2;", "constexpr int BLOCKS_PER_SM = 2;",
        "constexpr int GU_STAGES = 3, DN_STAGES = 2;", "constexpr int QH = 1440, QI = 368;", "constexpr int GU_PAIRS = 2,",
        "static_assert(GU_MAIN + BM * 8 == 93184", "constexpr int DBM = 64,", "static_assert(DN_MAIN + DBM * 4 == 43776"] {
        assert!(src.contains(line), "model.cu lacks `{line}`");
    }
    assert!(src.contains("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64"));
    // The three GEMM entries are compiled for at most 128 registers a thread: `down`'s two 256-thread blocks on an SM,
    // `gate_up`'s one of 512.
    let gu = "__global__ void __launch_bounds__(moe_prefill_ns::GU_THREADS, moe_prefill_ns::GU_BLOCKS_PER_SM)\ngemm_moe_gate_up_fp4(";
    assert!(src.contains(gu), "gate_up has no pair launch bound");
    for k in ["gemm_moe_down_fp4", "gemm_moe_down_fp4_ordered"] {
        let entry = format!("__global__ void __launch_bounds__(moe_prefill_ns::THREADS, moe_prefill_ns::BLOCKS_PER_SM)\n{k}(");
        assert!(src.contains(&entry), "{k} has no two-block launch bound");
    }
    // The per-linear prefill GEMMs of the experts have no source and are never generated.
    for k in ["gemm_expert_gate_up", "gemm_expert_down"] {
        assert!(codegen::kernel_body(src, k).is_none(), "{k} has no source");
        assert!(g.kernels.iter().filter(|e| e.entry == k).all(|e| e.status == "planned"), "{k} stays planned");
    }
}

#[test]
fn without_a_grouped_plan_no_grouped_kernel_is_listed() {
    let mut v = raw();
    let ql = v["quantization_config"]["quantized_layers"].as_object_mut().unwrap();
    for (k, e) in ql.iter_mut() {
        if k.ends_with("mlp.experts") {
            *e = json!({"quant_algo": "W4A16_NVFP4", "group_size": 16});
        }
    }
    for p in [plan_at(&v, 16_384, &GB10), plan_at(&raw(), 16_384, &Target { arch: "sm_121", ..GB10 }),
        plan::build(&spec_of(&serde_json::from_str(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap()).unwrap()), &GB10, &plan::PlanOpts { prefill_tokens: 4096, ctx: 4096, verify_rows: vec![], mtp: None })] {
        let g = codegen::generate(&p);
        let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
        for k in MOE_PREFILL_KERNELS {
            assert!(g.kernels.iter().all(|e| e.entry != k), "{}: {k} is listed", p.model.arch);
            assert!(codegen::kernel_body(src, k).is_none(), "{}: {k} has source", p.model.arch);
        }
    }
}

// ---- 5.4: the checked launch, on the host (no GPU, nothing launched) ----

use sparkforge::moe_prefill::{check_launch, needs, Bound, Combine, GroupedLayer, RouteShape, LAYER_ARGS};

const LAYER: &str = "layers.7.mlp.experts";

/// A stand-in for one of a layer's six device buffers: its size and address, and what reading it
/// back returns (`data`, or `bytes` copies of a normal S0E5M3 scale byte).
#[derive(Clone)]
struct Fake {
    bytes: usize,
    addr: u64,
    data: Option<Vec<u8>>,
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// One layer's six buffers at their sizes, 256-byte aligned like a cudaMalloc, with normal scale
/// bytes, unit `weight_scale_2` and gate/up `input_scale` 1.
fn fakes(p: &MoePrefillPlan) -> Vec<Fake> {
    let n = needs(p, 1, Combine::Atomic);
    LAYER_ARGS.iter().enumerate().map(|(i, arg)| {
        let bytes = n.iter().find(|n| n.arg == *arg).unwrap().bytes;
        let data = matches!(*arg, "weight_scale_2" | "input_scale").then(|| f32_bytes(&vec![1.0; bytes / 4]));
        Fake { bytes, addr: 0x7e00_0000_0000 + (i as u64) * (1 << 36), data }
    }).collect()
}

fn layer<'a>(p: &MoePrefillPlan, f: &'a [Fake]) -> anyhow::Result<GroupedLayer<'a, Fake>> {
    GroupedLayer::check(p, LAYER, std::array::from_fn(|i| &f[i]), |b| (b.bytes, b.addr),
        |b| Ok(b.data.clone().unwrap_or_else(|| vec![0x78; b.bytes])))
}

fn layer_refusal(p: &MoePrefillPlan, f: &[Fake]) -> String {
    format!("{:#}", layer(p, f).err().expect("the layer is refused"))
}

/// Every non-layer buffer `needs` lists, at its size, 256-byte aligned like a cudaMalloc.
fn bind_all(p: &MoePrefillPlan, tokens: u32, mode: Combine) -> Vec<Bound> {
    needs(p, tokens, mode).into_iter().filter(|n| !LAYER_ARGS.contains(&n.arg)).enumerate()
        .map(|(i, n)| Bound { arg: n.arg, bytes: n.bytes, addr: 0x7f00_0000_0000 + (i as u64) * (1 << 36) }).collect()
}

fn shape(p: &MoePrefillPlan, tokens: u32) -> RouteShape {
    RouteShape { tokens, k: p.topk, bm: p.bm, experts: p.experts }
}

fn refusal(p: &MoePrefillPlan, tokens: u32, routes: RouteShape, mode: Combine, b: &[Bound]) -> String {
    let f = fakes(p);
    let l = layer(p, &f).unwrap();
    format!("{:#}", check_launch(p, &l, tokens, routes, mode, b).expect_err("the launch is refused"))
}

#[test]
fn a_well_bound_launch_passes_in_both_modes_and_at_a_shorter_chunk() {
    let p = grouped(16_384);
    let f = fakes(&p);
    let l = layer(&p, &f).unwrap();
    assert_eq!((l.name(), l.input_scale()), (LAYER, 1.0));
    for mode in [Combine::Atomic, Combine::Ordered] {
        for t in [16_384, 4_096, 1] {
            check_launch(&p, &l, t, shape(&p, t), mode, &bind_all(&p, t, mode)).unwrap();
        }
    }
    // The weight buffers are one layer's, whatever T: gate_up 512 x 1,280 x 2,560 / 2 bytes.
    let n = needs(&p, 1, Combine::Atomic);
    let gu = n.iter().find(|n| n.arg == "gate_up.weight").unwrap();
    assert_eq!((gu.bytes, gu.exact), (512 * 1280 * 2560 / 2, true));
    // Ordered mode adds the sorted rows and the slot table; atomic binds neither.
    assert!(!n.iter().any(|n| n.arg == "down_rows" || n.arg == "slot_row"));
}

#[test]
fn a_chunk_over_the_plan_is_refused_naming_both_lengths() {
    let p = grouped(16_384);
    let e = refusal(&p, 16_385, shape(&p, 16_385), Combine::Atomic, &bind_all(&p, 16_385, Combine::Atomic));
    assert!(e.contains("16385-token chunk") && e.contains("16384-token grouped plan") && e.contains(LAYER), "{e}");
    let e = refusal(&p, 0, shape(&p, 0), Combine::Atomic, &bind_all(&p, 0, Combine::Atomic));
    assert!(e.contains("at least one token"), "{e}");
}

#[test]
fn a_layer_with_a_non_normal_scale_is_refused_naming_the_layer_and_count() {
    let p = grouped(4096);
    for (i, what) in [(1, "gate_up.scale"), (3, "down.scale")] {
        let mut f = fakes(&p);
        let mut d = vec![0x78u8; f[i].bytes];
        d[100] = 0x33; // the S0E5M3 byte of a subnormal E4M3 scale
        f[i].data = Some(d);
        let e = layer_refusal(&p, &f);
        assert!(e.contains(LAYER) && e.contains(&format!("1 {what} bytes are zero or subnormal")), "{e}");
    }
}

#[test]
fn a_table_built_for_another_t_k_or_bm_is_refused() {
    let p = grouped(16_384);
    let b = bind_all(&p, 8192, Combine::Atomic);
    let good = shape(&p, 8192);
    for (what, s) in [("T", RouteShape { tokens: 8191, ..good }), ("k", RouteShape { k: 8, ..good }), ("BM", RouteShape { bm: 64, ..good }),
                      ("experts", RouteShape { experts: 256, ..good })] {
        let e = refusal(&p, 8192, s, Combine::Atomic, &b);
        assert!(e.contains("the route table was built for") && e.contains("this launch is 8192 tokens, k = 10, BM = 128, 512 experts"), "{what}: {e}");
    }
}

#[test]
fn a_short_missing_wrong_sized_or_misaligned_buffer_is_refused() {
    let p = grouped(16_384);
    let (t, mode) = (16_384, Combine::Ordered);
    let set = |arg: &str, f: &dyn Fn(&mut Bound)| {
        let mut b = bind_all(&p, t, mode);
        f(b.iter_mut().find(|b| b.arg == arg).unwrap());
        refusal(&p, t, shape(&p, t), mode, &b)
    };
    // 163,840 sorted rows of 368 bytes.
    let e = set("inter", &|b| b.bytes -= 1);
    assert!(e.contains("inter holds 60293119 B, short of the 60293120 B 16384 tokens need"), "{e}");
    let e = set("x", &|b| b.addr += 8);
    assert!(e.contains("x at 0x") && e.contains("is not 16-byte aligned"), "{e}");
    let e = set("tiles", &|b| b.bytes = 16 * 1791);
    assert!(e.contains("tiles holds 28656 B, short of the 28672 B"), "{e}");
    // Ordered mode without its sorted-row buffer.
    let b: Vec<Bound> = bind_all(&p, t, mode).into_iter().filter(|b| b.arg != "down_rows").collect();
    let e = refusal(&p, t, shape(&p, t), mode, &b);
    assert!(e.contains("no down_rows buffer is bound"), "{e}");
    // `down` given gate_up's buffer: twice the bytes, so only the layer's exact size catches it;
    // and a misaligned scale buffer.
    let mut f = fakes(&p);
    f[2] = f[0].clone();
    assert!(layer_refusal(&p, &f).contains("down.weight holds 838860800 B; one layer's is 419430400 B"));
    let mut f = fakes(&p);
    f[5].addr += 2;
    assert!(layer_refusal(&p, &f).contains("input_scale at 0x") );
    // An extra `down.weight` in `bound` does not stand in for the layer's own.
    let mut b = bind_all(&p, t, mode);
    b.insert(0, Bound { arg: "down.weight", bytes: 1, addr: 3 });
    let f = fakes(&p);
    check_launch(&p, &layer(&p, &f).unwrap(), t, shape(&p, t), mode, &b).unwrap();
}

// ---- 6.1: route files and chunks ----

use sparkforge::moe_prefill::{parse_routes, read_routes};

fn route_bytes(tokens: u32, k: u32, ids: &[i32], weights: &[f32]) -> Vec<u8> {
    let mut b = vec![];
    b.extend(tokens.to_le_bytes());
    b.extend(k.to_le_bytes());
    ids.iter().for_each(|i| b.extend(i.to_le_bytes()));
    weights.iter().for_each(|w| b.extend(w.to_le_bytes()));
    b
}

#[test]
fn a_route_file_round_trips_and_chunks_repeat_its_first_tokens() {
    // 3 tokens of 2 experts.
    let ids = [5, 1, 0, 7, 2, 3];
    let w = [0.5f32, 0.25, 0.75, 0.125, 1.0, 0.0625];
    let r = parse_routes(&route_bytes(3, 2, &ids, &w), 8).unwrap();
    assert_eq!((r.tokens, r.k, r.ids.as_slice(), r.weights.as_slice()), (3, 2, &ids[..], &w[..]));
    let (ci, cw, repeated) = r.chunk(5);
    assert_eq!(ci, [5, 1, 0, 7, 2, 3, 5, 1, 0, 7]);
    assert_eq!((cw[6], cw[9], repeated), (0.5, 0.125, 2));
    let (ci, _, repeated) = r.chunk(2);
    assert_eq!((ci, repeated), (vec![5, 1, 0, 7], 0));
}

#[test]
fn a_short_long_or_out_of_range_route_file_names_the_file_and_first_bad_token() {
    let ids: Vec<i32> = (0..8).collect();
    let w = vec![0.1f32; 8];
    let good = route_bytes(4, 2, &ids, &w);
    // Cut in the ids: token 2 (ids 4, 5) is the first incomplete one.
    let e = format!("{:#}", parse_routes(&good[..8 + 4 * 5], 8).unwrap_err());
    assert!(e.contains("token 2's ids are cut off"), "{e}");
    // Cut in the weights: token 3.
    let e = format!("{:#}", parse_routes(&good[..good.len() - 4], 8).unwrap_err());
    assert!(e.contains("token 3's weights are cut off"), "{e}");
    let mut long = good.clone();
    long.push(0);
    assert!(format!("{:#}", parse_routes(&long, 8).unwrap_err()).contains("1 more than that"));
    // Id 7 at token 3, slot 1 is out of range for 7 experts.
    let e = format!("{:#}", parse_routes(&good, 7).unwrap_err());
    assert!(e.contains("token 3, slot 1: expert id 7 is not in 0..7"), "{e}");
    // The file name is in the error.
    // A fresh private directory this test alone created and removes (SHA-1334).
    let dir = common::dir("sha759-routes");
    let path = dir.join("l00.bin");
    std::fs::write(&path, &good[..good.len() - 4]).unwrap();
    let e = format!("{:#}", read_routes(&path, 8).unwrap_err());
    assert!(e.contains("l00.bin") && e.contains("token 3"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

// ---- 6.2: the random inputs and the intermediate comparison ----

use sparkforge::moe_prefill::{code_bounds, intermediate_excess, Synthetic, DOWN_SCALE_SPREAD};

fn small_synthetic() -> (Synthetic, Vec<u16>) {
    let (h, i) = (256, 128);
    let mut rng = sparkforge::reference::Rng(0x5eed);
    let sample = rng.bf16(32 * h);
    (Synthetic::generate(8, h, i, &sample, 7).unwrap(), sample)
}

#[test]
fn random_inputs_span_the_down_scales_and_every_normal_exponent() {
    let (s, _) = small_synthetic();
    let dn: Vec<f32> = (0..s.experts).map(|e| s.input_scale[e * 3 + 2]).collect();
    let (lo, hi) = dn.iter().fold((f32::MAX, 0f32), |(a, b), &v| (a.min(v), b.max(v)));
    assert!(f64::from(hi / lo) >= 743.0 && f64::from(hi / lo) <= DOWN_SCALE_SPREAD * 1.0001, "{}", hi / lo);
    // Gate and up share one input scale across the layer, as the checkpoint does.
    assert!((0..s.experts).all(|e| s.input_scale[e * 3] == s.input_scale[0] && s.input_scale[e * 3 + 1] == s.input_scale[0]));
    for scales in [&s.gu_scales, &s.dn_scales] {
        for exp in 1..=15u8 {
            assert!(scales.iter().any(|&b| b >> 3 == exp && b != 0x7f), "exponent field {exp}");
        }
        assert!(scales.iter().all(|&b| (1..=15).contains(&(b >> 3)) && b != 0x7f), "every scale byte is normal E4M3");
    }
    let (packed, nonnormal) = s.packed().unwrap();
    assert_eq!(nonnormal, 0);
    // The packed weights hold the same bytes, rearranged.
    let mut back = vec![0u8; 2 * 128 * 256 / 2];
    sparkforge::repack::unpack_fp4(&packed[0][..back.len()], 2 * 128, 256, &mut back).unwrap();
    assert_eq!(back, s.gu_codes[..back.len()]);
}

#[test]
fn a_host_quantized_intermediate_is_within_half_a_step_and_a_wrong_scale_is_not() {
    let (s, sample) = small_synthetic();
    let (h, i) = (s.hidden, s.inter);
    let q = quantize_rows(&sample[..h], h, fp4::global_scale(s.input_scale[0]));
    let cols: Vec<usize> = (0..i).collect();
    let r = s.bank().gate_up(&q, 3, &cols).unwrap();
    let isd = s.input_scale[3 * 3 + 2];
    let stored = quantize_rows_f32(&r.iter().map(|&v| v as f32).collect::<Vec<_>>(), i, fp4::global_scale(isd));
    assert_eq!(intermediate_excess(&stored, i, isd, &cols, &r), 0.0);
    // The same codes read with another expert's down scale (as if the epilogue used the wrong
    // one) are off by more than half a step.
    let other = s.input_scale[2];
    assert_ne!(other, isd);
    let amax = r.iter().fold(0f64, |a, &v| a.max(v.abs()));
    assert!(intermediate_excess(&stored, i, other, &cols, &r) / amax > 1.0 / 64.0);
    assert_eq!((code_bounds(0x0), code_bounds(0x3), code_bounds(0x4), code_bounds(0x6)), ((-0.25, 0.25), (1.25, 1.75), (1.75, 2.5), (3.5, 5.0)));
    assert_eq!((code_bounds(0x7), code_bounds(0xe), code_bounds(0x8)), ((5.0, f64::INFINITY), (-5.0, -3.5), (-0.25, 0.25)));
}

#[test]
fn a_saturated_block_compares_against_its_range_and_a_wrongly_saturated_one_fails() {
    use sparkforge::moe_prefill::{intermediate_excess_counted, E4M3_MAX};
    let i = 16;
    let cols: Vec<usize> = (0..i).collect();
    // One block whose amax is 4x past what scale 448 holds at input_scale 1: the quantizer
    // saturates the scale to 448 and the largest values to code 6.
    let refs: Vec<f64> = (0..i).map(|c| if c == 0 { 4.0 * 6.0 * 448.0 } else { 100.0 * c as f64 }).collect();
    let stored = quantize_rows_f32(&refs.iter().map(|&v| v as f32).collect::<Vec<_>>(), i, 1.0);
    let (_, scales) = unpermute_rows(&stored, i);
    assert_eq!(scales[0], E4M3_MAX);
    let (excess, saturated) = intermediate_excess_counted(&stored, i, 1.0, &cols, &refs);
    assert_eq!((excess, saturated), (0.0, 1));
    // A block of small values stored with scale 448 (codes all 0) is not saved by the bound.
    let small: Vec<f64> = (0..i).map(|c| 1.0 + c as f64).collect();
    let mut wrong = quantize_rows_f32(&small.iter().map(|&v| v as f32).collect::<Vec<_>>(), i, 1.0);
    wrong[..8].fill(0);
    wrong[8] = E4M3_MAX;
    let (excess, saturated) = intermediate_excess_counted(&wrong, i, 1.0, &cols, &small);
    assert!(excess >= 15.0 && saturated == 0, "{excess} {saturated}");
}

#[test]
fn the_16k_chunk_of_a_14568_token_prefill_repeats_1816_and_skips_name_the_flag() {
    // The probes prefill's length, k = 10: the 16K chunk is all of it, then its first 1,816 tokens.
    let (t, k) = (14_568u32, 10usize);
    let ids: Vec<i32> = (0..t as usize * k).map(|n| (n % 512) as i32).collect();
    let w: Vec<f32> = (0..t as usize * k).map(|n| n as f32).collect();
    let r = parse_routes(&route_bytes(t, k as u32, &ids, &w), 512).unwrap();
    let (ci, cw, repeated) = r.chunk(16_384);
    assert_eq!((repeated, ci.len(), cw[14_568 * k], cw[16_383 * k]), (1816, 16_384 * k, 0.0, (1815 * k) as f32));
    assert_eq!(&ci[..k], &ci[14_568 * k..14_569 * k]);
    let (_, _, repeated) = r.chunk(4096);
    assert_eq!(repeated, 0);
    assert!(sparkforge::moe_prefill::SKIP_NO_ROUTES.contains("--moe-routes"));
}

// ---- 7.1: the bench arithmetic ----

#[test]
fn the_bench_floor_flops_and_copies_follow_the_routed_rows_and_touched_experts() {
    use sparkforge::moe_prefill::{bench_copies, down_flops, expert_bytes, gate_up_flops, weight_floor_ms, FP4_MMA_PEAK_TFLOPS, MEASURED_DRAM_GBS};
    // Flash Next: 1,280 x 2,560 + 2,560 x 640 weights at 9/16 byte.
    assert_eq!(expert_bytes(2560, 640), 2_764_800);
    // All 512 experts touched: 1.4156 GB at 262.6 GB/s.
    let floor = weight_floor_ms(512, 2560, 640);
    assert!((floor - 512.0 * 2_764_800.0 / 262.6e6).abs() < 1e-9 && (5.38..5.40).contains(&floor), "{floor}");
    // A 16K chunk's 163,840 routed rows: 1.07 TFLOP in gate_up (2.16 ms at peak), half that in down.
    assert_eq!(gate_up_flops(163_840, 2560, 640), 2.0 * 163_840.0 * 1280.0 * 2560.0);
    assert_eq!(down_flops(163_840, 2560, 640) * 2.0, gate_up_flops(163_840, 2560, 640));
    assert!((gate_up_flops(163_840, 2560, 640) / (FP4_MMA_PEAK_TFLOPS * 1e12) * 1e3 - 2.156).abs() < 1e-3);
    // Copies: one when the touched experts are 3 x L2 or more; else enough that 3 x L2 bytes pass
    // between two reads of a copy.
    let l2 = 24 << 20;
    assert_eq!(bench_copies(512 * 2_764_800, l2), 1);
    assert_eq!(bench_copies(3 * l2, l2), 1);
    assert_eq!(bench_copies(10 * 2_764_800, l2), 3);
    assert_eq!(MEASURED_DRAM_GBS, 262.6);
    // Touched experts come from the table's tiles, once per expert however many tiles it has.
    let t = RouteTable::build(&[3, 3, 3, 5], &[1.0; 4], 4, 1, 8, 2).unwrap();
    assert_eq!((t.tiles.len(), t.touched()), (3, 2));
}

// ---- PR #155 review cycle 1 ----

#[test]
fn an_engine_built_for_one_chunk_size_is_refused_with_another_sizes_plan() {
    use sparkforge::moe_prefill::check_compiled;
    // 4,096 and 8,192 tokens both tile at BM 64 but group 5 and 4 N-tiles: the kernel names and model shapes
    // match, and the 4,096-token kernels, launched for 5 groups, would address 2,560..3,199 of 2,560 columns.
    let (p4, p8) = (grouped(4096), grouped(8192));
    assert_eq!((p4.bm, p8.bm, p4.down_group, p8.down_group), (64, 64, 5, 4));
    let src4 = &codegen::generate(&plan_at(&raw(), 4096, &GB10)).files[0].1;
    check_compiled(src4, &p4).unwrap();
    let e = format!("{:#}", check_compiled(src4, &p8).unwrap_err());
    assert!(e.contains("not generated for this plan (8192 tokens, BM = 64, N group 4)"), "{e}");
}

/// A valid 3-token, k = 2 table over 4 experts at BM 2.
fn small_table() -> RouteTable {
    RouteTable::build(&[0, 1, 1, 2, 0, 1], &[0.5; 6], 3, 2, 4, 2).unwrap()
}

#[test]
fn a_route_table_with_an_index_outside_its_buffers_fails_validation() {
    small_table().validate().unwrap();
    let bad = |f: &dyn Fn(&mut RouteTable)| {
        let mut t = small_table();
        f(&mut t);
        format!("{:#}", t.validate().unwrap_err())
    };
    // The review's case: a row's token past the chunk, which gate_up gathers and down adds into.
    let e = bad(&|t| t.row_token[0] = 3);
    assert!(e.contains("row 0's token 3 is not below 3"), "{e}");
    let e = bad(&|t| t.slot_row[1] = 6);
    assert!(e.contains("token 0, slot 1: row 6 is not below 6"), "{e}");
    let e = bad(&|t| t.slot_row[1] = t.slot_row[0]);
    assert!(e.contains("is another slot's too"), "{e}");
    let e = bad(&|t| t.tiles[0][0] = 4);
    assert!(e.contains("M-tile 0: expert 4 is not below 4"), "{e}");
    let e = bad(&|t| t.tiles[0][2] = 0);
    assert!(e.contains("M-tile 0: 0 rows, not 1..=2"), "{e}");
    let e = bad(&|t| t.tiles[1][1] += 1);
    assert!(e.contains("M-tile 1 starts at row"), "{e}");
    let e = bad(&|t| { t.tiles.pop(); });
    assert!(e.contains("the M-tiles cover 5 rows of 6"), "{e}");
    let e = bad(&|t| t.row_weight[2] = f32::NAN);
    assert!(e.contains("row 2's routing weight NaN is not finite"), "{e}");
    let e = bad(&|t| { t.row_token.pop(); });
    assert!(e.contains("5 row tokens, 6 row weights and 6 slot rows for 6 routed rows"), "{e}");
}

#[test]
fn a_layer_whose_experts_have_different_gate_or_up_input_scales_is_refused() {
    use sparkforge::moe_prefill::layer_input_scale;
    // The review's case: expert 0's gate and up at 0.001, expert 1's at 0.01; down scales differ
    // per expert and are allowed to.
    let mut v = vec![0.001f32, 0.001, 0.5, 0.01, 0.01, 0.7];
    let e = format!("{:#}", layer_input_scale(&v).unwrap_err());
    assert!(e.contains("expert 1 gate input_scale is 1e-2, but expert 0 gate's is 1e-3"), "{e}");
    v[3] = 0.001;
    let e = format!("{:#}", layer_input_scale(&v).unwrap_err());
    assert!(e.contains("expert 1 up input_scale"), "{e}");
    v[4] = 0.001;
    assert_eq!(layer_input_scale(&v).unwrap(), 0.001);
    v[5] = 0.0;
    assert!(format!("{:#}", layer_input_scale(&v).unwrap_err()).contains("expert 1 down input_scale is 0, not finite and positive"));
    // A layer whose buffers hold those scales is refused, naming it and the mismatch.
    let p = grouped(4096);
    let mut f = fakes(&p);
    let mut is = vec![0.001f32; 512 * 3];
    is[3] = 0.01;
    is[4] = 0.01;
    f[5].data = Some(f32_bytes(&is));
    let e = layer_refusal(&p, &f);
    assert!(e.contains(LAYER) && e.contains("one gate/up scale per layer"), "{e}");
}

#[test]
fn the_atomic_bf16_combine_loses_aligned_contributions_under_half_a_step() {
    use sparkforge::reference::{bf2f, f2bf};
    // The review's case: an accumulator at 1.0 and ten slots of 0.1 x 36/1024 each. Every bf16x2
    // atomic rounds 1.0 + 0.0035 back to 1.0 (half a BF16 step above 1.0 is 2^-8), whatever the
    // order, where the ordered path adds in f32 and rounds once.
    let c = 0.1f32 * 36.0 / 1024.0;
    let atomic = (0..10).fold(f2bf(1.0), |a, _| f2bf(bf2f(a) + bf2f(f2bf(c))));
    let ordered = f2bf((0..10).fold(1.0f32, |a, _| a + c));
    assert_eq!((bf2f(atomic), bf2f(ordered)), (1.0, 1.03125));
    // So the atomic path's error is bounded by k half-steps of the accumulator, not by 1/64 of
    // the largest value: 10 x 2^-8 here, 3.9% of 1.0 (kernel-codegen "atomic combine precision").
    let want = 1.0 + 10.0 * f64::from(c);
    assert!((want - 1.0) / want > 1.0 / 64.0 && want - 1.0 <= 10.0 * 2f64.powi(-8));
}

#[test]
fn a_block_scale_two_e4m3_codes_from_the_reference_fails_at_an_exponent_boundary() {
    use sparkforge::moe_prefill::{scale_code, scale_within_one_code};
    // The review's case: a block of [12, 0, ...] at input scale 1 wants scale 2.0 (0x40). 1.875
    // (0x3f) is the next code down; 1.75 (0x3e) is two, but within 1/8 of 2.0.
    assert_eq!(scale_code(2.0), 0x40);
    assert!(scale_within_one_code(0x3f, 2.0) && scale_within_one_code(0x41, 2.0));
    assert!(!scale_within_one_code(0x3e, 2.0));
    // Saturation and the subnormal range are one code apart too.
    assert_eq!((scale_code(448.0), scale_code(1e6), scale_code(0.0)), (0x7e, 0x7e, 0x00));
    assert!(scale_within_one_code(0x7e, 1e6) && !scale_within_one_code(0x7c, 1e6));
    assert_eq!(scale_code(3.0 * 2f64.powi(-9)), 0x03);
    assert!(scale_within_one_code(0x02, 3.0 * 2f64.powi(-9)) && !scale_within_one_code(0x05, 3.0 * 2f64.powi(-9)));
    // Through the row check: scale 1.75 with code 6 (10.5) passes the value check alone, but the
    // whole-row scale check fails it; 1.875 with code 6 (11.25) passes both.
    let i = 16;
    let cols: Vec<usize> = (0..i).collect();
    let mut refs = vec![0.0f64; i];
    refs[0] = 12.0;
    let row = |scale: u8| {
        let mut r = quantize_rows_f32(&[0.0; 16], i, 1.0);
        r[0] = 0x07;
        r[8] = scale;
        r
    };
    assert_eq!(sparkforge::moe_prefill::intermediate_excess(&row(0x3e), i, 1.0, &cols[..1], &refs[..1]), 0.0);
    assert_eq!(sparkforge::moe_prefill::intermediate_excess(&row(0x3e), i, 1.0, &cols, &refs), f64::INFINITY);
    assert_eq!(sparkforge::moe_prefill::intermediate_excess(&row(0x3f), i, 1.0, &cols, &refs), 0.0);
}

#[test]
fn a_route_header_whose_length_overflows_is_an_error_not_a_panic() {
    // The review's case: 2^31 tokens of 2^30 slots in an 8-byte file.
    let mut b = (1u32 << 31).to_le_bytes().to_vec();
    b.extend((1u32 << 30).to_le_bytes());
    let e = format!("{:#}", parse_routes(&b, 512).unwrap_err());
    assert!(e.contains("2147483648 tokens of 1073741824") && (e.contains("address range") || e.contains("short of")), "{e}");
}

// ---- PR #155 review cycle 2 ----

#[test]
fn a_token_with_a_repeated_expert_is_refused_before_any_bench_allocation() {
    // The review's case: one token, ten slots, expert 0 in each.
    let e = format!("{:#}", RouteTable::build(&[0; 10], &[0.1; 10], 1, 10, 512, 64).unwrap_err());
    assert!(e.contains("token 0: expert id 0 is in slots 0 and 1; top-k picks distinct experts"), "{e}");
    // Ten distinct experts are fine, and validate passes them.
    let ids: Vec<i32> = (0..10).collect();
    RouteTable::build(&ids, &[0.1; 10], 1, 10, 512, 64).unwrap().validate().unwrap();
    // A table edited after build so one token's two slots land in one expert's tile fails validate.
    let mut t = small_table();
    t.tiles = vec![[0, 0, 2], [0, 2, 2], [2, 4, 2]];
    let e = format!("{:#}", t.validate().unwrap_err());
    assert!(e.contains("top-k picks distinct experts"), "{e}");
}

#[test]
fn a_code_rounded_up_across_the_narrow_side_of_its_range_fails() {
    // The review's case: [6, 3.25, 0, ...] at scale 1 stores 6 and 3 (code 5); storing 4 (code 6)
    // for 3.25 is wrong, since 4's range starts at 3.5, though 3.25 is within 4's wider half gap of 1.
    let i = 16;
    let cols: Vec<usize> = (0..i).collect();
    let mut refs = vec![0.0f64; i];
    refs[0] = 6.0;
    refs[1] = 3.25;
    let good = quantize_rows_f32(&refs.iter().map(|&v| v as f32).collect::<Vec<_>>(), i, 1.0);
    let (codes, scales) = unpermute_rows(&good, i);
    assert_eq!((codes[0], scales[0]), (0x57, 0x38));
    assert_eq!(intermediate_excess(&good, i, 1.0, &cols, &refs), 0.0);
    let mut bad = good.clone();
    bad[0] = 0x67;
    let excess = intermediate_excess(&bad, i, 1.0, &cols, &refs);
    assert_eq!(excess, 0.25);
    assert!(excess / 6.0 > 1.0 / 64.0);
}

#[test]
fn the_grouped_plan_stops_at_cudas_grid_height() {
    // BM 128, 512 experts, k = 10: floor(10 T / 128) + 512 M-tiles. 832,307 tokens is 65,535;
    // one more is 65,536.
    let last = grouped(832_307);
    assert_eq!((last.bm, last.max_tiles), (128, 65_535));
    let p = plan_at(&raw(), 832_308, &GB10);
    assert!(p.moe_prefill.is_none());
    assert!(note_with(&p, "needs 65536 M-tiles, over CUDA's grid height of 65535").is_some(), "{:#?}", p.notes);
    // The review's 1,048,576-token chunk is refused the same way.
    assert!(plan_at(&raw(), 1 << 20, &GB10).moe_prefill.is_none());
}

#[test]
fn a_layer_checked_once_cannot_vouch_for_another_layers_buffers() {
    // The review's case (fp:89ad6048b83f): layer A has uniform scales, layer B has expert 1's gate
    // and up at 0.01 against expert 0's 0.001, with buffers of the same sizes. Every fact a launch
    // relies on comes from the buffers the layer holds, so B is refused however A was checked, and
    // A's weights with B's input_scale are refused too.
    let p = grouped(4096);
    let a = fakes(&p);
    layer(&p, &a).unwrap();
    let mut b = fakes(&p);
    let mut is = vec![0.001f32; 512 * 3];
    is[3] = 0.01;
    is[4] = 0.01;
    b[5].data = Some(f32_bytes(&is));
    assert!(layer_refusal(&p, &b).contains("expert 1 gate input_scale is 1e-2, but expert 0 gate's is 1e-3"));
    let mut mixed = a.clone();
    mixed[5] = b[5].clone();
    assert!(layer_refusal(&p, &mixed).contains("expert 1 gate input_scale"));
    // A layer checked for one model's shapes is refused by another plan.
    let other = plan_at(&{ let mut v = raw(); v["text_config"]["moe_intermediate_size"] = json!(512); v }, 4096, &GB10).moe_prefill.unwrap();
    let e = format!("{:#}", check_launch(&other, &layer(&p, &a).unwrap(), 4096, shape(&other, 4096), Combine::Atomic, &bind_all(&other, 4096, Combine::Atomic)).unwrap_err());
    assert!(e.contains("checked for 512 experts of 2560 x 640, but the plan is 512 experts of 2560 x 512"), "{e}");
    // weight_scale_2 must be finite and positive.
    let mut f = fakes(&p);
    let mut ws = vec![1.0f32; 512 * 3];
    ws[7] = f32::NAN;
    f[4].data = Some(f32_bytes(&ws));
    assert!(layer_refusal(&p, &f).contains("expert 2 up weight_scale_2 is NaN"));
}

// ---- PR #156 (archive) review cycle 1: spec statements the code already enforced ----

#[test]
fn a_route_table_built_for_another_expert_count_is_refused_at_launch() {
    use sparkforge::moe_prefill::RouteTable;
    // The review's case: a table for 1,024 experts that uses expert 512, on a 512-expert plan.
    let ids: Vec<i32> = (503..513).collect();
    let t = RouteTable::build(&ids, &[0.1; 10], 1, 10, 1024, 64).unwrap();
    t.validate().unwrap();
    let e = format!("{:#}", t.check_for(&grouped(4_096), 1).unwrap_err());
    assert!(e.contains("1024 experts") && e.contains("512 experts"), "{e}");
}

#[test]
fn a_route_table_with_more_tiles_than_the_plan_bound_fails_validation() {
    use sparkforge::moe_prefill::{max_tiles, RouteTable};
    // The review's case: 4,096 tokens on the same ten experts, each expert's 4,096 rows split into
    // 128 tiles of 32 rows (legal sizes at BM 64): 1,280 tiles against a bound of 1,152.
    let ids: Vec<i32> = (0..4_096).flat_map(|_| 0..10).collect();
    let mut t = RouteTable::build(&ids, &vec![0.1; ids.len()], 4_096, 10, 512, 64).unwrap();
    t.validate().unwrap();
    t.tiles = t.tiles.iter().flat_map(|&[e, first, n]| [[e, first, n / 2], [e, first + n / 2, n - n / 2]]).collect();
    assert_eq!((t.tiles.len(), max_tiles(4_096, 10, 512, 64)), (1_280, 1_152));
    let e = format!("{:#}", t.validate().unwrap_err());
    assert!(e.contains("1280 M-tiles exceed the grid bound 1152"), "{e}");
}

#[test]
fn the_down_group_is_one_tile_when_even_one_tile_is_over_a_third_of_the_l2() {
    // One 128-column tile's BF16 slice is T x 256 B; a third of GB10's 24 MiB L2 is 8,388,608 B.
    // 32,768 tokens fit it exactly; 32,769 do not, and the plan still runs one tile per group.
    assert_eq!(32_768 * 256, 8_388_608);
    assert_eq!(grouped(32_768).down_group, 1);
    assert_eq!(grouped(32_769).down_group, 1);
}

// ---- PR #156 (archive) review cycle 2 ----

#[test]
fn the_atomic_error_bound_counts_half_steps_at_each_intermediate_sum() {
    use sparkforge::reference::{bf2f, f2bf};
    // The review's case: 1.0, then +255, eight +1, -255. 257 rounds to even at 256, where a BF16
    // step is 2, so every +1 is lost.
    let adds = [255.0f32].into_iter().chain([1.0; 8]).chain([-255.0]).collect::<Vec<_>>();
    let mut a = f2bf(1.0);
    let mut bound = 0.0f64;
    for &c in &adds {
        a = f2bf(bf2f(a) + c);
        let r = f64::from(bf2f(a)).abs();
        // Half a BF16 step at the add's result: 2^(exponent - 8).
        bound += if r == 0.0 { 0.0 } else { 2f64.powi(r.log2().floor() as i32 - 8) };
    }
    let exact = 1.0 + adds.iter().map(|&c| f64::from(c)).sum::<f64>();
    let err = (exact - f64::from(bf2f(a))).abs();
    assert_eq!((bf2f(a), exact, err), (1.0, 9.0, 8.0));
    // 256 after each of the first nine adds (half a step there is 1), then 1.0.
    assert_eq!(bound, 9.0 + 2f64.powi(-8));
    assert!(err <= bound);
    // The bound at the start or the end alone misses it.
    assert!(err > 10.0 * 2f64.powi(-8) && err > 10.0 * 2f64.powi(3 - 8));
}

/// The atomic mode's adds in one order: each row rounds to BF16, then the running sum does.
fn atomic_adds(seed: u16, rows: impl Iterator<Item = f32>) -> u16 {
    use sparkforge::reference::{bf2f, f2bf};
    rows.fold(seed, |a, r| f2bf(bf2f(a) + bf2f(f2bf(r))))
}

#[test]
fn the_seed_6_value_over_a_64th_is_an_order_of_the_adds_and_inside_their_bound() {
    use sparkforge::moe_prefill::atomic_steps;
    use sparkforge::reference::{bf2f, f2bf};
    // Token 4055, column 2389 of `verify --seed 6` on spark-5 at a1235d4: the accumulator's preset and
    // the ten routed rows, in slot order.
    let rows = [26.989838f32, -8.316544, 0.43382087, -0.24622078, 1.5282162, -0.92957574, -4.0738153, 0.5225305, 0.17623848, -0.69489866];
    let seed = f2bf(-0.72265625);
    let ordered = f2bf(bf2f(seed) + rows.iter().sum::<f32>());
    let atomic = atomic_adds(seed, [0, 2, 1, 3, 4, 5, 7, 8, 9, 6].iter().map(|&i| rows[i]));
    assert_eq!((bf2f(ordered), bf2f(atomic)), (14.6875, 14.4375), "both as the GPU left them");
    // Over 1/64 of 15.875, the largest output the check sampled, though every add is right.
    assert!(0.25 / 15.875 > 1.0 / 64.0);
    let by_row: Vec<&[f32]> = rows.iter().map(std::slice::from_ref).collect();
    let share = |a: u16| atomic_steps(&[seed], &[ordered], &[a], &by_row);
    assert!((share(atomic) - 0.178).abs() < 1e-3, "{}", share(atomic));
    // A lost add of 1.53 or more is outside the bound even in one column. A smaller one is not, so the
    // check reads every column (`atomic_worst`).
    for lost in [0, 1, 4, 6] {
        let a = atomic_adds(seed, (0..10).filter(|&i| i != lost).map(|i| rows[i]));
        assert!(share(a) > 1.0, "without row {lost}: {}", share(a));
    }
}

#[test]
fn the_atomic_check_covers_every_token_and_column_and_names_the_worst_token() {
    use sparkforge::moe_prefill::{atomic_worst, RouteTable};
    use sparkforge::reference::{bf2f, f2bf, Rng};
    let (t, k, ne, h) = (6usize, 10usize, 16u32, 64usize);
    // Token t takes experts t..t + 10, so sorted rows interleave the tokens.
    let ids: Vec<i32> = (0..t * k).map(|i| (i / k + i % k) as i32).collect();
    let table = RouteTable::build(&ids, &vec![0.1; t * k], t as u32, k as u32, ne, 64).unwrap();
    let mut rng = Rng(7);
    let rows: Vec<f32> = (0..table.rows() * h).map(|_| 4.0 * rng.unif()).collect();
    let seed: Vec<u16> = (0..t * h).map(|_| f2bf(rng.unif())).collect();
    let add = |tok: usize, c: usize, s: usize| rows[table.slot_row[tok * k + s] as usize * h + c];
    let ordered: Vec<u16> = (0..t * h).map(|i| f2bf(bf2f(seed[i]) + (0..k).map(|s| add(i / h, i % h, s)).sum::<f32>())).collect();
    // The adds land last slot first; `lost` leaves out one (token, slot).
    let atomic = |lost: Option<(usize, usize)>| -> Vec<u16> {
        (0..t * h).map(|i| atomic_adds(seed[i], (0..k).rev().filter(|&s| lost != Some((i / h, s))).map(|s| add(i / h, i % h, s)))).collect()
    };
    let right = atomic(None);
    assert_ne!(right, ordered, "the orders round differently somewhere");
    let (worst, _) = atomic_worst(&table, h, &seed, &ordered, &right, &rows).unwrap();
    assert!(worst > 0.0 && worst <= 1.0, "{worst}");
    for tok in 0..t {
        for s in 0..k {
            let (worst, at) = atomic_worst(&table, h, &seed, &ordered, &atomic(Some((tok, s))), &rows).unwrap();
            assert!(worst > 1.0 && at == tok, "token {tok} without slot {s}: {worst} at token {at}");
        }
    }
    // A row the ordered run never wrote (the check's NaN sentinel) bounds nothing.
    let mut unwritten = rows.clone();
    unwritten[table.slot_row[3 * k + 2] as usize * h..][..h].fill(f32::NAN);
    assert_eq!(atomic_worst(&table, h, &seed, &ordered, &right, &unwritten).unwrap(), (f64::INFINITY, 3));
    assert!(atomic_worst(&table, h, &seed, &ordered[1..], &right, &rows).is_err());
    assert!(atomic_worst(&table, h, &seed, &ordered, &right, &rows[h..]).is_err());
}

// ---- SHA-1316: grouped NVFP4 prefill hardening (codex-review follow-ups from PRs #155 and #156) ----

/// fp:6620304c087c: only 0x48..=0xbe come from a normal E4M3 scale; 0xbf would become E4M3's NaN.
#[test]
fn only_s0e5m3_bytes_of_normal_e4m3_scales_count_as_normal() {
    use sparkforge::repack::s0e5m3_is_normal;
    for b in 0..=255u8 {
        assert_eq!(s0e5m3_is_normal(b), (0x48..=0xbe).contains(&b), "{b:#04x}");
    }
    let p = grouped(4096);
    for (i, what) in [(1, "gate_up.scale"), (3, "down.scale")] {
        for bad in [0xbfu8, 0xff] {
            let mut f = fakes(&p);
            let mut d = vec![0x78u8; f[i].bytes];
            d[7] = bad;
            f[i].data = Some(d);
            let e = layer_refusal(&p, &f);
            assert!(e.contains(LAYER) && e.contains(&format!("1 {what} bytes are")), "{bad:#04x}: {e}");
        }
    }
}

/// fp:5c9bf3497da3: a token naming one expert twice, or a routing weight that is not finite,
/// fails when the file is parsed, before any expert weights are generated, wherever it is.
#[test]
fn a_route_file_with_a_repeated_expert_or_a_non_finite_weight_is_refused_when_parsed() {
    let (tokens, k) = (5000u32, 2u32);
    let ids: Vec<i32> = (0..tokens as usize * 2).map(|i| (i % 8) as i32).collect();
    let w = vec![0.5f32; ids.len()];
    parse_routes(&route_bytes(tokens, k, &ids, &w), 8).unwrap();
    // Token 0, the first chunk's first token, and token 4,500, past a 4,096-token chunk.
    for t in [0usize, 4500] {
        let mut bad = ids.clone();
        bad[2 * t + 1] = bad[2 * t];
        let e = format!("{:#}", parse_routes(&route_bytes(tokens, k, &bad, &w), 8).unwrap_err());
        assert!(e.contains(&format!("token {t}: expert id {} is in slots 0 and 1", bad[2 * t])), "{e}");
    }
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad = w.clone();
        bad[2 * 4500 + 1] = v;
        let e = format!("{:#}", parse_routes(&route_bytes(tokens, k, &ids, &bad), 8).unwrap_err());
        assert!(e.contains("token 4500, slot 1: routing weight") && e.contains("is not finite"), "{e}");
    }
}

/// fp:fa216e44fe37: a chunk of T tokens is the file's first T tokens, its first tokens repeated
/// after its last until there are T, whatever the file's length.
#[test]
fn chunks_of_a_route_file_shorter_or_longer_than_the_chunk_are_defined() {
    let k = 1u32;
    let file = |tokens: u32| {
        let ids: Vec<i32> = (0..tokens as i32).map(|t| t % 512).collect();
        parse_routes(&route_bytes(tokens, k, &ids, &vec![1.0; tokens as usize]), 512).unwrap()
    };
    // 4,095 tokens: the 4K chunk is all of them and token 0 again.
    let (ids, _, repeated) = file(4095).chunk(4096);
    assert_eq!((ids.len(), ids[4094], ids[4095], repeated), (4096, 4094 % 512, 0, 1));
    // 16,385 tokens: the 16K chunk is the first 16,384, as the 4K chunk is the first 4,096.
    let r = file(16_385);
    let (ids, _, repeated) = r.chunk(16_384);
    assert_eq!((ids.len(), ids[16_383], repeated), (16_384, 16_383 % 512, 0));
    assert_eq!(r.chunk(4096).0, ids[..4096]);
}

/// fp:fec323f76ad2: a block of scale byte 0 holds only zero codes, and its references must be ones
/// the quantizer rounds to scale 0.
#[test]
fn a_block_of_scale_zero_is_held_to_the_quantizers_underflow_rule() {
    use sparkforge::moe_prefill::{intermediate_excess, SCALE_UNDERFLOW};
    let i = 16;
    let cols: Vec<usize> = (0..i).collect();
    let row = |code: u8| {
        let mut r = quantize_rows_f32(&[0.0; 16], i, 1.0);
        r[0] = code;
        r[8] = 0x00;
        r
    };
    let refs = |v: f64| {
        let mut r = vec![0.0f64; i];
        r[0] = v;
        r
    };
    // The review's cases at input scale 1: [0.012, 0, ...] stored with code 7 fails, and the
    // correctly underflowed [0.003, 0, ...] with zero codes passes.
    assert_eq!(intermediate_excess(&row(0x07), i, 1.0, &cols, &refs(0.012)), f64::INFINITY);
    assert_eq!(intermediate_excess(&row(0x07), i, 1.0, &cols[..1], &refs(0.012)[..1]), f64::INFINITY);
    assert_eq!(intermediate_excess(&row(0x00), i, 1.0, &cols, &refs(0.003)), 0.0);
    assert_eq!(intermediate_excess(&row(0x00), i, 1.0, &cols[..1], &refs(0.003)[..1]), 0.0);
    // fp:5bc270d33879: code 7 in column 1 fails although only column 0, a zero, is sampled.
    assert_eq!(intermediate_excess(&row(0x70), i, 1.0, &cols[..1], &refs(0.0)[..1]), f64::INFINITY);
    // The quantizer itself gives [0.003, 0, ...] scale 0 and zero codes.
    assert_eq!(quantize_rows_f32(&refs(0.003).iter().map(|&v| v as f32).collect::<Vec<_>>(), i, 1.0), row(0x00));
    // A value past the underflow limit, stored as zero, is that far outside.
    let limit = 6.0 * SCALE_UNDERFLOW;
    assert_eq!(intermediate_excess(&row(0x00), i, 1.0, &cols[..1], &refs(limit)[..1]), 0.0);
    assert_eq!(intermediate_excess(&row(0x00), i, 1.0, &cols[..1], &refs(0.012)[..1]), 0.012 - limit);
    // At input scale 4 the limit is four times as wide.
    assert_eq!(intermediate_excess(&row(0x00), i, 4.0, &cols[..1], &refs(0.012)[..1]), 0.0);
}

/// The least expert bytes certain to be read between two reads of one byte when a stage's
/// launches rotate over `copies` copies, whatever order each launch's blocks run in. `step` lists
/// each launch's slices on one copy as (slice, bytes). A launch can read a slice last and its next
/// run on the same copy read it first, so only the launches strictly between those two runs are
/// certain; their slices are collected as (copy, launch, slice), so bytes read twice count once.
fn least_between(step: &[Vec<(u32, u64)>], copies: usize) -> u64 {
    let l = step.len();
    let launch = |n: usize| ((n / l) % copies, n % l);
    (0..copies * l).map(|n| {
        let mut seen = std::collections::HashMap::new();
        for m in n + 1..n + copies * l {
            let (c, j) = launch(m);
            for &(slice, bytes) in &step[j] {
                seen.insert((c, j, slice), bytes);
            }
        }
        seen.values().sum::<u64>()
    }).min().unwrap()
}

/// [`least_between`] for launches of distinct slices, given as each launch's bytes on one copy: the
/// launches strictly between run n and run n + copies x launches, summed one by one.
fn walked_between(step: &[u64], copies: usize) -> u64 {
    let l = step.len();
    (0..copies * l).map(|n| (n + 1..n + copies * l).map(|m| step[m % l]).sum::<u64>()).min().unwrap()
}

/// fp:c59c0b7bd307: the grouped bench's copies keep 3 x L2 of other reads between two reads of any
/// expert byte for every launch order, in each timed stage, counted from the launches themselves.
#[test]
fn the_grouped_bench_rotation_holds_for_any_block_order() {
    use sparkforge::moe_prefill::{bench_stage_copies, down_expert_bytes};
    let l2 = GB10.l2_bytes;
    for tokens in [4096, 16_384] {
        let p = grouped(tokens);
        let groups = p.hidden / 128 / p.down_group;
        let d = down_expert_bytes(p.hidden, p.inter);
        for touched in [1u32, 10, 82, 83, 200, 436, p.experts] {
            // Each launch's slices, built from what the kernels read: gate_up reads every touched
            // expert's gate and up rows, each down launch its N group's columns of each.
            let gate_up: Vec<(u32, u64)> = (0..touched).map(|e| (e, 2 * d)).collect();
            let downs: Vec<Vec<(u32, u64)>> = (0..groups).map(|g| (0..touched).map(|e| (e * groups + g, d / u64::from(groups))).collect()).collect();
            let stages = [vec![gate_up.clone()], downs.clone(), std::iter::once(gate_up).chain(downs).collect::<Vec<_>>()];
            let c = bench_stage_copies(&p, touched as usize, l2);
            for (name, step) in ["gate_up", "down", "layer"].iter().zip(&stages) {
                assert!(least_between(step, c) >= 3 * l2, "{tokens} tokens, {touched} experts, {name}: {c} copies");
            }
            assert!(c == 1 || stages.iter().any(|s| least_between(s, c - 1) < 3 * l2), "{tokens} tokens, {touched} experts: {c} is not the least");
        }
        // Every count from 1 to all experts, so each step of the ceiling division is crossed
        // (codex-review fp:880c2e7daeeb): the slices of one launch on one copy are distinct, so the
        // bytes between two runs are the sum over the launches between them, walked one by one.
        for touched in 1..=p.experts {
            let gate_up = 2 * u64::from(touched) * d;
            let down = u64::from(touched) * d / u64::from(groups);
            let stages = [vec![gate_up], vec![down; groups as usize], std::iter::once(gate_up).chain(std::iter::repeat_n(down, groups as usize)).collect()];
            let c = bench_stage_copies(&p, touched as usize, l2);
            assert!(stages.iter().all(|s| walked_between(s, c) >= 3 * l2), "{tokens} tokens, {touched} experts: {c} copies");
            assert!(c == 1 || stages.iter().any(|s| walked_between(s, c - 1) < 3 * l2), "{tokens} tokens, {touched} experts: {c} is not the least");
        }
    }
    // The review's case: 83 experts at 4,096 tokens. The old count, one copy when a launch's
    // bytes less one expert's cover 3 x L2, leaves a down launch only the other N groups between
    // two reads of a slice, and gate_up nothing at all.
    let p = grouped(4096);
    let d = down_expert_bytes(p.hidden, p.inter);
    let groups = p.hidden / 128 / p.down_group;
    assert!(83 * d - d >= 3 * l2 && groups > 1);
    let downs: Vec<Vec<(u32, u64)>> = (0..groups).map(|g| (0..83).map(|e| (e * groups + g, d / u64::from(groups))).collect()).collect();
    assert!(least_between(&downs, 1) < 3 * l2);
    assert_eq!(least_between(&[(0..83).map(|e| (e, 2 * d)).collect()], 1), 0);
    assert_eq!(bench_stage_copies(&p, 83, l2), 2);
}

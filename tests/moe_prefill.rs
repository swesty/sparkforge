//! Grouped NVFP4 W4A4 prefill of the routed experts (OpenSpec change `add-nvfp4-prefill-gemm`):
//! the plan (kernel-planning), the host numerics and route table (kernel-codegen), and the checked
//! launch's refusals.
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
    plan::build(&spec_of(v), t, &plan::PlanOpts { prefill_tokens: tokens, ctx: 4096 })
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
fn stages_are_the_most_that_fit_a_gb10_block() {
    // BM = 128: a stage is 128 x 80 (A) + 128 x 8 (A scales) + 16 x 544 (packed tiles) + 8 x 128
    // (weight scales) = 20,992 B; 4 stages plus 128 x 8 B of row tokens and weights = 84,992 B.
    let g = grouped(16_384);
    assert_eq!((g.gate_up_stages, g.gate_up_smem), (4, 84_992));
    assert_eq!((g.down_stages, g.down_smem), (4, 84_992));
    assert!(g.gate_up_smem <= GB10.smem_per_block_optin && g.down_smem <= GB10.smem_per_block_optin);
    // BM = 64: 5,120 + 512 + 8,704 + 1,024 = 15,360 B a stage; 4 of them plus 512 = 61,952 B.
    let g = grouped(4_096);
    assert_eq!((g.gate_up_stages, g.gate_up_smem), (4, 61_952));
}

#[test]
fn a_49152_byte_target_gets_no_grouped_plan_and_a_note() {
    // Two stages are 2 x 20,992 = 41,984 B, but the gate_up epilogue stages 128 rows x 132 f32 =
    // 67,584 B (plus 1,024 B of row tokens and weights): 68,608 B > 49,152.
    let small = Target { smem_per_block_optin: 49_152, ..GB10 };
    let p = plan_at(&raw(), 16_384, &small);
    assert!(p.moe_prefill.is_none());
    let n = note_with(&p, "grouped W4A4 prefill GEMMs need 68608 B").expect("a note names the shared memory");
    assert!(n.contains("49152 B per-block limit"), "{n}");
    // At 4,096 tokens (BM = 64) the floor is 64 x 132 x 4 + 512 = 34,304 B: 2 stages of 15,360 fit
    // under it, 3 (46,080 + 512) too, 4 (61,952) do not.
    let g = plan_at(&raw(), 4_096, &small).moe_prefill.expect("BM = 64 fits 49,152 B");
    assert_eq!((g.gate_up_stages, g.gate_up_smem, g.down_stages, g.down_smem), (3, 46_592, 3, 46_592));
}

#[test]
fn a_target_that_cannot_hold_two_stages_gets_a_note() {
    // At 4,096 tokens (BM = 64), 2 stages need max(30,720, 33,792 epilogue) + 512 = 34,304 B.
    let tiny = Target { smem_per_block_optin: 30_000, ..GB10 };
    let p = plan_at(&raw(), 4_096, &tiny);
    assert!(p.moe_prefill.is_none());
    let n = note_with(&p, "grouped W4A4 prefill GEMMs need 34304 B").expect("a note names the shared memory");
    assert!(n.contains("30000 B per-block limit"), "{n}");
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
fn the_down_group_keeps_the_accumulator_slice_in_half_the_l2() {
    // 20 N-tiles. 16,384 x 128 x 4 B = 8 MiB per tile: G = 2 would be 16 MiB > 12 MiB, so G = 1.
    assert_eq!(grouped(16_384).down_group, 1);
    // 4,096 x 128 x 4 B = 2 MiB per tile: G = 5 is 10 MiB; the next divisor, 10, is 20 MiB.
    assert_eq!(grouped(4_096).down_group, 5);
}

#[test]
fn sparkforge_plan_prints_both_grouped_kernels() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).args(["plan", CFG]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    // `plan` sizes for 2,048-token chunks: 40 rows per expert, so BM = 64; 2,048 x 128 x 4 B = 1 MiB
    // per N-tile, so G = 10 (10 MiB).
    let line = |k: &str| text.lines().find(|l| l.trim_start().starts_with(k)).unwrap_or_else(|| panic!("no {k} line in:\n{text}"));
    let gu = line("gemm_moe_gate_up_fp4");
    assert!(gu.contains("tile 64x128x128") && gu.contains("stages 4") && gu.contains("smem  61952"), "{gu}");
    let dn = line("gemm_moe_down_fp4");
    assert!(dn.contains("tile 64x128x128") && dn.contains("stages 4") && dn.contains("smem  61952") && dn.contains("G=10"), "{dn}");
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
    // gate_up: I/64 = 10 column blocks by the 1,792 M-tile bound, the plan's shared memory.
    assert_eq!((entry("gemm_moe_gate_up_fp4").grid, entry("gemm_moe_gate_up_fp4").dyn_smem), ([10, 1792, 1], 84_992));
    // down: one N group (G = 1) per launch.
    assert_eq!((entry("gemm_moe_down_fp4").grid, entry("gemm_moe_down_fp4_ordered").dyn_smem), ([1, 1792, 1], 84_992));
    // Every shape is a constexpr from the plan; QH = 1,280 + 160, QI = 320 + 40 padded to 368.
    for line in ["constexpr int E = 512, TOPK = 10, H = 2560, I = 640, TOKENS = 16384;",
        "constexpr int BM = 128, BN = 128, BK = 128, THREADS = 256, GROUP = 1;",
        "constexpr int GU_STAGES = 4, DN_STAGES = 4;", "constexpr int QH = 1440, QI = 368;",
        "static_assert(GU_MAIN + BM * 8 == 84992", "static_assert(DN_MAIN + BM * 8 == 84992"] {
        assert!(src.contains(line), "model.cu lacks `{line}`");
    }
    assert!(src.contains("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64"));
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
        plan::build(&spec_of(&serde_json::from_str(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap()).unwrap()), &GB10, &plan::PlanOpts { prefill_tokens: 4096, ctx: 4096 })] {
        let g = codegen::generate(&p);
        let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
        for k in MOE_PREFILL_KERNELS {
            assert!(g.kernels.iter().all(|e| e.entry != k), "{}: {k} is listed", p.model.arch);
            assert!(codegen::kernel_body(src, k).is_none(), "{}: {k} has source", p.model.arch);
        }
    }
}

// ---- 5.4: the checked launch, on the host (no GPU, nothing launched) ----

use sparkforge::moe_prefill::{check_launch, needs, Bound, Combine, RouteShape};

const LAYER: &str = "layers.7.mlp.experts";

/// Every buffer `needs` lists, at its size, 256-byte aligned like a cudaMalloc.
fn bind_all(p: &MoePrefillPlan, tokens: u32, mode: Combine) -> Vec<Bound> {
    needs(p, tokens, mode).into_iter().enumerate().map(|(i, n)| Bound { arg: n.arg, bytes: n.bytes, addr: 0x7f00_0000_0000 + (i as u64) * (1 << 36) }).collect()
}

fn shape(p: &MoePrefillPlan, tokens: u32) -> RouteShape {
    RouteShape { tokens, k: p.topk, bm: p.bm, experts: p.experts }
}

fn refusal(p: &MoePrefillPlan, nonnormal: u64, tokens: u32, routes: RouteShape, mode: Combine, b: &[Bound]) -> String {
    format!("{:#}", check_launch(p, LAYER, nonnormal, tokens, routes, mode, b).expect_err("the launch is refused"))
}

#[test]
fn a_well_bound_launch_passes_in_both_modes_and_at_a_shorter_chunk() {
    let p = grouped(16_384);
    for mode in [Combine::Atomic, Combine::Ordered] {
        for t in [16_384, 4_096, 1] {
            check_launch(&p, LAYER, 0, t, shape(&p, t), mode, &bind_all(&p, t, mode)).unwrap();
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
    let e = refusal(&p, 0, 16_385, shape(&p, 16_385), Combine::Atomic, &bind_all(&p, 16_385, Combine::Atomic));
    assert!(e.contains("16385-token chunk") && e.contains("16384-token grouped plan") && e.contains(LAYER), "{e}");
    let e = refusal(&p, 0, 0, shape(&p, 0), Combine::Atomic, &bind_all(&p, 0, Combine::Atomic));
    assert!(e.contains("at least one token"), "{e}");
}

#[test]
fn a_layer_with_a_non_normal_scale_is_refused_naming_the_layer_and_count() {
    let p = grouped(4096);
    let e = refusal(&p, 1, 4096, shape(&p, 4096), Combine::Atomic, &bind_all(&p, 4096, Combine::Atomic));
    assert!(e.contains(LAYER) && e.contains("1 routed-expert scale bytes are zero or subnormal"), "{e}");
}

#[test]
fn a_table_built_for_another_t_k_or_bm_is_refused() {
    let p = grouped(16_384);
    let b = bind_all(&p, 8192, Combine::Atomic);
    let good = shape(&p, 8192);
    for (what, s) in [("T", RouteShape { tokens: 8191, ..good }), ("k", RouteShape { k: 8, ..good }), ("BM", RouteShape { bm: 64, ..good }),
                      ("experts", RouteShape { experts: 256, ..good })] {
        let e = refusal(&p, 0, 8192, s, Combine::Atomic, &b);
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
        refusal(&p, 0, t, shape(&p, t), mode, &b)
    };
    // 163,840 sorted rows of 368 bytes.
    let e = set("inter", &|b| b.bytes -= 1);
    assert!(e.contains("inter holds 60293119 B, short of the 60293120 B 16384 tokens need"), "{e}");
    // `down` given gate_up's buffer: twice the bytes, so only an exact size catches it.
    let e = set("down.weight", &|b| b.bytes *= 2);
    assert!(e.contains("down.weight holds 838860800 B; one layer's is 419430400 B"), "{e}");
    let e = set("x", &|b| b.addr += 8);
    assert!(e.contains("x at 0x") && e.contains("is not 16-byte aligned"), "{e}");
    let e = set("tiles", &|b| b.bytes = 16 * 1791);
    assert!(e.contains("tiles holds 28656 B, short of the 28672 B"), "{e}");
    // Ordered mode without its sorted-row buffer.
    let b: Vec<Bound> = bind_all(&p, t, mode).into_iter().filter(|b| b.arg != "down_rows").collect();
    let e = refusal(&p, 0, t, shape(&p, t), mode, &b);
    assert!(e.contains("no down_rows buffer is bound"), "{e}");
}

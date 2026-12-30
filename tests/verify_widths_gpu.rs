//! The verify-width kernels on a GB10 on rows `sparkforge verify` does not build (OpenSpec change
//! `speed-up-wide-verify-kernels`, tasks 2.2, 2.3, 3.1 and 4.2): MoE layers whose tiles do not fill whole blocks, MXFP8 rows that need the f64 fallback,
//! router rows that tie or hold NaN and infinity, and recurrence kernels broken on purpose.
//! Run on spark-5: `cargo test --release --features cuda --test verify_widths_gpu`.
#![cfg(feature = "cuda")]

#[path = "common/mod.rs"]
#[allow(dead_code)]
mod common;

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use sparkforge::codegen::{self, Generated, KernelEntry};
use sparkforge::config::ModelSpec;
use sparkforge::fp4::Rng;
use sparkforge::hc::f2bf;
use sparkforge::plan::{self, Plan};
use sparkforge::runtime::Engine;
use sparkforge::target::GB10;
use sparkforge::verify::{gdn_widths, Opts};
use std::sync::OnceLock;

const CUDA_INCLUDE: &str = "/usr/local/cuda/include";
const WIDTHS: [u32; 3] = [2, 5, 8];

struct Fixture {
    p: Plan,
    g: Generated,
    e: Engine,
}

/// Flash Next at widths 2, 5 and 8, its kernels compiled once for every test here.
fn fx() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let s = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap(), None).unwrap();
        let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: WIDTHS.to_vec(), mtp: None });
        let g = codegen::generate(&p);
        let e = Engine::load(&g, CUDA_INCLUDE).expect("Flash Next's kernels compile and load");
        Fixture { p, g, e }
    })
}

/// The same kernels with one edit of their source, which must match exactly `n` times.
fn broken(from: &str, to: &str, n: usize) -> (Generated, Engine) {
    let mut g = fx().g.clone();
    let src = &mut g.files[0].1;
    assert_eq!(src.matches(from).count(), n, "the edit matches the source: {from}");
    *src = src.replace(from, to);
    g.cache_key = format!("{}-broken-{}", g.cache_key, codegen::source_digest(src));
    let e = Engine::load(&g, CUDA_INCLUDE).expect("the edited kernels compile");
    (g, e)
}

fn entry<'a>(g: &'a Generated, name: &str) -> &'a KernelEntry {
    g.kernels.iter().find(|k| k.entry == name && k.status == "generated").unwrap_or_else(|| panic!("{name} is generated"))
}

fn cfg(k: &KernelEntry) -> LaunchConfig {
    LaunchConfig { grid_dim: k.grid.into(), block_dim: (k.block, 1, 1), shared_mem_bytes: k.dyn_smem }
}

fn unit(rng: &mut Rng) -> f64 {
    (rng.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn bf(rng: &mut Rng, n: usize, scale: f64) -> Vec<u16> {
    (0..n).map(|_| f2bf(unit(rng) * scale)).collect()
}

// ---- 2.3: the f64 fallback ----

const HUGE: f64 = (1u128 << 120) as f64;

/// What sends the one-token kernel to f64: activations of up to 2^120 in one row, where some partial
/// sums pass FP32's limit although the whole sum does not, or output rows whose scale bytes are all
/// below 10.
#[derive(Clone, Copy, Debug)]
enum Extreme {
    HugeRow,
    TinyScales,
}

/// `gemv_gdn_out_proj_m<width>` with one extreme row or block of scales beside ordinary ones: the rows whose
/// bits differ from the one-token kernel's, and how many of the one-token outputs are finite.
fn projection_rows_off(g: &Generated, e: &Engine, width: u32, x: Extreme) -> (Vec<usize>, usize) {
    let s = e.stream();
    let w = fx().p.gemv_widths.iter().find(|w| w.linear == "gdn_out_proj" && w.rows == width).unwrap();
    let (n, k, m) = (w.n as usize, w.k as usize, width as usize);
    let mut rng = Rng(0x1432 + u64::from(width));
    let weights: Vec<u8> = (0..n * k).map(|_| { let r = rng.next(); ((r & 0x80) as u8) | (0x20 + (r >> 8) as u8 % 0x40) }).collect();
    let mut scales: Vec<u8> = (0..n * k / 32).map(|_| 121 + (rng.next() % 7) as u8).collect();
    let mut xs = bf(&mut rng, m * k, 1.0);
    let row = m / 2;
    match x {
        Extreme::HugeRow => xs[row * k..(row + 1) * k].copy_from_slice(&bf(&mut rng, k, HUGE)),
        Extreme::TinyScales => (0..n).step_by(5).for_each(|r| scales[r * k / 32..(r + 1) * k / 32].iter_mut().enumerate().for_each(|(i, v)| *v = (i % 10) as u8)),
    }
    let (dw, ds) = (s.memcpy_stod(&weights).unwrap(), s.memcpy_stod(&scales).unwrap());
    let run = |name: &str, x: &[u16], rows: usize| -> Vec<u16> {
        let (dx, mut y) = (s.memcpy_stod(x).unwrap(), s.memcpy_stod(&vec![0xffffu16; rows * n]).unwrap());
        unsafe { s.launch_builder(e.func(name).unwrap()).arg(&dw).arg(&ds).arg(&dx).arg(&mut y).launch(cfg(entry(g, name))).unwrap() };
        s.memcpy_dtov(&y).unwrap()
    };
    let wide = run(&format!("gemv_gdn_out_proj_m{width}"), &xs, m);
    let one: Vec<Vec<u16>> = (0..m).map(|r| run("gemv_gdn_out_proj", &xs[r * k..(r + 1) * k], 1)).collect();
    let finite = one.iter().flatten().filter(|&&v| v & 0x7f80 != 0x7f80).count();
    ((0..m).filter(|&r| wide[r * n..(r + 1) * n] != one[r][..]).collect(), finite)
}

#[test]
fn a_projection_keeps_the_one_token_bits_beside_rows_that_need_f64() {
    for width in WIDTHS {
        for x in [Extreme::HugeRow, Extreme::TinyScales] {
            let (off, finite) = projection_rows_off(&fx().g, &fx().e, width, x);
            assert!(off.is_empty(), "width {width}, {x:?}: rows {off:?} differ from the one-token kernel");
            assert!(finite * 2 > width as usize * 2560, "width {width}, {x:?}: only {finite} outputs are finite, so the rows prove little");
        }
    }
}

const VOTE: &str = "if (__all_sync(0xffffffffu, ok)) {";

#[test]
fn a_helper_that_ignores_the_vote_fails_on_the_rows_that_need_f64() {
    let (g, e) = broken(VOTE, "if (true) {", 1);
    for width in WIDTHS {
        assert_eq!(projection_rows_off(&g, &e, width, Extreme::HugeRow).0, [width as usize / 2], "only the huge row needs f64");
    }
}

/// The shared expert's activations (`act[m][top-k]`) from `moe_mixed_gate_up_m<width>` with one huge row, against
/// `moe_mixed_gate_up` on each row: the rows whose bits differ. Every id is expert 0, whose weights are zero.
fn shared_rows_off(g: &Generated, e: &Engine, width: u32) -> Vec<usize> {
    let (s, p) = (e.stream(), &fx().p);
    let (l, w) = (p.moe_layer.as_ref().unwrap(), p.moe_mixed_widths.iter().find(|w| w.rows == width).unwrap());
    let f = l.mixed.as_ref().unwrap();
    let (h, inter, k, m) = (l.hidden as usize, l.inter as usize, l.topk as usize, width as usize);
    let mut rng = Rng(0x5a + u64::from(width));
    let shared: Vec<u8> = (0..2 * inter * h).map(|_| { let r = rng.next(); ((r & 0x80) as u8) | (0x20 + (r >> 8) as u8 % 0x40) }).collect();
    let scales: Vec<u8> = (0..2 * inter * h / 32).map(|_| 121 + (rng.next() % 7) as u8).collect();
    let mut xs = bf(&mut rng, m * h, 1.0);
    xs[(m / 2) * h..(m / 2 + 1) * h].copy_from_slice(&bf(&mut rng, h, HUGE));
    let (we, se) = (s.alloc_zeros::<u8>(inter * h).unwrap(), s.alloc_zeros::<u8>(inter * h / 8).unwrap());
    let (gs, ws, ss, gate) = (s.memcpy_stod(&[1f32; 3]).unwrap(), s.memcpy_stod(&shared).unwrap(), s.memcpy_stod(&scales).unwrap(), s.alloc_zeros::<u16>(h).unwrap());
    let run = |name: &str, ids: &[i32], x: &[u16], rows: usize, work: u64, counters: u64| -> Vec<u16> {
        let (di, dx) = (s.memcpy_stod(ids).unwrap(), s.memcpy_stod(x).unwrap());
        let mut act = s.memcpy_stod(&vec![0xffffu16; rows * (k + 1) * inter]).unwrap();
        let mut sg = s.alloc_zeros::<f32>(rows).unwrap();
        let (mut part, mut cnt): (CudaSlice<u8>, CudaSlice<u32>) = (s.alloc_zeros(work.max(4) as usize).unwrap(), s.alloc_zeros((counters as usize / 4).max(1)).unwrap());
        unsafe {
            s.launch_builder(e.func(name).unwrap()).arg(&we).arg(&se).arg(&gs).arg(&di).arg(&dx).arg(&ws).arg(&ss).arg(&gate).arg(&mut act).arg(&mut sg)
                .arg(&mut part).arg(&mut cnt).launch(cfg(entry(g, name))).unwrap()
        };
        s.memcpy_dtov(&act).unwrap()
    };
    // One group: expert 0, which every row picked in slot 0.
    let mut groups = vec![-1i32; 1 + w.u_max as usize * (1 + m)];
    groups[..2 + m].copy_from_slice(&[vec![1, 0], vec![0; m]].concat());
    let wide = run(&format!("moe_mixed_gate_up_m{width}"), &groups, &xs, m, w.gu_workspace_bytes, w.gu_counter_bytes);
    (0..m).filter(|&r| {
        let one = run("moe_mixed_gate_up", &vec![0; k], &xs[r * h..(r + 1) * h], 1, f.gu_workspace_bytes, f.gu_counter_bytes);
        wide[(r * (k + 1) + k) * inter..(r + 1) * (k + 1) * inter] != one[k * inter..]
    }).collect()
}

#[test]
fn the_shared_expert_keeps_the_one_token_bits_beside_a_row_that_needs_f64() {
    let (g, e) = broken(VOTE, "if (true) {", 1);
    for width in WIDTHS {
        assert!(shared_rows_off(&fx().g, &fx().e, width).is_empty(), "width {width}");
        assert_eq!(shared_rows_off(&g, &e, width), [width as usize / 2], "a helper that ignores the vote, width {width}");
    }
}

// ---- 2.2: MoE shapes unlike Flash Next's ----

/// A block of 8 warps stages the activations of every split and group its warps reach. Flash Next's
/// blocks reach one; these models' reach two to five, checked as `verify` checks the layer: every row
/// bitwise against the one-token kernels.
#[test]
fn a_moe_layer_whose_tiles_do_not_fill_whole_blocks_keeps_the_one_token_bits() {
    for (hidden, inter) in [(256, 64), (768, 192)] {
        let mut config = common::tiny_config();
        let text = config["text_config"].as_object_mut().unwrap();
        for (key, value) in [("hidden_size", hidden), ("moe_intermediate_size", inter), ("shared_expert_intermediate_size", inter), ("num_experts", 128)] {
            text.insert(key.into(), serde_json::json!(value));
        }
        let s = ModelSpec::from_json(&config.to_string(), None).unwrap();
        let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 64, ctx: 256, verify_rows: vec![2, 3, 5, 8], mtp: None });
        let f = p.moe_layer.as_ref().and_then(|l| l.mixed.as_ref()).expect("the mixed MoE layer is planned");
        assert!(f.gu_splits > 1 && p.moe_mixed_widths.iter().any(|w| (inter / 64 * w.u_max) % 8 != 0) && (hidden / 64) % 8 != 0, "blocks span splits and groups");
        let g = codegen::generate(&p);
        let e = Engine::load(&g, CUDA_INCLUDE).expect("the small model's kernels compile and load");
        let o = Opts { bench: false, seed: 7, cuda_include: CUDA_INCLUDE.into(), width_staging: false, moe_routes: None };
        let rows = sparkforge::verify::moe_width_rows(&p, &g, &e, &o).unwrap();
        for m in [2, 3, 5, 8] {
            let r = rows.iter().find(|r| r.kernel == format!("moe_mixed_gate_up_m{m}")).unwrap_or_else(|| panic!("hidden {hidden}: no row at width {m}"));
            assert!(r.err <= 1.0 / 64.0 && r.case.contains("have the M = 1 bits"), "hidden {hidden}, width {m}: {} ({})", r.case, r.err);
        }
    }
}

// ---- 3.1: the router ----

#[test]
fn router_rows_that_tie_or_hold_nan_and_infinity_route_as_one_token_does() {
    let (e, g, p) = (&fx().e, &fx().g, &fx().p);
    let s = e.stream();
    let r = p.moe_router.as_ref().unwrap();
    let (n, h, k) = (r.experts as usize, r.hidden as usize, r.topk as usize);
    let mut rng = Rng(0x311);
    let mut w = bf(&mut rng, n * h, 0.05);
    // Repeated experts: 20 copies of one, more than the top-k holds.
    for i in 0..20 { w.copy_within(7 * h..8 * h, (100 + 3 * i) * h); }
    let dw = s.memcpy_stod(&w).unwrap();
    let run = |name: &str, x: &[u16], rows: usize, groups: usize| -> (Vec<u32>, Vec<i32>, Vec<u32>, u32) {
        let dx = s.memcpy_stod(x).unwrap();
        let (mut lg, mut ids, mut wt) = (s.memcpy_stod(&vec![9f32; rows * n]).unwrap(), s.memcpy_stod(&vec![-7i32; rows * k]).unwrap(), s.memcpy_stod(&vec![9f32; rows * k]).unwrap());
        let (mut c, mut gr) = (s.alloc_zeros::<u32>(1).unwrap(), s.alloc_zeros::<i32>(groups.max(1)).unwrap());
        let mut b = s.launch_builder(e.func(name).unwrap());
        b.arg(&dw).arg(&dx).arg(&mut lg).arg(&mut c).arg(&mut ids).arg(&mut wt);
        if groups > 0 { b.arg(&mut gr); }
        unsafe { b.launch(cfg(entry(g, name))).unwrap() };
        let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        (bits(s.memcpy_dtov(&lg).unwrap()), s.memcpy_dtov(&ids).unwrap(), bits(s.memcpy_dtov(&wt).unwrap()), s.memcpy_dtov(&c).unwrap()[0])
    };
    for wr in &p.moe_router_widths {
        let m = wr.rows as usize;
        let ordinary = bf(&mut rng, m * h, 1.0);
        let with = |f: &dyn Fn(usize) -> Option<Vec<u16>>| -> Vec<u16> { (0..m).flat_map(|i| f(i).unwrap_or_else(|| ordinary[i * h..(i + 1) * h].to_vec())).collect() };
        // One element off, so a few logits (those whose weight there is not 0) become NaN or infinite.
        let odd = |i: usize, v: u16| { let mut x = ordinary[i * h..(i + 1) * h].to_vec(); x[5] = v; x };
        let cases: [(&str, Vec<u16>); 5] = [
            ("every score equal", vec![0; m * h]),
            ("one row all equal", with(&|i| (i == m / 2).then(|| vec![0; h]))),
            ("rows repeated", ordinary[..h].repeat(m)),
            ("a NaN row", with(&|i| (i == m - 1).then(|| odd(i, 0x7fc0)))),
            ("an infinite row", with(&|i| (i == 0).then(|| odd(i, 0x7f80)))),
        ];
        for (name, x) in cases {
            let (lg, ids, wt, c) = run(&format!("moe_router_m{m}"), &x, m, wr.groups_len as usize);
            assert_eq!(c, 0, "width {m}, {name}: the counter is reset");
            for i in 0..m {
                let one = run("moe_router", &x[i * h..(i + 1) * h], 1, 0);
                assert_eq!(ids[i * k..(i + 1) * k], one.1[..], "width {m}, {name}: row {i}'s experts");
                assert_eq!(wt[i * k..(i + 1) * k], one.2[..], "width {m}, {name}: row {i}'s weights");
                assert_eq!(lg[i * n..(i + 1) * n], one.0[..], "width {m}, {name}: row {i}'s scores");
            }
        }
    }
}

// ---- 4.2: the recurrence ----

fn recurrence_problems(g: &Generated, e: &Engine, width: u32) -> Vec<String> {
    let d = fx().p.gdn.as_ref().unwrap();
    gdn_widths::differences(g, e, d, width, width, &gdn_widths::random(&gdn_widths::shape(d), &mut Rng(0x42))).unwrap()
}

#[test]
fn a_recurrence_that_drops_a_log_entry_fails() {
    // The fold skips the first update.
    let (g, e) = broken("for (int t = 0; t < count; ++t) {", "for (int t = 1; t < count; ++t) {", 1);
    let bad = recurrence_problems(&g, &e, 5);
    for j in 1..=5 {
        assert!(bad.iter().any(|b| b.starts_with(&format!("gdn_recurrence_m5: STATE WRONG AT ACCEPTED COUNT {j} "))), "count {j}: {bad:?}");
        assert!(bad.iter().any(|b| b.starts_with(&format!("gdn_state_fold: STATE WRONG AT ACCEPTED COUNT {j} "))), "count {j}: {bad:?}");
    }
    assert!(!bad.iter().any(|b| b.contains("COUNT 0")), "{bad:?}");
}

#[test]
fn a_recurrence_that_folds_one_update_too_many_fails() {
    let (g, e) = broken("for (int t = 0; t < count; ++t) {", "for (int t = 0; t < count + (count > 0 && count < LOG); ++t) {", 1);
    let bad = recurrence_problems(&g, &e, 5);
    assert!(bad.iter().any(|b| b.starts_with("gdn_recurrence_m5: STATE WRONG AT ACCEPTED COUNT 3 OF WIDTH 5")), "{bad:?}");
    assert!(recurrence_problems(&fx().g, &fx().e, 5).is_empty());
}

#[test]
fn a_recurrence_that_keeps_the_old_log_after_accepted_tokens_fails() {
    let write = "if (lane == 0) log[LOG_D";
    let (g, e) = broken(write, "if (lane == 0 && __ldcg(accepted) == 0) log[LOG_D", WIDTHS.len());
    let bad = recurrence_problems(&g, &e, 5);
    let want: Vec<String> = (1..=5).map(|j| format!("gdn_recurrence_m5: LOG WRONG AFTER ACCEPTED COUNT {j} OF WIDTH 5 (random)")).collect();
    assert_eq!(bad, want);
}

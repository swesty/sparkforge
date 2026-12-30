//! The MoE-layer prefill kernels on a GB10 (OpenSpec change `add-moe-prefill-layer`, tasks 3.2-3.4,
//! 4.1 and 4.2): the top-k against `moe::route`, the device route table against `RouteTable::build`
//! bitwise, the shared combine, and layer calls refused before their first launch.
//! Run on spark-5: `cargo test --release --features cuda --test moe_layer_prefill_gpu`.
#![cfg(feature = "cuda")]

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use sparkforge::codegen;
use sparkforge::config::ModelSpec;
use sparkforge::fp4::Rng;
use sparkforge::moe_prefill::{CheckedIds, DeviceRoutes, RouteTable, SharedKernels, SharedWeights};
use sparkforge::plan::{self, MoeLayerPrefillPlan, MoePrefillPlan};
use sparkforge::runtime::Engine;
use sparkforge::target::GB10;
use std::sync::OnceLock;

const CUDA_INCLUDE: &str = "/usr/local/cuda/include";

struct Fixture {
    p: plan::Plan,
    generated: codegen::Generated,
    e: Engine,
    l: MoeLayerPrefillPlan,
    g: MoePrefillPlan,
}

/// Flash Next planned for 16K chunks (BM = 128), its kernels compiled once for every test here.
fn fx() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let s = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap(), None).unwrap();
        let p = plan::build(&s, &GB10, &plan::PlanOpts { prefill_tokens: 16_384, ctx: 4096, verify_rows: vec![], mtp: None });
        let generated = codegen::generate(&p);
        let e = Engine::load(&generated, CUDA_INCLUDE).expect("Flash Next's kernels compile and load");
        let (l, g) = (p.moe_layer_prefill.clone().unwrap(), p.moe_prefill.clone().unwrap());
        Fixture { p, generated, e, l, g }
    })
}

fn uniform(rng: &mut Rng) -> f32 {
    (rng.next() % 1_000_000) as f32 / 1_000_000.0
}

/// Runs the top-k on `logits` (`[tokens][E]`) and returns its ids and weights.
fn topk(logits: &[f32], tokens: u32) -> (Vec<i32>, Vec<f32>) {
    let f = fx();
    let s = f.e.stream();
    let n = tokens as usize * f.l.topk as usize;
    let d_logits = s.memcpy_stod(logits).unwrap();
    let (mut ids, mut w) = (s.alloc_zeros::<i32>(n).unwrap(), s.alloc_zeros::<f32>(n).unwrap());
    let c = CheckedIds::topk(&f.e, &f.l, &f.g, &d_logits, &mut ids, &mut w, tokens).unwrap();
    c.download(s).unwrap()
}

/// Every token's ids equal `moe::route`'s on the same f32 logits, and its weights are within f32
/// rounding of the f64 weights.
fn assert_routes_match(logits: &[f32], ids: &[i32], w: &[f32]) {
    let (e, k) = (fx().l.experts as usize, fx().l.topk as usize);
    for t in 0..ids.len() / k {
        let (want, ww) = sparkforge::moe::route(&logits[t * e..][..e], k, fx().l.norm_topk_prob);
        let got: Vec<u32> = ids[t * k..][..k].iter().map(|&i| i as u32).collect();
        assert_eq!(got, want, "token {t}");
        for (j, (&g, &r)) in w[t * k..][..k].iter().zip(&ww).enumerate() {
            assert!((g as f64 - r).abs() <= 4e-6 * r.max(1e-30) + 1e-9, "token {t} slot {j}: weight {g} against {r}");
        }
    }
}

// ---- 3.2: the top-k ----

#[test]
fn nvrtc_compiles_every_layer_kernel_into_the_engine() {
    for k in codegen::MOE_LAYER_PREFILL_KERNELS {
        assert!(fx().e.func(k).is_some(), "{k} is not in the compiled engine");
    }
}

#[test]
fn a_tie_at_the_cutoff_goes_to_the_lower_id() {
    let e = fx().l.experts as usize;
    let mut logits = vec![0f32; 2 * e];
    let mut rng = Rng(7);
    for (i, l) in logits.iter_mut().enumerate() {
        *l = -1.0 - uniform(&mut rng) - (i % e) as f32 * 1e-4;
    }
    // Token 0: nine clear winners, then experts 300 and 7 level at the 10th place.
    for (j, x) in [100, 200, 3, 450, 64, 65, 511, 0, 128].iter().enumerate() {
        logits[*x] = 10.0 - j as f32;
    }
    logits[300] = 0.5;
    logits[7] = 0.5;
    // Token 1: the same with the tie between experts 1 and 2 (and -0 against +0 elsewhere).
    logits.copy_within(..e, e);
    logits[e + 300] = -5.0;
    logits[e + 7] = -5.0;
    logits[e + 2] = 0.0;
    logits[e + 1] = -0.0;
    let (ids, w) = topk(&logits, 2);
    assert_eq!(ids[9], 7, "expert 7 takes the 10th slot: {:?}", &ids[..10]);
    assert!(!ids[..10].contains(&300));
    assert_eq!(ids[19], 1, "-0 equals +0, so the lower id takes it: {:?}", &ids[10..]);
    assert_routes_match(&logits, &ids, &w);
}

#[test]
fn every_token_the_same_gets_the_same_ids_and_weights_as_moe_route() {
    let (e, k) = (fx().l.experts as usize, fx().l.topk as usize);
    let mut rng = Rng(11);
    let row: Vec<f32> = (0..e).map(|_| 4.0 * uniform(&mut rng) - 2.0).collect();
    let logits: Vec<f32> = row.iter().copied().cycle().take(4096 * e).collect();
    let (ids, w) = topk(&logits, 4096);
    assert_routes_match(&logits, &ids, &w);
    for t in 1..4096 {
        assert_eq!(&ids[t * k..][..k], &ids[..k], "token {t}");
        assert!(w[t * k..][..k].iter().zip(&w[..k]).all(|(a, b)| a.to_bits() == b.to_bits()), "token {t}'s weights");
    }
}

#[test]
fn random_tokens_route_as_moe_route_does() {
    let e = fx().l.experts as usize;
    let mut rng = Rng(13);
    let logits: Vec<f32> = (0..4096 * e).map(|_| 8.0 * uniform(&mut rng) - 4.0).collect();
    let (ids, w) = topk(&logits, 4096);
    assert_routes_match(&logits, &ids, &w);
}

// ---- 3.3 and 4.1: the device route table ----

/// `tokens` tokens of k distinct experts each, skewed toward low ids, with weights that sum to 1.
fn routes(tokens: usize, seed: u64) -> (Vec<i32>, Vec<f32>) {
    let (k, experts) = (fx().l.topk as usize, fx().l.experts);
    let mut rng = Rng(seed);
    let (mut ids, mut w) = (vec![], vec![]);
    for _ in 0..tokens {
        let mut pick: Vec<i32> = vec![];
        while pick.len() < k {
            let u = uniform(&mut rng) as f64;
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

/// The device table for host routes, downloaded.
fn device_table(ids: &[i32], w: &[f32], tokens: u32) -> RouteTable {
    let f = fx();
    let s = f.e.stream();
    let n = f.l.tokens as usize * f.l.topk as usize;
    let (mut d_ids, mut d_w) = (s.alloc_zeros::<i32>(n).unwrap(), s.alloc_zeros::<f32>(n).unwrap());
    let mut counts = s.alloc_zeros::<u32>((f.l.scratch.counts / 4) as usize).unwrap();
    let c = CheckedIds::upload(s, &f.l, ids, w, tokens, &mut d_ids, &mut d_w).unwrap();
    let r = DeviceRoutes::build(&f.e, &f.l, &f.g, &c, &mut counts).unwrap();
    r.download(s).unwrap()
}

fn assert_tables_equal(dev: &RouteTable, host: &RouteTable, what: &str) {
    assert_eq!(dev.shape(), host.shape(), "{what}");
    let first = |a: &[u32], b: &[u32]| a.iter().zip(b).position(|(x, y)| x != y);
    assert_eq!(first(&dev.row_token, &host.row_token), None, "{what}: row_token");
    let wb = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(first(&wb(&dev.row_weight), &wb(&host.row_weight)), None, "{what}: row_weight");
    assert_eq!(first(&dev.slot_row, &host.slot_row), None, "{what}: slot_row");
    assert_eq!(dev.tiles.len(), host.tiles.len(), "{what}: tile count");
    assert_eq!(dev.tiles.iter().zip(&host.tiles).position(|(a, b)| a != b), None, "{what}: tiles");
}

#[test]
fn device_tables_equal_the_host_tables_bitwise() {
    let (k, e, bm) = (fx().l.topk, fx().l.experts, fx().g.bm);
    for (tokens, seed) in [(1u32, 1u64), (31, 2), (32, 3), (33, 4), (4096, 5), (16_384, 6)] {
        let (ids, w) = routes(tokens as usize, seed);
        let host = RouteTable::build(&ids, &w, tokens, k, e, bm).unwrap();
        let dev = device_table(&ids, &w, tokens);
        assert_tables_equal(&dev, &host, &format!("{tokens} tokens"));
        if tokens == 16_384 {
            assert_eq!(device_table(&ids, &w, tokens), dev, "a second 16,384-token build is bitwise identical");
        }
    }
}

#[test]
fn ten_experts_taking_every_token_make_1280_full_m_tiles() {
    let (k, e, bm) = (fx().l.topk as usize, fx().l.experts, fx().g.bm);
    let tokens = 16_384u32;
    let pick = [5, 17, 300, 2, 511, 64, 9, 128, 77, 401];
    let ids: Vec<i32> = (0..tokens as usize).flat_map(|t| (0..k).map(move |j| pick[(t + j) % k])).collect();
    let w: Vec<f32> = (0..ids.len()).map(|i| 0.05 + (i % 7) as f32 * 0.01).collect();
    let dev = device_table(&ids, &w, tokens);
    assert_eq!(dev.tiles.len(), 1280);
    assert!(dev.tiles.len() as u64 <= sparkforge::moe_prefill::max_tiles(tokens, k as u32, e, bm));
    assert!(dev.tiles.iter().all(|t| t[2] == 128), "every M-tile holds 128 rows");
    assert_tables_equal(&dev, &RouteTable::build(&ids, &w, tokens, k as u32, e, bm).unwrap(), "ten experts");
}

// ---- 4.2: the shared combine ----

/// A layer's shared expert of zeros under scale 1, on the device, for calls that must launch nothing.
fn shared_buffers() -> [CudaSlice<u8>; 4] {
    let s = fx().e.stream();
    sparkforge::moe_prefill::shared_needs(&fx().l).map(|n| s.memcpy_stod(&vec![if n.arg.ends_with("scale") { 127u8 } else { 0 }; n.bytes]).unwrap())
}

fn shared_weights(b: &[CudaSlice<u8>; 4]) -> SharedWeights<'_> {
    SharedWeights { hidden: 2560, inter: 640, gate_up_weight: &b[0], gate_up_scale: &b[1], down_weight: &b[2], down_scale: &b[3] }
}

/// Runs `moe_prefill_shared_combine` on `tokens` tokens and returns acc.
fn combine(x: &[u16], g: &[u16], shared_out: &[u16], acc: &[u16], tokens: u32) -> Vec<u16> {
    let f = fx();
    let s = f.e.stream();
    let (dx, dg, ds) = (s.memcpy_stod(x).unwrap(), s.memcpy_stod(g).unwrap(), s.memcpy_stod(shared_out).unwrap());
    let mut da = s.memcpy_stod(acc).unwrap();
    let t = tokens as i32;
    let cfg = LaunchConfig { grid_dim: (tokens.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    unsafe { s.launch_builder(f.e.func("moe_prefill_shared_combine").unwrap()).arg(&dx).arg(&dg).arg(&ds).arg(&mut da).arg(&t).launch(cfg).unwrap() };
    s.memcpy_dtov(&da).unwrap()
}

fn bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

#[test]
fn a_closed_shared_gate_writes_zero_and_the_seed_overwrites_a_nan_accumulator() {
    let h = fx().l.hidden as usize;
    let tokens = 16u32;
    let mut rng = Rng(3);
    // x . g = -200 for token 0 (x[0] = 1, g[0] = -200), +2 for every other token (x[0] = -0.01).
    let mut g = vec![0u16; h];
    g[0] = bf16(-200.0);
    let mut x = vec![0u16; tokens as usize * h];
    x[0] = bf16(1.0);
    for t in 1..tokens as usize {
        x[t * h] = bf16(-0.01);
    }
    let shared: Vec<u16> = (0..tokens as usize * h).map(|_| bf16(uniform(&mut rng) * 4.0 - 2.0)).collect();
    let acc = combine(&x, &g, &shared, &vec![0x7fc0u16; tokens as usize * h], tokens);
    assert!(acc[..h].iter().all(|&a| a & 0x7fff == 0), "a gate logit of -200 writes zero");
    assert!(acc.iter().all(|&a| a & 0x7f80 != 0x7f80 || a & 0x7f == 0), "no NaN survives the seed");
    // The other tokens get bf16(sigmoid(dot) x shared), dot = -0.01 x -200 rounded through bf16.
    let dot = f32::from_bits((bf16(-0.01) as u32) << 16) * -200.0;
    let sg = 1.0 / (1.0 + (-dot as f64).exp());
    for i in h..2 * h {
        let want = sg * f32::from_bits((shared[i] as u32) << 16) as f64;
        let got = f32::from_bits((acc[i] as u32) << 16) as f64;
        assert!((got - want).abs() <= want.abs() / 128.0 + 1e-30, "element {i}: {got} against {want}");
    }
}

// ---- codex-review fp:6ed7125dd877: the experts' own allocations are checked before the first launch ----

#[test]
fn an_undersized_expert_buffer_checked_with_false_sizes_is_refused_before_the_router_launches() {
    use cudarc::driver::DevicePtr;
    use sparkforge::moe_prefill::{layer, needs, Combine, GroupedLayer, LayerWeights, MoePrefillScratch, LAYER_ARGS};
    let f = fx();
    let s = f.e.stream();
    let (h, ex) = (f.l.hidden as usize, f.l.experts as usize);
    let n = needs(&f.g, 1, Combine::Atomic);
    let want: Vec<usize> = LAYER_ARGS.iter().map(|arg| n.iter().find(|n| n.arg == *arg).unwrap().bytes).collect();
    // down.weight is 4 KiB; the rest are full size, normal scale bytes and unit f32 scales.
    let bufs: Vec<CudaSlice<u8>> = LAYER_ARGS.iter().zip(&want).map(|(arg, &bytes)| {
        let v = match *arg { "weight_scale_2" | "input_scale" => 1f32.to_le_bytes().repeat(bytes / 4), "down.weight" => vec![0; 4096], _ => vec![0x78; bytes] };
        s.memcpy_stod(&v).unwrap()
    }).collect();
    // A view that reports every buffer at the plan's size, and a read that returns valid scales.
    let view = |b: &CudaSlice<u8>| {
        let i = bufs.iter().position(|x| std::ptr::eq(x, b)).unwrap();
        (want[i], b.device_ptr(s).0)
    };
    let experts = GroupedLayer::check(&f.g, "false layer", std::array::from_fn(|i| &bufs[i]), view, |b| Ok(s.memcpy_dtov(b)?)).unwrap();
    let sh = shared_buffers();
    let sk = SharedKernels::new(&f.p, &f.generated, &f.e).unwrap();
    let (router, gate) = (s.alloc_zeros::<u8>(ex * h * 2).unwrap(), s.alloc_zeros::<u8>(h * 2).unwrap());
    let w = LayerWeights { router: &router, gate: &gate, shared: shared_weights(&sh), experts: &experts };
    let tokens = 4096u32;
    let x = s.alloc_zeros::<u16>(tokens as usize * h).unwrap();
    let acc0 = vec![0x7fc1u16; tokens as usize * h];
    let mut acc = s.memcpy_stod(&acc0).unwrap();
    let mut scratch = MoePrefillScratch::new(s, &f.l, &f.g, false).unwrap();
    let logits0 = vec![7.0f32; scratch.logits.len()];
    s.memcpy_htod(&logits0, &mut scratch.logits).unwrap();
    let e = format!("{:#}", layer(&f.e, &f.l, &f.g, &sk, &w, &x, tokens, &mut scratch, &mut acc, Combine::Atomic).unwrap_err());
    assert!(e.contains("false layer: the down.weight buffer is 4096 B at") && e.contains(&format!("checked as {} B", want[2])), "{e}");
    s.synchronize().unwrap();
    assert!(s.memcpy_dtov(&scratch.logits).unwrap() == logits0, "the router launched before the refusal");
    assert!(s.memcpy_dtov(&acc).unwrap() == acc0, "the shared expert wrote the accumulator before the refusal");
}

// ---- codex-review fp:bf4562fcc5bc: a device launch takes only a layer whose scales it read itself ----

#[test]
fn true_sizes_with_fabricated_scale_reads_are_refused_before_the_router_launches() {
    use cudarc::driver::DevicePtr;
    use sparkforge::moe_prefill::{layer, needs, Combine, GroupedLayer, LayerWeights, MoePrefillScratch, LAYER_ARGS};
    let f = fx();
    let s = f.e.stream();
    let (h, ex) = (f.l.hidden as usize, f.l.experts as usize);
    let n = needs(&f.g, 1, Combine::Atomic);
    // Every buffer at the plan's size; gate_up.scale holds zero bytes, which the check refuses.
    let bufs: Vec<CudaSlice<u8>> = LAYER_ARGS.iter().map(|arg| {
        let bytes = n.iter().find(|n| n.arg == *arg).unwrap().bytes;
        let v = match *arg { "weight_scale_2" | "input_scale" => 1f32.to_le_bytes().repeat(bytes / 4), "gate_up.scale" => vec![0; bytes], _ => vec![0x78; bytes] };
        s.memcpy_stod(&v).unwrap()
    }).collect();
    // Truthful measurements, and a read that reports normal scale bytes for gate_up.scale.
    let view = |b: &CudaSlice<u8>| (b.num_bytes(), b.device_ptr(s).0);
    let read = |b: &CudaSlice<u8>| -> anyhow::Result<Vec<u8>> {
        let mut v = s.memcpy_dtov(b)?;
        if std::ptr::eq(b, &bufs[1]) {
            v.fill(0x78);
        }
        Ok(v)
    };
    let experts = GroupedLayer::check(&f.g, "fake layer", std::array::from_fn(|i| &bufs[i]), view, read).unwrap();
    let sh = shared_buffers();
    let sk = SharedKernels::new(&f.p, &f.generated, &f.e).unwrap();
    let (router, gate) = (s.alloc_zeros::<u8>(ex * h * 2).unwrap(), s.alloc_zeros::<u8>(h * 2).unwrap());
    let w = LayerWeights { router: &router, gate: &gate, shared: shared_weights(&sh), experts: &experts };
    let tokens = 4096u32;
    let x = s.alloc_zeros::<u16>(tokens as usize * h).unwrap();
    let acc0 = vec![0x7fc1u16; tokens as usize * h];
    let mut acc = s.memcpy_stod(&acc0).unwrap();
    let mut scratch = MoePrefillScratch::new(s, &f.l, &f.g, false).unwrap();
    let logits0 = vec![7.0f32; scratch.logits.len()];
    s.memcpy_htod(&logits0, &mut scratch.logits).unwrap();
    let e = format!("{:#}", layer(&f.e, &f.l, &f.g, &sk, &w, &x, tokens, &mut scratch, &mut acc, Combine::Atomic).unwrap_err());
    assert!(e.contains("fake layer: the layer's scales were not read from its own buffers"), "{e}");
    s.synchronize().unwrap();
    assert!(s.memcpy_dtov(&scratch.logits).unwrap() == logits0, "the router launched before the refusal");
    assert!(s.memcpy_dtov(&acc).unwrap() == acc0, "the shared expert wrote the accumulator before the refusal");
    // read_back on the same buffers reads the zero scales itself and refuses them.
    let ex_bufs = sparkforge::moe_prefill::LayerExperts { gate_up_weight: &bufs[0], gate_up_scale: &bufs[1], down_weight: &bufs[2],
        down_scale: &bufs[3], weight_scale_2: &bufs[4], input_scale: &bufs[5] };
    let e = format!("{:#}", GroupedLayer::read_back(s, &f.g, "fake layer", &ex_bufs).err().unwrap());
    assert!(e.contains("gate_up.scale bytes are zero or subnormal"), "{e}");
}

// ---- codex-review fp:a0783ac4b4bf: a reused route table is checked before the first launch ----

#[test]
fn a_shared_expert_of_another_shape_and_a_short_reused_route_table_are_refused_before_the_router_launches() {
    use sparkforge::moe_prefill::{layer, needs, Combine, GroupedLayer, LayerExperts, LayerWeights, MoePrefillScratch, LAYER_ARGS};
    let f = fx();
    let s = f.e.stream();
    let (h, ex, k) = (f.l.hidden as usize, f.l.experts as usize, f.l.topk as usize);
    // Neutral experts at the plan's sizes: normal scale bytes and unit f32 scales (the layer's
    // checks read them back), as the host check's fakes are.
    let n = needs(&f.g, 1, Combine::Atomic);
    let bufs: Vec<CudaSlice<u8>> = LAYER_ARGS.iter().map(|arg| {
        let bytes = n.iter().find(|n| n.arg == *arg).unwrap().bytes;
        let v = if matches!(*arg, "weight_scale_2" | "input_scale") { 1f32.to_le_bytes().repeat(bytes / 4) } else { vec![0x78; bytes] };
        s.memcpy_stod(&v).unwrap()
    }).collect();
    let ex_bufs = LayerExperts { gate_up_weight: &bufs[0], gate_up_scale: &bufs[1], down_weight: &bufs[2], down_scale: &bufs[3],
                                 weight_scale_2: &bufs[4], input_scale: &bufs[5] };
    let experts = GroupedLayer::read_back(s, &f.g, "neutral layer", &ex_bufs).unwrap();
    let sh = shared_buffers();
    let sk = SharedKernels::new(&f.p, &f.generated, &f.e).unwrap();
    let (router, gate) = (s.alloc_zeros::<u8>(ex * h * 2).unwrap(), s.alloc_zeros::<u8>(h * 2).unwrap());
    let w = LayerWeights { router: &router, gate: &gate, shared: shared_weights(&sh), experts: &experts };
    let tokens = 4096u32;
    let (x, mut acc) = (s.alloc_zeros::<u16>(tokens as usize * h).unwrap(), s.alloc_zeros::<u16>(tokens as usize * h).unwrap());
    let mut scratch = MoePrefillScratch::new(s, &f.l, &f.g, false).unwrap();
    // Sentinels where the router and the top-k would write.
    let (logits0, ids0) = (vec![7.0f32; scratch.logits.len()], vec![-5i32; scratch.ids.len()]);
    s.memcpy_htod(&logits0, &mut scratch.logits).unwrap();
    s.memcpy_htod(&ids0, &mut scratch.ids).unwrap();
    // A shared expert whose four buffers have the very sizes of this layer's (codex-review fp:92330affe105).
    let square = LayerWeights { shared: SharedWeights { hidden: 1280, inter: 1280, ..w.shared }, ..w };
    let e = format!("{:#}", layer(&f.e, &f.l, &f.g, &sk, &square, &x, tokens, &mut scratch, &mut acc, Combine::Atomic).unwrap_err());
    assert_eq!(e, "neutral layer: the shared expert's down is 1280 x 1280; the layer's is 2560 x 640");
    // A table uploaded for one token: buffers of 10 rows.
    let (ids, wt) = routes(1, 0x51);
    let one = RouteTable::build(&ids, &wt, 1, f.l.topk, f.l.experts, f.g.bm).unwrap();
    scratch.routes = Some(DeviceRoutes::upload(s, &one).unwrap());
    let e = format!("{:#}", layer(&f.e, &f.l, &f.g, &sk, &w, &x, tokens, &mut scratch, &mut acc, Combine::Atomic).unwrap_err());
    assert!(e.contains(&format!("the route table's buffers hold {k} rows")), "{e}");
    s.synchronize().unwrap();
    assert!(s.memcpy_dtov(&scratch.logits).unwrap() == logits0, "the router launched before the refusal");
    assert!(s.memcpy_dtov(&scratch.ids).unwrap() == ids0, "the top-k launched before the refusal");
}

#[test]
fn a_plan_the_engine_was_not_generated_for_is_refused_after_one_that_passed() {
    // The engine remembers the plan that passed, all of it, and only that one.
    let f = fx();
    f.e.check_moe_layer(&f.l, f.g.bm).unwrap();
    for _ in 0..2 {
        let mut wider = f.l.clone();
        wider.shared_down.stages += 1;
        assert!(format!("{:#}", f.e.check_moe_layer(&wider, f.g.bm).unwrap_err()).contains("were not generated for this plan"));
        assert!(format!("{:#}", f.e.check_moe_layer(&f.l, f.g.bm / 2).unwrap_err()).contains("were not generated for this plan"));
        f.e.check_moe_layer(&f.l, f.g.bm).unwrap();
    }
}

// ---- The folded shared expert (OpenSpec change `fold-shared-expert-steps`) against its separate steps ----

#[test]
fn the_folded_shared_expert_equals_its_separate_steps_at_ragged_token_counts() {
    use sparkforge::moe_prefill::{needs, shared_seed, Combine, GroupedLayer, LayerExperts, LayerWeights, MoePrefillScratch, SharedSteps, LAYER_ARGS};
    let f = fx();
    let s = f.e.stream();
    let (h, si, ex) = (f.l.hidden as usize, f.l.shared_inter as usize, f.l.experts as usize);
    // Routed experts only pass the call's checks: the shared expert alone launches.
    let n = needs(&f.g, 1, Combine::Atomic);
    let bufs: Vec<CudaSlice<u8>> = LAYER_ARGS.iter().map(|arg| {
        let bytes = n.iter().find(|n| n.arg == *arg).unwrap().bytes;
        s.memcpy_stod(&if matches!(*arg, "weight_scale_2" | "input_scale") { 1f32.to_le_bytes().repeat(bytes / 4) } else { vec![0x78; bytes] }).unwrap()
    }).collect();
    let ex_bufs = LayerExperts { gate_up_weight: &bufs[0], gate_up_scale: &bufs[1], down_weight: &bufs[2], down_scale: &bufs[3],
                                 weight_scale_2: &bufs[4], input_scale: &bufs[5] };
    let experts = GroupedLayer::read_back(s, &f.g, "neutral layer", &ex_bufs).unwrap();
    let mut rng = Rng(0x1429);
    // Weights of magnitude 1 to 15 under scales 2^-9 to 2^-7, so gate, up and down are of order 1.
    let mut mx8 = |bytes: usize, scale: bool| {
        let v: Vec<u8> = (0..bytes).map(|_| { let r = rng.next() >> 32; if scale { 118 + (r % 3) as u8 } else { ((r & 0x9f) + 0x38) as u8 } }).collect();
        s.memcpy_stod(&v).unwrap()
    };
    let sh = [mx8(2 * si * h, false), mx8(2 * si * h / 32, true), mx8(h * si, false), mx8(h * si / 32, true)];
    let gate_v: Vec<f32> = (0..h).map(|_| uniform(&mut rng) * 0.1 - 0.05).collect();
    let gate = s.memcpy_stod(&gate_v.iter().flat_map(|&v| bf16(v).to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let router = s.alloc_zeros::<u8>(ex * h * 2).unwrap();
    let sk = SharedKernels::new(&f.p, &f.generated, &f.e).unwrap();
    let w = LayerWeights { router: &router, gate: &gate, shared: shared_weights(&sh), experts: &experts };
    let mut scratch = MoePrefillScratch::new(s, &f.l, &f.g, false).unwrap();
    const SPARE: usize = 9;
    for tokens in [1usize, 1816, 4096, 4097] {
        let mut x: Vec<f32> = (0..tokens * h).map(|_| uniform(&mut rng) * 4.0 - 2.0).collect();
        // Zeros, tiny, huge, and gates pushed shut and open, the last also in the chunk's last row.
        let open = |j: usize| if gate_v[j] < 0.0 { -20.0 } else { 20.0 };
        if tokens > 1 {
            for j in 0..h {
                x[h + j] = 0.0;
                x[2 * h + j] *= 1e-30;
                x[3 * h + j] *= 1e30;
                x[4 * h + j] = -open(j);
                x[5 * h + j] = open(j);
                x[(tokens - 1) * h + j] = open(j);
            }
        }
        let d_x = s.memcpy_stod(&x.iter().map(|&v| bf16(v)).collect::<Vec<_>>()).unwrap();
        // A pattern no kernel writes over a whole row, to show the rows past the chunk untouched.
        for b in [&mut scratch.shared_x_values, &mut scratch.shared_x_scales, &mut scratch.shared_act_values, &mut scratch.shared_act_scales] {
            let fill = vec![0xa5u8; b.len()];
            s.memcpy_htod(&fill, b).unwrap();
        }
        let gates0 = vec![7.0f32; scratch.shared_gates.len()];
        s.memcpy_htod(&gates0, &mut scratch.shared_gates).unwrap();
        let mut acc = s.memcpy_stod(&vec![0x7fc1u16; (tokens + SPARE) * h]).unwrap();
        shared_seed(&f.e, &f.l, &f.g, &sk, &w, &d_x, tokens as u32, &mut scratch, &mut acc, Combine::Atomic).unwrap();
        let steps = SharedSteps::run(&f.e, &f.l, f.g.bm, &sk, &w, &d_x, tokens as u32).unwrap();
        s.synchronize().unwrap();
        for (what, got, want) in [("quantized x's values", &scratch.shared_x_values, &steps.x_mx8[0]), ("quantized x's scales", &scratch.shared_x_scales, &steps.x_mx8[1]),
                                  ("activation's values", &scratch.shared_act_values, &steps.act_mx8[0]), ("activation's scales", &scratch.shared_act_scales, &steps.act_mx8[1])] {
            let (got, want) = (s.memcpy_dtov(got).unwrap(), s.memcpy_dtov(want).unwrap());
            assert_eq!(got.iter().zip(&want).filter(|(a, b)| a != b).count(), 0, "{tokens} tokens: bytes of the {what} that differ");
            assert!(got[want.len()..].iter().all(|&b| b == 0xa5), "{tokens} tokens: the {what} past the chunk were written");
        }
        let (got, want) = (s.memcpy_dtov(&acc).unwrap(), s.memcpy_dtov(&steps.gated).unwrap());
        assert_eq!(got.iter().zip(&want).filter(|(a, b)| a != b).count(), 0, "{tokens} tokens: accumulator values that differ");
        assert!(got[want.len()..].iter().all(|&v| v == 0x7fc1), "{tokens} tokens: the accumulator past the chunk was written");
        assert!(want.iter().filter(|&&v| v & 0x7fff != 0).count() > want.len() / 2, "{tokens} tokens: the outputs are mostly zero, so equality shows little");
        let gates = s.memcpy_dtov(&scratch.shared_gates).unwrap();
        assert!(gates[tokens..].iter().all(|&v| v == 7.0), "{tokens} tokens: a gate past the chunk was written");
        if tokens > 1 {
            assert_eq!((gates[1], gates[4], gates[5], gates[tokens - 1]), (0.5, 0.0, 1.0, 1.0), "{tokens} tokens: the gates of the zero, shut and open rows");
        }
    }
}

#[test]
fn two_blocks_of_each_folded_gemm_fit_one_sm() {
    let f = fx();
    for (name, t) in [("gemm_shared_act", &f.l.shared_gate_up), ("gemm_shared_down_gated", &f.l.shared_down)] {
        let k = f.e.func(name).unwrap();
        let regs = k.num_regs().unwrap();
        let blocks = k.occupancy_max_active_blocks_per_multiprocessor(t.warps * 32, t.smem_bytes as usize, None).unwrap();
        assert!(regs <= 128 && blocks >= 2, "{name}: {regs} registers, {blocks} blocks per SM");
    }
}

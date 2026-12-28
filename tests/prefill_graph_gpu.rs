//! A prefill chunk's graph on a GB10: prompt kernels captured once at a chunk's token count, then
//! replayed on other tokens' data. Run on spark-5:
//! `cargo test --release --features cuda --test prefill_graph_gpu`.
#![cfg(feature = "cuda")]

use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::CudaSlice;
use sparkforge::moe_prefill::{layer, Combine, GroupedLayer, LayerExperts, LayerWeights, MoePrefillScratch, SharedKernels, SharedWeights, Synthetic};
use sparkforge::plan::{self, PlanOpts};
use sparkforge::reference::Rng;
use sparkforge::{codegen, config::ModelSpec, runtime::Engine, target::GB10};

/// The MoE layer's routes depend on its input, so a graph holds up only if no launch in it was
/// sized or pointed by a value the host read while capturing. The graph is captured on one input
/// and replayed on another; ordered mode makes both runs' outputs exact, so they must be bitwise
/// equal to a direct call.
#[test]
fn a_captured_moe_layer_replays_bitwise_on_tokens_it_was_not_captured_with() {
    const T: u32 = 16_384;
    let spec = ModelSpec::from_json(&std::fs::read_to_string("configs/qwen3.8-flash-next-nvfp4.json").unwrap(), None).unwrap();
    let p = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: T, ctx: T, verify_rows: vec![], mtp: None });
    let (l, g) = (p.moe_layer_prefill.clone().unwrap(), p.moe_prefill.clone().unwrap());
    let generated = codegen::generate(&p);
    let e = Engine::load(&generated, "/usr/local/cuda/include").unwrap();
    // SAFETY: every launch and copy below is on the engine's one stream.
    unsafe { e.ctx().disable_event_tracking() };
    let e = e.on_new_stream().unwrap();
    let s = e.stream().clone();
    let (h, si, ex, k) = (l.hidden as usize, l.shared_inter as usize, l.experts as usize, l.topk as usize);

    let mut rng = Rng(0x1361);
    let experts = Synthetic::generate(ex, h, g.inter as usize, &rng.bf16(64 * h), 0x1361).unwrap();
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let bf16s = |v: Vec<u16>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let up = |v: &[u8]| s.memcpy_stod(v).unwrap();
    let ([guw, gus, dnw, dns], _) = experts.packed().unwrap();
    let d = [guw, gus, dnw, dns, f32s(&experts.ws2), f32s(&experts.input_scale)].map(|v| up(&v));
    let layer_bufs = LayerExperts { gate_up_weight: &d[0], gate_up_scale: &d[1], down_weight: &d[2], down_scale: &d[3], weight_scale_2: &d[4], input_scale: &d[5] };
    let grouped = GroupedLayer::read_back(&s, &g, "random layer", &layer_bufs).unwrap();
    // Every finite E4M3 code in turn, under scale 2^-7.
    let codes: Vec<u8> = (0..=255u8).filter(|c| c & 0x7f != 0x7f).cycle().take(2 * si * h).collect();
    let sh = [up(&codes), up(&codes[..si * h]), up(&vec![120; 2 * si * h / 32]), up(&vec![120; si * h / 32])];
    let shared = SharedWeights { hidden: l.hidden, inter: l.shared_inter, gate_up_weight: &sh[0], gate_up_scale: &sh[2], down_weight: &sh[1], down_scale: &sh[3] };
    let kernels = SharedKernels::new(&p, &generated, &e).unwrap();
    let (router, gate) = (up(&bf16s(rng.bf16_scaled(ex * h, 0.035))), up(&bf16s(rng.bf16_scaled(h, 0.035))));
    let w = LayerWeights { router: &router, gate: &gate, shared, experts: &grouped };
    let mut scratch = MoePrefillScratch::new(&s, &l, &g, true).unwrap();

    let mut resized = 0;
    for tokens in [1u32, 100, 4096, T] {
        let n = tokens as usize * h;
        let inputs = [rng.bf16(n), rng.bf16(n)];
        let mut x = s.memcpy_stod(&inputs[0]).unwrap();
        let mut acc = s.alloc_zeros::<u16>(n).unwrap();
        let nan = vec![0x7fc0u16; n];
        let read = |scratch: &MoePrefillScratch, acc: &CudaSlice<u16>| {
            let routes = scratch.routes.as_ref().unwrap().download(&s).unwrap();
            (s.memcpy_dtov(acc).unwrap(), s.memcpy_dtov(&scratch.ids.slice(0..tokens as usize * k)).unwrap(), routes.tiles)
        };
        // Direct calls. The first one of the test also allocates the route table, which a capture must not.
        let want = [0, 1].map(|i| {
            s.memcpy_htod(&inputs[i], &mut x).unwrap();
            s.memcpy_htod(&nan, &mut acc).unwrap();
            layer(&e, &l, &g, &kernels, &w, &x, tokens, &mut scratch, &mut acc, Combine::Ordered).unwrap();
            read(&scratch, &acc)
        });
        // The graph is compared with these, so they must not hold a position no launch wrote.
        for (i, (out, ..)) in want.iter().enumerate() {
            assert_eq!(out.iter().position(|&v| v & 0x7f80 == 0x7f80), None, "{tokens} tokens, input {i}: the first output a direct call left unwritten or not finite");
        }
        resized += usize::from(want[0].2.len() != want[1].2.len());
        assert!(want[0].1 != want[1].1, "{tokens} tokens: both inputs route alike, so a replay could not show a baked-in route");

        s.memcpy_htod(&inputs[0], &mut x).unwrap();
        s.synchronize().unwrap();
        s.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        let launched = layer(&e, &l, &g, &kernels, &w, &x, tokens, &mut scratch, &mut acc, Combine::Ordered);
        let graph = s.end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
        launched.unwrap();
        let graph = graph.unwrap().expect("the capture recorded launches");
        for i in [1, 0, 1] {
            s.memcpy_htod(&inputs[i], &mut x).unwrap();
            s.memcpy_htod(&nan, &mut acc).unwrap();
            graph.launch().unwrap();
            let got = read(&scratch, &acc);
            assert!(got.1 == want[i].1 && got.2 == want[i].2, "{tokens} tokens, input {i}: the graph routes differently from a direct call");
            assert_eq!(got.0.iter().zip(&want[i].0).position(|(a, b)| a != b), None, "{tokens} tokens, input {i}: the first output that differs");
        }
        println!("{tokens} tokens: {} and {} M-tiles, replays bitwise equal", want[0].2.len(), want[1].2.len());
    }
    assert!(resized > 0, "no length had inputs with different M-tile counts, so a tile count fixed at capture would pass");
}

//! A prompt chunk bound to a decode program's memory, and run on a GB10 against token-by-token
//! ingestion. The device test runs on spark-5:
//! `cargo test --release --features cuda --test prefill_chunk -- --nocapture`.
mod common;

use serde_json::json;
use sparkforge::config::ModelSpec;
use sparkforge::engine::{binding::{BoundDecode, Buffer}, chunk::ChunkBuffers, memory::DecodeMemory, prefill::ChunkPlan, program::{DecodeProgram, Stage}};
use sparkforge::hc_prefill::{check_mixer, DownWeights};
use sparkforge::input_prefill::{check_embed, check_ple, Span};
use sparkforge::load_plan::PleMode;
use sparkforge::plan::{self, Bf16Storage, Plan, PlanOpts};
use sparkforge::reference::{f2bf, Rng};
use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
use sparkforge::{codegen, target::GB10};
use std::path::PathBuf;

/// Tokens in a full chunk, and positions the decode memory holds.
const CHUNK: u32 = 256;
const CAPACITY: u32 = 512;

/// A 4-layer Flash Next, wide enough for every prompt kernel and for the 12-bit down weights.
fn config(hidden: u32) -> (serde_json::Value, ModelSpec) {
    let mut config = common::tiny_config();
    let text = config["text_config"].as_object_mut().unwrap();
    for (key, value) in [
        ("hidden_size", hidden), ("moe_intermediate_size", 128), ("shared_expert_intermediate_size", 128),
        ("linear_key_head_dim", 128), ("linear_value_head_dim", 128), ("indexer_head_dim", 128), ("hc_lowrank", 32), ("ple_embed_dim", 256),
        ("vocab_size", 1024), ("eos_token_id", 0),
        // The shapes that GDN's and QSA's prompt kernels take.
        ("linear_num_value_heads", 4), ("num_attention_heads", 12), ("num_key_value_heads", 1), ("head_dim", 256), ("indexer_n_heads", 4),
        // The router GEMM needs whole 64s of experts.
        ("num_experts", 64), ("num_experts_per_tok", 8),
    ] {
        text.insert(key.into(), json!(value));
    }
    text.get_mut("rope_parameters").unwrap()["mrope_section"] = json!([16, 8, 8]);
    let spec = ModelSpec::from_json(&config.to_string(), None).unwrap();
    (config, spec)
}

/// A checkpoint of [`config`] with random weights. The values keep activations near 1. The routed experts' `down` matrices are zero
/// outside the layers in `experts`: decode runs them on BF16 activations and a prompt chunk on FP4 ones,
/// so only without them do both compute the same function.
fn checkpoint(name: &str, experts: &[u32]) -> (PathBuf, ModelSpec, Checkpoint) {
    let (config, spec) = config(512);
    let tensors = common::hybrid_tensors(&spec, "layers.1.ple", common::TINY_TABLE_ROWS);
    let dir = common::write_hybrid(name, &config, &tensors, &common::TINY_VOCAB_SIZES);
    let file = dir.join("model.safetensors");
    let mut bytes = std::fs::read(&file).unwrap();
    let header_end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end]).unwrap();
    let mut rng = Rng(0x1361);
    for (name, dtype, shape) in &tensors {
        let at = |i: usize| header_end + header[name]["data_offsets"][i].as_u64().unwrap() as usize;
        let out = &mut bytes[at(0)..at(1)];
        let n = shape.iter().product::<usize>();
        let columns = *shape.last().unwrap_or(&1);
        let spread = 1.7 / (columns as f32).sqrt();
        let ends = |suffix: &str| name.ends_with(suffix);
        let mut bf16 = |centre: f32, spread: f32| (0..n).flat_map(|_| f2bf(centre + spread * rng.unif()).to_le_bytes()).collect::<Vec<u8>>();
        match *dtype {
            "BF16" if ends("embed_tokens.weight") => out.copy_from_slice(&bf16(0.0, 1.0)),
            "BF16" if ends("A_log") => out.copy_from_slice(&bf16(1.0, 1.0)),
            "BF16" if ends("dt_bias") => out.copy_from_slice(&bf16(-2.0, 1.0)),
            "BF16" if ends("norm.weight") => out.copy_from_slice(&bf16(1.0, 0.5)),
            "BF16" if ends("conv1d.weight") => out.copy_from_slice(&bf16(0.0, 0.5)),
            "BF16" => out.copy_from_slice(&bf16(0.0, spread)),
            "F32" => {
                let value = match name.strip_suffix(".weight_scale_2") {
                    // The intermediate rows must stay under the largest value FP4 holds at `input_scale`
                    // (672), and what the experts add must be far above rounding.
                    Some(module) if module.contains(".experts.") => if module.ends_with("down_proj") { 8.0 } else { 0.25 * 1.7 / 512f32.sqrt() },
                    Some(_) => 0.25 * spread,
                    None => if ends("input_scale") { 0.25 } else { 1.0 },
                };
                out.chunks_exact_mut(4).for_each(|v| v.copy_from_slice(&value.to_le_bytes()));
            }
            // MXFP8 weights of magnitude 1/8 to 1, and one power-of-two scale.
            "F8_E4M3" if ends(".weight") => out.iter_mut().for_each(|v| { let r = rng.next_u64(); *v = (r as u8 & 0x80) | (0x20 + (r >> 8) as u8 % 24) }),
            "U8" if ends("weight_scale") => out.fill((127.0 + (2.0 * spread).log2().round()) as u8),
            "F8_E4M3" => out.fill(0x38),
            "U8" => {
                // Drawn even when silenced, so that `experts` changes no other weight.
                out.iter_mut().for_each(|v| *v = (rng.next_u64() >> 8) as u8);
                if name.contains(".experts.") && ends("down_proj.weight") && !experts.iter().any(|l| name.contains(&format!("layers.{l}."))) {
                    out.fill(0);
                }
            }
            "I64" if ends("layer_multipliers") => out.chunks_exact_mut(8).zip([1i64, 7919, 104_729]).for_each(|(v, m)| v.copy_from_slice(&m.to_le_bytes())),
            _ => {}
        }
    }
    std::fs::write(&file, bytes).unwrap();
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    (dir, spec_from_checkpoint(&resolved, None, None).unwrap(), Checkpoint::open_dir(&resolved).unwrap())
}

fn plan_of(spec: &ModelSpec, storage: Bf16Storage) -> Plan {
    plan::build_stored(spec, &GB10, &PlanOpts { prefill_tokens: CHUNK, ctx: CAPACITY, verify_rows: vec![] }, storage).unwrap()
}

/// Made-up addresses, far apart: the decode arena, the chunk's values and the packed PLE rows, then
/// the weights one after another.
const ARENA: u64 = 1 << 40;
const VALUES: u64 = 2 << 40;
const ROWS: u64 = 3 << 40;

fn weight_spans(memory: &DecodeMemory) -> Vec<Span> {
    memory.weights().buffers.iter().scan(4u64 << 40, |at, b| {
        let span = Span { ptr: *at, bytes: b.bytes };
        *at = (*at + b.bytes).next_multiple_of(256);
        Some(span)
    }).collect()
}

#[test]
fn every_stage_of_a_chunk_binds_what_the_stage_before_it_wrote() {
    let (dir, spec, ck) = checkpoint("chunk_binding", &[]);
    for storage in [Bf16Storage::Checkpoint, Bf16Storage::Bf12] {
        let plan = plan_of(&spec, storage);
        let generated = codegen::generate(&plan);
        let program = DecodeProgram::from_resolved_plan(&plan).unwrap();
        let bound = program.bind(&generated).unwrap();
        let memory = DecodeMemory::prepare(&program, &bound, &ck, PleMode::Disk, CAPACITY, 1, None).unwrap();
        let chunk = ChunkPlan::new(&program, &bound, CAPACITY).unwrap();
        let spans = weight_spans(&memory);
        let x = ChunkBuffers::new(&program, &bound, &memory, &chunk, ARENA, VALUES, &spans).unwrap();
        assert!(plan.qsa_prefill.is_some() && plan.gdn_prefill.is_some(), "{:?}", plan.notes);
        let (input, mixers) = (plan.input_prefill.as_ref().unwrap(), plan.hc_prefill.as_ref().unwrap());
        assert_eq!(mixers.unpack, storage == Bf16Storage::Bf12);
        let named = |name: &str| spans[memory.weights().buffers.iter().position(|b| b.name == name).unwrap()];
        let (t, h, s) = (u64::from(CHUNK), u64::from(spec.hidden), 4u64);
        let rows = Span { ptr: ROWS, bytes: t * 256 * 9 / 16 };

        // What the stages so far have left: the residual, and a block output with its injection.
        let mut state = 0;
        let mut pending: Option<(u64, u64)> = None;
        let mut injection = 0;
        let mut mixed = 0;
        for stage in program.stages.iter().map(|item| item.stage) {
            match stage {
                Stage::Embed => {
                    let e = x.embed().unwrap();
                    // The second full chunk fits the decode memory, a token more does not.
                    check_embed(input, &e, CHUNK, CHUNK).unwrap();
                    assert!(check_embed(input, &e, CHUNK + 1, CHUNK).unwrap_err().to_string().contains("token history"));
                    assert_eq!((e.table, e.token_ids), (named("embed_tokens.weight"), x.token_ids().unwrap()));
                    state = e.wide.ptr;
                }
                Stage::Ple { .. } => {
                    let (w, p) = x.ple(stage, rows).unwrap();
                    check_ple(input, &w, &p, CHUNK, CHUNK).unwrap();
                    assert_eq!((w.key, w.value, w.filter), (named("layers.1.ple.key_proj.weight"), named("layers.1.ple.value_proj.weight"), named("layers.1.ple.conv1d.weight")));
                    assert_eq!((p.rows, p.state.ptr), (rows, state));
                    let from = p.pending.unwrap();
                    assert_eq!((Some((from.block.ptr, from.injection.ptr)), from.stride), (pending.take(), 4));
                    assert!((ARENA..VALUES).contains(&p.history.ptr), "the history ring is decode's");
                    state = p.out.ptr;
                }
                Stage::MixAttention { layer } | Stage::MixMoe { layer } => {
                    let (w, m) = x.mixer(stage).unwrap();
                    check_mixer(mixers, &w, &m, CHUNK).unwrap();
                    let module = format!("layers.{layer}.{}_hyper_connection", if matches!(stage, Stage::MixMoe { .. }) { "mlp" } else { "attn" });
                    assert_eq!((w.norm, w.up), (named(&format!("{module}.hc_norm.weight")), named(&format!("{module}.input_mix_weight_up.weight"))));
                    let (down, inject) = (format!("{module}.input_mix_weight_down.weight"), format!("{module}.block_inject_weight.weight"));
                    match w.down {
                        DownWeights::Bf16 { down: d, inject: i } => assert_eq!((d, i), (named(&down), Some(named(&inject)))),
                        DownWeights::Packed { down: d, inject: i, .. } => for (p, name) in [(d, down), (i.unwrap(), inject)] {
                            assert_eq!([p.rows, p.table, p.escapes], ["by_thread", "table", "escapes"].map(|part| named(&format!("{name}.bf12_{part}"))));
                        },
                    }
                    assert_eq!((m.state.ptr, m.pending.map(|p| (p.block.ptr, p.injection.ptr))), (state, pending.take()), "{stage:?}");
                    (state, injection, mixed) = (m.state_out.ptr, m.injection_out.unwrap().ptr, m.out.ptr);
                }
                Stage::Gdn { .. } | Stage::Qsa { .. } => {
                    // Decode kernels on one row: its mixed input and block output, and decode's own state.
                    let of = |row: u32| -> Vec<(Buffer, u64)> {
                        bound.launches.iter().filter(|l| l.stage == stage).flat_map(|l| l.args.iter().copied().zip(x.decode_args(l, row).unwrap())).collect()
                    };
                    let (first, last) = (of(0), of(CHUNK - 1));
                    let mut block = 0;
                    for (&(arg, a), &(_, b)) in first.iter().zip(&last) {
                        match arg {
                            Buffer::Output(_, "mixed") => assert_eq!((a, b), (mixed, mixed + (t - 1) * h * 2)),
                            Buffer::Output(_, "block") => {
                                assert_eq!(b, a + (t - 1) * h * 2);
                                block = a;
                            }
                            _ => assert!(a == b && !(VALUES..ROWS).contains(&a), "{arg:?}"),
                        }
                    }
                    assert_ne!(block, 0);
                    pending = Some((block, injection));
                }
                Stage::Moe { .. } => {
                    let (from, to) = x.moe(stage).unwrap();
                    assert_eq!((from.ptr, from.bytes, to.bytes), (mixed, t * h * 2, t * h * 2));
                    pending = Some((to.ptr, injection));
                }
                Stage::MixFinal => {
                    let launch = bound.launches.iter().find(|l| l.stage == stage).unwrap();
                    let at = |row: u32, name: &str| x.decode_args(launch, row).unwrap()[launch.kernel.args.iter().position(|&a| a == name).unwrap()];
                    let (block, injection) = pending.take().unwrap();
                    for row in [0, 99, CHUNK - 1] {
                        let r = u64::from(row);
                        assert_eq!([at(row, "state"), at(row, "block_output"), at(row, "injection")], [state + r * s * h * 2, block + r * h * 2, injection + r * s * 2]);
                        assert!((ARENA..VALUES).contains(&at(row, "y")));
                    }
                    assert_eq!(at(0, "norm_weight"), named("hyper_connection_mixer.hc_norm.weight").ptr);
                    assert!(x.decode_args(launch, CHUNK).is_err());
                }
                Stage::Head => for launch in bound.launches.iter().filter(|l| l.stage == stage) {
                    assert_eq!(x.decode_args(launch, 0).unwrap(), x.decode_args(launch, CHUNK - 1).unwrap());
                },
            }
        }
        // So is a chunk planned for a narrower model, before a row's address passes its buffer.
        let narrow = plan_of(&config(256).1, Bf16Storage::Checkpoint);
        let (g, p) = (codegen::generate(&narrow), DecodeProgram::build(&narrow, 1).unwrap());
        let other = ChunkPlan::new(&p, &p.bind(&g).unwrap(), CAPACITY).unwrap();
        let x = ChunkBuffers::new(&program, &bound, &memory, &other, ARENA, VALUES, &spans).unwrap();
        let launch = bound.launches.iter().find(|l| l.kernel.entry == "gemv_gdn_in_proj").unwrap();
        assert!(x.decode_args(launch, CHUNK / 2 - 1).is_ok());
        assert!(x.decode_args(launch, CHUNK / 2).unwrap_err().to_string().contains("planned for another model"));

        // A load that is not the plan's is refused.
        assert!(ChunkBuffers::new(&program, &bound, &memory, &chunk, ARENA, VALUES, &spans[1..]).is_err());
        let mut short = spans.clone();
        short[0].bytes -= 1;
        assert!(ChunkBuffers::new(&program, &bound, &memory, &chunk, ARENA, VALUES, &short).is_err());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// The parts of a decode arena that outlive a step, in a comparable form.
#[allow(dead_code)]
fn state_buffers(bound: &BoundDecode<'_>) -> Vec<Buffer> {
    let mut all: Vec<Buffer> = bound.launches.iter().flat_map(|l| l.args.iter().copied()).filter(|b| matches!(b, Buffer::Layer(..))).collect();
    all.sort();
    all.dedup();
    all
}

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use sparkforge::engine::{chunk::ChunkRunner, graph::DecodeGraph, ple::PleHash};
    use sparkforge::reference::bf2f;
    use sparkforge::runtime::Engine;
    use std::collections::BTreeMap;

    /// Everything a prompt leaves behind, and the tokens decode then generates from it.
    struct After {
        exact: [Vec<u8>; 2],
        values: BTreeMap<Buffer, Vec<f32>>,
        tokens: Vec<u32>,
    }

    fn floats(buffer: Buffer, bytes: &[u8]) -> Vec<f32> {
        match buffer {
            Buffer::Layer(_, "gdn_state") => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            Buffer::Layer(_, "qsa_k" | "qsa_v") => bytes.iter().map(|&b| sparkforge::mx8::e4m3(b) as f32).collect(),
            _ => bytes.chunks_exact(2).map(|c| bf2f(u16::from_le_bytes([c[0], c[1]]))).collect(),
        }
    }

    /// The largest difference between two runs of `n` tokens in any buffer, relative to the buffer's
    /// largest value.
    fn difference(a: &After, b: &After, n: usize) -> (f64, Buffer) {
        a.values.iter().map(|(&buffer, x)| {
            let y = &b.values[&buffer];
            let top = y.iter().fold(0f64, |m, v| m.max(f64::from(v.abs())));
            // The first compressed key is written once 4 tokens are in.
            let empty = n < 4 && matches!(buffer, Buffer::Layer(_, "qsa_compressed_keys"));
            assert!(top.is_finite() && (top > 0.0) != empty, "{buffer:?}'s largest value is {top}");
            let worst = x.iter().zip(y).map(|(p, q)| f64::from((p - q).abs())).fold(0f64, |m, d| if d.is_finite() { m.max(d) } else { f64::INFINITY });
            (if empty { worst } else { worst / top }, buffer)
        }).max_by(|p, q| p.0.total_cmp(&q.0)).unwrap()
    }

    struct Setup<'a> {
        spec: &'a ModelSpec,
        ck: &'a Checkpoint,
        engine: &'a Engine,
        generated: &'a codegen::Generated,
        program: &'a DecodeProgram<'a>,
        bound: &'a BoundDecode<'a>,
        memory: &'a DecodeMemory,
        chunk: &'a ChunkPlan,
    }

    impl Setup<'_> {
        /// Ingests `prompt` split at `chunks`' lengths, or token by token if there are none, then
        /// generates 8 tokens with decode.
        fn run(&self, prompt: &[u32], chunks: &[usize]) -> After {
            let table = &self.memory.weights().ple_table;
            let hash = PleHash::new(self.spec, self.ck, table).unwrap();
            let gather = |history: &[u32], range: std::ops::Range<usize>| {
                let mut rows = vec![];
                hash.chunk_rows(history, range.clone(), &mut rows).unwrap();
                let mut packed = vec![0; table.gather_size(range.len()).unwrap().1 as usize];
                table.gather(self.ck, &rows, &mut packed).unwrap();
                packed
            };
            let stream = self.engine.stream().clone();
            let admission = self.memory.admit().unwrap();
            let device = self.memory.allocate(&stream, self.ck, &admission).unwrap();
            drop(admission);
            if !chunks.is_empty() {
                assert_eq!(chunks.iter().sum::<usize>(), prompt.len());
                let mut runner = ChunkRunner::new(self.engine, self.generated, self.program, self.bound, self.memory, &device, self.chunk).unwrap();
                let mut start = 0;
                for &n in chunks {
                    let range = start..start + n;
                    // SAFETY: the memory is this run's own, and holds the state of `start` positions.
                    unsafe { runner.run(&prompt[range.clone()], start as u32, &gather(prompt, range), start + n == prompt.len()) }.unwrap();
                    start += n;
                }
                stream.synchronize().unwrap();
            }
            // SAFETY: the engine compiled this program, whose memory `device` is.
            let mut graph = unsafe { DecodeGraph::capture(self.engine, stream, self.bound, self.memory, device, true) }.unwrap();
            let step = |graph: &mut DecodeGraph<'_>, history: &[u32]| {
                graph.write_header("token", &history.last().unwrap().to_le_bytes()).unwrap();
                graph.write_ple_rows(&gather(history, history.len() - 1..history.len())).unwrap();
                // SAFETY: the memory holds the state of every earlier position, and capacity is left.
                unsafe { graph.replay() }.unwrap();
            };
            if chunks.is_empty() {
                (1..=prompt.len()).for_each(|n| step(&mut graph, &prompt[..n]));
            }
            let exact = [Buffer::Header("position"), Buffer::Scratch("token_history")].map(|b| graph.read(b).unwrap());
            let mut buffers = state_buffers(self.bound);
            buffers.push(Buffer::Output(Stage::Head, "logits"));
            let values = buffers.into_iter().map(|b| (b, floats(b, &graph.read(b).unwrap()))).collect();
            let mut history = prompt.to_vec();
            for i in 0..8 {
                let token = graph.read(Buffer::Header("token")).unwrap();
                history.push(u32::from_le_bytes(token[..4].try_into().unwrap()));
                if i < 7 {
                    step(&mut graph, &history);
                }
            }
            After { exact, values, tokens: history.split_off(prompt.len()) }
        }
    }

    /// Loads the checkpoint `name` and hands `test` what a run needs.
    fn with_setup<T>(name: &str, storage: Bf16Storage, experts: &[u32], test: impl FnOnce(&Setup<'_>, &[u32]) -> T) -> T {
        let (dir, spec, ck) = checkpoint(name, experts);
        let plan = plan_of(&spec, storage);
        let generated = codegen::generate(&plan);
        let program = DecodeProgram::from_resolved_plan(&plan).unwrap();
        let bound = program.bind(&generated).unwrap();
        let memory = DecodeMemory::prepare(&program, &bound, &ck, PleMode::Disk, CAPACITY, 1, None).unwrap();
        let chunk = ChunkPlan::new(&program, &bound, CAPACITY).unwrap();
        let engine = Engine::load(&generated, "/usr/local/cuda/include").unwrap().on_new_stream().unwrap();
        let mut rng = Rng(7);
        // Token 0 ends a sequence for the n-gram hash, and some land on both sides of a chunk edge.
        let prompt: Vec<u32> = (0..300).map(|i| if i % 50 == 49 || i == 255 { 0 } else { 1 + (rng.next_u64() % 1023) as u32 }).collect();
        let out = test(&Setup { spec: &spec, ck: &ck, engine: &engine, generated: &generated, program: &program, bound: &bound, memory: &memory, chunk: &chunk }, &prompt);
        std::fs::remove_dir_all(dir).unwrap();
        out
    }

    const LOGITS: Buffer = Buffer::Output(Stage::Head, "logits");

    /// Prompt kernels round sums in another order than decode's, and an MXFP8 cache rounds the result to
    /// 4 significant bits: next to the largest value one step is up to 1/8 of it. A row, position or
    /// weight that is not the right one differs by about the value itself.
    const MAX_DIFFERENCE: f64 = 0.2;

    /// Runs prompts of 1, 100, a full chunk, a full chunk and one token, and more splits, each against
    /// the same prompt token by token.
    fn compare(name: &str, storage: Bf16Storage) {
        with_setup(name, storage, &[], |setup, prompt| for lengths in [vec![1], vec![100], vec![256], vec![256, 1], vec![3, 97, 156], vec![256, 44]] {
            let n = lengths.iter().sum();
            let (got, want) = (setup.run(&prompt[..n], &lengths), setup.run(&prompt[..n], &[]));
            assert_eq!(u32::from_le_bytes(want.exact[0][..4].try_into().unwrap()) as usize, n);
            assert!(got.exact == want.exact, "{lengths:?}: position or token history");
            let (worst, buffer) = difference(&got, &want, n);
            println!("{storage:?}, {lengths:?}: largest difference {worst:.2e} in {buffer:?}; tokens {:?} and {:?}", got.tokens, want.tokens);
            assert!(worst < MAX_DIFFERENCE, "{lengths:?}: {buffer:?} differs by {worst:.2e} of its largest value");
            assert_eq!(got.tokens, want.tokens, "{lengths:?}");
        });
    }

    // Separate tests, so that they run side by side.
    #[test]
    fn chunks_leave_the_state_that_token_by_token_ingestion_does() {
        compare("chunk_run", Bf16Storage::Checkpoint);
    }

    #[test]
    fn chunks_with_12_bit_down_weights_leave_the_state_that_token_by_token_ingestion_does() {
        compare("chunk_run_bf12", Bf16Storage::Bf12);
    }

    /// A chunk rounds the routed experts' activations to FP4, as the checkpoint was quantized, and decode
    /// keeps them in BF16, so the two differ by more than rounding order. What the experts add must still
    /// be mostly the same, which another layer's experts, or none, would not give.
    #[test]
    fn a_chunk_runs_each_layer_s_own_routed_experts() {
        let rms = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(p, q)| f64::from(p - q).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
        let silent = with_setup("chunk_silent", Bf16Storage::Checkpoint, &[], |setup, prompt| setup.run(&prompt[..100], &[]));
        for layer in 0..4 {
            with_setup(&format!("chunk_experts_{layer}"), Bf16Storage::Checkpoint, &[layer], |setup, prompt| {
                let [whole, split, want] = [&[100][..], &[41, 59], &[]].map(|lengths| setup.run(&prompt[..100], lengths));
                let [w, p, d, s] = [&whole, &split, &want, &silent].map(|a| &a.values[&LOGITS][..]);
                // What the experts add to decode's logits, and how much of it a chunk computes differently.
                let effect = rms(d, s);
                let [fp4, splitting] = [rms(w, d), rms(p, w)].map(|v| v / effect);
                println!("experts of layer {layer}: change decode's logits by {effect:.3e} rms; of that, a chunk differs from decode by {fp4:.3} and a split chunk from a whole one by {splitting:.4}");
                // Decode's own BF16 activations would give no more than rounding does.
                assert!((0.1..0.5).contains(&fp4), "layer {layer}'s experts: {fp4:.3} of their effect differs from decode's");
                // Rounding alone gives 0.03 to 0.04.
                assert!(splitting < 0.1, "layer {layer}'s experts: splitting the chunk changes {splitting:.4} of their effect");
            });
        }
    }
}

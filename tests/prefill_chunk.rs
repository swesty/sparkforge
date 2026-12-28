//! A prompt chunk bound to a decode program's memory, and run on a GB10 against token-by-token
//! ingestion. The device test runs on spark-5:
//! `cargo test --release --features cuda --test prefill_chunk -- --nocapture`.
mod common;

use serde_json::json;
use sparkforge::config::ModelSpec;
use sparkforge::engine::{binding::{BoundDecode, Buffer}, chunk::{ChunkBuffers, Projection}, memory::DecodeMemory, prefill::ChunkPlan, program::{DecodeProgram, Stage}};
use sparkforge::gdn_prefill::check_gdn;
use sparkforge::hc_prefill::{check_mixer, DownWeights};
use sparkforge::input_prefill::{check_embed, check_ple, Span};
use sparkforge::load_plan::PleMode;
use sparkforge::qsa_prefill::check_qsa;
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
/// so only without them, and with GDN's and QSA's projection inputs rounded to FP8 in both, do both compute the same function.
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
                    Some(module) if module.contains(".experts.") => if module.ends_with("down_proj") { 32.0 } else { 0.25 * 1.7 / 512f32.sqrt() },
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
        let named = |name: &str| spans[memory.weights().buffers.iter().position(|b| b.name == name).unwrap_or_else(|| panic!("no weight {name}"))];
        let (t, h, s) = (u64::from(CHUNK), u64::from(spec.hidden), 4u64);
        let rows = Span { ptr: ROWS, bytes: t * 256 * 9 / 16 };

        let arena = |buffer: Buffer| {
            let range = memory.arena().range(buffer).unwrap();
            Span { ptr: ARENA + range.start, bytes: range.end - range.start }
        };
        // A projection has its GEMM's shape, reads `input` and the weight `module`, and writes `out`; its
        // buffers and the stage's `others` share no byte.
        let projected = |p: &Projection, linear: &str, module: &str, input: u64, out: u64, others: &[Span]| {
            let gemm = plan.mx8_gemm.iter().find(|g| g.linear == linear).unwrap();
            let (n, k) = (u64::from(gemm.n), u64::from(gemm.k));
            assert_eq!((p.input.ptr, p.out.ptr), (input, out), "{module}");
            assert_eq!([p.input, p.out].map(|s| s.bytes), [t * k * 2, t * n * 2], "{module}");
            assert_eq!(p.quantized.map(|s| s.bytes), [t * k, t * k / 32], "{module}");
            assert_eq!(p.weight, [named(&format!("{module}.weight")), named(&format!("{module}.weight_scale"))]);
            assert_eq!(p.weight.map(|s| s.bytes), [n * k, n * k / 32], "{module}");
            let mut all: Vec<Span> = [p.input, p.quantized[0], p.quantized[1], p.out].into_iter().chain(others.iter().copied()).collect();
            all.sort_by_key(|s| s.ptr);
            assert!(all.windows(2).all(|w| w[0].ptr + w[0].bytes <= w[1].ptr), "{module}: {all:?}");
        };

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
                Stage::Gdn { layer } => {
                    let ([before, after], w, g) = x.gdn(stage).unwrap();
                    check_gdn(plan.gdn_prefill.as_ref().unwrap(), &w, &g, CHUNK).unwrap();
                    let module = format!("layers.{layer}.linear_attn");
                    assert_eq!([w.conv, w.a_log, w.dt_bias, w.norm], ["conv1d.weight", "A_log", "dt_bias", "norm.weight"].map(|n| named(&format!("{module}.{n}"))));
                    assert_eq!([g.conv_state, g.state], ["gdn_conv", "gdn_state"].map(|n| arena(Buffer::Layer(layer, n))));
                    projected(&before, "gdn_in_proj", &format!("{module}.in_proj"), mixed, g.projection.ptr, &[g.y, g.conv_tail]);
                    let block = after.out.ptr;
                    projected(&after, "gdn_out_proj", &format!("{module}.out_proj"), g.y.ptr, block, &[]);
                    pending = Some((block, injection));
                }
                Stage::Qsa { layer } => {
                    let ([before, after], w, caches, q) = x.qsa(stage).unwrap();
                    let qsa = plan.qsa_prefill.as_ref().unwrap();
                    check_qsa(qsa, &w, &caches, &q, CHUNK, CHUNK).unwrap();
                    assert!(check_qsa(qsa, &w, &caches, &q, CHUNK + 1, CHUNK).is_err(), "the caches hold {CAPACITY} positions");
                    let module = format!("layers.{layer}.self_attn");
                    assert_eq!([w.q_norm, w.k_norm, w.index_q_norm, w.index_k_norm],
                        ["q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"].map(|n| named(&format!("{module}.{n}.weight"))));
                    assert_eq!([caches.raw_ring, caches.compressed, caches.keys, caches.values],
                        ["qsa_raw_ring", "qsa_compressed_keys", "qsa_k", "qsa_v"].map(|n| arena(Buffer::Layer(layer, n))));
                    projected(&before, "qsa_in_proj", &format!("{module}.in_proj"), mixed, q.projection.ptr, &[q.out, q.index_queries, q.rope, q.list, q.counts]);
                    let block = after.out.ptr;
                    projected(&after, "qsa_o_proj", &format!("{module}.o_proj"), q.out.ptr, block, &[]);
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
        // Only the final mixer and the head run with decode's kernels.
        let gdn = bound.launches.iter().find(|l| l.kernel.entry == "gemv_gdn_in_proj").unwrap();
        assert!(x.decode_args(gdn, 0).unwrap_err().to_string().contains("does not run with decode's kernels"));

        // A chunk planned for a narrower model is refused before a row's address passes its buffer.
        let narrow = plan_of(&config(256).1, Bf16Storage::Checkpoint);
        let (g, p) = (codegen::generate(&narrow), DecodeProgram::build(&narrow, 1).unwrap());
        let other = ChunkPlan::new(&p, &p.bind(&g).unwrap(), CAPACITY).unwrap();
        let x = ChunkBuffers::new(&program, &bound, &memory, &other, ARENA, VALUES, &spans).unwrap();
        let launch = bound.launches.iter().find(|l| l.stage == Stage::MixFinal).unwrap();
        assert!(x.decode_args(launch, CHUNK / 2 - 1).is_ok());
        assert!(x.decode_args(launch, CHUNK / 2).unwrap_err().to_string().contains("planned for another model"));

        // Bindings without a launch for one of the program's stages are another program's.
        let mut partial = program.bind(&generated).unwrap();
        partial.launches.retain(|l| l.stage != Stage::Gdn { layer: 2 });
        let error = ChunkBuffers::new(&program, &partial, &memory, &chunk, ARENA, VALUES, &spans).err().unwrap();
        assert!(error.to_string().contains("no launch for Gdn { layer: 2 }"), "{error}");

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
    use cudarc::driver::{result, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
    use sparkforge::engine::{chunk::ChunkRunner, graph::DecodeGraph, memory::DeviceMemory, ple::PleHash};
    use sparkforge::mx8::{decode_rows, quantize_block, BLOCK};
    use sparkforge::reference::bf2f;
    use sparkforge::runtime::Engine;
    use std::collections::BTreeMap;

    /// Everything a prompt leaves behind, and the logits at its last token and after each of [`NEXT`].
    struct After {
        exact: [Vec<u8>; 2],
        values: BTreeMap<Buffer, Vec<f32>>,
        logits: Vec<Vec<f32>>,
    }

    /// The tokens that decode ingests after every prompt.
    const NEXT: [u32; 7] = [5, 900, 17, 0, 333, 64, 1023];

    fn floats(buffer: Buffer, bytes: &[u8]) -> Vec<f32> {
        match buffer {
            Buffer::Layer(_, "gdn_state") => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            Buffer::Layer(_, "qsa_k" | "qsa_v") => bytes.iter().map(|&b| sparkforge::mx8::e4m3(b) as f32).collect(),
            _ => bytes.chunks_exact(2).map(|c| bf2f(u16::from_le_bytes([c[0], c[1]]))).collect(),
        }
    }

    /// The largest difference between two runs of `n` tokens over any 128 values in a row of any buffer
    /// (no row of a buffer is shorter), as a part of their rms or the buffer's, whichever is larger:
    /// first over layer 0's buffers, then over the other layers'.
    fn differences(a: &After, b: &After, n: usize) -> [(f64, Buffer); 2] {
        [true, false].map(|first| a.values.iter().filter(|(b, _)| matches!(b, Buffer::Layer(0, _)) == first).map(|(&buffer, x)| {
            let y = &b.values[&buffer];
            // Only the ingested positions of a cache hold values, and the first compressed key is
            // written once 4 tokens are in.
            let used = y.iter().rposition(|&v| v != 0.0).map_or(0, |last| (last + 1).next_multiple_of(128).min(y.len()));
            let empty = n < 4 && matches!(buffer, Buffer::Layer(_, "qsa_compressed_keys"));
            assert_eq!(used == 0, empty, "{buffer:?} holds values");
            assert!(x[used..].iter().all(|&v| v == 0.0), "{buffer:?} has values past the prompt's");
            let whole = rms(&y[..used], &vec![0.0; used]);
            let worst = x[..used].chunks(128).zip(y.chunks(128)).map(|(p, q)| rms(p, q) / whole.max(rms(q, &vec![0.0; q.len()]))).fold(0f64, |m, d| if d.is_finite() { m.max(d) } else { f64::INFINITY });
            (worst, buffer)
        }).max_by(|p, q| p.0.total_cmp(&q.0)).unwrap())
    }

    /// How a prompt gets into the decode memory.
    enum Ingest<'a> {
        /// In chunks of these lengths.
        Chunks(&'a [usize]),
        /// Token by token, as decode runs.
        Decode,
        /// Token by token with the inputs of GDN's and QSA's projections rounded to FP8, which a chunk's
        /// GEMMs take and decode's GEMVs do not. Host code rounds them, so this shares none of the chunk's.
        RoundedDecode,
    }

    struct Setup<'a> {
        spec: &'a ModelSpec,
        ck: &'a Checkpoint,
        plan: &'a Plan,
        engine: &'a Engine,
        generated: &'a codegen::Generated,
        program: &'a DecodeProgram<'a>,
        bound: &'a BoundDecode<'a>,
        memory: &'a DecodeMemory,
        chunk: &'a ChunkPlan,
    }

    impl Setup<'_> {
        /// One decode step with every kernel launched on its own, for [`Ingest::RoundedDecode`].
        fn rounded_step(&self, stream: &std::sync::Arc<CudaStream>, device: &DeviceMemory, token: u32, rows: &[u8]) {
            let weights: BTreeMap<&str, u64> = self.memory.weights().buffers.iter().map(|b| b.name.as_str()).zip(device.weights.buffers.iter().map(|b| b.device_ptr(stream).0)).collect();
            let base = device.arena.device_ptr(stream).0;
            let at = |arg: Buffer| match arg.checkpoint_name() {
                Some(name) => weights[name.as_str()],
                None if arg == Buffer::Null => 0,
                None => base + self.memory.arena().range(arg).unwrap().start,
            };
            // SAFETY: every address is this run's own live memory, and each copy waits for the kernels before it.
            unsafe {
                result::memcpy_htod_sync(at(Buffer::Header("token")), &[token]).unwrap();
                result::memcpy_htod_sync(at(Buffer::Scratch("ple_rows")), rows).unwrap();
                for launch in &self.bound.launches {
                    let kernel = launch.kernel;
                    let args: Vec<u64> = launch.args.iter().map(|&arg| at(arg)).collect();
                    if let Some(gemm) = self.plan.mx8_gemm.iter().find(|g| kernel.entry == format!("gemv_{}", g.linear) && matches!(launch.stage, Stage::Gdn { .. } | Stage::Qsa { .. })) {
                        let x = args[kernel.args.iter().position(|&a| a == "x").unwrap()];
                        let mut row = vec![0u16; gemm.k as usize];
                        stream.synchronize().unwrap();
                        result::memcpy_dtoh_sync(&mut row, x).unwrap();
                        for block in row.chunks_exact_mut(BLOCK) {
                            let (scale, codes) = quantize_block(block);
                            block.iter_mut().zip(decode_rows(&codes, &[scale])).for_each(|(v, rounded)| *v = f2bf(rounded));
                        }
                        result::memcpy_htod_sync(x, &row).unwrap();
                    }
                    let mut builder = stream.launch_builder(self.engine.func(&kernel.entry).unwrap());
                    args.iter().for_each(|arg| { builder.arg(arg); });
                    builder.launch(LaunchConfig { grid_dim: kernel.grid.into(), block_dim: (kernel.block, 1, 1), shared_mem_bytes: kernel.dyn_smem }).unwrap();
                }
            }
            stream.synchronize().unwrap();
        }

        /// Ingests `prompt`, then [`NEXT`] with decode.
        fn run(&self, prompt: &[u32], ingest: Ingest<'_>) -> After {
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
            if let Ingest::RoundedDecode = ingest {
                (0..prompt.len()).for_each(|i| self.rounded_step(&stream, &device, prompt[i], &gather(&prompt[..=i], i..i + 1)));
            }
            if let Ingest::Chunks(chunks) = ingest {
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
            if let Ingest::Decode = ingest {
                (1..=prompt.len()).for_each(|n| step(&mut graph, &prompt[..n]));
            }
            let exact = [Buffer::Header("position"), Buffer::Scratch("token_history")].map(|b| graph.read(b).unwrap());
            let values = state_buffers(self.bound).into_iter().map(|b| (b, floats(b, &graph.read(b).unwrap()))).collect();
            let mut history = prompt.to_vec();
            let mut logits = vec![floats(LOGITS, &graph.read(LOGITS).unwrap())];
            for next in NEXT {
                let chosen = u32::from_le_bytes(graph.read(Buffer::Header("token")).unwrap()[..4].try_into().unwrap());
                let last = logits.last().unwrap();
                assert!(last.iter().all(|&v| v <= last[chosen as usize]), "the sampler chose token {chosen}");
                history.push(next);
                step(&mut graph, &history);
                logits.push(floats(LOGITS, &graph.read(LOGITS).unwrap()));
            }
            After { exact, values, logits }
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
        let out = test(&Setup { spec: &spec, ck: &ck, plan: &plan, engine: &engine, generated: &generated, program: &program, bound: &bound, memory: &memory, chunk: &chunk }, &prompt);
        std::fs::remove_dir_all(dir).unwrap();
        out
    }

    const LOGITS: Buffer = Buffer::Output(Stage::Head, "logits");

    fn rms(a: &[f32], b: &[f32]) -> f64 {
        (a.iter().zip(b).map(|(p, q)| f64::from(p - q).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
    }

    /// Layer 0's inputs are the same to the bit, so its state shows what the chunk kernels themselves
    /// compute: 0.0005 was measured. After it, the order of sums differs in BF16's last bit, and FP8
    /// rounding of a projection's input turns some of those differences into whole steps of 1/16 to 1/8
    /// of a value, which add up over the layers: 0.25 was measured in the state and 0.021 in the logits.
    /// A row, position or weight that is not the right one differs by about the value itself.
    const MAX_FIRST: f64 = 0.01;
    const MAX_LATER: f64 = 0.35;
    const MAX_LOGITS: f64 = 0.05;

    /// Runs prompts of 1, 100, a full chunk, a full chunk and one token, and more splits, each against
    /// the same prompt token by token.
    fn compare(name: &str, storage: Bf16Storage) {
        with_setup(name, storage, &[], |setup, prompt| for lengths in [vec![1], vec![100], vec![256], vec![256, 1], vec![3, 97, 156], vec![256, 44]] {
            let n = lengths.iter().sum();
            let [got, want, decode] = [Ingest::Chunks(&lengths), Ingest::RoundedDecode, Ingest::Decode].map(|ingest| setup.run(&prompt[..n], ingest));
            assert_eq!(u32::from_le_bytes(want.exact[0][..4].try_into().unwrap()) as usize, n);
            assert!(got.exact == want.exact, "{lengths:?}: position or token history");
            let [first, later] = differences(&got, &want, n);
            let apart = |a: &After, b: &After| a.logits.iter().zip(&b.logits).map(|(a, b)| rms(a, b) / rms(b, &vec![0.0; b.len()])).collect::<Vec<_>>();
            let [logits, chunk, fp8] = [apart(&got, &want), apart(&got, &decode), apart(&want, &decode)];
            println!("{storage:?}, {lengths:?}: largest differences {first:.4?} and {later:.4?}; logits differ by {logits:.3?} of their rms");
            println!("  against decode's BF16 projection inputs: a chunk's by {chunk:.3?}, FP8 inputs by {fp8:.3?}");
            assert!(first.0 < MAX_FIRST && later.0 < MAX_LATER, "{lengths:?}: the state differs by {first:?} and {later:?}");
            assert!(logits.iter().all(|&d| d < MAX_LOGITS), "{lengths:?}: the logits differ by {logits:?}");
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
    /// keeps them in BF16, so the two differ by more than rounding order (decode's projection inputs are rounded to FP8 here too). What the experts add must still
    /// be mostly the same, which another layer's experts, or none, would not give.
    #[test]
    fn a_chunk_runs_each_layer_s_own_routed_experts() {
        let silent = with_setup("chunk_silent", Bf16Storage::Checkpoint, &[], |setup, prompt| setup.run(&prompt[..100], Ingest::RoundedDecode));
        for layer in 0..4 {
            with_setup(&format!("chunk_experts_{layer}"), Bf16Storage::Checkpoint, &[layer], |setup, prompt| {
                let [whole, split, want] = [Ingest::Chunks(&[100]), Ingest::Chunks(&[41, 59]), Ingest::RoundedDecode].map(|ingest| setup.run(&prompt[..100], ingest));
                let [w, p, d, s] = [&whole, &split, &want, &silent].map(|a| &a.logits[0][..]);
                // What the experts add to decode's logits, and how much of it a chunk computes differently.
                let effect = rms(d, s);
                let [fp4, splitting] = [rms(w, d), rms(p, w)].map(|v| v / effect);
                println!("experts of layer {layer}: change decode's logits by {effect:.3e} rms; of that, a chunk differs from decode by {fp4:.3} and a split chunk from a whole one by {splitting:.4}");
                // Another layer's experts, or none, would give 1 or more.
                assert!(fp4 < 0.5, "layer {layer}'s experts: {fp4:.3} of their effect differs from decode's");
                assert!(splitting < 0.3, "layer {layer}'s experts: splitting the chunk changes {splitting:.4} of their effect");
            });
        }
    }
}

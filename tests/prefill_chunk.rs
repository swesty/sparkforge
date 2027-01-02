//! A prompt chunk bound to a decode program's memory, and run on a GB10 against token-by-token
//! ingestion. The device test runs on spark-5:
//! `cargo test --release --features cuda --test prefill_chunk -- --nocapture`.
mod common;

use serde_json::json;
use sparkforge::config::ModelSpec;
use sparkforge::engine::{binding::{BoundDecode, Buffer, Launch}, chunk::{ChunkBuffers, Projection}, memory::DecodeMemory, prefill::ChunkPlan, program::{DecodeProgram, Stage}};
use sparkforge::gdn_prefill::check_gdn;
use sparkforge::hc_prefill::{check_mixer, DownWeights};
use sparkforge::input_prefill::{check_embed, check_ple, Rows, Span};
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
/// outside the layers in `experts`: rounding their inputs to FP4 turns a last-bit difference between two
/// ways of adding the same numbers into a whole FP4 step, so runs are compared most closely without them.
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
    plan::build_stored(spec, &GB10, &PlanOpts { prefill_tokens: CHUNK, ctx: CAPACITY, verify_rows: vec![], mtp: None }, storage).unwrap()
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
        // The MXFP8 rows a stage left for the projection after it.
        let mx8 = |rows: Rows| match rows {
            Rows::Mx8(both) => both,
            Rows::Bf16(out) => panic!("{out:?} still needs a quantizer"),
        };
        // A projection has its GEMM's shape, reads exactly the rows `input` that the kernel before it wrote and
        // the weight `module`, and writes `out`; its buffers and the stage's `others` share no byte.
        let projected = |p: &Projection, linear: &str, module: &str, input: [Span; 2], out: u64, others: &[Span]| {
            let gemm = plan.mx8_gemm.iter().find(|g| g.linear == linear).unwrap();
            let (n, k) = (u64::from(gemm.n), u64::from(gemm.k));
            assert_eq!((p.input, p.out.ptr), (input, out), "{module}");
            assert_eq!([p.input[0], p.input[1], p.out].map(|s| s.bytes), [t * k, t * k / 32, t * n * 2], "{module}");
            assert_eq!(p.weight, [named(&format!("{module}.weight")), named(&format!("{module}.weight_scale"))]);
            assert_eq!(p.weight.map(|s| s.bytes), [n * k, n * k / 32], "{module}");
            let mut all: Vec<Span> = [p.input[0], p.input[1], p.out].into_iter().chain(others.iter().copied()).collect();
            all.sort_by_key(|s| s.ptr);
            assert!(all.windows(2).all(|w| w[0].ptr + w[0].bytes <= w[1].ptr), "{module}: {all:?}");
        };

        // What the stages so far have left: the residual, and a block output with its injection.
        let mut state = 0;
        let mut pending: Option<(u64, u64)> = None;
        let mut injection = 0;
        let mut mixed = None;
        let mut tiled = false;
        let mut held: Option<(u64, u64)> = None;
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
                    assert!(!std::mem::take(&mut tiled), "PLE reads and writes rows");
                    state = p.out.ptr;
                }
                Stage::MixAttention { layer } | Stage::MixMoe { layer } => {
                    let (w, m) = x.mixer(stage).unwrap();
                    check_mixer(mixers, mixers.one_pass, &w, &m, CHUNK).unwrap();
                    let module = format!("layers.{layer}.{}_hyper_connection", if matches!(stage, Stage::MixMoe { .. }) { "mlp" } else { "attn" });
                    assert_eq!((w.norm, w.up), (named(&format!("{module}.hc_norm.weight")), named(&format!("{module}.input_mix_weight_up.weight"))));
                    let (down, inject) = (format!("{module}.input_mix_weight_down.weight"), format!("{module}.block_inject_weight.weight"));
                    match w.down {
                        DownWeights::Bf16 { down: d, inject: i, .. } => assert_eq!((d, i), (named(&down), Some(named(&inject)))),
                        DownWeights::Packed { down: d, inject: i, .. } => for (p, name) in [(d, down), (i.unwrap(), inject)] {
                            assert_eq!([p.rows, p.table, p.escapes], ["by_thread", "table", "escapes"].map(|part| named(&format!("{name}.bf12_{part}"))));
                        },
                    }
                    let places = |p: Option<sparkforge::hc_prefill::Pending>| p.map(|p| (p.block.ptr, p.injection.ptr));
                    assert_eq!((m.state.ptr, m.state_tiled, places(m.pending), places(m.held)), (state, tiled, pending, held.take()), "{stage:?}");
                    assert_eq!(m.state_out.is_none(), mixers.one_pass && matches!(stage, Stage::MixAttention { .. }), "{stage:?}");
                    match m.state_out {
                        // The next mixer gets this one's streams as they were and its pending output.
                        None => held = pending.take(),
                        Some(out) => {
                            assert_eq!(m.out_tiled, chunk.tiled(stage), "{stage:?}");
                            (state, tiled, pending) = (out.ptr, m.out_tiled, None);
                        }
                    }
                    (injection, mixed) = (m.injection_out.unwrap().ptr, Some(m.out));
                }
                Stage::Gdn { layer } => {
                    let ([before, after], w, g) = x.gdn(stage).unwrap();
                    check_gdn(plan.gdn_prefill.as_ref().unwrap(), &w, &g, CHUNK).unwrap();
                    let module = format!("layers.{layer}.linear_attn");
                    assert_eq!([w.conv, w.a_log, w.dt_bias, w.norm], ["conv1d.weight", "A_log", "dt_bias", "norm.weight"].map(|n| named(&format!("{module}.{n}"))));
                    assert_eq!([g.conv_state, g.state], ["gdn_conv", "gdn_state"].map(|n| arena(Buffer::Layer(layer, n))));
                    projected(&before, "gdn_in_proj", &format!("{module}.in_proj"), mx8(mixed.take().unwrap()), g.projection.ptr, &[mx8(g.y)[0], mx8(g.y)[1], g.conv_tail]);
                    let block = after.out.ptr;
                    projected(&after, "gdn_out_proj", &format!("{module}.out_proj"), mx8(g.y), block, &[]);
                    pending = Some((block, injection));
                }
                Stage::Qsa { layer } => {
                    let ([before, after], w, caches, q) = x.qsa(stage).unwrap();
                    let qsa = plan.qsa_prefill.as_ref().unwrap();
                    check_qsa(qsa, sparkforge::codegen::qsa_prefill_ring(&plan), &w, &caches, &q, CHUNK, CHUNK).unwrap();
                    assert!(check_qsa(qsa, sparkforge::codegen::qsa_prefill_ring(&plan), &w, &caches, &q, CHUNK + 1, CHUNK).is_err(), "the caches hold {CAPACITY} positions");
                    let module = format!("layers.{layer}.self_attn");
                    assert_eq!([w.q_norm, w.k_norm, w.index_q_norm, w.index_k_norm],
                        ["q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"].map(|n| named(&format!("{module}.{n}.weight"))));
                    assert_eq!([caches.raw_ring, caches.compressed, caches.keys, caches.values],
                        ["qsa_raw_ring", "qsa_compressed_keys", "qsa_k", "qsa_v"].map(|n| arena(Buffer::Layer(layer, n))));
                    projected(&before, "qsa_in_proj", &format!("{module}.in_proj"), mx8(mixed.take().unwrap()), q.projection.ptr, &[mx8(q.out)[0], mx8(q.out)[1], q.index_queries, q.rope, q.list, q.counts]);
                    let block = after.out.ptr;
                    projected(&after, "qsa_o_proj", &format!("{module}.o_proj"), mx8(q.out), block, &[]);
                    pending = Some((block, injection));
                }
                Stage::Moe { .. } => {
                    let (from, to) = x.moe(stage).unwrap();
                    // The MoE stage's router reads BF16.
                    let Some(Rows::Bf16(rows)) = mixed.take() else { panic!("{stage:?} reads BF16 rows") };
                    assert_eq!((from.ptr, from.bytes, to.bytes), (rows.ptr, t * h * 2, t * h * 2));
                    pending = Some((to.ptr, injection));
                }
                Stage::MixFinal => {
                    assert!(!tiled, "the final mixer reads rows");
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
                Stage::Mtp { .. } => panic!("the target program has no MTP stage: {stage:?}"),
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
    use sparkforge::hc_prefill::{HcPrefill, MixerChunk};
    use sparkforge::moe_prefill::{nvfp4_round_bf16, Combine};
    use sparkforge::mx8::{decode_rows, quantize_block, BLOCK};
    use sparkforge::reference::{bf2f, f64_to_bf16};
    use sparkforge::runtime::Engine;
    use sparkforge::weights::text_tensors;
    use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

    /// The GPU's memory: the small models share it, and a run of the real checkpoint needs all of it.
    static GPU: std::sync::RwLock<()> = std::sync::RwLock::new(());

    /// Everything a prompt leaves behind, and the logits at its last token and after each of [`NEXT`].
    struct After {
        exact: [Vec<u8>; 2],
        values: BTreeMap<Buffer, Vec<u8>>,
        logits: Vec<Vec<f32>>,
        /// Every MoE stage's input rows, unless the run was not looked into, and from a chunk its output rows.
        moe: MoeRows,
    }

    type MoeRows = BTreeMap<Stage, [Vec<u16>; 2]>;

    /// The tokens that decode ingests after every prompt.
    const NEXT: [u32; 7] = [5, 900, 17, 0, 333, 64, 1023];

    fn floats(buffer: Buffer, bytes: &[u8]) -> Vec<f32> {
        match buffer {
            Buffer::Layer(_, "gdn_state") => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            Buffer::Layer(_, "qsa_k" | "qsa_v") => bytes.iter().map(|&b| sparkforge::mx8::e4m3(b) as f32).collect(),
            _ => bytes.chunks_exact(2).map(|c| bf2f(u16::from_le_bytes([c[0], c[1]]))).collect(),
        }
    }

    /// How far `x` is from `y`, the values of a state buffer after `n` tokens: the worst 128 values in a row, as a part
    /// of their rms or the buffer's, whichever is larger, and all of them, as a part of the buffer's.
    fn apart(buffer: Buffer, x: &[f32], y: &[f32], n: usize) -> [f64; 2] {
        // Only the ingested positions of a cache hold values, and the first compressed key is
        // written once 4 tokens are in.
        let used = y.iter().rposition(|&v| v != 0.0).map_or(0, |last| (last + 1).next_multiple_of(128).min(y.len()));
        let empty = n < 4 && matches!(buffer, Buffer::Layer(_, "qsa_compressed_keys"));
        assert_eq!(used == 0, empty, "{buffer:?} holds values");
        assert!(x[used..].iter().all(|&v| v == 0.0), "{buffer:?} has values past the prompt's");
        if empty {
            return [0.0; 2];
        }
        let whole = rms(&y[..used], &vec![0.0; used]);
        let worst = x[..used].chunks(128).zip(y.chunks(128)).map(|(p, q)| rms(p, q) / whole.max(rms(q, &vec![0.0; q.len()]))).fold(0f64, |m, d| if d.is_finite() { m.max(d) } else { f64::INFINITY });
        [worst, rms(&x[..used], &y[..used]) / whole]
    }

    /// The largest difference between two runs of `n` tokens over any 128 values in a row of any buffer
    /// (no row of a buffer is shorter), as a part of their rms or the buffer's, whichever is larger:
    /// first over layer 0's buffers, then over the other layers'.
    fn differences(a: &After, b: &After, n: usize) -> [(f64, Buffer); 2] {
        [true, false].map(|first| a.values.iter().filter(|(b, _)| matches!(b, Buffer::Layer(0, _)) == first).map(|(&buffer, x)| {
            let [x, y] = [x, &b.values[&buffer]].map(|bytes| floats(buffer, bytes));
            (apart(buffer, &x, &y, n)[0], buffer)
        }).max_by(|p, q| p.0.total_cmp(&q.0)).unwrap())
    }

    /// BF16 values rounded as `quant_mx8_rows` does.
    fn mxfp8_round(row: &[u16]) -> Vec<u16> {
        row.chunks_exact(BLOCK).flat_map(|block| {
            let (scale, codes) = quantize_block(block);
            decode_rows(&codes, &[scale]).into_iter().map(f2bf).collect::<Vec<_>>()
        }).collect()
    }

    /// How a prompt gets into the decode memory.
    #[derive(Clone, Copy)]
    enum Ingest<'a> {
        /// In chunks of these lengths.
        Chunks(&'a [usize]),
        /// The same, stopping after every MoE stage to read its rows.
        Watched(&'a [usize]),
        /// The same, but with a bug: every chunk gets the PLE rows of the prompt's first tokens.
        FirstRows(&'a [usize]),
        /// Token by token, as decode runs.
        Decode,
        /// Token by token with the inputs of GDN's and QSA's projections and of the shared expert's matrices
        /// rounded to FP8, which a chunk's GEMMs take and decode's GEMVs do not, and with `w4a4` the inputs of
        /// the routed experts' matrices rounded to FP4 as well. The mixers' down products round where the chunk's
        /// one pass does. Host code does all of it, so this shares none of the chunk's. What follows an MoE stage that is in `moe` reads that stage's output rows there, not its own.
        Rounded { w4a4: bool, moe: Option<&'a MoeRows> },
    }

    /// What a decode step launched kernel by kernel rounds, which its own kernels keep in BF16. Unless it is nothing, and
    /// if the plan has the one-pass mixer, each layer's mixers also take [`one_pass_down`]'s sums.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Round {
        /// Nothing: decode as it runs.
        Nothing,
        /// The inputs of GDN's and QSA's projections and of the shared expert's matrices, to FP8.
        Fp8,
        /// Those, and the inputs of the routed experts' matrices, to FP4.
        W4a4,
    }

    /// `n` values at `ptr`, after the work queued on `stream`.
    ///
    /// # Safety
    ///
    /// `ptr` must be live device memory of at least `n` values.
    unsafe fn read<T: Copy + Default>(stream: &CudaStream, ptr: u64, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        stream.synchronize().unwrap();
        unsafe { result::memcpy_dtoh_sync(&mut out, ptr) }.unwrap();
        out
    }

    /// Copies `values` to `ptr` after the kernels launched before it, and waits until they are there.
    /// `memcpy_htod_sync` promises only that `values` has been read, so a kernel launched next can start
    /// before they arrive (12 of 40,000 did on spark-5), and `memcpy_htod_async` may still be reading `values`.
    ///
    /// # Safety
    ///
    /// `ptr` must be live device memory of at least as many values.
    unsafe fn upload<T: Copy>(stream: &CudaStream, ptr: u64, values: &[T]) {
        unsafe { result::memcpy_htod_async(ptr, values, stream.cu_stream()) }.unwrap();
        stream.synchronize().unwrap();
    }

    /// The positions of chunks of these lengths.
    fn ranges(lengths: &[usize]) -> Vec<std::ops::Range<usize>> {
        lengths.iter().scan(0, |end, n| { *end += n; Some(*end - n..*end) }).collect()
    }

    /// The down product of one token as the one-pass mixer defines it: the sum over streams of f (bf16(c + c w) . W), `c` the
    /// combined stream, `w` its norm weight and f = 1 / sqrt(mean(c^2) + eps). Decode's kernel has f inside the rounding.
    fn one_pass_down(state: &[u16], norm: &[f32], hidden: usize, eps: f64, weights: &[f32]) -> Vec<u16> {
        let streams: Vec<(f64, Vec<f32>)> = state.chunks_exact(hidden).zip(norm.chunks_exact(hidden)).map(|(c, w)| {
            let mean = c.iter().map(|&c| f64::from(bf2f(c)).powi(2)).sum::<f64>() / hidden as f64;
            (1.0 / (mean + eps).sqrt(), c.iter().zip(w).map(|(&c, &w)| bf2f(f2bf(bf2f(c).mul_add(w, bf2f(c))))).collect())
        }).collect();
        weights.chunks_exact(state.len()).map(|row| {
            let sum: f64 = streams.iter().zip(row.chunks_exact(hidden)).map(|((f, x), w)| {
                let mut lanes = [0f64; 8];
                for (x, w) in x.chunks_exact(8).zip(w.chunks_exact(8)) {
                    lanes.iter_mut().zip(x).zip(w).for_each(|((sum, &x), &w)| *sum += f64::from(x) * f64::from(w));
                }
                f * lanes.iter().sum::<f64>()
            }).sum();
            f64_to_bf16(sum)
        }).collect()
    }

    struct Setup<'a> {
        dir: &'a std::path::Path,
        spec: &'a ModelSpec,
        ck: &'a Checkpoint,
        plan: &'a Plan,
        engine: &'a Engine,
        generated: &'a codegen::Generated,
        program: &'a DecodeProgram<'a>,
        bound: &'a BoundDecode<'a>,
        memory: &'a DecodeMemory,
        chunk: &'a ChunkPlan,
        /// The rows of the down and then the injection matrix of the mixers that [`Setup::down_rows`] has read.
        down: RefCell<BTreeMap<Stage, Rc<Vec<f32>>>>,
    }

    impl Setup<'_> {
        /// Where each buffer of the decode program is in `device`.
        fn addresses<'a>(&'a self, stream: &CudaStream, device: &DeviceMemory) -> impl Fn(Buffer) -> u64 + use<'a> {
            let weights: BTreeMap<&str, u64> = self.memory.weights().buffers.iter().map(|b| b.name.as_str()).zip(device.weights.buffers.iter().map(|b| b.device_ptr(stream).0)).collect();
            let base = device.arena.device_ptr(stream).0;
            move |arg| match arg.checkpoint_name() {
                Some(name) => weights[name.as_str()],
                None if arg == Buffer::Null => 0,
                None => base + self.memory.arena().range(arg).unwrap().start,
            }
        }

        /// The packed PLE rows of the tokens `range` of `history`.
        fn gather(&self, history: &[u32], range: std::ops::Range<usize>) -> Vec<u8> {
            let table = &self.memory.weights().ple_table;
            let (mut rows, mut packed) = (vec![], vec![0; table.gather_size(range.len()).unwrap().1 as usize]);
            PleHash::new(self.spec, self.ck, table).unwrap().chunk_rows(history, range, &mut rows).unwrap();
            table.gather(self.ck, &rows, &mut packed).unwrap();
            packed
        }

        /// The down and then the injection rows of a layer's mixer, from the checkpoint: the plan may store them in 12 bits.
        fn down_rows(&self, stage: Stage) -> Rc<Vec<f32>> {
            self.down.borrow_mut().entry(stage).or_insert_with(|| {
                // By whole name: the MTP layer's end in the first layer's.
                let (tensors, mut bytes) = (text_tensors(self.ck).unwrap().by_name, vec![]);
                Rc::new(["input_mix_weight_down.weight", "block_inject_weight.weight"].into_iter().flat_map(|name| {
                    self.ck.read_into(tensors[Buffer::Weight(stage, name).checkpoint_name().unwrap().as_str()], &mut bytes).unwrap();
                    bytes.chunks_exact(2).map(|c| bf2f(u16::from_le_bytes([c[0], c[1]]))).collect::<Vec<_>>()
                }).collect())
            }).clone()
        }

        /// Launches one of decode's kernels on the memory that `at` gives its arguments, after `round`.
        ///
        /// # Safety
        ///
        /// `at` must give live device memory of the size the decode memory's plan has for each buffer.
        unsafe fn launch(&self, stream: &std::sync::Arc<CudaStream>, at: &dyn Fn(Buffer) -> u64, launch: &Launch<'_>, round: Round) {
            unsafe {
                let kernel = launch.kernel;
                let args: Vec<u64> = launch.args.iter().map(|&arg| at(arg)).collect();
                let arg = |name: &str| args[kernel.args.iter().position(|&a| a == name).unwrap()];
                let run = || {
                    let mut builder = stream.launch_builder(self.engine.func(&kernel.entry).unwrap());
                    args.iter().for_each(|arg| { builder.arg(arg); });
                    builder.launch(LaunchConfig { grid_dim: kernel.grid.into(), block_dim: (kernel.block, 1, 1), shared_mem_bytes: kernel.dyn_smem }).unwrap();
                };
                let gemm = self.plan.mx8_gemm.iter().find(|g| kernel.entry == format!("gemv_{}", g.linear) && matches!(launch.stage, Stage::Gdn { .. } | Stage::Qsa { .. }));
                if let Some(gemm) = gemm.filter(|_| round != Round::Nothing) {
                    upload(stream, arg("x"), &mxfp8_round(&read(stream, arg("x"), gemm.k as usize)));
                }
                run();
                if round != Round::Nothing && kernel.entry == "gemv_hc_down_inject" && self.plan.hc_prefill.as_ref().unwrap().one_pass {
                    let (hidden, rows) = (self.spec.hidden as usize, self.down_rows(launch.stage));
                    let wide = self.plan.hc_prefill.as_ref().unwrap().streams as usize * hidden;
                    let (state, norm): (Vec<u16>, Vec<f32>) = (read(stream, arg("state_out"), wide), read(stream, arg("norm_weight"), wide));
                    upload(stream, arg("y"), &one_pass_down(&state, &norm, hidden, self.spec.rms_eps, &rows));
                }
                if round != Round::Nothing && kernel.entry == "moe_mixed_gate_up" {
                    // The launch above gave the shared expert's gate from `x` as it is, as the chunk's.
                    let moe = self.plan.moe_layer.as_ref().unwrap();
                    let (hidden, inter, topk, slots) = (moe.hidden as usize, moe.inter as usize, moe.topk as usize, moe.slots as usize);
                    let gate: f32 = read(stream, arg("sg"), 1)[0];
                    let (x, mut act): (Vec<u16>, Vec<u16>) = (read(stream, arg("x"), hidden), read(stream, arg("act"), slots * inter));
                    // The shared expert's rows from `x` rounded to MXFP8, then rounded as `down`'s input.
                    upload(stream, arg("x"), &mxfp8_round(&x));
                    run();
                    let shared = mxfp8_round(&read::<u16>(stream, arg("act"), slots * inter)[topk * inter..]);
                    if round == Round::W4a4 {
                        // The routed experts' from `x` rounded to NVFP4, then rounded at each expert's own scale.
                        let fp4 = |row: &[u16], scale: f32| nvfp4_round_bf16(&row.iter().map(|&v| bf2f(v)).collect::<Vec<_>>(), scale);
                        // By expert: the input scales of gate, up and down.
                        let scales: Vec<f32> = read(stream, at(Buffer::Weight(launch.stage, "experts.input_scale")), 3 * self.plan.moe_router.as_ref().unwrap().experts as usize);
                        upload(stream, arg("x"), &fp4(&x, scales[0]));
                        run();
                        let (routed, ids): (Vec<u16>, Vec<u32>) = (read(stream, arg("act"), slots * inter), read(stream, arg("ids"), topk));
                        act = ids.iter().zip(routed.chunks_exact(inter)).flat_map(|(&e, row)| fp4(row, scales[3 * e as usize + 2])).collect();
                    }
                    act.truncate(topk * inter);
                    act.extend(shared);
                    upload(stream, arg("act"), &act);
                    upload(stream, arg("sg"), &[gate]);
                    upload(stream, arg("x"), &x);
                }
            }
        }

        /// One decode step with every kernel launched on its own, on the memory that `at` gives. Adds the MoE stages'
        /// input rows to `seen`, and gives what follows an MoE stage that is in `moe` that stage's output rows from there.
        ///
        /// # Safety
        ///
        /// As for [`Setup::launch`].
        unsafe fn step(&self, stream: &std::sync::Arc<CudaStream>, at: &dyn Fn(Buffer) -> u64, token: u32, rows: &[u8], round: Round, mut seen: Option<&mut MoeRows>, moe: Option<&MoeRows>) {
            let hidden = self.spec.hidden as usize;
            unsafe {
                upload(stream, at(Buffer::Header("token")), &[token]);
                upload(stream, at(Buffer::Scratch("ple_rows")), rows);
                for launch in &self.bound.launches {
                    let arg = |name: &str| at(launch.args[launch.kernel.args.iter().position(|&a| a == name).unwrap()]);
                    if let ("moe_router", Some(seen)) = (launch.kernel.entry.as_str(), &mut seen) {
                        seen.entry(launch.stage).or_default()[0].extend(read::<u16>(stream, arg("x"), hidden));
                    }
                    self.launch(stream, at, launch, round);
                    if let ("moe_mixed_down", Some(seen), Some([_, out])) = (launch.kernel.entry.as_str(), &seen, moe.and_then(|moe| moe.get(&launch.stage))) {
                        let end = seen[&launch.stage][0].len();
                        upload(stream, arg("out"), &out[end - hidden..end]);
                    }
                }
            }
            stream.synchronize().unwrap();
        }

        /// Ingests `prompt`, then [`NEXT`] with decode.
        fn run(&self, prompt: &[u32], ingest: Ingest<'_>) -> After {
            self.run_then(prompt, ingest, &NEXT)
        }

        /// Ingests `prompt`, then `next` with decode.
        fn run_then(&self, prompt: &[u32], ingest: Ingest<'_>, next: &[u32]) -> After {
            let gather = |history: &[u32], range| self.gather(history, range);
            let stream = self.engine.stream().clone();
            let admission = self.memory.admit().unwrap();
            let device = self.memory.allocate(&stream, self.ck, &admission).unwrap();
            drop(admission);
            // Before the prompt, as `generate` does it.
            // SAFETY: the engine compiled this program, whose memory `device` is.
            let mut graph = unsafe { DecodeGraph::capture(self.engine, stream.clone(), self.bound, self.memory, device, true) }.unwrap();
            let mut seen = MoeRows::new();
            if let Ingest::Rounded { w4a4, moe } = ingest {
                let (at, round) = (self.addresses(&stream, graph.device()), if w4a4 { Round::W4a4 } else { Round::Fp8 });
                // SAFETY: every address is this run's own live memory.
                (0..prompt.len()).for_each(|i| unsafe { self.step(&stream, &at, prompt[i], &gather(&prompt[..=i], i..i + 1), round, Some(&mut seen), moe) });
            }
            // The tokens whose PLE rows a chunk at `range` gets.
            let first = |range: &std::ops::Range<usize>| if let Ingest::FirstRows(_) = ingest { 0..range.len() } else { range.clone() };
            if let Ingest::Chunks(chunks) | Ingest::Watched(chunks) | Ingest::FirstRows(chunks) = ingest {
                assert_eq!(chunks.iter().sum::<usize>(), prompt.len());
                let mut runner = ChunkRunner::new(self.engine, self.generated, self.program, self.bound, self.memory, graph.device(), self.chunk).unwrap();
                // SAFETY: the memory is this run's own and holds the state of the positions before each chunk.
                unsafe {
                    // Something for `clear` to clear.
                    runner.run(&prompt[..1], 0, &gather(prompt, 0..1), true).unwrap();
                    runner.clear().unwrap();
                    let ranges = ranges(chunks);
                    if let Ingest::Watched(_) = ingest {
                        for range in ranges {
                            runner.run_watched(&prompt[range.clone()], range.start as u32, &gather(prompt, range.clone()), range.end == prompt.len(), |stage, buffers| {
                                if let Stage::Moe { .. } = stage {
                                    let (x, out) = buffers.moe(stage)?;
                                    let rows = seen.entry(stage).or_default();
                                    [x, out].iter().zip(rows).for_each(|(span, rows)| rows.extend(read::<u16>(&stream, span.ptr, range.len() * self.spec.hidden as usize)));
                                }
                                Ok(())
                            }).unwrap();
                        }
                    } else if ranges == sparkforge::engine::prefill::chunks(prompt.len(), self.chunk.tokens() as usize).unwrap() {
                        runner.ingest(prompt, |range, out| { out.copy_from_slice(&gather(prompt, first(&range))); Ok(()) }).unwrap();
                    } else {
                        for range in ranges {
                            runner.run(&prompt[range.clone()], range.start as u32, &gather(prompt, range.clone()), range.end == prompt.len()).unwrap();
                        }
                    }
                }
                stream.synchronize().unwrap();
            }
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
            let values = state_buffers(self.bound).into_iter().map(|b| (b, graph.read(b).unwrap())).collect();
            let sampled = |graph: &mut DecodeGraph<'_>, logits: &[f32]| {
                let chosen = u32::from_le_bytes(graph.read(Buffer::Header("token")).unwrap()[..4].try_into().unwrap());
                assert!(logits.iter().all(|&v| v <= logits[chosen as usize]), "the sampler chose token {chosen}");
            };
            let mut history = prompt.to_vec();
            let mut logits = vec![floats(LOGITS, &graph.read(LOGITS).unwrap())];
            for &next in next {
                sampled(&mut graph, logits.last().unwrap());
                history.push(next);
                step(&mut graph, &history);
                logits.push(floats(LOGITS, &graph.read(LOGITS).unwrap()));
            }
            sampled(&mut graph, logits.last().unwrap());
            After { exact, values, logits, moe: seen }
        }
    }

    /// Loads the checkpoint `name` and hands `test` what a run needs, and a prompt of 300 tokens.
    fn with_setup<T>(name: &str, storage: Bf16Storage, experts: &[u32], test: impl FnOnce(&Setup<'_>, &[u32]) -> T) -> T {
        with_sizes(name, storage, false, experts, [CHUNK, CAPACITY], 300, test)
    }

    /// [`with_setup`] for chunks and a capacity of `sizes` tokens and a prompt of `length`, with the exact mixer if `hc_exact`.
    fn with_sizes<T>(name: &str, storage: Bf16Storage, hc_exact: bool, experts: &[u32], sizes: [u32; 2], length: usize, test: impl FnOnce(&Setup<'_>, &[u32]) -> T) -> T {
        // A failed test leaves nothing broken behind the lock.
        let _shared = GPU.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (dir, spec, ck) = checkpoint(name, experts);
        let mut rng = Rng(7);
        // Token 0 ends a sequence for the n-gram hash, and some land on both sides of a chunk edge.
        let prompt: Vec<u32> = (0..length).map(|i| if i % 50 == 49 || i == 255 { 0 } else { 1 + (rng.next_u64() % 1023) as u32 }).collect();
        let out = with_checkpoint(&dir, &spec, &ck, storage, hc_exact, sizes, |setup| test(setup, &prompt));
        std::fs::remove_dir_all(dir).unwrap();
        out
    }

    /// What a run of the checkpoint `ck` in `dir` needs, for chunks and a capacity of `sizes` tokens.
    fn with_checkpoint<T>(dir: &std::path::Path, spec: &ModelSpec, ck: &Checkpoint, storage: Bf16Storage, hc_exact: bool, sizes: [u32; 2], test: impl FnOnce(&Setup<'_>) -> T) -> T {
        let [longest, capacity] = sizes;
        let plan = plan::build_stored(spec, &GB10, &PlanOpts { prefill_tokens: longest, ctx: capacity, verify_rows: vec![], mtp: None }, storage).unwrap();
        let plan = if hc_exact { plan.with_hc_exact().unwrap() } else { plan };
        assert_eq!(plan.hc_prefill.as_ref().unwrap().one_pass, !hc_exact);
        let generated = codegen::generate(&plan);
        let program = DecodeProgram::from_resolved_plan(&plan).unwrap();
        let bound = program.bind(&generated).unwrap();
        let memory = DecodeMemory::prepare(&program, &bound, ck, PleMode::Disk, capacity, 1, Some(ChunkPlan::new(&program, &bound, capacity).unwrap())).unwrap();
        let chunk = memory.chunk().unwrap();
        let engine = Engine::load(&generated, "/usr/local/cuda/include").unwrap();
        // SAFETY: everything runs on the engine's one new stream.
        unsafe { engine.ctx().disable_event_tracking() };
        let engine = engine.on_new_stream().unwrap();
        test(&Setup { dir, spec, ck, plan: &plan, engine: &engine, generated: &generated, program: &program, bound: &bound, memory: &memory, chunk, down: RefCell::default() })
    }

    const LOGITS: Buffer = Buffer::Output(Stage::Head, "logits");

    fn rms(a: &[f32], b: &[f32]) -> f64 {
        (a.iter().zip(b).map(|(p, q)| f64::from(p - q).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
    }

    /// Layer 0's inputs are the same to the bit, so its state shows what the chunk kernels themselves
    /// compute: 0.0005 was measured. After it, the order of sums differs in BF16's last bit, and FP8
    /// rounding of a projection's input turns some of those differences into whole steps of 1/16 to 1/8
    /// of a value, which add up over the layers: 0.16 was measured in the state and 0.025 in the logits.
    /// A row, position or weight that is not the right one differs by about the value itself.
    const MAX_FIRST: f64 = 0.01;
    const MAX_LATER: f64 = 0.35;
    const MAX_LOGITS: f64 = 0.05;

    /// The same for the inputs of the MoE stages: 0.006 was measured.
    const MAX_MOE_INPUT: f64 = 0.03;

    /// The logits when nothing of the chunk's is given to the reference. The shared expert rounds its `x` and
    /// its activations, so an `x` that differs by 0.003 makes its output differ by 0.07 (by 0.015 on the same
    /// `x`), and the layers after it add to that: 0.114 was measured.
    const MAX_FREE_LOGITS: f64 = 0.25;

    /// Runs prompts of 1, 100, a full chunk, a full chunk and one token, and more splits, each against
    /// the same prompt token by token. That reference takes its MoE stages' outputs from the chunk, so that their
    /// rounding does not hide an error in another stage. `a_chunk_runs_each_layer_s_own_experts` checks
    /// those outputs, and the logits are also compared with a reference that takes nothing from the chunk.
    fn compare(name: &str, storage: Bf16Storage, hc_exact: bool) {
        with_sizes(name, storage, hc_exact, &[], [CHUNK, CAPACITY], 300, |setup, prompt| for lengths in [vec![1], vec![100], vec![256], vec![256, 1], vec![3, 97, 156], vec![256, 44]] {
            let n = lengths.iter().sum();
            let run = |ingest| setup.run(&prompt[..n], ingest);
            let [got, watched] = [Ingest::Chunks(&lengths), Ingest::Watched(&lengths)].map(run);
            let [want, free, decode] = [Ingest::Rounded { w4a4: false, moe: Some(&watched.moe) }, Ingest::Rounded { w4a4: false, moe: None }, Ingest::Decode].map(run);
            assert_eq!(u32::from_le_bytes(want.exact[0][..4].try_into().unwrap()) as usize, n);
            assert!(got.exact == want.exact, "{lengths:?}: position or token history");
            let [first, later] = differences(&got, &want, n);
            let part = |a: &[f32], b: &[f32]| rms(a, b) / rms(b, &vec![0.0; b.len()]);
            let apart = |a: &After, b: &After| a.logits.iter().zip(&b.logits).map(|(a, b)| part(a, b)).collect::<Vec<_>>();
            let [logits, alone, chunk, fp8] = [apart(&got, &want), apart(&got, &free), apart(&got, &decode), apart(&free, &decode)];
            let floats = |rows: &[u16]| rows.iter().map(|&v| bf2f(v)).collect::<Vec<_>>();
            let inputs: Vec<f64> = watched.moe.iter().map(|(stage, [x, _])| part(&floats(x), &floats(&want.moe[stage][0]))).collect();
            println!("{storage:?}, exact mixer {hc_exact}, {lengths:?}: largest differences {first:.4?} and {later:.4?}; logits differ by {logits:.3?} of their rms, MoE inputs by {inputs:.4?}");
            println!("  with the reference's own MoE outputs the logits differ by {alone:.3?}");
            println!("  against decode's BF16 inputs: a chunk's by {chunk:.3?}, FP8 inputs by {fp8:.3?}");
            assert!(first.0 < MAX_FIRST && later.0 < MAX_LATER, "{lengths:?}: the state differs by {first:?} and {later:?}");
            assert!(logits.iter().all(|&d| d < MAX_LOGITS), "{lengths:?}: the logits differ by {logits:?}");
            assert!(inputs.len() == 4 && inputs.iter().all(|&d| d < MAX_MOE_INPUT), "{lengths:?}: the MoE stages' inputs differ by {inputs:?}");
            assert!(alone.iter().all(|&d| d < MAX_FREE_LOGITS), "{lengths:?}: the logits differ by {alone:?} from an independent reference");
        });
    }

    // Separate tests, so that they run side by side.
    #[test]
    fn chunks_leave_the_state_that_token_by_token_ingestion_does() {
        compare("chunk_run", Bf16Storage::Checkpoint, false);
    }

    #[test]
    fn chunks_with_12_bit_down_weights_leave_the_state_that_token_by_token_ingestion_does() {
        compare("chunk_run_bf12", Bf16Storage::Bf12, false);
    }

    /// `--hc-exact`: the same limits, against a reference whose mixers are decode's own.
    #[test]
    fn chunks_with_the_exact_mixer_leave_the_state_that_token_by_token_ingestion_does() {
        compare("chunk_run_exact", Bf16Storage::Checkpoint, true);
    }

    /// The most that a chunk's experts may differ from decode's kernels on inputs rounded to FP4: 0.024 was
    /// measured, and 0.10 to 0.21 without that rounding. The checks also need the latter to be over twice this.
    const MAX_W4A4: f64 = 0.04;

    /// The stages of decode that are `kind`, in the order they run in.
    fn layers_of(setup: &Setup<'_>, kind: impl Fn(Stage) -> bool) -> Vec<Stage> {
        let mut stages: Vec<Stage> = setup.bound.launches.iter().map(|l| l.stage).filter(|&s| kind(s)).collect();
        stages.dedup();
        stages
    }

    /// Runs `prompt` in chunks of `lengths` on cleared memory and gives, for each chunk and MoE layer, how far
    /// the chunk's output is from what decode's MoE kernels make of the rows that the layer read, if they round
    /// the routed experts' inputs to FP4, and how far the latter is from decode's that keep
    /// them in BF16: both as parts of the output's rms, over at most 256 rows of a chunk. The chunks from number
    /// `joined` on count as one.
    fn moe_layers(setup: &Setup<'_>, device: &DeviceMemory, runner: &mut ChunkRunner<'_>, prompt: &[u32], lengths: &[usize], joined: usize) -> Vec<(Stage, std::ops::Range<usize>, [f64; 2])> {
        let stream = setup.engine.stream().clone();
        let hidden = setup.spec.hidden as usize;
        let mut stages: Vec<(Stage, std::ops::Range<usize>, [Vec<u16>; 2])> = vec![];
        // SAFETY: nothing else uses the memory, and each read waits for the stage.
        unsafe {
            runner.clear().unwrap();
            for (i, range) in ranges(lengths).into_iter().enumerate() {
                let (rows, mut ran) = (setup.gather(prompt, range.clone()), vec![]);
                runner.run_watched(&prompt[range.clone()], range.start as u32, &rows, range.end == prompt.len(), |stage, buffers| {
                    if let Stage::Moe { .. } = stage {
                        let (x, out) = buffers.moe(stage)?;
                        let sampled = [x, out].map(|span| read::<u16>(&stream, span.ptr, range.len() * hidden).chunks_exact(hidden).step_by(range.len().div_ceil(256)).flatten().copied().collect::<Vec<_>>());
                        ran.push((stage, range.clone(), sampled));
                    }
                    Ok(())
                }).unwrap();
                assert!(ran.iter().map(|s| s.0).eq(layers_of(setup, |s| matches!(s, Stage::Moe { .. }))), "tokens {range:?}: an MoE layer did not run");
                if i <= joined {
                    stages.extend(ran);
                    continue;
                }
                let last = stages.len() - ran.len();
                for ((_, tokens, all), (_, more, rows)) in stages[last..].iter_mut().zip(ran) {
                    tokens.end = more.end;
                    all.iter_mut().zip(rows).for_each(|(all, rows)| all.extend(rows));
                }
            }
        }
        stream.synchronize().unwrap();
        let at = setup.addresses(&stream, device);
        stages.into_iter().map(|(stage, range, [x, chunk])| {
            let launches: Vec<_> = setup.bound.launches.iter().filter(|l| l.stage == stage).collect();
            let arg = |entry: &str, name: &str| {
                let launch = launches.iter().find(|l| l.kernel.entry == entry).unwrap();
                at(launch.args[launch.kernel.args.iter().position(|&a| a == name).unwrap()])
            };
            let decode = |round: Round| x.chunks_exact(hidden).flat_map(|row| {
                // SAFETY: the prompt is in, so the decode memory's scratch is free.
                unsafe {
                    upload(&stream, arg("moe_router", "x"), row);
                    launches.iter().for_each(|launch| setup.launch(&stream, &at, launch, round));
                    read::<u16>(&stream, arg("moe_mixed_down", "out"), hidden)
                }
            }).map(bf2f).collect::<Vec<f32>>();
            let (w4a4, w4a16) = (decode(Round::W4a4), decode(Round::Fp8));
            let chunk: Vec<f32> = chunk.into_iter().map(bf2f).collect();
            let whole = rms(&w4a4, &vec![0.0; w4a4.len()]);
            (stage, range, [&chunk, &w4a16].map(|v| rms(v, &w4a4) / whole))
        }).collect()
    }

    /// Largest difference of a GDN or QSA layer's output, as a part of its rms, and of any 128 values in a row of its
    /// state, from what decode's kernels make of the same rows if they round their projections' inputs to FP8: 0.0087
    /// and 0.0005 were measured. With BF16 inputs decode's differ by at least 0.039 (on a chunk of one token) and 0.051.
    const MAX_ATTENTION: [f64; 2] = [0.015, 0.005];

    /// How far a chunk's GDN or QSA stage is from decode's kernels on the rows that the stage read.
    struct Replayed {
        stage: Stage,
        /// The chunk's tokens.
        range: std::ops::Range<usize>,
        /// Whether the inputs of decode's projections were rounded to FP8.
        round: Round,
        /// The output's distance as a part of its rms.
        out: f64,
        /// The state buffers' distances, as [`apart`] gives them.
        state: Vec<(Buffer, [f64; 2])>,
        /// The state buffers where the chunk changed a value that decode [`left`] as it was.
        damaged: Vec<Buffer>,
    }

    /// Whether `got` still has the bits of `before` wherever `want`, which decode's kernels made of them, has those of 128
    /// values of `size` bytes in a row. Rounding cannot excuse a difference there, so this shows a single wrong value in the
    /// cache of earlier tokens.
    fn left(before: &[u8], got: &[u8], want: &[u8], size: usize) -> bool {
        let block = 128 * size;
        before.chunks(block).zip(got.chunks(block)).zip(want.chunks(block)).all(|((before, got), want)| want != before || got == before)
    }

    /// As numbers the two zeros are equal.
    #[test]
    fn a_cached_zero_that_changes_its_sign_is_a_change() {
        let zeros = [0u8; 512];
        let mut negative = zeros;
        negative[1] = 0x80;
        assert_eq!(bf2f(u16::from_le_bytes([negative[0], negative[1]])), 0.0);
        assert!(left(&zeros, &zeros, &zeros, 2) && !left(&zeros, &negative, &zeros, 2));
        // Decode changed the block too, so rounding may.
        assert!(left(&zeros, &negative, &negative, 2));
    }

    /// Runs `prompt` in chunks of `lengths` on cleared memory, and then, for each chunk after the first `skip`, decode's
    /// kernels of each GDN and QSA layer from the state that the chunk before it left, on every row that the layer's mixer
    /// made, in order, with their projections' inputs rounded to FP8 and as they are. The mixer itself writes FP8, so the
    /// rows come from a second run of it with a BF16 output, in buffers of its own.
    fn attention_layers(setup: &Setup<'_>, device: &DeviceMemory, runner: &mut ChunkRunner<'_>, prompt: &[u32], lengths: &[usize], skip: usize) -> Vec<Replayed> {
        let stream = setup.engine.stream().clone();
        let hidden = setup.spec.hidden as usize;
        let at = setup.addresses(&stream, device);
        // SAFETY: the buffers are live and this long, and `read` waits for the queued work.
        let bytes = |b: Buffer| {
            let range = setup.memory.arena().range(b).unwrap();
            unsafe { read::<u8>(&stream, at(b), (range.end - range.start) as usize) }
        };
        let mixers = HcPrefill::new(setup.plan, setup.generated, setup.engine).unwrap();
        // SAFETY: the mixer's inputs are live, and it writes only these new buffers, which `read` waits for.
        let unrounded = |buffers: &ChunkBuffers<'_>, stage: Stage, tokens: usize| -> Vec<u16> {
            let (w, m) = buffers.mixer(stage).unwrap();
            // A mixer that stores no streams has none to give a place.
            let own = [m.state_out.unwrap_or(m.factors), m.factors, m.partials, m.activated, m.injection_out.unwrap()].map(|s| stream.alloc_zeros::<u8>(s.bytes as usize).unwrap());
            let out = stream.alloc_zeros::<u16>(tokens * hidden).unwrap();
            let [state_out, factors, partials, activated, injection] = [0, 1, 2, 3, 4].map(|i| Span { ptr: own[i].device_ptr(&stream).0, bytes: own[i].len() as u64 });
            let rows = Span { ptr: out.device_ptr(&stream).0, bytes: 2 * out.len() as u64 };
            let again = MixerChunk { state_out: m.state_out.map(|_| state_out), factors, partials, activated, injection_out: Some(injection), out: Rows::Bf16(rows), ..m };
            unsafe {
                mixers.mixer(&w, &again, tokens as u32).unwrap();
                read::<u16>(&stream, rows.ptr, tokens * hidden)
            }
        };
        let state = || state_buffers(setup.bound).into_iter().map(|b| (b, bytes(b))).collect::<BTreeMap<_, _>>();
        let mut chunks = vec![];
        // SAFETY: nothing else uses the memory, and each read waits for the stage.
        unsafe { runner.clear() }.unwrap();
        let mut before = state();
        for (i, range) in ranges(lengths).into_iter().enumerate() {
            let (mut stages, mut mixed) = (vec![], vec![]);
            // SAFETY: as above, and the memory holds the state of the positions before the chunk.
            unsafe {
                runner.run_watched(&prompt[range.clone()], range.start as u32, &setup.gather(prompt, range.clone()), range.end == prompt.len(), |stage, buffers| {
                    let around = match stage {
                        Stage::MixAttention { .. } if i >= skip => {
                            mixed = unrounded(buffers, stage, range.len());
                            return Ok(());
                        }
                        Stage::Gdn { .. } if i >= skip => buffers.gdn(stage)?.0,
                        Stage::Qsa { .. } if i >= skip => buffers.qsa(stage)?.0,
                        _ => return Ok(()),
                    };
                    stages.push((stage, [std::mem::take(&mut mixed), read::<u16>(&stream, around[1].out.ptr, range.len() * hidden)]));
                    Ok(())
                }).unwrap();
            }
            // Once the whole chunk is done, so that a later stage's damage shows too.
            let after = state();
            if i >= skip {
                assert!(stages.iter().map(|s| s.0).eq(layers_of(setup, |s| matches!(s, Stage::Gdn { .. } | Stage::Qsa { .. }))), "tokens {range:?}: a GDN or QSA layer did not run");
                chunks.push((range, before, stages, after.clone()));
            }
            before = after;
        }
        chunks.into_iter().flat_map(|(range, before, stages, after)| stages.into_iter().flat_map(|(stage, [x, out])| {
            let launches: Vec<_> = setup.bound.launches.iter().filter(|l| l.stage == stage).collect();
            let arg = |entry: &str, name: &str| {
                let launch = launches.iter().find(|l| l.kernel.entry == entry).unwrap();
                at(launch.args[launch.kernel.args.iter().position(|&a| a == name).unwrap()])
            };
            let [first, last] = if let Stage::Gdn { .. } = stage { ["gemv_gdn_in_proj", "gemv_gdn_out_proj"] } else { ["gemv_qsa_in_proj", "gemv_qsa_o_proj"] };
            let out: Vec<f32> = out.into_iter().map(bf2f).collect();
            // The layer's PLE stage has a buffer too.
            let used: Vec<Buffer> = before.keys().copied().filter(|b| launches.iter().any(|l| l.args.contains(b))).collect();
            [Round::Fp8, Round::Nothing].map(|round| {
                // SAFETY: the chunks are done, so the state and the decode memory's scratch are free.
                let decode: Vec<f32> = unsafe {
                    used.iter().for_each(|&b| upload(&stream, at(b), &before[&b]));
                    x.chunks_exact(hidden).zip(range.clone()).flat_map(|(row, position)| {
                        upload(&stream, at(Buffer::Header("position")), &[position as u32]);
                        upload(&stream, arg(first, "x"), row);
                        launches.iter().for_each(|launch| setup.launch(&stream, &at, launch, round));
                        read::<u16>(&stream, arg(last, "y"), hidden)
                    }).map(bf2f).collect()
                };
                let (mut state, mut damaged) = (vec![], vec![]);
                for &b in &used {
                    let [before, got, want] = [&before[&b], &after[&b], &bytes(b)];
                    let [x, y] = [got, want].map(|bytes| floats(b, bytes));
                    state.push((b, apart(b, &x, &y, range.end)));
                    let left = |got: &[u8]| left(before, got, want, got.len() / x.len());
                    if !left(got) {
                        damaged.push(b);
                    }
                    if range.start > 0 && matches!(b, Buffer::Layer(_, "qsa_k")) {
                        let mut wrong = before.clone();
                        wrong[0] ^= 1;
                        assert!(!left(&wrong), "one wrong bit of the first token's in {b:?} would pass");
                    }
                }
                Replayed { stage, range: range.clone(), round, out: rms(&out, &decode) / rms(&decode, &vec![0.0; decode.len()]), state, damaged }
            })
        }).collect::<Vec<_>>()).collect()
    }

    /// Given the same rows, each GDN and QSA layer of a chunk writes what decode's kernels do if the inputs of their
    /// projections are rounded to FP8. A difference that whole prompts show in a later layer is then its input's. A second
    /// chunk goes on from the first one's state and leaves the values of the tokens before it alone.
    #[test]
    fn a_chunk_runs_each_layer_s_own_attention_as_fp8() {
        with_setup("chunk_attention", Bf16Storage::Checkpoint, &[], |setup, prompt| {
            let device = setup.memory.allocate(setup.engine.stream(), setup.ck, &setup.memory.admit().unwrap()).unwrap();
            let mut runner = ChunkRunner::new(setup.engine, setup.generated, setup.program, setup.bound, setup.memory, &device, setup.chunk).unwrap();
            let mut layers = vec![];
            for lengths in [[CHUNK as usize, 1], [CHUNK as usize, 44]] {
                layers.extend(attention_layers(setup, &device, &mut runner, &prompt[..lengths.iter().sum()], &lengths, 0));
            }
            assert_eq!(layers.len(), 32);
            for layer in &layers {
                println!("{layer}");
                let worst = layer.state.iter().map(|(_, [worst, _])| *worst).fold(0.0, f64::max);
                if layer.round == Round::Fp8 {
                    assert!(layer.out < MAX_ATTENTION[0] && worst < MAX_ATTENTION[1] && layer.damaged.is_empty(), "{layer}");
                } else {
                    assert!(layer.out > 2.0 * MAX_ATTENTION[0] && worst > 2.0 * MAX_ATTENTION[1], "this could not tell FP8 inputs from BF16 ones: {layer}");
                }
            }
        });
    }

    impl std::fmt::Display for Replayed {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "{:?}, tokens {:?}: from decode with {:?} rounded on the same rows, the output differs by {:.4} of its rms", self.stage, self.range, self.round, self.out)?;
            self.state.iter().try_for_each(|(b, [worst, whole])| match b {
                Buffer::Layer(_, name) => write!(f, "; {name} {whole:.4} (worst 128 values {worst:.4})"),
                _ => Ok(()),
            })?;
            if self.damaged.is_empty() { Ok(()) } else { write!(f, "; CHANGED EARLIER VALUES of {:?}", self.damaged) }
        }
    }

    /// Decode's MoE kernels, on the very rows that a chunk's MoE stages read, give what the chunk wrote if
    /// they round the routed experts' inputs to FP4 as the checkpoint was quantized, and not if they keep
    /// them in BF16. Compared layer by layer, a difference does not grow through the layers after it, and
    /// an error in one layer of only the second chunk is not lost among the other layers.
    #[test]
    fn a_chunk_runs_each_layer_s_own_experts() {
        // With the routed experts silent, the output is the shared expert's alone.
        for experts in [&[0, 1, 2, 3][..], &[]] { with_setup(&format!("chunk_experts_{}", experts.len()), Bf16Storage::Checkpoint, experts, |setup, prompt| {
            let device = setup.memory.allocate(setup.engine.stream(), setup.ck, &setup.memory.admit().unwrap()).unwrap();
            let mut runner = ChunkRunner::new(setup.engine, setup.generated, setup.program, setup.bound, setup.memory, &device, setup.chunk).unwrap();
            let layers = moe_layers(setup, &device, &mut runner, prompt, &[CHUNK as usize, 44], 1);
            assert_eq!(layers.len(), 8);
            for (stage, range, [near, far]) in layers {
                println!("{stage:?}, tokens {range:?}: from W4A4 experts a chunk's output differs by {near:.4} of its rms, W4A16 experts' by {far:.4}");
                assert!(near < MAX_W4A4, "{stage:?}, tokens {range:?}: the chunk's output differs from W4A4 experts' by {near:.4}");
                assert!(experts.is_empty() || far > 2.0 * MAX_W4A4, "{stage:?}, tokens {range:?}: W4A16 experts differ by only {far:.4}, so this could not tell them from W4A4");
            }
        }) }
    }

    /// Runs the first `n` tokens of `prompt`, for each of `lengths`, [`REPEATS`] times stage by stage and as often as a graph, as
    /// `generate` does, and says for each way of adding the experts' rows which runs left other bits than the first (logits,
    /// state, position and history), and the first MoE stage whose input or output rows did. Gives the lengths at which a
    /// fixed order did not repeat.
    fn repeats(setup: &Setup<'_>, prompt: &[u32], lengths: &[usize], say: &dyn Fn(String)) -> Vec<String> {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let hash = |bytes: &[u8]| { let mut h = DefaultHasher::new(); bytes.hash(&mut h); h.finish() };
        let stream = setup.engine.stream().clone();
        let device = setup.memory.allocate(&stream, setup.ck, &setup.memory.admit().unwrap()).unwrap();
        let mut runner = ChunkRunner::new(setup.engine, setup.generated, setup.program, setup.bound, setup.memory, &device, setup.chunk).unwrap();
        let at = setup.addresses(&stream, &device);
        let left: Vec<Buffer> = [LOGITS, Buffer::Header("position"), Buffer::Scratch("token_history")].into_iter().chain(state_buffers(setup.bound)).collect();
        // Every MoE stage's input and output rows of the longest prompt.
        let stages = layers_of(setup, |s| matches!(s, Stage::Moe { .. })).len();
        let rows = stream.alloc_zeros::<u8>(2 * stages * lengths.iter().max().unwrap() * setup.spec.hidden as usize * 2).unwrap();
        let mut wrong = vec![];
        for (mode, &n) in [Combine::Atomic, Combine::Ordered].iter().flat_map(|mode| lengths.iter().map(move |n| (*mode, n))) {
            runner.set_combine(mode).unwrap();
            let (prompt, width) = (&prompt[..n], setup.spec.hidden as usize * 2);
            let mut run = |graph: bool| {
                let mut seen: Vec<(Stage, u64, usize)> = vec![];
                // SAFETY: nothing else uses the memory, which holds the state of the positions before each chunk, `rows` has
                // room for every MoE stage's input and output rows, and each read waits for the work before it.
                unsafe {
                    runner.clear().unwrap();
                    let mut end = rows.device_ptr(&stream).0;
                    for range in ranges(&planned(setup, n)) {
                        let (tokens, start, packed, last) = (&prompt[range.clone()], range.start as u32, setup.gather(prompt, range.clone()), range.end == n);
                        let copy = |stage: Stage, buffers: &ChunkBuffers<'_>| {
                            if let Stage::Moe { .. } = stage {
                                let (x, out) = buffers.moe(stage)?;
                                let bytes = range.len() * width;
                                for span in [x, out] {
                                    result::memcpy_dtod_async(end, span.ptr, bytes, stream.cu_stream())?;
                                    seen.push((stage, end, bytes));
                                    end += bytes as u64;
                                }
                            }
                            Ok(())
                        };
                        if graph { runner.run_with(tokens, start, &packed, last, copy) } else { runner.run_watched(tokens, start, &packed, last, copy) }.unwrap();
                    }
                    let state: Vec<u64> = left.iter().map(|&b| {
                        let range = setup.memory.arena().range(b).unwrap();
                        hash(&read::<u8>(&stream, at(b), (range.end - range.start) as usize))
                    }).collect();
                    let moe: Vec<(Stage, u64)> = seen.iter().map(|&(stage, ptr, bytes)| (stage, hash(&read::<u8>(&stream, ptr, bytes)))).collect();
                    (state, moe)
                }
            };
            let first = run(false);
            assert!(!first.1.is_empty(), "no MoE stage ran");
            // Each run that differs, with the first MoE rows that do: a stage's input comes before its output.
            let differ: Vec<String> = (1..2 * REPEATS).filter_map(|i| {
                let graph = i >= REPEATS;
                let (state, moe) = run(graph);
                let begins = moe.iter().zip(&first.1).position(|(a, b)| a != b);
                (state != first.0 || begins.is_some()).then(|| {
                    let place = begins.map_or("no MoE rows".into(), |i| format!("{:?} {}", moe[i].0, if i % 2 == 0 { "input" } else { "output on equal inputs" }));
                    format!("run {i}{}: {place}", if graph { " (graph)" } else { "" })
                })
            }).collect();
            say(format!("{mode:?}, {n} tokens: {} of {} runs left other bits than the first; first different rows: {differ:?}", differ.len(), 2 * REPEATS - 1));
            if mode == Combine::Ordered && !differ.is_empty() {
                wrong.push(format!("{n} tokens"));
            }
        }
        wrong
    }

    /// Runs of each kind that [`repeats`] makes.
    const REPEATS: usize = 5;

    /// The adds of the routed experts' rows are all that differs between two runs of a prompt chunk: summed in a fixed order,
    /// every run leaves the same bits. The default adds them in the order they finish in, and mostly does not.
    #[test]
    fn a_chunk_repeats_exactly_if_the_experts_rows_are_added_in_a_fixed_order() {
        with_sizes("chunk_repeats", Bf16Storage::Checkpoint, false, &[0, 1, 2, 3], [4096, 4160], 4096, |setup, prompt| {
            let wrong = repeats(setup, prompt, &[100, 1024, 4096], &|text| println!("{text}"));
            assert!(wrong.is_empty(), "a fixed order of addition gave other bits: {wrong:?}");
        });
    }

    /// The same on the real checkpoint.
    #[test]
    fn the_checkpoint_repeats_exactly_if_the_experts_rows_are_added_in_a_fixed_order() {
        with_real_checkpoint("100,1024,16384", |setup, prompt, points, say| {
            let wrong = repeats(setup, prompt, points, say);
            assert!(wrong.is_empty(), "a fixed order of addition gave other bits: {wrong:?}");
        });
    }

    /// The same through to the logits at a prompt's last token, as a part of what the experts add to them: medians over
    /// [`expert_prompts`]. At one position a single FP4 code or expert that a last-bit difference changes moves the logits as
    /// much as rounding does: of 24 prompts, decode's own mixer took 5 over these limits and the one-pass mixer 5 (SHA-1430).
    const MAX_W4A4_LOGITS: f64 = 0.15;
    const MAX_W4A4_PART: f64 = 0.8;

    /// Chunk lengths of prompts of 30 to 151 tokens, every other one in two chunks.
    fn expert_prompts() -> Vec<Vec<usize>> {
        (0..12).map(|i| (i, 30 + 11 * i)).map(|(i, n)| if i % 2 == 0 { vec![n] } else { vec![2 * n / 5, n - 2 * n / 5] }).collect()
    }

    fn median(mut values: Vec<f64>) -> f64 {
        values.sort_by(f64::total_cmp);
        (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
    }

    /// Each layer's experts alone reach the logits as decode's kernels on inputs rounded to
    /// FP4 make them. The reference takes the other layers' MoE outputs from the chunk, because their
    /// rounding would hide what this layer's experts do. With all four layers' experts and nothing from the
    /// chunk, inputs differ by enough to move FP4 codes and to pick another expert at a near tie, so there only the
    /// bulk of what they add must agree.
    #[test]
    fn logits_with_routed_experts_match_a_w4a4_reference() {
        let with = |experts: &[u32], test: &dyn Fn(&dyn Fn(&[usize], Ingest<'_>) -> After)| with_setup(&format!("chunk_logits_{experts:?}"), Bf16Storage::Checkpoint, experts, |setup, prompt| test(&|lengths, ingest| setup.run_then(&prompt[..lengths.iter().sum()], ingest, &[])));
        let prompts = expert_prompts();
        let silent = std::cell::OnceCell::new();
        with(&[], &|run| silent.set(prompts.iter().map(|lengths| run(lengths, Ingest::Rounded { w4a4: false, moe: None }).logits.swap_remove(0)).collect::<Vec<_>>()).unwrap());
        // `a` and `b` apart on prompt `i`, as a part of what the experts add to `b`. Another layer's experts gave 0.97.
        let apart = |i: usize, a: &After, b: &After| rms(&a.logits[0], &b.logits[0]) / rms(&b.logits[0], &silent.get().unwrap()[i]);
        for layer in 0..4 {
            with(&[layer], &|run| {
                let (near, part): (Vec<f64>, Vec<f64>) = prompts.iter().enumerate().map(|(i, lengths)| {
                    let mut chunk = run(lengths, Ingest::Watched(lengths));
                    chunk.moe.remove(&Stage::Moe { layer }).unwrap();
                    let [w4a4, w4a16] = [true, false].map(|w4a4| run(lengths, Ingest::Rounded { w4a4, moe: Some(&chunk.moe) }));
                    let [near, far] = [&chunk, &w4a16].map(|run| apart(i, run, &w4a4));
                    println!("experts in [{layer}], chunks of {lengths:?}: from W4A4 a chunk's logits differ by {near:.4} of what the experts add, W4A16 by {far:.4}");
                    (near, near / far)
                }).unzip();
                let [near, part] = [near, part].map(median);
                println!("experts in [{layer}], medians: from W4A4 a chunk's logits differ by {near:.4}, {part:.4} of what W4A16's do");
                assert!(near < MAX_W4A4_LOGITS && part < MAX_W4A4_PART, "experts in [{layer}]: from W4A4 the logits differ by {near:.4}, {part:.4} of what W4A16's do");
            });
        }
        with(&[0, 1, 2, 3], &|run| {
            let near = median(prompts.iter().enumerate().map(|(i, lengths)| {
                let near = apart(i, &run(lengths, Ingest::Chunks(lengths)), &run(lengths, Ingest::Rounded { w4a4: true, moe: None }));
                println!("experts in every layer, chunks of {lengths:?}: from W4A4 a chunk's logits differ by {near:.4} of what the experts add");
                near
            }).collect());
            println!("experts in every layer, median: from W4A4 a chunk's logits differ by {near:.4}");
            assert!(near < 0.3, "experts in every layer: the logits differ by {near:.4}");
        });
    }

    /// How two runs' logits at one position compare.
    struct Agreement {
        /// How far `got` is from `want`, as a part of `want`'s rms.
        apart: f64,
        /// The KL divergence from `want` to `got`.
        kl: f64,
        /// The tokens that `got` and `want` pick.
        picks: [u32; 2],
        /// The probability that `want` gives its own pick.
        p: f64,
        /// How much less likely `want` finds `got`'s pick than its own, as the log of the ratio.
        gap: f64,
    }

    impl Agreement {
        /// Whether both runs can be right, given the most that `apart` and `gap` may be. Different tokens can: at a near
        /// tie, rounding decides. The distance alone would miss two swapped scores among a whole vocabulary's.
        fn within(&self, [apart, gap]: [f64; 2]) -> bool {
            self.apart < apart && self.gap < gap
        }
    }

    impl std::fmt::Display for Agreement {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let Self { apart, kl, picks: [got, want], p, gap } = self;
            write!(f, "logits differ by {apart:.4} of their rms, KL {kl:.5}, picks {got} for {want} ({}, p {p:.3}, gap {gap:.3})", if got == want { "same" } else { "DIFFERENT" })
        }
    }

    /// The most that a whole prompt's logits may be from a reference with the same rounding, as [`Agreement::within`] takes
    /// it, with the routed experts on and zeroed. The most measured on the checkpoint at 1 to 16,385 tokens: 0.250 and 0.140,
    /// once another token, at a gap of 0.5 with the experts on; after up to 7 more tokens 0.440 and 0.110. On a small random
    /// model at the same lengths but 4,096: 0.393 and 0.089, and once each another token, at a gap of 0.469 and 0.094.
    const MAX_PROMPT: [[f64; 2]; 2] = [[0.5, 2.0], [0.25, 0.5]];

    /// Two errors that the limits must catch, one each: the pick's score swapped with the median token's, which hardly
    /// moves the distance, and all scores too small, which keeps the pick.
    fn corrupted(logits: &[f32]) -> [Vec<f32>; 2] {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        let mut swapped = logits.to_vec();
        swapped.swap(greedy(logits) as usize, order[order.len() / 2]);
        [swapped, logits.iter().map(|v| 0.25 * v).collect()]
    }

    fn agreement(got: &[f32], want: &[f32]) -> Agreement {
        let log_softmax = |logits: &[f32]| {
            let top = f64::from(logits.iter().copied().fold(f32::MIN, f32::max));
            let total = logits.iter().map(|&v| (f64::from(v) - top).exp()).sum::<f64>().ln();
            logits.iter().map(|&v| f64::from(v) - top - total).collect::<Vec<_>>()
        };
        let (p, q) = (log_softmax(want), log_softmax(got));
        let kl: f64 = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum();
        let picks = [got, want].map(greedy);
        let [other, pick] = picks.map(|token| p[token as usize]);
        Agreement { apart: rms(got, want) / rms(want, &vec![0.0; want.len()]), kl, picks, p: pick.exp(), gap: pick - other }
    }

    /// Runs `test` on the real checkpoint with the ids of a prompt and the lengths of it to compare, or prints that it is
    /// skipped. It takes all of a GB10's memory, so it runs alone, and only if `SPARKFORGE_FLASH_NEXT_CHECKPOINT` names the
    /// checkpoint's directory and `SPARKFORGE_FLASH_NEXT_PROMPT` a file with a JSON array of token ids. It fails if only one of
    /// them is set. `SPARKFORGE_FLASH_NEXT_LENGTHS` lists other lengths than `lengths`.
    fn with_real_checkpoint(lengths: &str, test: impl FnOnce(&Setup<'_>, &[u32], &[usize], &dyn Fn(String))) {
        let [dir, ids] = ["CHECKPOINT", "PROMPT"].map(|name| std::env::var_os(format!("SPARKFORGE_FLASH_NEXT_{name}")));
        let (dir, ids) = match (dir, ids) {
            (Some(dir), Some(ids)) => (dir, ids),
            (None, None) => return println!("skipped: SPARKFORGE_FLASH_NEXT_CHECKPOINT and SPARKFORGE_FLASH_NEXT_PROMPT are not set"),
            (Some(_), None) => panic!("SPARKFORGE_FLASH_NEXT_CHECKPOINT is set, but SPARKFORGE_FLASH_NEXT_PROMPT is not"),
            (None, Some(_)) => panic!("SPARKFORGE_FLASH_NEXT_PROMPT is set, but SPARKFORGE_FLASH_NEXT_CHECKPOINT is not"),
        };
        let _alone = GPU.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let path = std::path::Path::new(&dir);
        let dir = resolve_checkpoint_dir(path).unwrap();
        let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(ids).unwrap()).unwrap();
        let points: Vec<usize> = std::env::var("SPARKFORGE_FLASH_NEXT_LENGTHS").as_deref().unwrap_or(lengths).split(',').map(|n| n.parse().unwrap()).collect();
        let longest = *points.last().unwrap();
        assert!(points.is_sorted() && ids.len() >= longest, "{} ids for {points:?}", ids.len());
        let (spec, ck) = (spec_from_checkpoint(&dir, None, None).unwrap(), Checkpoint::open_dir(&dir).unwrap());
        let start = std::time::Instant::now();
        let say = |text: String| println!("[{:6.0} s] {text}", start.elapsed().as_secs_f64());
        with_checkpoint(path, &spec, &ck, Bf16Storage::Auto, false, [sparkforge::engine::prefill::CHUNK_TOKENS, longest as u32 + 63], |setup| test(setup, &ids[..longest], &points, &say));
    }

    /// The lengths of the chunks that `generate` cuts `n` tokens into.
    fn planned(setup: &Setup<'_>, n: usize) -> Vec<usize> {
        sparkforge::engine::prefill::chunks(n, setup.chunk.tokens() as usize).unwrap().iter().map(|r| r.len()).collect()
    }

    /// Says how far each layer of `prompt`'s chunks is from decode's kernels on the rows that it read, and gives those that
    /// are more than half as far from decode with the chunk's rounding as decode as it runs is. It compares the GDN and QSA
    /// layers of the last chunk only, because each replayed token takes a tenth of a second, from the state that the others
    /// left, and the MoE layers of every chunk on up to 256 of its rows.
    fn wrong_layers(setup: &Setup<'_>, device: &DeviceMemory, runner: &mut ChunkRunner<'_>, prompt: &[u32], say: &dyn Fn(String)) -> Vec<String> {
        let (n, lengths) = (prompt.len(), planned(setup, prompt.len()));
        let mut wrong = vec![];
        for [rounded, plain] in attention_layers(setup, device, runner, prompt, &lengths, lengths.len() - 1).as_chunks().0 {
            for layer in [rounded, plain] {
                say(format!("{n} tokens, {layer}"));
            }
            // The output and each state buffer.
            let state = rounded.state.iter().zip(&plain.state).all(|((_, [worst, near]), (_, [_, far]))| 2.0 * near <= *far && *worst < MAX_CHECKPOINT_STATE);
            if !(2.0 * rounded.out < plain.out && state && rounded.damaged.is_empty()) {
                wrong.push(format!("{n} tokens, {:?}, tokens {:?}", rounded.stage, rounded.range));
            }
        }
        // One row says little about an MoE layer: of 1,024 rows of layers that are right, 3 were over half as far from the
        // W4A4 reference as from W4A16. So a short last chunk is run again on the tokens that follow, the prompt's own first ones.
        let (last, count) = (*lengths.last().unwrap(), lengths.len());
        let lengths: Vec<usize> = lengths.into_iter().chain(std::iter::repeat_n(last, MOE_ROWS.div_ceil(last) - 1)).collect();
        let more: Vec<u32> = prompt.iter().chain(prompt.iter().cycle().take(MOE_ROWS)).copied().take(lengths.iter().sum()).collect();
        for (stage, range, [near, far]) in moe_layers(setup, device, runner, &more, &lengths, count - 1) {
            say(format!("{n} tokens, {stage:?}, tokens {range:?} in chunks of {}: from W4A4 experts a chunk's output differs by {near:.4} of its rms, W4A16 experts' by {far:.4}", if range.start < n - last { lengths[0] } else { last }));
            // `far` is between the two references, not from the chunk.
            if !(2.0 * near < far) {
                wrong.push(format!("{n} tokens, {stage:?}, tokens {range:?}"));
            }
        }
        wrong
    }

    /// The fewest rows that an MoE layer is judged on. The decode memory has room for 63 tokens after the longest prompt.
    const MOE_ROWS: usize = 64;

    /// The most that 128 values in a row of a layer's state may differ from decode's with the same rounding, as [`apart`]
    /// gives it: 0.031 was measured on the checkpoint. Another token's values differ by about 1.
    const MAX_CHECKPOINT_STATE: f64 = 0.05;

    /// Each layer of the real checkpoint against decode's kernels on the rows that a chunk's layer read, a few minutes with
    /// the default lengths. GDN and QSA are replayed in a prompt's last chunk only, so of a full chunk only at a length of
    /// 16,384, which takes about a quarter of an hour. Whole prompts cannot show a wrong layer there: rounding grows through 48
    /// layers, and cutting a prompt in two moves its logits by up to 0.3 of their rms.
    #[test]
    fn the_checkpoint_s_layers_match_decode_s_on_the_same_rows() {
        with_real_checkpoint("100,1024,16385", |setup, prompt, points, say| {
            let device = setup.memory.allocate(setup.engine.stream(), setup.ck, &setup.memory.admit().unwrap()).unwrap();
            let mut runner = ChunkRunner::new(setup.engine, setup.generated, setup.program, setup.bound, setup.memory, &device, setup.chunk).unwrap();
            say("weights loaded".into());
            // Printed whole before any of it can fail.
            let wrong: Vec<String> = points.iter().flat_map(|&n| wrong_layers(setup, &device, &mut runner, &prompt[..n], say)).collect();
            assert!(wrong.is_empty(), "layers not within half of what rounding decode's inputs changes, or with a wrong state: {wrong:#?}");
        });
    }

    /// The real checkpoint's prompts, whole, against decode's kernels token by token: about 90 minutes. The logits must be
    /// within [`MAX_PROMPT`] of the reference that rounds as a chunk does, at the prompt's last token and while decode's
    /// kernels, with that rounding and as they run, go on from the state that each left. The layers of the longest prompt must
    /// match as in the test above.
    #[test]
    fn the_checkpoint_s_prompts_match_token_by_token_references() {
        with_real_checkpoint("1,100,1024,4096,16384,16385", |setup, prompt, points, say| {
            let longest = prompt.len();
            let ck = setup.ck;
            let table = &setup.memory.weights().ple_table;
            let hash = PleHash::new(setup.spec, ck, table).unwrap();
            // Each token's rows, packed on their own as a decode step reads them.
            let rows: Vec<Vec<u8>> = (0..longest).map(|i| {
                let (mut rows, mut packed) = (vec![], vec![0; table.gather_size(1).unwrap().1 as usize]);
                hash.chunk_rows(prompt, i..i + 1, &mut rows).unwrap();
                table.gather(ck, &rows, &mut packed).unwrap();
                packed
            }).collect();
            say(format!("PLE rows of {longest} tokens read"));
            let stream = setup.engine.stream().clone();
            let device = setup.memory.allocate(&stream, ck, &setup.memory.admit().unwrap()).unwrap();
            let mut runner = ChunkRunner::new(setup.engine, setup.generated, setup.program, setup.bound, setup.memory, &device, setup.chunk).unwrap();
            say("weights loaded".into());
            let at = setup.addresses(&stream, &device);
            // SAFETY: the buffers are live and this long, and `read` waits for the queued work.
            let bytes = |buffer: Buffer| {
                let range = setup.memory.arena().range(buffer).unwrap();
                unsafe { read::<u8>(&stream, at(buffer), (range.end - range.start) as usize) }
            };
            let after = |state: bool| After {
                exact: [Buffer::Header("position"), Buffer::Scratch("token_history")].map(&bytes),
                values: if state { state_buffers(setup.bound).into_iter().map(|b| (b, bytes(b))).collect() } else { BTreeMap::new() },
                logits: vec![floats(LOGITS, &bytes(LOGITS))],
                moe: MoeRows::new(),
            };

            // The state that `from` left after the first `n` tokens, again in the device's memory.
            let put_back = |from: &After| {
                let exact = [Buffer::Header("position"), Buffer::Scratch("token_history")].into_iter().zip(&from.exact);
                // SAFETY: the buffers are live and this long.
                exact.chain(from.values.iter().map(|(&b, bytes)| (b, bytes))).for_each(|(b, bytes)| unsafe { upload(&stream, at(b), bytes) });
            };
            // The logits after each token that decode's kernels ingest from that state, once for each of `ways` to round: the
            // prompt's own first ones, because an unlikely text's logits may differ by more.
            let go_on = |from: &After, n: usize, ways: [Round; 2]| {
                let history: Vec<u32> = prompt[..n].iter().chain(prompt.iter().cycle().take(NEXT.len())).copied().collect();
                ways.into_iter().flat_map(|round| {
                    put_back(from);
                    (n..history.len()).map(|i| {
                        // SAFETY: every address is this run's own live memory, and capacity is left.
                        unsafe { setup.step(&stream, &at, history[i], &setup.gather(&history, i..i + 1), round, None, None) };
                        floats(LOGITS, &bytes(LOGITS))
                    }).collect::<Vec<_>>()
                }).collect::<Vec<_>>()
            };

            // Layer by layer first. All of it is printed before a difference can fail it.
            let mut wrong = wrong_layers(setup, &device, &mut runner, prompt, say);
            for experts in [true, false] {
                if !experts {
                    // Codes of 0 are values of 0, for the chunk's kernels and decode's alike.
                    for launch in setup.bound.launches.iter().filter(|l| l.kernel.entry == "moe_mixed_down") {
                        let weight = Buffer::Weight(launch.stage, "experts.down.weight");
                        let name = weight.checkpoint_name().unwrap();
                        let size = setup.memory.weights().buffers.iter().find(|b| b.name == name.as_str()).unwrap().bytes;
                        // SAFETY: the buffer is live and this long, and nothing runs.
                        unsafe { result::memset_d8_async(at(weight), 0, size as usize, stream.cu_stream()) }.unwrap();
                    }
                    stream.synchronize().unwrap();
                }
                let name = if experts { "experts on" } else { "experts zeroed" };
                // How far two ways of cutting a prompt are apart is the least that any comparison can ask for.
                let mut chunked = |lengths: &[usize]| {
                    let prompt = &prompt[..lengths.iter().sum()];
                    // SAFETY: nothing else uses the memory, which holds the state of the positions before each chunk.
                    unsafe {
                        runner.clear().unwrap();
                        for range in ranges(lengths) {
                            runner.run(&prompt[range.clone()], range.start as u32, &setup.gather(prompt, range.clone()), range.end == prompt.len()).unwrap();
                        }
                    }
                    after(true)
                };
                let rounded = if experts { Round::W4a4 } else { Round::Fp8 };
                let ways = [rounded, Round::Nothing];
                let whole: Vec<After> = points.iter().map(|&n| {
                    let mut after = chunked(&planned(setup, n));
                    after.logits.extend(go_on(&after, n, ways));
                    after
                }).collect();
                for (&n, got) in points.iter().zip(&whole).filter(|(&n, _)| n >= 100 && n <= setup.chunk.tokens() as usize) {
                    // The experts' rows are added in BF16 in the order they finish in, so only zeroed ones must repeat exactly.
                    let again = chunked(&[n]);
                    let same = again.logits[0] == got.logits[0] && again.exact == got.exact && again.values == got.values;
                    say(format!("{name}, {n} tokens: run again, {}, {}", if same { "the same bits" } else { "other bits" }, agreement(&again.logits[0], &got.logits[0])));
                    assert!(experts || same, "{name}, {n} tokens: a second run gave another state or other logits");
                    let split = chunked(&[n / 2, n - n / 2]);
                    say(format!("{name}, {n} tokens: cut in two, {}", agreement(&split.logits[0], &got.logits[0])));
                }
                for round in ways {
                    // SAFETY: nothing else uses the memory.
                    unsafe { runner.clear() }.unwrap();
                    // With experts on, decode as it runs only shows how large a difference is, so part of the prompt does.
                    let steps = if experts && round == Round::Nothing { points.iter().copied().filter(|&n| n <= 4096).max().unwrap_or(longest) } else { longest };
                    for i in 0..steps {
                        // SAFETY: every address is this run's own live memory.
                        unsafe { setup.step(&stream, &at, prompt[i], &rows[i], round, None, None) };
                        let Some(point) = points.iter().position(|&n| n == i + 1) else { continue };
                        // The whole state only where it is compared, or put back after going on from it.
                        let (n, got, mut want) = (i + 1, &whole[point], after(!experts || round != Round::Nothing));
                        let logits = agreement(&got.logits[0], &want.logits[0]);
                        say(format!("{name}, {n} tokens: from decode with {round:?} rounded, {logits}"));
                        if round != Round::Nothing {
                            let limits = MAX_PROMPT[usize::from(!experts)];
                            if !logits.within(limits) {
                                wrong.push(format!("{name}, {n} tokens: {logits}"));
                            }
                            want.logits.extend(go_on(&want, n, ways));
                            put_back(&want);
                            for (i, (got, want)) in got.logits[1..].iter().zip(&want.logits[1..]).enumerate() {
                                let (way, next, logits) = (ways[i / NEXT.len()], i % NEXT.len() + 1, agreement(got, want));
                                let text = format!("{name}, {n} tokens from a chunk or from decode with {round:?} rounded, and {next} more with {way:?} rounded: {logits}");
                                if !logits.within(limits) {
                                    wrong.push(text.clone());
                                }
                                say(text);
                            }
                            for (error, logits) in ["swapped", "too small"].into_iter().zip(corrupted(&got.logits[0])) {
                                let logits = agreement(&logits, &want.logits[0]);
                                assert!(!logits.within(limits), "{name}, {n} tokens: scores {error} would pass: {logits}");
                            }
                        }
                        assert_eq!(u32::from_le_bytes(got.exact[0][..4].try_into().unwrap()) as usize, n, "committed length");
                        assert!(got.exact == want.exact, "{name}, {n} tokens: position or token history");
                        if !experts {
                            let [first, later] = differences(got, &want, n);
                            say(format!("{name}, {n} tokens: from decode with {round:?} rounded, the state differs by {first:.4?} and {later:.4?}"));
                        }
                    }
                }
            }
            assert!(wrong.is_empty(), "too far from the rounded references: {wrong:#?}");
        });
    }

    /// The four output ids of `generate` on `prompt`, and all that it printed.
    fn generate(setup: &Setup<'_>, prompt: &[u32], extra: &[&str]) -> (Vec<u32>, String) {
        let tokens = prompt.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).arg("generate").arg(setup.dir)
            .args(["--tokens", &tokens, "--steps", "4"]).args(extra).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(out.status.success(), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
        let ids: Vec<u32> = serde_json::from_str(text.lines().find_map(|l| l.strip_prefix("output ids: ")).unwrap()).unwrap();
        (ids, text)
    }

    /// The runner's greedy tokens after `prompt`, if decode is fed `ids`, equal them.
    fn assert_runner_gives(ids: &[u32], setup: &Setup<'_>, prompt: &[u32], chunks: &[usize]) {
        let top: Vec<_> = setup.run_then(prompt, Ingest::Chunks(chunks), &ids[..3]).logits.iter().map(|l| greedy(l)).collect();
        assert_eq!(ids, top, "the command's tokens and the runner's");
    }

    /// The sampler's choice: the lowest id of equal logits, which are common in BF16.
    fn greedy(logits: &[f32]) -> u32 {
        (0..logits.len()).rev().max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32
    }

    /// The command plans chunks of 16,384 tokens, so only a longer prompt takes it two.
    #[test]
    fn generate_runs_a_long_prompt_in_two_chunks() {
        let longest = sparkforge::engine::prefill::CHUNK_TOKENS;
        let length = longest as usize + 44;
        with_sizes("chunk_generate_long", Bf16Storage::Checkpoint, false, &[], [longest, longest + 64], length, |setup, prompt| {
            let chunks = [longest as usize, 44];
            // Another token's PLE rows change the first output token about once in 20 times, so look for a last token where they do.
            let told_apart = |&last: &u32| {
                let prompt = [&prompt[..length - 1], &[last]].concat();
                let [right, wrong] = [Ingest::Chunks(&chunks), Ingest::FirstRows(&chunks)].map(|ingest| setup.run_then(&prompt, ingest, &[]).logits.remove(0));
                println!("last token {last}: the first tokens' PLE rows change the logits by {:.3} of their rms, the output token from {} to {}",
                    rms(&wrong, &right) / rms(&right, &vec![0.0; right.len()]), greedy(&right), greedy(&wrong));
                greedy(&right) != greedy(&wrong)
            };
            let last = (1..=90).find(told_apart).expect("no last token whose output shows which PLE rows a chunk got");
            let prompt = [&prompt[..length - 1], &[last]].concat();
            let (ids, text) = generate(setup, &prompt, &[]);
            assert!(text.contains("(16428 prompt tokens in chunks of up to 16384"), "{text}");
            assert_runner_gives(&ids, setup, &prompt, &chunks);
        });
    }

    /// The command ingests a prompt as the runner does, whatever it times beside it, and decodes on from there.
    #[test]
    fn generate_decodes_on_from_its_prompt_chunks() {
        with_setup("chunk_generate", Bf16Storage::Checkpoint, &[], |setup, prompt| {
            let generate = |extra: &[&str]| generate(setup, prompt, extra);
            let (ids, text) = generate(&[]);
            assert!(text.contains("(300 prompt tokens in chunks of up to 300"), "{text}");
            assert_runner_gives(&ids, setup, prompt, &[256, 44]);

            // The timed prompts are another length, and one is longer than the prompt.
            let (timed, text) = generate(&["--bench-prefill", "100,400"]);
            assert_eq!(timed, ids, "after --bench-prefill");
            for line in ["prefill 100 tokens: ", "prefill 400 tokens: "] {
                assert!(text.contains(line), "{text}");
            }
            let seeded = ["--temperature", "8", "--seed", "4294967297"];
            let (sampled, _) = generate(&seeded);
            assert_ne!(sampled, ids);
            assert_eq!(sampled, generate(&[&seeded[..], &["--bench-prefill", "100"]].concat()).0);
            let (_, text) = generate(&["--token-by-token"]);
            assert!(text.contains("(300 prompt tokens, token-by-token)"), "{text}");
        });
    }

    /// `generate --serve-steps` drives the decode graph that `generate --token-by-token` runs: the same greedy
    /// tokens, a second sequence that sees nothing of the first, and the residual stream of an in-process step.
    #[test]
    fn the_step_pipe_drives_decode_s_own_graph() {
        use sparkforge::engine::steps::{boundaries, combine, Boundary};
        use std::io::Write;
        // The experts of every layer add something, so no boundary equals another.
        with_setup("serve_steps", Bf16Storage::Auto, &[0, 1, 2, 3], |setup, prompt| {
            let prompt = &prompt[..60];
            let (ids, _) = generate(setup, prompt, &["--token-by-token"]);
            let forced = [prompt, &ids[..3]].concat();
            let mut requests = format!("{{\"prefill\": [{}], \"id\": \"0\"}}\n", forced[0]);
            for (i, token) in forced[1..].iter().enumerate() {
                requests += &format!("{{\"decode\": {token}, \"activations\": {}, \"id\": \"{:x}\"}}\n", i % 2 == 1, i + 1);
            }
            requests += &format!("{{\"prefill\": {prompt:?}, \"id\": \"a\"}}\n{{\"score\": {}, \"id\": \"b\"}}\n", ids[0]);
            let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).arg("generate").arg(setup.dir)
                .args(["--serve-steps", "--capacity", &CAPACITY.to_string()])
                .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn().unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let feed = std::thread::spawn(move || stdin.write_all(requests.as_bytes()));
            let out = child.wait_with_output().unwrap();
            feed.join().unwrap().unwrap();
            assert!(out.status.success());
            let answers: Vec<serde_json::Value> = String::from_utf8(out.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
            assert_eq!(answers.len(), forced.len() + 2);
            let top1 = |i: usize| answers[i]["top1"].as_u64().unwrap() as u32;
            assert_eq!((0..4).map(|i| top1(prompt.len() - 1 + i)).collect::<Vec<_>>(), ids, "the pipe's tokens and generate's");
            let [again, score] = [&answers[forced.len()], &answers[forced.len() + 1]];
            assert_eq!((again["position"].as_u64(), again["top1"].as_u64()), (Some(prompt.len() as u64), Some(u64::from(ids[0]))), "a second sequence");
            assert_eq!(score["logprob"], answers[prompt.len()]["logprob"], "the first output token's logprob, in both sequences");

            // The same tokens on a graph of this process, whose memory the test can read.
            let stream = setup.engine.stream().clone();
            let device = setup.memory.allocate(&stream, setup.ck, &setup.memory.admit().unwrap()).unwrap();
            let at = setup.addresses(&stream, &device);
            // SAFETY: the engine compiled this program, whose memory `device` is.
            let mut graph = unsafe { DecodeGraph::capture(setup.engine, stream.clone(), setup.bound, setup.memory, device, true) }.unwrap();
            let last = forced.len() - 1;
            assert!(!answers[last]["activations"].is_null(), "the last step was asked for its activations");
            for i in 0..=last {
                graph.write_header("token", &forced[i].to_le_bytes()).unwrap();
                graph.write_ple_rows(&setup.gather(&forced[..=i], i..i + 1)).unwrap();
                // SAFETY: one replay per position, within the capacity.
                unsafe { graph.replay() }.unwrap();
                if i == prompt.len() - 1 {
                    let logits: Vec<f32> = graph.read(LOGITS).unwrap().as_chunks::<2>().0.iter().map(|&b| bf2f(u16::from_le_bytes(b))).collect();
                    let sum: f64 = logits.iter().map(|&v| f64::from(v).exp()).sum();
                    let want = f64::from(logits[ids[0] as usize]) - sum.ln();
                    let got = score["logprob"].as_f64().expect("the score has a logprob");
                    assert!(want < -1e-6 && (got - want).abs() < 1e-6, "logprob {got}, {want} from this process's logits");
                }
            }
            let mut values = |b: Buffer, n: usize| graph.read(b).unwrap().as_chunks::<2>().0[..n].iter().map(|&b| u16::from_le_bytes(b)).collect::<Vec<_>>();
            let hidden = setup.spec.hidden as usize;
            for (i, boundary) in boundaries(setup.bound, setup.spec.layers).unwrap().into_iter().enumerate() {
                let want = match boundary {
                    Boundary::Stored(b) => values(b, 4 * hidden),
                    Boundary::Combined { state, block, injection } => {
                        assert_eq!(i, 1, "the PLE module is in layer 1");
                        let host = combine(&values(state, 4 * hidden), &values(block, hidden), &values(injection, 4)).unwrap();
                        // The device's own sum of the three, from a mixer that is given them.
                        let mut mixer = setup.bound.launches.iter().find(|l| l.stage == Stage::MixAttention { layer: 2 }).map(|l| Launch { stage: l.stage, kernel: l.kernel, args: l.args.clone(), grid: l.grid, pdl: false }).unwrap();
                        for (name, buffer) in [("state", state), ("block_output", block), ("injection", injection)] {
                            mixer.args[mixer.kernel.args.iter().position(|&a| a == name).unwrap()] = buffer;
                        }
                        let kept = values(Buffer::Output(mixer.stage, "wide"), 4 * hidden);
                        // SAFETY: every address is this test's live memory.
                        unsafe { setup.launch(&stream, &at, &mixer, Round::Nothing) };
                        let device = values(Buffer::Output(mixer.stage, "wide"), 4 * hidden);
                        assert!(host == device, "{} of {} combined values differ from the device's", host.iter().zip(&device).filter(|(a, b)| a != b).count(), host.len());
                        // SAFETY: as above; the next boundary is read from here.
                        unsafe { upload(&stream, at(Buffer::Output(mixer.stage, "wide")), &kept) };
                        host
                    }
                };
                let bytes: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
                assert!(answers[last]["activations"]["hidden"][i] == sparkforge::serve::base64(&bytes).as_str(), "boundary {i}");
                assert!(i == 0 || answers[last]["activations"]["hidden"][i] != answers[last]["activations"]["hidden"][i - 1], "boundary {i} repeats the one before");
            }
        });
    }

    /// A step engine made from a graph that has already run starts a sequence of its own, and a token past the
    /// vocabulary is refused before it takes a position.
    #[test]
    fn a_step_engine_starts_clean_and_refuses_a_token_past_the_vocabulary() {
        use sparkforge::{engine::steps::FlashNextSteps, load_plan::PleReader, serve::StepEngine};
        with_setup("serve_steps_clean", Bf16Storage::Auto, &[0, 1, 2, 3], |setup, prompt| {
            let stream = setup.engine.stream().clone();
            let device = setup.memory.allocate(&stream, setup.ck, &setup.memory.admit().unwrap()).unwrap();
            // SAFETY: the engine compiled this program, whose memory `device` is.
            let mut graph = unsafe { DecodeGraph::capture(setup.engine, stream, setup.bound, setup.memory, device, true) }.unwrap();
            for _ in 0..3 {
                graph.write_header("token", &prompt[1].to_le_bytes()).unwrap();
                // SAFETY: three positions of the memory's capacity.
                unsafe { graph.replay() }.unwrap();
            }
            let mut steps = FlashNextSteps::new(graph, setup.bound, setup.spec, setup.ck, PleReader::with_threads(PleReader::MAX_DEPTH, 1).unwrap()).unwrap();
            let past = steps.vocab() as u32;
            assert!(steps.decode(0, past, false).unwrap_err().to_string().contains("past the vocabulary"));
            let got = (steps.decode(0, prompt[0], false).unwrap().0, steps.logits().unwrap());
            assert!(steps.prefill(&[prompt[0], past]).unwrap_err().to_string().contains("past the vocabulary"));
            assert!(got == (steps.prefill(&prompt[..1]).unwrap(), steps.logits().unwrap()), "the used graph's sequence leaked into the engine's");
        });
    }

    /// A table read that fails before the step runs leaves the sequence where it was: the same position is
    /// still the next one. (The checkpoint refuses a file that changed, so this read can't succeed again.)
    /// The engine's capacity is its memory's.
    #[test]
    fn a_failed_table_read_does_not_advance_the_step_engine() {
        use sparkforge::{engine::steps::FlashNextSteps, load_plan::PleReader, serve::StepEngine};
        with_setup("serve_steps_read", Bf16Storage::Auto, &[0, 1, 2, 3], |setup, prompt| {
            let stream = setup.engine.stream().clone();
            let device = setup.memory.allocate(&stream, setup.ck, &setup.memory.admit().unwrap()).unwrap();
            // SAFETY: the engine compiled this program, whose memory `device` is.
            let graph = unsafe { DecodeGraph::capture(setup.engine, stream, setup.bound, setup.memory, device, true) }.unwrap();
            let mut steps = FlashNextSteps::new(graph, setup.bound, setup.spec, setup.ck, PleReader::with_threads(PleReader::MAX_DEPTH, 1).unwrap()).unwrap();
            assert_eq!(steps.capacity(), CAPACITY as usize);
            assert!(steps.prefill(&vec![1; CAPACITY as usize + 1]).unwrap_err().to_string().contains("no position left"));

            let (first, token) = (&prompt[..20], prompt[20]);
            steps.prefill(first).unwrap();
            // This test's own checkpoint, which holds the table.
            for file in std::fs::read_dir(setup.dir).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "safetensors")) {
                std::fs::write(file, []).unwrap();
            }
            for _ in 0..2 {
                let read = steps.decode(20, token, true).unwrap_err().to_string();
                assert!(!read.contains("a step at position"), "the failed step was counted: {read}");
            }
            let skipped = steps.decode(21, token, true).unwrap_err().to_string();
            assert!(skipped.contains("a step at position 21 after 20 tokens"), "{skipped}");
        });
    }
}

//! The HyperConnection mixers at prefill (OpenSpec change `add-hc-prefill`), host side: the plan, the
//! generated kernels and the checks before a launch.
use serde_json::{json, Value};
use sparkforge::codegen::{self, HC_PREFILL_KERNELS, HC_PREFILL_ONE_PASS_KERNEL, HC_PREFILL_UNPACK_KERNEL, HC_PREFILL_UP_MX8_KERNEL};
use sparkforge::config::ModelSpec;
use sparkforge::engine::{binding::Buffer, prefill::ChunkPlan, program::{DecodeProgram, Stage}};
use sparkforge::hc_prefill::{check_mixer, DownWeights, MixerChunk, MixerWeights, PackedRows, Pending};
use sparkforge::input_prefill::{Rows, Span};
use sparkforge::plan::{self, Bf16Storage, HcPrefillPlan, Plan, PlanOpts};
use sparkforge::target::{Target, GB10};

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";
const R: u64 = 10_240;

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(FLASH_NEXT).unwrap()).unwrap()
}

fn plan_on(v: &Value, target: &Target, storage: Bf16Storage) -> Plan {
    plan::build_stored(&ModelSpec::from_json(&v.to_string(), None).unwrap(), target, &PlanOpts { prefill_tokens: 16_384, ctx: 32_768, verify_rows: vec![], mtp: None }, storage).unwrap()
}

fn mixer(storage: Bf16Storage) -> HcPrefillPlan {
    plan_on(&raw(), &GB10, storage).hc_prefill.expect("Flash Next has a mixer prefill plan")
}

#[test]
fn flash_nexts_mixers_are_planned_from_its_shapes() {
    let x = mixer(Bf16Storage::Checkpoint);
    assert_eq!((x.tokens, x.hidden, x.streams, x.lowrank, x.combine_blocks, x.unpack), (16_384, 2560, 4, 320, 192, false));
    // 3 stages of 32 K elements for 128 tokens and 328 output rows, the last block's flag, and the one
    // pass's factor for each token and 4 sums of squares, one per 8 elements of a step.
    assert_eq!((x.down.tokens, x.down.threads, x.down.smem_bytes, x.down.blocks_per_sm), (128, 512, 3 * (128 + 328) * 64 + 16 + 128 * 5 * 4, 1));
    assert!(x.one_pass);
    // 128 tokens and 32 columns of 4 streams; two blocks share an SM.
    assert_eq!((x.up.tokens, x.up.threads, x.up.smem_bytes, x.up.blocks_per_sm), (128, 256, 3 * (128 + 128) * 64, 2));
    for t in [&x.down, &x.up] {
        assert!(t.smem_bytes <= GB10.smem_per_block_optin && t.smem_bytes * t.blocks_per_sm <= GB10.smem_per_sm && t.threads * t.blocks_per_sm <= GB10.max_threads_per_sm, "{t:?}");
    }
    // Partial sums come in whole token tiles.
    assert_eq!((x.partial_bytes(1), x.partial_bytes(128), x.partial_bytes(129)), (128 * 4 * 328 * 4, 128 * 4 * 328 * 4, 256 * 4 * 328 * 4));
    assert!(mixer(Bf16Storage::Bf12).unpack);
}

#[test]
fn the_kernels_are_generated_with_the_plans_launches() {
    let one_pass = [HC_PREFILL_ONE_PASS_KERNEL, "hc_prefill_up", HC_PREFILL_UP_MX8_KERNEL];
    let exact = [HC_PREFILL_KERNELS.as_slice(), &[HC_PREFILL_UP_MX8_KERNEL]].concat();
    for (storage, one, names) in [
        (Bf16Storage::Checkpoint, false, exact.clone()), (Bf16Storage::Bf12, false, [exact.as_slice(), &[HC_PREFILL_UNPACK_KERNEL]].concat()),
        (Bf16Storage::Checkpoint, true, one_pass.to_vec()), (Bf16Storage::Bf12, true, [one_pass.as_slice(), &[HC_PREFILL_UNPACK_KERNEL]].concat()),
    ] {
        let p = plan_on(&raw(), &GB10, storage);
        let p = if one { p } else { p.with_hc_exact().unwrap() };
        let g = codegen::generate(&p);
        let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
        let made: Vec<&str> = g.kernels.iter().map(|k| k.entry.as_str()).filter(|k| k.starts_with("hc_prefill")).collect();
        assert_eq!(made, names);
        for name in HC_PREFILL_KERNELS.into_iter().chain([HC_PREFILL_ONE_PASS_KERNEL, HC_PREFILL_UNPACK_KERNEL]).filter(|n| !names.contains(n)) {
            assert!(codegen::kernel_body(src, name).is_none(), "{name} is not launched, so it has no source");
        }
        for name in names {
            let k = g.kernels.iter().find(|k| k.entry == name).unwrap();
            assert_eq!(k.status, "generated", "{name}");
            assert!(codegen::kernel_body(src, name).is_some(), "{name} has a body");
            // The manifest's arguments are the kernel's, in order.
            let at = src.find(&format!("{name}(const")).unwrap();
            let signature = &src[at + name.len() + 1..at + src[at..].find(')').unwrap()];
            let args: Vec<&str> = signature.split(',').map(|a| a.rsplit([' ', '*']).next().unwrap()).collect();
            assert_eq!(args, k.args, "{name}");
        }
        let grid = |name: &str| g.kernels.iter().find(|k| k.entry == name).unwrap().grid;
        assert_eq!((grid(if one { HC_PREFILL_ONE_PASS_KERNEL } else { "hc_prefill_down" }), grid("hc_prefill_up")), ([512, 1, 1], [80, 128, 1]));
        assert_eq!(grid(HC_PREFILL_UP_MX8_KERNEL), grid("hc_prefill_up"));
        assert!(src.contains("__device__ unsigned arrived[128];"), "one arrival counter per token tile");
    }
}

#[test]
fn the_exact_mixer_is_an_option_and_the_one_pass_the_default() {
    let p = plan_on(&raw(), &GB10, Bf16Storage::Auto);
    let (shipped, before) = (p.hc_prefill.clone().unwrap(), serde_json::to_value(&p).unwrap());
    assert_eq!(before["hc_prefill"]["one_pass"], json!(true));
    assert!(shipped.down.smem_bytes <= GB10.smem_per_block_optin && !p.notes.iter().any(|n| n.contains("hc_prefill_combine_down")));
    let p = p.with_hc_exact().unwrap();
    let x = p.hc_prefill.clone().unwrap();
    assert_eq!((x.one_pass, x.down.smem_bytes), (false, shipped.down.smem_bytes - 128 * 5 * 4));
    // Nothing else in the plan moves, and the option taken twice is the option.
    let mut after = serde_json::to_value(&p).unwrap();
    assert!(after["hc_prefill"].get("one_pass").is_none());
    after["hc_prefill"]["one_pass"] = json!(true);
    after["hc_prefill"]["down"]["smem_bytes"] = before["hc_prefill"]["down"]["smem_bytes"].clone();
    assert_eq!(after, before);
    assert_eq!(p.with_hc_exact().unwrap().hc_prefill.unwrap().down.smem_bytes, x.down.smem_bytes);
}

#[test]
fn the_exact_option_needs_a_mixer_plan() {
    let refused = |p: Plan| p.with_hc_exact().unwrap_err().to_string();
    let mut two = raw();
    two["text_config"]["hc_count"] = json!(2);
    assert!(refused(plan_on(&two, &GB10, Bf16Storage::Checkpoint)).contains("this model has 2"));
    let dense = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let dense = plan::build(&dense, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    assert_eq!(refused(dense), "the exact mixer needs a mixer prefill plan: this model has no HyperConnection mixers");
}

#[test]
fn a_block_too_small_for_the_one_pass_gets_the_exact_kernels_and_a_note() {
    let exact = plan_on(&raw(), &GB10, Bf16Storage::Checkpoint).with_hc_exact().unwrap().hc_prefill.unwrap().down.smem_bytes;
    let mut small = GB10;
    // Room for the exact kernels but not for the factors and squares after the stages.
    small.smem_per_block_optin = exact;
    let p = plan_on(&raw(), &small, Bf16Storage::Checkpoint);
    let x = p.hc_prefill.as_ref().unwrap();
    assert_eq!((x.one_pass, x.down.smem_bytes), (false, exact));
    assert!(p.notes.iter().any(|n| n.ends_with("hc_prefill_combine_down needs 90128 B of shared memory, a block has 87568 B")), "{:?}", p.notes);
    let made: Vec<String> = codegen::generate(&p).kernels.iter().map(|k| k.entry.clone()).filter(|k| k.starts_with("hc_prefill")).collect();
    assert_eq!(made, [HC_PREFILL_KERNELS.as_slice(), &[HC_PREFILL_UP_MX8_KERNEL]].concat());
    // With exactly the bytes it needs, the one pass is planned.
    small.smem_per_block_optin = 90_128;
    assert!(plan_on(&raw(), &small, Bf16Storage::Checkpoint).hc_prefill.unwrap().one_pass);
}

#[test]
fn a_model_whose_mixers_do_not_fit_gets_a_note_and_no_kernels() {
    let refused = |v: &Value, target: &Target, why: &str| {
        let p = plan_on(v, target, Bf16Storage::Checkpoint);
        assert!(p.hc_prefill.is_none());
        let note = p.notes.iter().find(|n| n.starts_with("no mixer prefill plan")).expect("a note says why");
        assert!(note.contains(why), "{note}");
        assert!(!codegen::generate(&p).kernels.iter().any(|k| k.entry.starts_with("hc_prefill")));
    };
    let with = |key: &str, value: u32| { let mut v = raw(); v["text_config"][key] = json!(value); v };
    refused(&with("hc_count", 2), &GB10, "the kernels hold 4 residual streams, this model has 2");
    refused(&with("hc_lowrank", 328), &GB10, "the low rank 328 is not a multiple of 32");
    refused(&with("hc_lowrank", 512), &GB10, "hc_prefill_down needs 124432 B of shared memory");
    let mut narrow = GB10;
    narrow.max_threads_per_block = 256;
    refused(&raw(), &narrow, "the hidden width 2560 is not a multiple of 256 up to 2048");

    let dense = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let p = plan::build(&dense, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    assert!(p.hc_prefill.is_none() && !p.notes.iter().any(|n| n.contains("mixer prefill")));
}

/// Hands out buffers of exactly the size asked for, 4 GiB apart.
fn spans() -> impl FnMut(u64) -> Span {
    let mut at = 0u64;
    move |bytes| { at += 1 << 32; Span { ptr: at, bytes } }
}

/// The buffers of a combining mixer over `t` tokens in a buffer set of exactly that size.
fn operands(x: &HcPrefillPlan, t: u64) -> (MixerWeights, MixerChunk) {
    let mut span = spans();
    let w = MixerWeights { norm: span(R * 4), down: DownWeights::Bf16 { down: span(320 * R * 2), inject: Some(span(4 * R * 2)) }, up: span(R * 320 * 2) };
    let c = MixerChunk { state: span(t * R * 2), pending: Some(Pending { block: span(t * 5120), injection: span(t * 8) }), state_out: span(t * R * 2),
        factors: span(t * 16), partials: span(x.partial_bytes(t as u32)), activated: span(t * 640), injection_out: Some(span(t * 8)), out: Rows::Bf16(span(t * 5120)) };
    (w, c)
}

#[test]
fn a_mixer_call_with_a_short_misaligned_or_shared_buffer_is_refused() {
    let x = mixer(Bf16Storage::Checkpoint);
    for t in [1, 100, 129, 16_384] {
        let (w, c) = operands(&x, t);
        check_mixer(&x, &w, &c, t as u32).unwrap();
    }
    let (w, c) = operands(&x, 128);
    let refused = |w: &MixerWeights, c: &MixerChunk, tokens: u32| check_mixer(&x, w, c, tokens).unwrap_err().to_string();
    assert_eq!(refused(&w, &c, 0), "a chunk of 0 tokens is not in 1..=16384");
    assert_eq!(refused(&w, &c, 16_385), "a chunk of 16385 tokens is not in 1..=16384");
    assert_eq!(refused(&w, &c, u32::MAX), "a chunk of 4294967295 tokens is not in 1..=16384");
    assert_eq!(refused(&w, &c, 129), "the state holds 2621440 bytes; 129 tokens need 2641920");
    // A chunk that ends inside a tile still needs the whole tile's partial sums.
    let mut y = c;
    y.partials.bytes -= 16;
    assert!(refused(&w, &y, 1).starts_with("the partial sums holds"));
    y = c;
    y.activated.ptr += 8;
    assert!(refused(&w, &y, 128).ends_with("is not 16-byte aligned"));
    y = c;
    y.state_out = y.state;
    assert_eq!(refused(&w, &y, 128), "the combined state is written and overlaps the state");
    y = c;
    y.out = Rows::Bf16(y.pending.unwrap().block);
    assert_eq!(refused(&w, &y, 128), "the output is written and overlaps the pending block output");
}

/// The attention's and the recurrent layer's input projections read MXFP8. A model where neither has an MXFP8 GEMM
/// has nothing to read such rows, so it gets no kernel that writes them, and a call that asks for one is refused.
#[test]
fn a_mixer_writes_mxfp8_only_where_a_gemm_reads_it() {
    let far = |i: u64, bytes: u64| Span { ptr: (1 << 50) + (i << 32), bytes };
    let out = |values: u64, scales: u64| Rows::Mx8([far(0, values), far(1, scales)]);
    let x = mixer(Bf16Storage::Checkpoint);
    assert!(x.quantize);
    let (w, c) = operands(&x, 128);
    check_mixer(&x, &w, &MixerChunk { out: out(128 * 2560, 128 * 80), ..c }, 128).unwrap();
    let short = check_mixer(&x, &w, &MixerChunk { out: out(128 * 2560, 128 * 80 - 1), ..c }, 128).unwrap_err().to_string();
    assert_eq!(short, "the output's scales holds 10239 bytes; 128 tokens need 10240");

    let mut v = raw();
    v["quantization_config"]["quantized_layers"].as_object_mut().unwrap().retain(|k, _| !k.contains("linear_attn") && !k.contains("self_attn"));
    let p = plan_on(&v, &GB10, Bf16Storage::Checkpoint);
    let x = p.hc_prefill.as_ref().unwrap();
    assert!(!x.quantize);
    assert!(!codegen::generate(&p).kernels.iter().any(|k| k.entry == HC_PREFILL_UP_MX8_KERNEL));
    check_mixer(x, &w, &c, 128).unwrap();
    let refused = check_mixer(x, &w, &MixerChunk { out: out(128 * 2560, 128 * 80), ..c }, 128).unwrap_err().to_string();
    assert_eq!(refused, "the plan has no kernel that writes a mixer's output in MXFP8");
}

#[test]
fn an_injection_matrix_and_output_come_together() {
    let x = mixer(Bf16Storage::Checkpoint);
    let (w, c) = operands(&x, 5);
    let DownWeights::Bf16 { down, .. } = w.down else { unreachable!() };
    let last = MixerWeights { down: DownWeights::Bf16 { down, inject: None }, ..w };
    let refused = |w: &MixerWeights, c: &MixerChunk| check_mixer(&x, w, c, 5).unwrap_err().to_string();
    assert_eq!(refused(&last, &c), "a mixer needs both an injection matrix and an injection output, or neither");
    let end = MixerChunk { injection_out: None, ..c };
    assert_eq!(refused(&w, &end), "a mixer needs both an injection matrix and an injection output, or neither");
    check_mixer(&x, &last, &end, 5).unwrap();
}

#[test]
fn packed_down_weights_need_the_unpack_kernel_and_room_for_the_rebuilt_rows() {
    let x = mixer(Bf16Storage::Bf12);
    let (w, c) = operands(&x, 100);
    let mut span = spans();
    let mut far = |bytes: u64| { let s = span(bytes); Span { ptr: s.ptr + (1 << 40), ..s } };
    let mut rows = |n: u64| PackedRows { rows: far(n * R * 3 / 2), table: far(8 * (n + 1)), escapes: far(n * R / 512 * 4) };
    let (down, inject) = (rows(320), rows(4));
    let packed = |inject: Option<PackedRows>, bytes: u64| MixerWeights { down: DownWeights::Packed { down, inject, weights: Span { ptr: 1 << 50, bytes } }, ..w };
    assert_eq!(x.down_weight_bytes(), 324 * R * 2);
    check_mixer(&x, &packed(Some(inject), x.down_weight_bytes()), &c, 100).unwrap();
    // The final mixer rebuilds its down rows only.
    check_mixer(&x, &packed(None, 320 * R * 2), &MixerChunk { injection_out: None, ..c }, 100).unwrap();
    assert!(check_mixer(&x, &packed(Some(inject), 320 * R * 2), &c, 100).unwrap_err().to_string().starts_with("the unpacked weights holds"));
    let plain = mixer(Bf16Storage::Checkpoint);
    assert_eq!(check_mixer(&plain, &packed(Some(inject), x.down_weight_bytes()), &c, 100).unwrap_err().to_string(), "the plan has no kernel that unpacks 12-bit down weights");
}

#[test]
fn a_chunk_with_12_bit_down_weights_holds_one_mixers_unpacked_rows() {
    let plan = plan_on(&raw(), &GB10, Bf16Storage::Bf12);
    let generated = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let chunk = ChunkPlan::new(&program, &program.bind(&generated).unwrap(), 16_384).unwrap();
    for stage in [Stage::MixAttention { layer: 0 }, Stage::MixMoe { layer: 47 }] {
        let r = chunk.values().range(Buffer::Output(stage, "weights")).unwrap();
        assert_eq!(r.end - r.start, 324 * R * 2);
    }
}

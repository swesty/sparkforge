//! The input stages at prefill (OpenSpec change `add-input-prefill`), host side: the plan, the
//! generated kernels and the checks before a launch.
use serde_json::{json, Value};
use sparkforge::codegen::{self, INPUT_PREFILL_KERNELS};
use sparkforge::config::ModelSpec;
use sparkforge::input_prefill::{check_embed, check_ple, EmbedChunk, Pending, PleChunk, PleWeights, Span};
use sparkforge::plan::{self, InputPrefillPlan, Plan, PlanOpts};
use sparkforge::target::{Target, GB10};

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(FLASH_NEXT).unwrap()).unwrap()
}

fn plan_on(v: &Value, target: &Target) -> Plan {
    plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), target, &PlanOpts { prefill_tokens: 16_384, ctx: 32_768, verify_rows: vec![], mtp: None })
}

fn input() -> InputPrefillPlan {
    plan_on(&raw(), &GB10).input_prefill.expect("Flash Next has an input prefill plan")
}

#[test]
fn flash_nexts_input_stages_are_planned_from_its_shapes() {
    let i = input();
    assert_eq!((i.tokens, i.hidden, i.streams, i.embed, i.taps, i.dilation), (16_384, 2560, 4, 2560, 4, 3));
    assert_eq!((i.key.n, i.key.k, i.value.n, i.value.k), (10_240, 2560, 2560, 2560));
    for t in [&i.key, &i.value] {
        assert!(t.n.is_multiple_of(t.bn) && t.k.is_multiple_of(t.bk) && t.smem_bytes <= GB10.smem_per_block_optin, "{t:?}");
    }
    // Nine rows of 10,240 BF16 values.
    assert_eq!((i.history(), i.ring_bytes()), (9, 184_320));
    // A chunk shorter than the ring moves only the rows it filled, read once and written once.
    assert_eq!([1, 8, 9, 10, 16_384].map(|t| i.commit_bytes(t)), [40_960, 327_680, 368_640, 368_640, 368_640]);
    // Whole runs for each of 4 streams x 3 residues, six blocks per SM.
    assert_eq!((i.apply_blocks, i.row_blocks), (288, 192));
    let mut small = GB10;
    small.sm_count = 5;
    assert_eq!(plan_on(&raw(), &small).input_prefill.unwrap().apply_blocks, 36, "30 blocks round up to whole runs");
}

#[test]
fn the_kernels_are_generated_with_the_plans_launches() {
    let p = plan_on(&raw(), &GB10);
    let g = codegen::generate(&p);
    let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    for name in INPUT_PREFILL_KERNELS {
        let k = g.kernels.iter().find(|k| k.entry == name).unwrap_or_else(|| panic!("{name} is not in the manifest"));
        assert_eq!(k.status, "generated", "{name}");
        assert!(codegen::kernel_body(src, name).is_some(), "{name} has a body");
        // The manifest's arguments are the kernel's, in order.
        let at = src.find(&format!("{name}(const")).unwrap();
        let signature = &src[at + name.len() + 1..at + src[at..].find(')').unwrap()];
        let names: Vec<&str> = signature.split(',').map(|a| a.rsplit([' ', '*']).next().unwrap()).collect();
        assert_eq!(names, k.args, "{name}");
    }
    assert!(p.gemm.is_empty(), "the projections' tiles stay out of the dense GEMM list");
}

#[test]
fn a_model_whose_input_stages_do_not_fit_gets_a_note_and_no_kernels() {
    let mut narrow = GB10;
    narrow.max_threads_per_block = 256;
    let p = plan_on(&raw(), &narrow);
    assert!(p.input_prefill.is_none());
    let note = p.notes.iter().find(|n| n.starts_with("no input prefill plan")).expect("a note says why");
    assert!(note.contains("the hidden width 2560 is not a multiple of 256 up to 2048"), "{note}");
    assert!(!codegen::generate(&p).kernels.iter().any(|k| INPUT_PREFILL_KERNELS.contains(&k.entry.as_str())));

    let mut quantized = raw();
    quantized["quantization_config"]["quantized_layers"].as_object_mut().unwrap()
        .insert("model.language_model.layers.1.ple.key_proj".into(), json!({"quant_algo": "MXFP8", "group_size": 32}));
    let p = plan_on(&quantized, &GB10);
    assert!(p.input_prefill.is_none());
    assert!(p.notes.iter().any(|n| n.starts_with("no input prefill plan") && n.contains("ple_key_proj is not BF16")), "{:?}", p.notes);

    let dense = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let p = plan::build(&dense, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    assert!(p.input_prefill.is_none() && !p.notes.iter().any(|n| n.contains("input prefill")));
}

/// Buffers of exactly the size a call of `t` tokens needs, 4 GiB apart.
fn operands(t: u64) -> (PleWeights, PleChunk) {
    let mut at = 0u64;
    let mut span = |bytes: u64| { at += 1 << 32; Span { ptr: at, bytes } };
    let (wide, narrow) = (10_240 * 2, 2560 * 2);
    let w = PleWeights { global_scale: span(4), key: span(10_240 * 2560 * 2), value: span(2560 * 2560 * 2), query_norm: span(40_960), key_norm: span(40_960),
        conv_norm: span(40_960), filter: span(10_240 * 4 * 2) };
    let x = PleChunk { rows: span(t * 1440), state: span(t * wide), pending: Some(Pending { block: span(t * narrow), injection: span(((t - 1) * 324 + 4) * 2), stride: 324 }),
        embedding: span(t * narrow), key: span(t * wide), value: span(t * narrow), history: span(184_320), tail: span(184_320), out: span(t * wide) };
    (w, x)
}

#[test]
fn a_ple_call_with_a_short_misaligned_or_shared_buffer_is_refused() {
    let i = input();
    for t in [1, 9, 16_384] {
        let (w, x) = operands(t);
        check_ple(&i, &w, &x, 14, t as u32).unwrap();
    }
    let (w, x) = operands(100);
    let refused = |w: &PleWeights, x: &PleChunk, start: u32, tokens: u32| format!("{:#}", check_ple(&i, w, x, start, tokens).unwrap_err());
    assert_eq!(refused(&w, &x, 0, 0), "a chunk of 0 tokens is not in 1..=16384");
    assert_eq!(refused(&w, &x, 0, 16_385), "a chunk of 16385 tokens is not in 1..=16384");
    assert_eq!(refused(&w, &x, i32::MAX as u32 - 99, 100), "100 tokens from position 2147483548 pass the last position");
    assert_eq!(refused(&w, &x, 0, 101), "the packed rows holds 144000 bytes; 101 tokens need 145440");
    let mut y = x;
    y.pending.as_mut().unwrap().injection.bytes -= 2;
    assert!(refused(&w, &y, 0, 100).starts_with("the injection holds"));
    y = x;
    y.key.ptr += 2;
    assert!(refused(&w, &y, 0, 100).contains("the keys at") && refused(&w, &y, 0, 100).contains("16-byte aligned"));
    // In place, a block would read rows that another block has already updated.
    y = x;
    y.out = y.state;
    assert_eq!(refused(&w, &y, 0, 100), "the output is written and overlaps the residual");
    y = x;
    y.pending.as_mut().unwrap().stride = 3;
    assert!(refused(&w, &y, 0, 100).contains("cannot hold 4 streams"));
}

#[test]
fn an_embedding_call_checks_the_history_up_to_the_chunks_last_position() {
    let i = input();
    let span = |k: u64, bytes: u64| Span { ptr: k << 32, bytes };
    let x = EmbedChunk { table: span(1, 1 << 30), token_ids: span(2, 400), history: span(3, 114 * 4), wide: span(4, 100 * 20_480) };
    check_embed(&i, &x, 14, 100).unwrap();
    assert_eq!(check_embed(&i, &x, 15, 100).unwrap_err().to_string(), "the token history holds 456 bytes; 100 tokens need 460");
    // An output may not start in any row of the table, not only the first.
    let inside = |bytes| Span { ptr: x.table.ptr + 5_120, bytes };
    let wide = EmbedChunk { wide: inside(x.wide.bytes), ..x };
    assert_eq!(check_embed(&i, &wide, 14, 100).unwrap_err().to_string(), "the embedded rows is written and overlaps the embedding table");
    let history = EmbedChunk { history: inside(x.history.bytes), ..x };
    assert_eq!(check_embed(&i, &history, 14, 100).unwrap_err().to_string(), "the token history is written and overlaps the embedding table");
}

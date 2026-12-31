//! QSA at prefill (OpenSpec change `add-prefill-attention`), host side: the plan, the generated
//! kernels and the checks before a launch.
use serde_json::{json, Value};
use sparkforge::codegen::{self, QSA_PREFILL_ATTENTION_MX8_KERNEL, QSA_PREFILL_KERNELS};
use sparkforge::config::ModelSpec;
use sparkforge::input_prefill::{Rows, Span};
use sparkforge::plan::{self, Plan, PlanOpts, QsaPrefillPlan};
use sparkforge::qsa_prefill::{check_append, QsaAppend, check_list, check_qsa, QsaCaches, QsaChunk, QsaWeights};
use sparkforge::target::{Target, GB10};

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(FLASH_NEXT).unwrap()).unwrap()
}

fn plan_on(v: &Value, target: &Target) -> Plan {
    plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), target, &PlanOpts { prefill_tokens: 16_384, ctx: 32_768, verify_rows: vec![], mtp: None })
}

fn qsa() -> QsaPrefillPlan {
    plan_on(&raw(), &GB10).qsa_prefill.expect("Flash Next has a QSA prefill plan")
}

#[test]
fn flash_nexts_sparse_attention_is_planned_from_its_shapes() {
    let x = qsa();
    assert_eq!((x.tokens, x.hidden, x.heads, x.kv_heads, x.head_dim, x.rotary_dim), (16_384, 2560, 24, 2, 256, 64));
    assert_eq!((x.index_heads, x.index_head_dim, x.compress_ratio, x.group_budget, x.max_groups), (4, 128, 4, 512, 65_536));
    // 24 heads of query and gate, 2 of key and value, and the index's 4 queries and one key of 128.
    assert_eq!(x.projection_width, 2 * 24 * 256 + 2 * 2 * 256 + 5 * 128);
    // 2,048 candidates and 512 winners of 8 bytes, 256 bins and 9 words, per token of 4; a count a thread.
    assert_eq!((x.select_threads, x.select_smem_bytes), (512, 4 * (2560 * 8 + 1024 + 36) + 2048));
    // 3 tiles of 32 keys and values and their entries; 2 blocks share an SM.
    assert_eq!((x.attention_threads, x.attention_smem_bytes, x.attention_blocks_per_sm), (192, 49_504, 2));
    assert!(x.select_smem_bytes <= GB10.smem_per_block_optin && x.attention_smem_bytes * 2 <= GB10.smem_per_sm);
    // A list holds every token's 512 groups and its incomplete one, in whole tiles of 8.
    assert_eq!((x.list_width(), x.positions()), (2056, 262_144));
    assert_eq!((x.blocks(1), x.blocks(4), x.blocks(5), x.blocks(16_384)), (1, 1, 2, 4096));
    assert_eq!(x.scratch(5), [("index_queries", 5 * 1024), ("rope", 5 * 128), ("list", 2 * 2056 * 4), ("counts", 8)]);
}

#[test]
fn the_kernels_are_generated_with_the_plans_launches() {
    let g = codegen::generate(&plan_on(&raw(), &GB10));
    let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    let made: Vec<&str> = g.kernels.iter().map(|k| k.entry.as_str()).filter(|k| k.starts_with("qsa_prefill")).collect();
    let names: Vec<&str> = QSA_PREFILL_KERNELS.into_iter().chain([QSA_PREFILL_ATTENTION_MX8_KERNEL]).collect();
    assert_eq!(made, names);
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
    let launch = |name: &str| { let k = g.kernels.iter().find(|k| k.entry == name).unwrap(); (k.grid, k.block) };
    assert_eq!((launch("qsa_prefill_select"), launch("qsa_prefill_attention")), (([4096, 1, 1], 512), ([4096, 2, 1], 192)));
    assert_eq!(launch(QSA_PREFILL_ATTENTION_MX8_KERNEL), launch("qsa_prefill_attention"));
}

#[test]
fn a_model_whose_attention_does_not_fit_gets_a_note_and_no_kernels() {
    let refused = |v: &Value, target: &Target, why: &str| {
        let p = plan_on(v, target);
        assert!(p.qsa_prefill.is_none());
        let note = p.notes.iter().find(|n| n.starts_with("no QSA prefill plan")).expect("a note says why");
        assert!(note.contains(why), "{note}");
        assert!(!codegen::generate(&p).kernels.iter().any(|k| k.entry.starts_with("qsa_prefill")));
    };
    let with = |key: &str, value: Value| { let mut v = raw(); v["text_config"][key] = value; v };
    refused(&with("num_key_value_heads", json!(4)), &GB10, "the attention takes gated heads of 256, 12 a K/V head, this model has 24 over 4 of 256");
    refused(&with("max_position_embeddings", json!(524_288)), &GB10, "524288 positions make 131072 groups, above 65536");
    refused(&with("max_position_embeddings", json!(8192)), &GB10, "a chunk of 16384 tokens passes the model's 8192 positions");
    let mut narrow = GB10;
    narrow.max_threads_per_block = 256;
    refused(&raw(), &narrow, "qsa_prefill_select needs 88208 B of shared memory and 512 threads");

    let dense = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let p = plan::build(&dense, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    assert!(p.qsa_prefill.is_none() && !p.notes.iter().any(|n| n.contains("QSA prefill")));
}

#[test]
fn a_chunk_as_long_as_the_models_positions_is_planned() {
    let mut v = raw();
    v["text_config"]["max_position_embeddings"] = json!(16_384);
    assert_eq!(plan_on(&v, &GB10).qsa_prefill.expect("16,384 tokens fit").positions(), 16_384);
}

#[test]
fn a_list_names_each_group_once_for_tokens_the_block_has() {
    let entry = |group: u32, mask: u32| group << 16 | mask;
    check_list(&[], 4).unwrap();
    check_list(&[entry(0, 3), entry(65_535, 2)], 2).unwrap();
    let refused = |entries: &[u32], live: u32| check_list(entries, live).unwrap_err().to_string();
    // Each token sees group 0 once, but the block reads it twice.
    assert_eq!(refused(&[entry(0, 1), entry(0, 2)], 2), "group 0 is listed twice");
    assert_eq!(refused(&[entry(7, 0)], 4), "group 7 is listed for no token");
    assert_eq!(refused(&[entry(7, 4)], 2), "group 7 has mask 0x4, the block has 2 tokens");
    assert_eq!(refused(&[entry(7, 0x11)], 4), "group 7 has mask 0x11, the block has 4 tokens");
}

/// The buffers of a chunk of `t` tokens from `start`, each of exactly the size it needs, 4 GiB apart.
fn operands(x: &QsaPrefillPlan, start: u64, t: u64) -> (QsaWeights, QsaCaches, QsaChunk) {
    let mut at = 0u64;
    let mut span = |bytes: u64| { at += 1 << 32; Span { ptr: at, bytes } };
    let end = start + t;
    let w = QsaWeights { q_norm: span(512), k_norm: span(512), index_q_norm: span(256), index_k_norm: span(256) };
    let caches = QsaCaches { raw_ring: span(4 * 256), compressed: span((end / 4).max(1) * 256), keys: span(end * 512), values: span(end * 512) };
    let [queries, rope, list, counts] = x.scratch(t as u32).map(|(_, bytes)| bytes);
    let c = QsaChunk { projection: span(t * u64::from(x.projection_width) * 2), index_queries: span(queries), rope: span(rope), list: span(list), counts: span(counts), out: Rows::Bf16(span(t * 6144 * 2)) };
    (w, caches, c)
}

#[test]
fn a_call_with_a_short_misaligned_or_shared_buffer_is_refused() {
    let x = qsa();
    for (start, t) in [(0, 1), (3, 1), (5002, 100), (0, 16_384), (262_144 - 16_384, 16_384)] {
        let (w, caches, c) = operands(&x, start, t);
        check_qsa(&x, 4, &w, &caches, &c, start as u32, t as u32).unwrap();
    }
    let (w, caches, c) = operands(&x, 8, 100);
    // The cache writes alone (the MTP prefill's blocks) need no group list and no output.
    let append = |rope: Span, tokens: u32| check_append(&x, 4, &w, &caches, &QsaAppend { projection: c.projection, index_queries: c.index_queries, rope }, 8, tokens);
    append(c.rope, 100).unwrap();
    assert_eq!(append(c.projection, 100).unwrap_err().to_string(), "the rotary table is written and overlaps the projection");
    assert!(append(c.rope, 101).unwrap_err().to_string().contains("101 tokens need"));
    let refused = |caches: &QsaCaches, c: &QsaChunk, start: u32, tokens: u32| check_qsa(&x, 4, &w, caches, c, start, tokens).unwrap_err().to_string();
    assert_eq!(refused(&caches, &c, 8, 0), "a chunk of 0 tokens is not in 1..=16384");
    assert_eq!(refused(&caches, &c, 8, 16_385), "a chunk of 16385 tokens is not in 1..=16384");
    assert_eq!(refused(&caches, &c, 262_143, 2), "2 tokens from position 262143 pass the model's 262144 positions");
    // The sum must not wrap at 32 bits.
    assert!(refused(&caches, &c, u32::MAX, 100).ends_with("pass the model's 262144 positions"));
    // A later start needs longer caches; the chunk's own buffers do not change.
    assert_eq!(refused(&caches, &c, 9, 100), "the key cache holds 55296 bytes; 100 tokens need 55808");
    let mut y = c;
    y.list.bytes -= 4;
    assert!(refused(&caches, &y, 8, 100).starts_with("the group lists holds"));
    y = c;
    let Rows::Bf16(out) = c.out else { unreachable!() };
    y.out = Rows::Bf16(Span { ptr: out.ptr + 8, ..out });
    assert!(refused(&caches, &y, 8, 100).ends_with("is not 16-byte aligned"));
    y = c;
    y.out = Rows::Bf16(y.projection);
    assert_eq!(refused(&caches, &y, 8, 100), "the output is written and overlaps the projection");
    // An MXFP8 output takes a byte a value and one a block of 32, in two buffers.
    let far = |i: u64, bytes: u64| Span { ptr: (1 << 50) + (i << 32), bytes };
    let mx8 = |values: u64, scales: u64| QsaChunk { out: Rows::Mx8([far(0, values), far(1, scales)]), ..c };
    check_qsa(&x, 4, &w, &caches, &mx8(100 * 6144, 100 * 192), 8, 100).unwrap();
    assert_eq!(refused(&caches, &mx8(100 * 6144 - 1, 100 * 192), 8, 100), "the quantized output holds 614399 bytes; 100 tokens need 614400");
    assert_eq!(refused(&caches, &mx8(100 * 6144, 100 * 192 - 1), 8, 100), "the output's scales holds 19199 bytes; 100 tokens need 19200");
    let shared = QsaCaches { values: caches.keys, ..caches };
    assert_eq!(refused(&shared, &c, 8, 100), "the key cache is written and overlaps the value cache");
    // A verify pass's wider ring (SHA-775: 4 + 8 - 1 slots) needs that many slots, and no ring is
    // shorter than a group.
    let ring = |slots: u32| check_qsa(&x, slots, &w, &caches, &c, 8, 100).unwrap_err().to_string();
    assert_eq!(ring(11), "the raw key ring holds 1024 bytes; 100 tokens need 2816");
    assert_eq!(ring(3), "a raw key ring of 3 slots holds less than a group of 4");
}

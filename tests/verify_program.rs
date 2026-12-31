//! The target's verify pass and the round's state select (OpenSpec change
//! `add-mtp-speculative-decoding`, task 4.2; designs D2 and D3): their launch lists and their
//! buffers in the decode arena, without a GPU.
use sparkforge::codegen::{self, Generated};
use sparkforge::config::ModelSpec;
use sparkforge::engine::binding::{BoundDecode, Buffer};
use sparkforge::engine::program::{DecodeProgram, Stage};
use sparkforge::plan::{self, Bf16Storage, Plan, PlanOpts};
use sparkforge::target::GB10;

mod common;

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn flash_next(mtp: Option<u32>, storage: Bf16Storage) -> Plan {
    let spec = ModelSpec::from_json(&std::fs::read_to_string(FLASH_NEXT).unwrap(), None).unwrap();
    plan::build_stored(&spec, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp }, storage).unwrap()
}

fn verify<'g>(program: &DecodeProgram<'_>, g: &'g Generated) -> BoundDecode<'g> {
    let bound = program.bind_verify(g, 5).unwrap();
    bound.require_complete().unwrap();
    bound
}

fn entries<'a>(bound: &'a BoundDecode<'_>, stage: Stage) -> Vec<&'a str> {
    bound.launches.iter().filter(|l| l.stage == stage).map(|l| l.kernel.entry.as_str()).collect()
}

/// Every width GEMV class runs once at five rows; the kernels with no width form run once per row,
/// in row order: the GDN recurrence once for all rows, each QSA layer's indexer row
/// by row, then every row's K/V append before the rows attend in one tensor-core launch
/// (`qsa_sparse_attention_rows`, SHA-1315), and each PLE row's history saved
/// after its convolution. Nothing reads or writes a plain decode buffer, under both BF16 storages.
#[test]
fn flash_next_binds_the_verify_pass_row_by_row() {
    for storage in [Bf16Storage::Auto, Bf16Storage::Checkpoint] {
        let plan = flash_next(Some(4), storage);
        let g = codegen::generate(&plan);
        let program = DecodeProgram::build(&plan, 1).unwrap();
        let bound = verify(&program, &g);
        let h = plan.model.hybrid.as_ref().unwrap();
        let (gdn, qsa) = (h.schedule.iter().position(|k| *k == sparkforge::config::LayerKind::LinearAttention).unwrap() as u32,
            h.schedule.iter().position(|k| *k == sparkforge::config::LayerKind::FullAttention).unwrap() as u32);

        assert_eq!(entries(&bound, Stage::Embed), [&["verify_row_positions"][..], &["embed_gather"; 5]].concat());
        assert_eq!(entries(&bound, Stage::Gdn { layer: gdn }),
            ["gemv_gdn_in_proj_m5", "gdn_recurrence_m5", "gemv_gdn_out_proj_m5"]);
        let per_row = ["qsa_index_prep", "qsa_index_select"].repeat(5);
        assert_eq!(entries(&bound, Stage::Qsa { layer: qsa }), [&["gemv_qsa_in_proj_m5"][..], &per_row,
            &["qsa_qk_norm_rope_kv_append"; 5], &["qsa_sparse_attention_rows", "gemv_qsa_o_proj_m5"]].concat());
        assert_eq!(entries(&bound, Stage::Ple { layer: 1 }), [&["ple_ngram_gather"; 5][..], &["gemv_ple_key_proj_m5", "gemv_ple_value_proj_m5"],
            &["ple_conv_norm_apply", "ple_history_save"].repeat(5)].concat());
        assert_eq!(entries(&bound, Stage::Moe { layer: 0 }), ["moe_router_m5", "moe_mixed_gate_up_m5", "moe_mixed_down_m5"]);
        assert_eq!(entries(&bound, Stage::MixFinal), ["hc_down_pre_m5", "gemv_hc_down_final_m5", "gemv_hc_up_m5"]);
        assert_eq!(entries(&bound, Stage::Head), ["gemv_lm_head_m5", "argmax_rows"]);
        let argmax = bound.launches.last().unwrap();
        assert_eq!(argmax.grid, [5, 1, 1]);
        assert_eq!(argmax.args[1], Buffer::Wide(Stage::Head, "argmax", 5));

        // Row 0 takes the committed token, row i > 0 draft i - 1; each row its own position slot.
        let embed: Vec<_> = bound.launches.iter().filter(|l| l.kernel.entry == "embed_gather").collect();
        assert_eq!(embed[0].args[1], Buffer::Header("token"));
        assert_eq!(embed[3].args[1], Buffer::RowView(Stage::Embed, "drafts", 5, 2 * 4));
        assert_eq!(embed[3].args[2], Buffer::RowView(Stage::Embed, "positions", 5, 3 * 16));
        assert_eq!(embed[3].args[4], Buffer::RowView(Stage::Embed, "wide", 5, 3 * 4 * 2560 * 2));

        // The width recurrence takes the layer's one state, its log and the kept rows' count; the width
        // projection writes the rows' conv windows from conv slot 1 on, reading the committed one in slot 0.
        let st = Stage::Gdn { layer: gdn };
        let rec = bound.launches.iter().find(|l| l.stage == st && l.kernel.entry == "gdn_recurrence_m5").unwrap();
        assert_eq!(rec.args[4..7], [Buffer::Layer(gdn, "gdn_state"), Buffer::Layer(gdn, "gdn_log"), Buffer::Scratch("gdn_accepted")]);
        let in_proj = bound.launches.iter().find(|l| l.stage == st).unwrap();
        assert_eq!(&in_proj.args[5..], [Buffer::Layer(gdn, "gdn_conv"), Buffer::LayerView(gdn, "gdn_conv", h.gdn.conv_state_bytes())]);

        // Row 3 of a QSA layer: its projection row, index query offset and selection.
        let st = Stage::Qsa { layer: qsa };
        let prep: Vec<_> = bound.launches.iter().filter(|l| l.stage == st && l.kernel.entry == "qsa_index_prep").collect();
        assert_eq!(prep[3].args[0], Buffer::RowView(st, "projection", 5, 3 * 27_904 + 26_624));
        assert_eq!(prep[3].args[5], Buffer::RowView(Stage::Embed, "positions", 5, 3 * 16));
        // The rows attend in one launch: 17 splits of 128 slots, both KV heads, five rows, reading the
        // rows' buffers whole at their strides, with the split partials and counters in scratch.
        let attention = bound.launches.iter().find(|l| l.stage == st && l.kernel.entry == "qsa_sparse_attention_rows").unwrap();
        assert_eq!(attention.grid, [17, 2, 5]);
        assert_eq!(&attention.args[2..4], [Buffer::Wide(st, "selected", 5), Buffer::Wide(Stage::Embed, "positions", 5)]);
        assert_eq!(&attention.args[7..], [Buffer::Scratch("qsa_attn_partials"), Buffer::Scratch("qsa_attn_counter")]);

        // PLE row 3 reads the injection logits after the 320 low-rank values of the MoE mixer's
        // row 3 (324 values a row), and saves the ring into history block 3.
        let st = Stage::Ple { layer: 1 };
        let conv: Vec<_> = bound.launches.iter().filter(|l| l.stage == st && l.kernel.entry == "ple_conv_norm_apply").collect();
        assert_eq!(conv[3].args[2], Buffer::RowView(Stage::MixMoe { layer: 0 }, "down", 5, 3 * 648 + 640));
        assert_eq!(conv[3].args[0], Buffer::RowView(Stage::MixMoe { layer: 0 }, "wide", 5, 3 * 4 * 2560 * 2));
        let saves: Vec<_> = bound.launches.iter().filter(|l| l.kernel.entry == "ple_history_save").collect();
        assert_eq!(saves[3].args, [Buffer::Layer(1, "ple_conv"), Buffer::LayerView(1, "ple_history_blocks", 3 * 184_320)]);

        // Only the width buffers, state and scratch: no plain decode output, and the header only read.
        for l in &bound.launches {
            for a in &l.args {
                assert!(!matches!(a, Buffer::Output(..) | Buffer::View(..)), "{} binds {a:?}", l.kernel.entry);
            }
        }
        let headers: Vec<_> = bound.launches.iter().filter(|l| l.args.iter().any(|a| matches!(a, Buffer::Header(_)))).map(|l| l.kernel.entry.as_str()).collect();
        assert_eq!(headers, ["verify_row_positions", "embed_gather"]);

        let select = program.bind_state_select(&g).unwrap();
        select.require_complete().unwrap();
        assert_eq!(select.launches.len(), 1);
    }
}

/// At every draft count a verify pass launches each GDN layer's width recurrence once and the
/// one-token form never, and `bind_state_fold` applies each layer's own log to its own state once.
#[test]
fn flash_next_runs_each_recurrence_once_per_pass() {
    for k in 1..=4u32 {
        let plan = flash_next(Some(k), Bf16Storage::Auto);
        let g = codegen::generate(&plan);
        let program = DecodeProgram::build(&plan, 1).unwrap();
        let gdn: Vec<u32> = program.stages.iter().filter_map(|s| match s.stage { Stage::Gdn { layer } => Some(layer), _ => None }).collect();
        assert_eq!(gdn.len(), 36);
        let bound = program.bind_verify(&g, k + 1).unwrap();
        let count = |entry: &str| bound.launches.iter().filter(|l| l.kernel.entry == entry).count();
        assert_eq!((count(&format!("gdn_recurrence_m{}", k + 1)), count("gdn_recurrence")), (36, 0), "k {k}");
        let fold = program.bind_state_fold(&g).unwrap();
        fold.require_complete().unwrap();
        let got: Vec<_> = fold.launches.iter().map(|l| (l.kernel.entry.as_str(), l.args.clone())).collect();
        let want: Vec<_> = gdn.iter().map(|&l| ("gdn_state_fold", vec![Buffer::Layer(l, "gdn_state"), Buffer::Layer(l, "gdn_log"), Buffer::Scratch("gdn_accepted")])).collect();
        assert_eq!(got, want, "k {k}");
    }
}

/// The step, the verify pass and the state select share one arena: the verify pass needs
/// rows + 1 conv history slots and k + 1 PLE history blocks, and its rows sit at the strides the width
/// kernels use. The indexer ring holds the compress ratio plus four slots, so no rejected row
/// overwrites a committed raw key; plain decode keeps four.
#[test]
fn flash_next_arena_holds_the_verify_pass() {
    let plan = flash_next(Some(4), Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let mut bound = program.bind(&g).unwrap();
    bound.extend(verify(&program, &g));
    bound.extend(program.bind_state_select(&g).unwrap());
    bound.extend(program.bind_state_fold(&g).unwrap());
    bound.require_complete().unwrap();
    let arena = program.arena(&bound, 4096, 6).unwrap();
    let bytes = |arg| {
        let range = arena.range(arg).unwrap();
        assert!(range.end <= arena.bytes());
        range.end - range.start
    };
    for launch in &bound.launches {
        for &arg in &launch.args {
            if arg.checkpoint_name().is_none() && arg != Buffer::Null {
                bytes(arg);
            }
        }
    }
    let h = plan.model.hybrid.as_ref().unwrap();
    let wide = |stage, name| Buffer::Wide(stage, name, 5);
    assert_eq!(bytes(wide(Stage::Embed, "positions")), 5 * 16);
    assert_eq!(bytes(wide(Stage::Embed, "drafts")), 5 * 4);
    assert_eq!(bytes(wide(Stage::Embed, "ple_rows")), 5 * u64::from(h.ple.embed_dim) * 9 / 16);
    assert_eq!(bytes(wide(Stage::MixFinal, "down")), 5 * 324 * 2);
    assert_eq!(bytes(wide(Stage::Head, "logits")), 5 * 248_320 * 2);
    assert_eq!(bytes(wide(Stage::Moe { layer: 7 }, "expert_activations")), 5 * 11 * 640 * 2);
    assert_eq!(bytes(Buffer::Layer(0, "gdn_state")), h.gdn.state_bytes());
    assert_eq!(bytes(Buffer::Layer(0, "gdn_log")), plan.gdn_widths[0].log_bytes);
    assert_eq!(bytes(Buffer::Layer(0, "gdn_conv")), 6 * h.gdn.conv_state_bytes());
    assert_eq!(bytes(Buffer::Layer(1, "ple_history_blocks")), 5 * 184_320);
    assert_eq!(bytes(Buffer::Layer(3, "qsa_raw_ring")), 8 * 128 * 2);
    let w5 = plan.moe_mixed_widths.iter().find(|w| w.rows == 5).unwrap();
    assert!(bytes(Buffer::Scratch("moe_down_partials")) >= w5.dn_workspace_bytes.max(16));
    assert!(bytes(Buffer::Scratch("router_logits")) >= 5 * 512 * 4);

    // One slot short: the last row's conv window has nowhere to go.
    let error = format!("{:#}", program.arena(&bound, 4096, 5).unwrap_err());
    assert!(error.contains("outside its buffer"), "{error}");

    // The select table: the kept rows' count, each GDN layer's conv window from slot j + 1, the PLE ring from block j.
    let copies = program.select_copies(&arena, 1 << 32).unwrap();
    let gdn_layers = h.schedule.iter().filter(|k| **k == sparkforge::config::LayerKind::LinearAttention).count();
    assert_eq!(copies.len(), gdn_layers + 2);
    let at = |b| arena.range(b).unwrap().start + (1 << 32);
    let (count, conv, bytes_conv) = (at(Buffer::Scratch("gdn_accepted")), at(Buffer::Layer(0, "gdn_conv")), h.gdn.conv_state_bytes());
    assert_eq!((copies[0].dst, copies[0].src, copies[0].stride, copies[0].bytes), (count, count + 16, 16, 16));
    assert_eq!((copies[1].dst, copies[1].src, copies[1].stride), (conv, conv + bytes_conv, bytes_conv));
    let ple = copies.iter().find(|c| c.bytes == 184_320).unwrap();
    assert_eq!(ple.src, arena.range(Buffer::Layer(1, "ple_history_blocks")).unwrap().start + (1 << 32));
    assert!(bytes(Buffer::Scratch("select_copies")) >= copies.len() as u64 * 32);

    // Plain decode keeps the four-slot ring and the one-slot state.
    let plain = flash_next(None, Bf16Storage::Auto);
    let g = codegen::generate(&plain);
    let program = DecodeProgram::build(&plain, 1).unwrap();
    let arena = program.arena(&program.bind(&g).unwrap(), 4096, 1).unwrap();
    let ring = arena.range(Buffer::Layer(3, "qsa_raw_ring")).unwrap();
    assert_eq!(ring.end - ring.start, 4 * 128 * 2);
    assert_eq!(codegen::qsa_ring_slots(&plain, plain.qsa_indexer.as_ref().unwrap()), 4);
}

/// A verify pass names its width and the rows of its row views; a plan without the width has none.
#[test]
fn the_verify_pass_needs_its_width() {
    let plan = flash_next(Some(4), Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let error = program.bind_verify(&g, 1).unwrap_err().to_string();
    assert!(error.contains("2..8 rows"), "{error}");
    let error = program.bind_verify(&g, 3).unwrap_err().to_string();
    assert!(error.contains("generated for 5 rows, not 3"), "{error}");
    // Width kernels with no round kernels (`--verify-rows` alone): the pass reports what it lacks.
    let spec = ModelSpec::from_json(&std::fs::read_to_string(FLASH_NEXT).unwrap(), None).unwrap();
    let rows_only = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![5], mtp: None });
    let g = codegen::generate(&rows_only);
    let program = DecodeProgram::build(&rows_only, 1).unwrap();
    let missing = program.bind_verify(&g, 5).unwrap().missing;
    assert!(missing.contains("verify_row_positions") && missing.contains("ple_history_save"), "{missing:?}");
}

/// The tiny decodable config with rows the verify pass can view at 16-byte strides: a PLE of four
/// heads of 64 (144 bytes a row: `ple_ngram_rows` needs whole 16-byte blocks) and four GDN value
/// heads (a projection row of 1,544 values, where two give 1,028). Its indexer selects 4 groups of
/// 4 (a budget of 16 positions), so a 40-token prompt selects among up to 9 groups and a wrong
/// compressed key can change which positions a query attends to.
fn tiny_verify_config() -> serde_json::Value {
    let mut config = common::decodable_tiny_config();
    config["text_config"]["ple_embed_dim"] = serde_json::json!(256);
    config["text_config"]["linear_num_value_heads"] = serde_json::json!(4);
    config["text_config"]["indexer_budget"] = serde_json::json!(16);
    config
}

/// [`tiny_verify_config`] at the shapes the prompt-chunk kernels take (`tests/prefill_chunk.rs`'s
/// model), so the speculative run can also take its prompt in chunks (task 5.5).
fn tiny_chunk_config() -> serde_json::Value {
    let mut config = tiny_verify_config();
    let text = config["text_config"].as_object_mut().unwrap();
    for (key, value) in [
        ("hidden_size", 512), ("moe_intermediate_size", 128), ("shared_expert_intermediate_size", 128),
        ("linear_key_head_dim", 128), ("linear_value_head_dim", 128), ("indexer_head_dim", 128), ("hc_lowrank", 32),
        ("vocab_size", 1024), ("eos_token_id", 0),
        ("num_attention_heads", 12), ("num_key_value_heads", 1), ("head_dim", 256), ("indexer_n_heads", 4),
        // The router GEMM needs whole 64s of experts.
        ("num_experts", 64), ("num_experts_per_tok", 8),
    ] {
        text.insert(key.into(), serde_json::json!(value));
    }
    text.get_mut("rope_parameters").unwrap()["mrope_section"] = serde_json::json!([16, 8, 8]);
    config
}

/// The tiny decodable checkpoint's plan with an MTP layer binds a complete verify pass, the plan
/// the GPU check (`verify::verify_pass`) runs.
#[test]
fn the_tiny_checkpoint_binds_the_verify_pass() {
    let config = tiny_verify_config();
    let spec = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let plan = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 64, ctx: 256, verify_rows: vec![], mtp: Some(4) });
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let mut bound = program.bind(&g).unwrap();
    bound.extend(verify(&program, &g));
    bound.extend(program.bind_state_select(&g).unwrap());
    bound.require_complete().unwrap();
    if let Err(e) = program.arena(&bound, 256, 6) { panic!("{e:#}"); }
}

/// Flash Next's round binds complete with and without index sharing, at sampling and greedy, and
/// its arena resolves with the round's six conv history slots (task 2.2; what `generate --mtp 4` admits).
#[test]
fn flash_next_binds_the_whole_round() {
    let full = flash_next(Some(4), Bf16Storage::Auto);
    let copied = full.clone().with_draft_head(&[]).unwrap();
    for (sample, share, plan) in [(false, true, &full), (false, false, &full), (true, true, &full), (false, true, &copied), (true, false, &copied)] {
        let g = codegen::generate(plan);
        let program = DecodeProgram::build(plan, 1).unwrap();
        let bound = program.bind_round(&g, sample, share).unwrap();
        assert_eq!(bound.launches.iter().any(|l| l.kernel.entry == "qsa_draft_selection"), share);
        assert_eq!(bound.launches.iter().any(|l| l.kernel.entry == "qsa_sparse_attention_shared"), share);
        // The order of design D1: catch-up, row j select, draft 1's head, drafts 2..k, verify,
        // accept, state select.
        let entries: Vec<&str> = bound.launches.iter().map(|l| l.kernel.entry.as_str()).collect();
        let count = |name: &str| entries.iter().filter(|&&e| e == name).count();
        let at = |name: &str| entries.iter().position(|&e| e == name).unwrap_or_else(|| panic!("no {name} in {entries:?}"));
        assert_eq!(entries[0], "mtp_input_norm", "{entries:?}");
        assert_eq!(count("mtp_input_norm"), 4, "the catch-up and drafts 2..4: {entries:?}");
        assert_eq!(count("qsa_draft_selection"), if share { 3 } else { 0 });
        assert_eq!(count("state_select"), 2, "{entries:?}");
        // Every draft's head and no other launch reads the 4-bit copy when the plan has one.
        let (head, other) = if plan.draft_head().is_some() { ("gemv_lm_head_draft", "gemv_lm_head") } else { ("gemv_lm_head", "gemv_lm_head_draft") };
        assert_eq!((count(head), count(other), count("gemv_lm_head_m5")), (4, 0, 1), "{entries:?}");
        assert!(at("state_select") < at(head) && at(head) < at("argmax_rows"), "{entries:?}");
        assert!(at("argmax_rows") < at("verify_row_positions"), "draft 1 before the draft positions: {entries:?}");
        let accept = if sample { "accept_sampled" } else { "accept_greedy" };
        assert_eq!(count(accept), 1);
        assert_eq!(count(if sample { "accept_greedy" } else { "accept_sampled" }), 0);
        assert_eq!(count("sample_rows_partials"), usize::from(sample));
        assert_eq!(count("ple_ngram_rows"), 1, "the verify's device PLE rows: {entries:?}");
        assert!(at(accept) < entries.len() - 1 && entries[entries.len() - 1] == "state_select", "{entries:?}");
        assert!(at("ple_ngram_rows") < at(accept));
        if let Err(e) = program.arena(&bound, 4096 + 5, 6) { panic!("{e:#}"); }
    }
}

/// Task 2.2 (spec weight-loading), on the tiny checkpoint without a GPU: speculative decode copies
/// the plain decode load's weights, every `mtp.*` tensor among them and its experts packed as the
/// target's are; only with `--mtp` does the arena hold the MTP layer's caches and widened norms,
/// `drafts + 2` conv history slots and `drafts + 1` provisional positions. A 4-bit draft head adds
/// its three buffers to the weights and its split sums and counters, if it is split, to the arena. Admission refuses before any copy,
/// naming the bytes asked for and available.
#[test]
fn speculative_memory_copies_the_same_weights_and_admits_the_round_state() {
    use sparkforge::engine::memory::DecodeMemory;
    use sparkforge::load_plan::{Piece, PleMode};
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    use std::collections::BTreeSet;
    let config = tiny_verify_config();
    let written = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&written, "layers.1.ple", common::TINY_TABLE_ROWS);
    let dir = common::write_hybrid("round_memory", &config, &ts, &common::TINY_VOCAB_SIZES);
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    let (spec, ck) = (spec_from_checkpoint(&resolved, None, None).unwrap(), Checkpoint::open_dir(&resolved).unwrap());
    let capacity = 128u32;
    let opts = |mtp: Option<u32>| PlanOpts { prefill_tokens: 64, ctx: capacity + mtp.map_or(0, |k| k + 1), verify_rows: vec![], mtp };
    let placed = |m: &DecodeMemory| -> BTreeSet<String> {
        m.weights().buffers.iter().flat_map(|b| &b.pieces).flat_map(|p| match p {
            Piece::Tensor(t) => vec![t.clone()],
            Piece::PackedFp4 { parts, .. } | Piece::Scales { parts, .. } => parts.clone(),
            Piece::Bf12Rows { tensor, .. } | Piece::Bf12Table { tensor, .. } | Piece::Bf12Escapes { tensor, .. }
            | Piece::Nvfp4Tiles { tensor, .. } | Piece::Nvfp4Scales { tensor, .. } | Piece::Nvfp4GlobalScale { tensor, .. } => vec![tensor.clone()],
        }).collect()
    };
    let kinds = |m: &DecodeMemory, name: &str| -> Vec<std::mem::Discriminant<Piece>> {
        let b = m.weights().buffers.iter().find(|b| b.name == name).unwrap_or_else(|| panic!("no buffer {name}"));
        b.pieces.iter().map(std::mem::discriminant).collect()
    };

    // Plain decode, as `generate` without `--mtp` prepares it, with the table resident as `--mtp`
    // holds it so the weight bytes compare like for like.
    let plain_plan = plan::build(&spec, &GB10, &opts(None));
    let gp = codegen::generate(&plain_plan);
    let pp = DecodeProgram::from_resolved_plan(&plain_plan).unwrap();
    let plain = DecodeMemory::prepare(&pp, &pp.bind(&gp).unwrap(), &ck, PleMode::Resident, capacity, 1, None).unwrap();
    let mtp_tensors: BTreeSet<String> = ck.tensors.keys().filter(|t| t.starts_with("mtp.")).cloned().collect();
    assert!(mtp_tensors.len() > 20, "{mtp_tensors:?}");
    assert!(mtp_tensors.is_subset(&placed(&plain)), "plain decode leaves out {:?}", mtp_tensors.difference(&placed(&plain)).collect::<Vec<_>>());
    let gdn = pp.stages.iter().find_map(|s| match s.stage { Stage::Gdn { layer } => Some(layer), _ => None }).unwrap();
    let qsa = pp.stages.iter().find_map(|s| match s.stage { Stage::Qsa { layer } => Some(layer), _ => None }).unwrap();
    let len = |m: &DecodeMemory, b: Buffer| m.arena().range(b).map(|r| r.end - r.start);
    let mtp_layer = pp.mtp_layer();

    for (drafts, share) in [(4, true), (4, false), (1, true)] {
        let round_plan = plan::build(&spec, &GB10, &opts(Some(drafts)));
        let gr = codegen::generate(&round_plan);
        let pr = DecodeProgram::from_resolved_plan(&round_plan).unwrap();
        assert_eq!(pr.mtp_layer(), mtp_layer);
        let bound = pr.bind_speculation(&gr, false, share).unwrap();
        let shared = bound.launches.iter().any(|l| l.kernel.entry == "qsa_draft_selection");
        assert_eq!(shared, share && drafts > 1, "drafts {drafts}, sharing {share}");
        let round = DecodeMemory::prepare_round(&pr, &bound, &ck, capacity).unwrap();
        let case = format!("--mtp {drafts}, sharing {share}");

        // The same weights: equal bytes, the same tensors, the MTP experts packed as the target's.
        assert_eq!(round.weights().bytes, plain.weights().bytes, "{case}");
        assert_eq!(placed(&round), placed(&plain), "{case}");
        assert_eq!((round.weights().mode, round.weights().on_disk_bytes), (PleMode::Resident, 0), "{case}");
        for buffer in ["gate_up.weight", "gate_up.scale", "down.weight", "down.scale"] {
            assert_eq!(kinds(&round, &format!("mtp.layers.0.mlp.experts.{buffer}")), kinds(&round, &format!("layers.0.mlp.experts.{buffer}")), "{case} {buffer}");
        }

        // The extra state, only with --mtp.
        let room = u64::from(capacity + drafts + 1);
        let per_position = len(&plain, Buffer::Layer(qsa, "qsa_k")).unwrap() / u64::from(capacity);
        for name in ["qsa_k", "qsa_v"] {
            assert_eq!(len(&round, Buffer::Layer(qsa, name)).unwrap(), room * per_position, "{case} {name}");
            assert_eq!(len(&round, Buffer::Layer(mtp_layer, name)).unwrap(), room * per_position, "{case} MTP {name}");
        }
        for name in ["qsa_raw_ring", "qsa_compressed_keys", "attn_hc_norm", "mlp_hc_norm", "final_hc_norm"] {
            assert!(len(&round, Buffer::Layer(mtp_layer, name)).is_ok(), "{case}: no MTP {name}");
        }
        for (name, slots) in [("gdn_state", 1), ("gdn_conv", drafts + 2)] {
            assert_eq!(len(&round, Buffer::Layer(gdn, name)).unwrap(), u64::from(slots) * len(&plain, Buffer::Layer(gdn, name)).unwrap(), "{case} {name}");
        }
        assert_eq!(len(&round, Buffer::Scratch("token_history")).unwrap(), room * 4, "{case}");
        assert!(round.total_bytes() > plain.total_bytes(), "{case}");

        // The 4-bit draft head: every buffer of the load without it and its own three. This model's is
        // split, so the arena also holds its sums and counters, each rounded up to the alignment.
        let copied_plan = round_plan.clone().with_draft_head(&[]).unwrap();
        let gc = codegen::generate(&copied_plan);
        let pc = DecodeProgram::from_resolved_plan(&copied_plan).unwrap();
        let copied = DecodeMemory::prepare_round(&pc, &pc.bind_speculation(&gc, false, share).unwrap(), &ck, capacity).unwrap();
        let sizes = |m: &DecodeMemory| -> std::collections::BTreeMap<String, u64> { m.weights().buffers.iter().map(|b| (b.name.clone(), b.bytes)).collect() };
        let mut want = sizes(&round);
        let elems = u64::from(spec.vocab) * u64::from(spec.hidden);
        want.extend([("lm_head.weight.nvfp4".into(), elems / 2), ("lm_head.weight.nvfp4_scale".into(), elems / 16), ("lm_head.weight.nvfp4_gscale".into(), 4)]);
        assert_eq!(sizes(&copied), want, "{case}");
        assert_eq!(copied.weights().bytes, round.weights().bytes + elems / 2 + elems / 16 + 4, "{case}");
        let fp4 = copied_plan.draft_head().unwrap().fp4.as_ref().unwrap();
        assert!(fp4.splits > 1);
        let scratch = |name| len(&copied, Buffer::Scratch(name)).unwrap();
        assert_eq!((scratch("lm_head_draft_partials"), scratch("lm_head_draft_counters")), (fp4.workspace_bytes, fp4.counter_bytes.max(16)), "{case}");
        let grown = copied.arena().bytes() - round.arena().bytes();
        assert!((fp4.workspace_bytes + fp4.counter_bytes..fp4.workspace_bytes + fp4.counter_bytes + 1024).contains(&grown), "{case}: the arena grew by {grown}");
        assert!(copied.total_bytes() >= round.total_bytes() + grown + elems / 2 + elems / 16 + 4, "{case}: admission leaves the copy out");
    }
    for name in ["qsa_k", "attn_hc_norm", "qsa_compressed_keys"] {
        assert!(len(&plain, Buffer::Layer(mtp_layer, name)).is_err(), "plain decode holds MTP {name}");
    }

    // Admission refuses before any copy and names the bytes asked for and available.
    let round_plan = plan::build(&spec, &GB10, &opts(Some(4)));
    let gr = codegen::generate(&round_plan);
    let pr = DecodeProgram::from_resolved_plan(&round_plan).unwrap();
    let round = DecodeMemory::prepare_round(&pr, &pr.bind_speculation(&gr, false, true).unwrap(), &ck, capacity).unwrap();
    let lock = common::dir("round_admission").join("admission.lock");
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let short = round.total_bytes();
    let e = round.admit_in(&lock, || Some(short)).map(drop).unwrap_err().to_string();
    assert!(e.starts_with(&format!("refusing to copy {:.2} GiB: MemAvailable is {:.2} GiB and 4 GiB must stay free", gib(round.total_bytes()), gib(short))), "{e}");
    drop(round.admit_in(&lock, || Some(round.total_bytes() + (4 << 30))).unwrap());
    // With the prompt in chunks (task 5.5), the total adds the chunk's buffers and the MTP prefill's
    // final streams: the prompt's rows, the chunk's injections at YS and
    // eight normalized rows.
    {
        use sparkforge::engine::{chunk::StreamsOut, memory::row_table_bytes, prefill::ChunkPlan};
        let config = tiny_chunk_config();
        let written = ModelSpec::from_json(&config.to_string(), None).unwrap();
        let ts = common::hybrid_tensors(&written, "layers.1.ple", common::TINY_TABLE_ROWS);
        let dir = common::write_hybrid("round_memory_chunks", &config, &ts, &common::TINY_VOCAB_SIZES);
        let resolved = resolve_checkpoint_dir(&dir).unwrap();
        let (spec, ck) = (spec_from_checkpoint(&resolved, None, None).unwrap(), Checkpoint::open_dir(&resolved).unwrap());
        let round_plan = plan::build(&spec, &GB10, &opts(Some(4)));
        let gr = codegen::generate(&round_plan);
        let pr = DecodeProgram::from_resolved_plan(&round_plan).unwrap();
        let round = DecodeMemory::prepare_round(&pr, &pr.bind_speculation(&gr, false, true).unwrap(), &ck, capacity).unwrap();
        let step = pr.bind_with_sampling(&gr, false).unwrap();
        let prompt = 100u32;
        let chunk = ChunkPlan::new(&pr, &step, prompt).unwrap();
        let row = u64::from(round_plan.model.hybrid.as_ref().unwrap().hc.streams) * u64::from(round_plan.model.hidden) * 2;
        let ys = u64::from(codegen::hc_down_stride(&round_plan)) * 2;
        assert_eq!(StreamsOut::sizes(&pr, &chunk, prompt).unwrap(), [100 * row, u64::from(chunk.tokens()) * ys, 8 * row]);
        // No host gather for the chunks: they copy their PLE rows from the resident table, whose
        // lookup tables admission counts (SHA-1458, codex-review fp:001efdfb5733 on #259).
        let tables = row_table_bytes(&pr, &round.weights().ple_table).unwrap();
        let heads = round.weights().ple_table.heads.len() as u64;
        let shards = round.weights().ple_table.shards.len() as u64;
        assert_eq!(tables, (u64::from(round_plan.model.hybrid.as_ref().unwrap().ple.ngram_size) + 2 * heads + 2 * shards) * 8);
        let extra = chunk.bytes().unwrap() + StreamsOut::bytes(&pr, &chunk, prompt).unwrap() + tables;
        let chunked = DecodeMemory::prepare_round_chunked(&pr, &pr.bind_speculation(&gr, false, true).unwrap(), &ck, capacity, chunk, prompt).unwrap();
        assert_eq!(chunked.total_bytes(), round.total_bytes() + extra);
        assert_eq!((chunked.weights().bytes, chunked.arena().bytes()), (round.weights().bytes, round.arena().bytes()));
        assert_eq!(chunked.chunk().map(|c| c.tokens()), Some(64));
    }
    // Provisional room past max_position_embeddings is refused.
    let e = DecodeMemory::prepare_round(&pr, &pr.bind_speculation(&gr, false, true).unwrap(), &ck, spec.max_pos - 4).map(drop).unwrap_err().to_string();
    assert!(e.ends_with(&format!("and 5 provisional ones exceed max_position_embeddings {}", spec.max_pos)), "{e}");
    std::fs::remove_dir_all(lock.parent().unwrap()).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A small xorshift generator for the fixture's weights.
#[cfg(feature = "cuda")]
struct Rng(u64);

#[cfg(feature = "cuda")]
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A BF16 of random sign, exponent -8..=-2 and mantissa: magnitudes 2^-8 to just under 2^-1,
    /// seven exponents, so the 12-bit storage packs every matrix with no escape.
    fn bf16(&mut self) -> u16 {
        let r = self.next();
        ((r & 1) << 15 | (127 - 8 + (r >> 1) % 7) << 7 | (r >> 8) & 0x7f) as u16
    }

    /// An E4M3 of random sign, exponent 1..=8 (2^-6 up to 3.75) and mantissa: never NaN.
    fn e4m3(&mut self) -> u8 {
        let r = self.next();
        ((r & 1) << 7 | (1 + (r >> 1) % 8) << 3 | (r >> 8) & 7) as u8
    }
}

/// The tiny verify checkpoint with every tensor replaced by bounded random values: BF16 weights
/// below 1/2, MXFP8 codes scaled by 2^-6, NVFP4 codes with block scales 1/4..1 and a global scale
/// of 1/64, F32 norms below 1/4, and the PLE table's integer metadata as written.
#[cfg(feature = "cuda")]
fn random_checkpoint(name: &str) -> std::path::PathBuf {
    random_checkpoint_of(name, tiny_verify_config())
}

/// [`random_checkpoint`] of `config`.
#[cfg(feature = "cuda")]
fn random_checkpoint_of(name: &str, config: serde_json::Value) -> std::path::PathBuf {
    let spec = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&spec, "layers.1.ple", common::TINY_TABLE_ROWS);
    let dir = common::write_hybrid(name, &config, &ts, &common::TINY_VOCAB_SIZES);
    let file = dir.join("model.safetensors");
    let mut bytes = std::fs::read(&file).unwrap();
    let header_end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end]).unwrap();
    let mut rng = Rng(0x5eed_7750_0000_0001);
    for (name, dtype, _) in &ts {
        let offsets = &header[name]["data_offsets"];
        let start = header_end + offsets[0].as_u64().unwrap() as usize;
        let end = header_end + offsets[1].as_u64().unwrap() as usize;
        let values = &mut bytes[start..end];
        match *dtype {
            "BF16" => values.as_chunks_mut::<2>().0.iter_mut().for_each(|v| *v = rng.bf16().to_le_bytes()),
            "F32" if name.ends_with(".input_scale") || name.ends_with("ngram_embedding.weight_scale_2") => {
                values.copy_from_slice(&1.0f32.to_le_bytes())
            }
            "F32" if name.ends_with(".weight_scale_2") => values.copy_from_slice(&(1.0f32 / 64.0).to_le_bytes()),
            "F32" => values.as_chunks_mut::<4>().0.iter_mut()
                .for_each(|v| *v = ((rng.next() % 1024) as f32 / 4096.0 - 0.125).to_le_bytes()),
            // NVFP4 block scales 1/4..1 (E4M3 0x28..=0x38).
            "F8_E4M3" if name.ends_with(".weight_scale") => values.iter_mut().for_each(|v| *v = 0x28 + (rng.next() % 17) as u8),
            "F8_E4M3" => values.iter_mut().for_each(|v| *v = rng.e4m3()),
            // MXFP8 block scales (E8M0 2^-6); every other U8 is packed FP4 codes.
            "U8" if name.ends_with(".weight_scale") => values.fill(121),
            "U8" => values.iter_mut().for_each(|v| *v = rng.next() as u8),
            _ => {}
        }
    }
    std::fs::write(&file, bytes).unwrap();
    dir
}

/// On a GB10, the verify pass and state select of the tiny checkpoint with random weights against
/// plain decode (`verify::verify_pass`): every accepted row's logits, and for every accepted count the
/// state after the select and the fold, plain steps after it, and a second pass straight after the
/// select, all bit for bit; the check also proves it sees a missing rollback and a lost count.
#[cfg(feature = "cuda")]
#[test]
fn the_verify_pass_matches_plain_decode_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_VERIFY_PASS").is_none() {
        return;
    }
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    let dir = random_checkpoint("verify_pass");
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    let spec = spec_from_checkpoint(&resolved, None, None).unwrap();
    let ck = Checkpoint::open_dir(&resolved).unwrap();
    let plan = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 64, ctx: 256, verify_rows: vec![], mtp: Some(4) });
    let g = codegen::generate(&plan);
    let e = sparkforge::runtime::Engine::load(&g, "/usr/local/cuda/include").unwrap();
    // 40 tokens: the pass at 28 (a multiple of the compress ratio 4), steps after it to 36, second
    // passes up to 37.
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % spec.vocab).collect();
    let rows = sparkforge::verify::verify_pass(&plan, &g, &e, &ck, &prompt).unwrap();
    for r in &rows {
        println!("{:<12} {} {}", r.kernel, r.case, r.err);
    }
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.err == 0.0), "{:#?}", rows.iter().map(|r| &r.case).collect::<Vec<_>>());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// On a GB10, index sharing across drafts (design D6) on the tiny checkpoint with random weights
/// (`verify::shared_drafts`): the catch-up over the prompt, then drafts 2..k for every accepted
/// count with `qsa_draft_selection` in place of the indexer. Each list equals the host model, no
/// indexer state changes, attention matches the f64 reference, and the plain drafts replayed over the
/// last sequence from the same state select differently (the tiny indexer keeps 4 of the prompt's
/// groups), completing a compression group on the way.
#[cfg(feature = "cuda")]
#[test]
fn shared_drafts_reuse_the_catch_ups_selection_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_SHARED_DRAFTS").is_none() {
        return;
    }
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    let dir = random_checkpoint("shared_drafts");
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    let spec = spec_from_checkpoint(&resolved, None, None).unwrap();
    let ck = Checkpoint::open_dir(&resolved).unwrap();
    let plan = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 64, ctx: 256, verify_rows: vec![], mtp: Some(4) });
    let g = codegen::generate(&plan);
    let e = sparkforge::runtime::Engine::load(&g, "/usr/local/cuda/include").unwrap();
    // 45 tokens: the catch-up anchors 40..44, the last sequence at 45..47, where the plain control
    // completes compression group 44..47 from ring entries only its own drafts wrote.
    let prompt: Vec<u32> = (0..45u32).map(|i| (i * 37 + 11) % spec.vocab).collect();
    let rows = sparkforge::verify::shared_drafts(&plan, &g, &e, &ck, &prompt).unwrap();
    for r in &rows {
        println!("{:<18} {} {}", r.kernel, r.case, r.err);
    }
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.err < sparkforge::verify::TOL), "{:#?}", rows.iter().map(|r| &r.case).collect::<Vec<_>>());
    assert!(rows[2].case.contains("differs"), "the control could not tell sharing from not sharing: {}", rows[2].case);
    assert!(rows[2].case.contains("a compression group completes"), "{}", rows[2].case);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Task 5.1 on a GB10, the tiny checkpoint with random weights (`verify::round_graph`): the speculative
/// round captured as one graph and the same launches run plainly from the same arena leave the whole
/// arena bit for bit equal (result ring, header, j, committed state), greedy with index sharing and
/// sampled without it, and again from the same state with j forced to another value; once more at
/// k = 1.
#[cfg(feature = "cuda")]
#[test]
fn the_captured_round_matches_plain_launches_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_ROUND_GRAPH").is_none() {
        return;
    }
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    let dir = random_checkpoint("round_graph");
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    let spec = spec_from_checkpoint(&resolved, None, None).unwrap();
    let ck = Checkpoint::open_dir(&resolved).unwrap();
    let plan = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 64, ctx: 256, verify_rows: vec![], mtp: Some(4) });
    let g = codegen::generate(&plan);
    let e = sparkforge::runtime::Engine::load(&g, "/usr/local/cuda/include").unwrap();
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % spec.vocab).collect();
    let mut rows = vec![];
    for (sample, share) in [(false, true), (true, false)] {
        rows.extend(sparkforge::verify::round_graph(&plan, &g, &e, &ck, &prompt, sample, share).unwrap());
    }
    drop(e);
    // One draft (k = 1): the forced j must still differ from the warm-up's, so it is k, not k - 1.
    let plan1 = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 64, ctx: 256, verify_rows: vec![], mtp: Some(1) });
    let g1 = codegen::generate(&plan1);
    let e1 = sparkforge::runtime::Engine::load(&g1, "/usr/local/cuda/include").unwrap();
    rows.extend(sparkforge::verify::round_graph(&plan1, &g1, &e1, &ck, &prompt, false, true).unwrap());
    drop(e1);
    // Drafts scored with the 4-bit copy of lm_head.
    let plan4 = plan.clone().with_draft_head(&[]).unwrap();
    let g4 = codegen::generate(&plan4);
    let e4 = sparkforge::runtime::Engine::load(&g4, "/usr/local/cuda/include").unwrap();
    let copied = sparkforge::verify::round_graph(&plan4, &g4, &e4, &ck, &prompt, false, true).unwrap();
    assert!(!copied.is_empty() && copied.iter().all(|r| r.err == 0.0), "{:#?}", copied.iter().map(|r| (&r.case, r.err)).collect::<Vec<_>>());
    assert!(rows.last().unwrap().case.starts_with("k 1,"), "{}", rows.last().unwrap().case);
    for r in &rows {
        println!("{:<16} {} {}", r.kernel, r.case, r.err);
    }
    assert!(rows.iter().all(|r| r.err == 0.0), "{:#?}", rows.iter().map(|r| &r.case).collect::<Vec<_>>());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Task 5.2 on a GB10, the tiny checkpoint with random weights (`verify::mtp_prefill`): the MTP
/// prefill in groups of 8 and a one-row tail leaves the MTP layer's caches with the bytes of
/// per-token MTP passes, writes exactly positions 0..P - 2, and the first round from it (B = P - 1,
/// j = 0) gives the same result; skipping a group changes the caches.
#[cfg(feature = "cuda")]
#[test]
fn the_mtp_prefill_matches_per_token_passes_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_MTP_PREFILL").is_none() {
        return;
    }
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    let dir = random_checkpoint("mtp_prefill");
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    let spec = spec_from_checkpoint(&resolved, None, None).unwrap();
    let ck = Checkpoint::open_dir(&resolved).unwrap();
    let plan = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 64, ctx: 256, verify_rows: vec![], mtp: Some(4) });
    let g = codegen::generate(&plan);
    let e = sparkforge::runtime::Engine::load(&g, "/usr/local/cuda/include").unwrap();
    // 40 tokens: MTP positions 0..38, four groups of 8 and a tail of 7.
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % spec.vocab).collect();
    let rows = sparkforge::verify::mtp_prefill(&plan, &g, &e, &ck, &prompt).unwrap();
    for r in &rows {
        println!("{:<12} {} {}", r.kernel, r.case, r.err);
    }
    assert!(rows.iter().all(|r| r.err == 0.0), "{:#?}", rows.iter().map(|r| &r.case).collect::<Vec<_>>());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Task 5.3 on a GB10, the tiny checkpoint with random weights (`verify::speculate`): a whole
/// speculative run as `generate --mtp` runs it, its drafts scored with the full head and then with
/// the 4-bit copy, gives plain decode's greedy output with index sharing on and off, stops through a stop token, and repeats its sampled output for a seed.
#[cfg(feature = "cuda")]
#[test]
fn a_speculative_run_matches_plain_decode_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_SPECULATE").is_none() {
        return;
    }
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    let dir = random_checkpoint_of("speculate", tiny_chunk_config());
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    let spec = spec_from_checkpoint(&resolved, None, None).unwrap();
    let ck = Checkpoint::open_dir(&resolved).unwrap();
    let full = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 64, ctx: 256, verify_rows: vec![], mtp: Some(4) });
    let copied = full.clone().with_draft_head(&[]).unwrap();
    for plan in [full, copied] {
        let g = codegen::generate(&plan);
        let e = sparkforge::runtime::Engine::load(&g, "/usr/local/cuda/include").unwrap();
        // Prompt chunks are captured graphs: the engine's own stream, and no cudarc events inside them.
        unsafe { e.ctx().disable_event_tracking() };
        let e = e.on_new_stream().unwrap();
        let empty = sparkforge::verify::speculate(&plan, &g, &e, &ck, &[]).unwrap_err().to_string();
        assert!(empty.contains("needs a prompt"), "{empty}");
        let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % spec.vocab).collect();
        let rows = sparkforge::verify::speculate(&plan, &g, &e, &ck, &prompt).unwrap();
        for r in &rows {
            println!("{:<14} {} {} {}", r.kernel, r.case, r.err, if r.skipped { "(skipped)" } else { "" });
        }
        // Four token-by-token runs, then the prompt chunks' final streams and greedy run.
        assert_eq!(rows.len(), 6);
        assert!(rows.iter().all(|r| !r.skipped), "the tiny checkpoint's prompt runs in chunks");
        assert!(rows.iter().all(|r| r.err == 0.0), "{:#?}", rows.iter().map(|r| &r.case).collect::<Vec<_>>());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// On a GB10, `generate --repeatable` on the tiny checkpoint with random weights. With the experts' rows added in a fixed
/// order, every speculative run of one chunked prompt leaves the same bits in the whole decode arena; the default
/// order is run beside it and only reported. Then the command itself, plain, speculative and sampled: three
/// processes each give the same ids.
#[cfg(feature = "cuda")]
#[test]
fn a_repeatable_run_leaves_the_same_bits_on_gb10() {
    if std::env::var_os("SPARKFORGE_TEST_SPECULATE").is_none() {
        return;
    }
    use sparkforge::engine::{memory::DecodeMemory, prefill::ChunkPlan, speculate};
    use sparkforge::moe_prefill::Combine;
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    const STEPS: usize = 24;
    const RUNS: usize = 5;
    let dir = random_checkpoint_of("repeatable", tiny_chunk_config());
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    let spec = spec_from_checkpoint(&resolved, None, None).unwrap();
    let ck = Checkpoint::open_dir(&resolved).unwrap();
    // Two whole chunks and a short one.
    let prompt: Vec<u32> = (0..133u32).map(|i| (i * 37 + 11) % spec.vocab).collect();
    let plan = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 64, ctx: 256, verify_rows: vec![], mtp: Some(4) });
    let g = codegen::generate(&plan);
    {
        let e = sparkforge::runtime::Engine::load(&g, "/usr/local/cuda/include").unwrap();
        // SAFETY: everything below runs on the engine's one new stream.
        unsafe { e.ctx().disable_event_tracking() };
        let e = e.on_new_stream().unwrap();
        let program = DecodeProgram::from_resolved_plan(&plan).unwrap();
        let step = program.bind_with_sampling(&g, false).unwrap();
        let all = program.bind_speculation(&g, false, true).unwrap();
        let (tokens, capacity) = (prompt.len() as u32, (prompt.len() + STEPS - 1) as u32);
        for mode in [Combine::Atomic, Combine::Ordered] {
            let chunk = ChunkPlan::new(&program, &step, tokens).unwrap().with_combine(&program, mode).unwrap();
            let memory = DecodeMemory::prepare_round_chunked(&program, &all, &ck, capacity, chunk, tokens).unwrap();
            let device = memory.allocate(e.stream(), &ck, &memory.admit().unwrap()).unwrap();
            let mut differ = vec![];
            // SAFETY: the plan, source, engine and memory belong together, and the graph has the memory to itself.
            unsafe {
                let (mut graph, programs) = speculate::capture(&e, e.stream().clone(), &program, &g, &memory, device, false, true, true).unwrap();
                let mut run = || {
                    let mut chunked = speculate::Chunked { engine: &e, generated: &g, step: &step, admission: None };
                    let run = speculate::run(&mut graph, programs, &program, &memory, &ck, &prompt, STEPS, None, &[], Some(&mut chunked)).unwrap();
                    assert_eq!(run.outcome.tokens.len(), STEPS - 1);
                    (run.first, run.outcome.tokens, graph.read_arena().unwrap())
                };
                let first = run();
                for i in 1..RUNS {
                    let again = run();
                    if again != first {
                        let bytes = again.2.iter().zip(&first.2).filter(|(a, b)| a != b).count();
                        differ.push(format!("run {i}: {bytes} bytes, {} ids", if (again.0, &again.1) == (first.0, &first.1) { "same" } else { "other" }));
                    }
                }
            }
            println!("{mode:?}: {} of {} runs left another arena: {differ:?}", differ.len(), RUNS - 1);
            assert!(mode == Combine::Atomic || differ.is_empty(), "a fixed order left other bits: {differ:?}");
        }
    }
    let run = |options: &[&str]| std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).arg("generate").arg(&dir)
        .args(["--tokens", &prompt.iter().map(u32::to_string).collect::<Vec<_>>().join(","), "--steps", "24", "--repeatable"]).args(options).output().unwrap();
    for options in [&[][..], &["--mtp", "4"], &["--temperature", "0.7", "--seed", "7"]] {
        let ids: Vec<String> = (0..3).map(|_| {
            let out = run(options);
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "{options:?}: {text}\n{}", String::from_utf8_lossy(&out.stderr));
            text.lines().find(|l| l.starts_with("output ids: ")).unwrap_or_else(|| panic!("{options:?}: no ids in {text}")).to_string()
        }).collect();
        println!("{options:?}: {}", ids[0]);
        assert!(ids.iter().all(|i| *i == ids[0]), "{options:?}: {ids:#?}");
    }
    // Where it would change nothing, it is refused.
    for (options, names) in [(&["--token-by-token"][..], "--token-by-token"), (&["--serve-steps"], "--serve-steps")] {
        let out = run(options);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains("cannot be used with") && err.contains(names), "{options:?}: {err}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

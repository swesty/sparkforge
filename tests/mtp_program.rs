//! The MTP layer's program (OpenSpec change `add-mtp-speculative-decoding`, task 4.1; designs D1,
//! D2, D9 to D11): its launch lists for a draft and for the catch-up, their buffers in the decode
//! arena, and the weights they bind in the decode load, without a GPU.
use sparkforge::codegen::{self, Generated};
use sparkforge::config::ModelSpec;
use sparkforge::engine::binding::{BoundDecode, Buffer};
use sparkforge::engine::program::{DecodeProgram, MtpPart, Stage};
use sparkforge::plan::{self, Bf16Storage, Plan, PlanOpts};
use sparkforge::target::GB10;

mod common;

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn flash_next(mtp: u32, storage: Bf16Storage) -> Plan {
    let spec = ModelSpec::from_json(&std::fs::read_to_string(FLASH_NEXT).unwrap(), None).unwrap();
    plan::build_stored(&spec, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: Some(mtp) }, storage).unwrap()
}

fn entries<'a>(bound: &'a BoundDecode<'_>, part: MtpPart, rows: u32) -> Vec<&'a str> {
    bound.launches.iter().filter(|l| l.stage == Stage::Mtp { part, rows }).map(|l| l.kernel.entry.as_str()).collect()
}

fn bind<'g>(program: &DecodeProgram<'_>, g: &'g Generated, rows: u32) -> BoundDecode<'g> {
    let bound = program.bind_mtp(g, rows).unwrap();
    bound.require_complete().unwrap();
    bound
}

/// With the 4-bit copy of `lm_head` planned, a draft and draft 1's own head score with it, reading
/// its three buffers and no scratch. The step, the catch-up, the verify pass and the MTP prefill,
/// which scores no token, bind what they bind without it, under both BF16 storages.
#[test]
fn drafts_score_with_the_4_bit_copy_when_the_plan_has_one() {
    for storage in [Bf16Storage::Auto, Bf16Storage::Checkpoint] {
        let full = flash_next(4, storage);
        let copied = full.clone().with_draft_head(&[]).unwrap();
        let (gf, gc) = (codegen::generate(&full), codegen::generate(&copied));
        let (pf, pc) = (DecodeProgram::build(&full, 1).unwrap(), DecodeProgram::build(&copied, 1).unwrap());
        let st = Stage::Mtp { part: MtpPart::Head, rows: 1 };
        let token = Buffer::Output(st, "token");
        for draft in [bind(&pc, &gc, 1), pc.bind_mtp_head(&gc, token).unwrap()] {
            assert!(draft.missing.is_empty(), "{:?}", draft.missing);
            assert_eq!(entries(&draft, MtpPart::Head, 1), ["gemv_lm_head_draft", "argmax_rows"]);
            let head = draft.launches.iter().find(|l| l.kernel.entry == "gemv_lm_head_draft").unwrap();
            assert_eq!(head.args, [
                Buffer::Packed(st, "lm_head.weight.nvfp4"), Buffer::Packed(st, "lm_head.weight.nvfp4_scale"),
                Buffer::Packed(st, "lm_head.weight.nvfp4_gscale"), Buffer::Null,
                Buffer::Output(Stage::Mtp { part: MtpPart::MixFinal, rows: 1 }, "mixed"), Buffer::Output(st, "logits"),
                Buffer::Null, Buffer::Null,
            ]);
            assert!(head.pdl, "the kernel waits for the mixer that writes its activations");
        }
        // Every launch as (stage, kernel, arguments, grid).
        let list = |b: &BoundDecode<'_>| -> Vec<String> {
            b.launches.iter().map(|l| format!("{:?} {} {:?} {:?} {}", l.stage, l.kernel.entry, l.args, l.grid, l.pdl)).collect()
        };
        assert_eq!(list(&pc.bind(&gc).unwrap()), list(&pf.bind(&gf).unwrap()), "the step");
        assert_eq!(list(&bind(&pc, &gc, 5)), list(&bind(&pf, &gf, 5)), "the catch-up");
        assert_eq!(list(&pc.bind_verify(&gc, 5).unwrap()), list(&pf.bind_verify(&gf, 5).unwrap()), "the verify pass");
        let (prefill, full_prefill) = (pc.bind_mtp_prefill(&gc).unwrap(), pf.bind_mtp_prefill(&gf).unwrap());
        for (c, f) in prefill.iter().zip(&full_prefill) {
            assert_eq!(list(c), list(f), "the MTP prefill");
            assert!(!c.launches.iter().any(|l| l.kernel.entry.starts_with("gemv_lm_head")), "the MTP prefill scores no token");
        }
    }
}

/// A draft runs every MTP kernel at M = 1 and ends in the target's head and one argmax; the
/// catch-up runs the width variants at drafts + 1 rows, fc_hidden over its 20 stream vectors as
/// 8 + 8 + 4, and the sparse-attention kernels once per row: indexer prep and select row by row,
/// then every row's append, then every row's attention. Under both BF16 storages.
#[test]
fn flash_next_binds_a_draft_and_the_catch_up() {
    for storage in [Bf16Storage::Auto, Bf16Storage::Checkpoint] {
        let plan = flash_next(4, storage);
        let g = codegen::generate(&plan);
        let program = DecodeProgram::build(&plan, 1).unwrap();
        let draft = bind(&program, &g, 1);
        assert_eq!(entries(&draft, MtpPart::Input, 1), ["mtp_input_norm", "gemv_mtp_fc_embedding", "gemv_mtp_fc_hidden_m4", "mtp_input_add"]);
        assert_eq!(entries(&draft, MtpPart::MixAttention, 1), ["gemv_mtp_hc_down_inject", "gemv_mtp_hc_up"]);
        assert_eq!(entries(&bind(&program, &g, 5), MtpPart::MixAttention, 5), ["hc_down_pre_m5", "gemv_mtp_hc_down_inject_m5", "gemv_mtp_hc_up_m5"],
            "a width down is the shared pre-pass, then its rows");
        assert_eq!(entries(&draft, MtpPart::Qsa, 1), ["gemv_mtp_qsa_in_proj", "qsa_index_prep", "qsa_index_select",
            "qsa_qk_norm_rope_kv_append", "qsa_sparse_attention", "gemv_mtp_qsa_o_proj"]);
        assert_eq!(entries(&draft, MtpPart::Moe, 1), ["moe_router", "mtp_moe_mixed_gate_up", "mtp_moe_mixed_down"]);
        assert_eq!(entries(&draft, MtpPart::MixFinal, 1), ["gemv_mtp_hc_down_final", "gemv_mtp_hc_up"]);
        assert_eq!(entries(&draft, MtpPart::Head, 1), ["gemv_lm_head", "argmax_rows"]);
        let argmax = draft.launches.last().unwrap();
        assert_eq!((argmax.grid, argmax.kernel.grid), ([1, 1, 1], [5, 1, 1]), "one row of the k + 1-row argmax");
        assert_eq!(argmax.args[1], Buffer::Output(Stage::Mtp { part: MtpPart::Head, rows: 1 }, "token"));

        let up = bind(&program, &g, 5);
        assert_eq!(entries(&up, MtpPart::Input, 5), ["mtp_input_norm", "gemv_mtp_fc_embedding_m5", "gemv_mtp_fc_hidden_m8",
            "gemv_mtp_fc_hidden_m8", "gemv_mtp_fc_hidden_m4", "mtp_input_add"]);
        let qsa = entries(&up, MtpPart::Qsa, 5);
        let per_row = ["qsa_index_prep", "qsa_index_select"].repeat(5).into_iter()
            .chain(["qsa_qk_norm_rope_kv_append"; 5]).chain(["qsa_sparse_attention"; 5]);
        assert_eq!(qsa, ["gemv_mtp_qsa_in_proj_m5"].into_iter().chain(per_row).chain(["gemv_mtp_qsa_o_proj_m5"]).collect::<Vec<_>>());
        assert_eq!(entries(&up, MtpPart::Moe, 5), ["moe_router_m5", "mtp_moe_mixed_gate_up_m5", "mtp_moe_mixed_down_m5"]);
        assert_eq!(entries(&up, MtpPart::MixFinal, 5), ["hc_down_pre_m5", "gemv_mtp_hc_down_final_m5", "gemv_mtp_hc_up_m5"]);
        assert!(entries(&up, MtpPart::Head, 5).is_empty(), "the catch-up's row j is selected on the device before the head");
        let norm = &up.launches[0];
        assert_eq!((norm.grid, norm.kernel.grid), ([2, 5, 1], [2, 1, 1]), "one grid row per MTP row");

        // Row i of the per-row kernels reads its slice of the width buffers and its own position.
        let st = |part| Stage::Mtp { part, rows: 5 };
        let prep: Vec<_> = up.launches.iter().filter(|l| l.kernel.entry == "qsa_index_prep").collect();
        assert_eq!(prep[3].args[0], Buffer::View(st(MtpPart::Qsa), "projection", 3 * 27_904 + 26_624));
        assert_eq!(prep[3].args[5], Buffer::View(st(MtpPart::Input), "positions", 3 * 16));
        let attention: Vec<_> = up.launches.iter().filter(|l| l.kernel.entry == "qsa_sparse_attention").collect();
        // 2,051 selected positions of 4 bytes, padded to 8,208.
        assert_eq!(attention[2].args[2], Buffer::View(st(MtpPart::Qsa), "selected", 2 * 8_208));
        assert_eq!(attention[2].args[6], Buffer::View(st(MtpPart::Qsa), "attention", 2 * 12_288));

        // Weights resolve to the MTP layer's checkpoint modules, the head and embedding to the target's.
        let names: Vec<String> = draft.launches.iter().flat_map(|l| &l.args).filter_map(|a| a.checkpoint_name()).collect();
        for want in ["mtp.fc_hidden.weight", "mtp.pre_fc_norm_hidden.weight", "embed_tokens.weight", "mtp.layers.0.self_attn.in_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight", "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "mtp.layers.0.mlp.experts.gate_up.weight", "mtp.layers.0.mlp.shared_gate_up.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight"] {
            assert!(names.iter().any(|n| n == want), "{want} under {storage:?}");
        }
        assert!(names.iter().all(|n| !n.contains("hc_norm")), "the mixers read the widened norms, not the BF16 tensors");
        let head = if storage == Bf16Storage::Auto { "lm_head.weight.bf12" } else { "lm_head.weight" };
        assert!(names.iter().any(|n| n == head));
        let load = program.bind_mtp_load(&g).unwrap();
        load.require_complete().unwrap();
        assert_eq!(load.launches.iter().map(|l| (l.args[0].checkpoint_name().unwrap(), l.args[1])).collect::<Vec<_>>(), [
            ("mtp.layers.0.attn_hyper_connection.hc_norm.weight".to_string(), Buffer::Layer(48, "attn_hc_norm")),
            ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight".to_string(), Buffer::Layer(48, "mlp_hc_norm")),
            ("mtp.hyper_connection_mixer.hc_norm.weight".to_string(), Buffer::Layer(48, "final_hc_norm")),
        ]);
    }
}

/// Only 1 row (a draft), drafts + 1 (the catch-up) and 8 (the MTP prefill) bind, and only with the
/// MTP layer planned.
#[test]
fn the_mtp_program_needs_the_mtp_plan_and_a_round_width() {
    let plan = flash_next(4, Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    for rows in [0, 2, 6, 9] {
        let e = program.bind_mtp(&g, rows).unwrap_err().to_string();
        assert!(e.contains("1 row (a draft), 5 (the catch-up) or 8"), "{e}");
    }
    let plain = plan::build(&plan.model, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    let program = DecodeProgram::build(&plain, 1).unwrap();
    assert!(program.bind_mtp(&codegen::generate(&plain), 1).unwrap_err().to_string().contains("no MTP layer"));
}

/// The MTP layer at the prefill's 8 rows (design D7) is the catch-up's program: every width class at its `_m8`
/// variant (fc_hidden over 32 stream vectors as four launches of 8), the sparse-attention kernels
/// once per row, no head; and its buffers share the arena with the step, a draft and the catch-up.
#[test]
fn flash_next_binds_the_mtp_prefill_at_8_rows() {
    let plan = flash_next(4, Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let pre = bind(&program, &g, 8);
    assert_eq!(entries(&pre, MtpPart::Input, 8), ["mtp_input_norm", "gemv_mtp_fc_embedding_m8", "gemv_mtp_fc_hidden_m8",
        "gemv_mtp_fc_hidden_m8", "gemv_mtp_fc_hidden_m8", "gemv_mtp_fc_hidden_m8", "mtp_input_add"]);
    let per_row = ["qsa_index_prep", "qsa_index_select"].repeat(8).into_iter()
        .chain(["qsa_qk_norm_rope_kv_append"; 8]).chain(["qsa_sparse_attention"; 8]);
    assert_eq!(entries(&pre, MtpPart::Qsa, 8),
        ["gemv_mtp_qsa_in_proj_m8"].into_iter().chain(per_row).chain(["gemv_mtp_qsa_o_proj_m8"]).collect::<Vec<_>>());
    assert_eq!(entries(&pre, MtpPart::Moe, 8), ["moe_router_m8", "mtp_moe_mixed_gate_up_m8", "mtp_moe_mixed_down_m8"]);
    assert_eq!(entries(&pre, MtpPart::MixFinal, 8), ["hc_down_pre_m8", "gemv_mtp_hc_down_final_m8", "gemv_mtp_hc_up_m8"]);
    assert!(entries(&pre, MtpPart::Head, 8).is_empty());
    let mut bound = program.bind(&g).unwrap();
    for part in [program.bind_mtp_load(&g).unwrap(), bind(&program, &g, 1), bind(&program, &g, 5), pre] {
        bound.extend(part);
    }
    let arena = program.arena(&bound, 4096, 1).unwrap();
    let st = |part| Stage::Mtp { part, rows: 8 };
    let bytes = |arg| { let r = arena.range(arg).unwrap(); r.end - r.start };
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Input), "hidden")), 8 * 4 * 2560 * 2);
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Input), "tokens")), 8 * 4);
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Input), "positions")), 8 * 16);
}

/// The MTP prefill's own lists (SHA-1433) are the whole layer's launches, in order and with the same
/// arguments, without the group selection and everything after the K/V append. No launch they leave
/// out may write a cache, and the round names no buffer of the 8-row stages, so nothing reads what is
/// no longer computed.
#[test]
fn the_mtp_prefill_stops_after_the_last_cache_write() {
    let plan = flash_next(4, Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let launches = |b: &BoundDecode<'_>| b.launches.iter().map(|l| (l.stage, l.kernel.entry.clone(), l.args.clone())).collect::<Vec<_>>();
    let prefill = program.bind_mtp_prefill(&g).unwrap();
    for (cut, rows) in prefill.iter().zip([8, 1]) {
        let (cut, full) = (launches(cut), launches(&bind(&program, &g, rows)));
        let last = full.iter().rposition(|(_, e, _)| e == "qsa_qk_norm_rope_kv_append").unwrap();
        let kept: Vec<_> = full[..=last].iter().filter(|(_, e, _)| e != "qsa_index_select").cloned().collect();
        assert_eq!(cut, kept, "{rows} rows");
        for (_, entry, args) in full.iter().filter(|l| !cut.contains(l)) {
            let caches: Vec<_> = args.iter().filter(|a| matches!(a, Buffer::Layer(48, name) if name.starts_with("qsa_"))).collect();
            let reads: &[Buffer] = match entry.as_str() {
                "qsa_index_select" => &[Buffer::Layer(48, "qsa_compressed_keys")],
                "qsa_sparse_attention" => &[Buffer::Layer(48, "qsa_k"), Buffer::Layer(48, "qsa_v")],
                _ => &[],
            };
            assert_eq!(caches, reads.iter().collect::<Vec<_>>(), "{entry} is left out but names a cache it may write");
        }
    }
    for share in [false, true] {
        for l in program.bind_round(&g, false, share).unwrap().launches {
            let eight = |a: &Buffer| matches!(a, Buffer::Output(Stage::Mtp { rows: 8, .. }, _) | Buffer::View(Stage::Mtp { rows: 8, .. }, ..));
            assert!(!l.args.iter().any(eight), "{} reads the prefill's rows", l.kernel.entry);
        }
    }
}

/// The step, the MTP load, a draft and the catch-up share one arena: every buffer they name
/// resolves, aligned, at its size, and the MTP layer's caches and norms are its own.
#[test]
fn flash_next_arena_holds_the_mtp_layers_buffers() {
    let plan = flash_next(4, Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let mut bound = program.bind(&g).unwrap();
    for part in [program.bind_mtp_load(&g).unwrap(), bind(&program, &g, 1), bind(&program, &g, 5)] {
        bound.extend(part);
    }
    bound.require_complete().unwrap();
    let arena = program.arena(&bound, 4096, 1).unwrap();
    let bytes = |arg| {
        let range = arena.range(arg).unwrap();
        assert!(range.end <= arena.bytes());
        assert_eq!(range.start % 16, 0, "{arg:?}");
        range.end - range.start
    };
    for launch in &bound.launches {
        for &arg in &launch.args {
            if arg.checkpoint_name().is_none() && arg != Buffer::Null {
                bytes(arg);
            }
        }
    }
    let st = |part, rows| Stage::Mtp { part, rows };
    assert_eq!(bytes(Buffer::Layer(48, "qsa_k")), 4096 * 512);
    assert_eq!(bytes(Buffer::Layer(48, "qsa_compressed_keys")), 1024 * 128 * 2);
    assert_eq!(bytes(Buffer::Layer(48, "final_hc_norm")), 4 * 2560 * 4);
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Input, 5), "positions")), 5 * 16);
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Input, 5), "hidden")), 5 * 4 * 2560 * 2);
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Qsa, 5), "selected")), 5 * 8_208);
    // The width mixers' down rows at the target's down stride (324 values), the M = 1 ones as the step's.
    assert_eq!(bytes(Buffer::Output(st(MtpPart::MixFinal, 5), "down")), 5 * 324 * 2);
    assert_eq!(bytes(Buffer::Output(st(MtpPart::MixFinal, 1), "down")), 320 * 2);
    // Every row's activations of its 10 routed slots and the shared expert's.
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Moe, 5), "expert_activations")), 5 * 11 * 640 * 2);
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Head, 1), "logits")), 248_320 * 2);
    let mtp = plan.mtp.as_ref().unwrap();
    let w5 = mtp.moe_mixed_widths.iter().find(|w| w.rows == 5).unwrap();
    assert!(bytes(Buffer::Scratch("moe_down_partials")) >= w5.dn_workspace_bytes.max(16));
    assert!(bytes(Buffer::Scratch("router_logits")) >= 5 * 512 * 4);
    let (main, own) = (arena.range(Buffer::Layer(3, "qsa_k")).unwrap(), arena.range(Buffer::Layer(48, "qsa_k")).unwrap());
    assert!(main.end <= own.start || own.end <= main.start, "the MTP layer's KV cache is its own");
}

/// A draft after the first with index sharing (design D6, task 4.3) launches no indexer kernel:
/// `qsa_draft_selection` reads the catch-up's selections and positions and the accepted count, and
/// the wide attention reads its list. Everything else is the plain draft's. It shares an arena with
/// the step and the catch-up, its list sized for the reused selection and its tail.
#[test]
fn a_shared_draft_reads_the_catch_ups_selection_and_runs_no_indexer() {
    let plan = flash_next(4, Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let shared = program.bind_mtp_shared_from(&g, None).unwrap();
    shared.require_complete().unwrap();
    let all: Vec<&str> = shared.launches.iter().map(|l| l.kernel.entry.as_str()).collect();
    assert!(all.iter().all(|e| !e.starts_with("qsa_index")), "{all:?}");
    assert_eq!(entries(&shared, MtpPart::Qsa, 1), ["gemv_mtp_qsa_in_proj", "qsa_draft_selection",
        "qsa_qk_norm_rope_kv_append", "qsa_sparse_attention_shared", "gemv_mtp_qsa_o_proj"]);
    let plain = bind(&program, &g, 1);
    let others = |b: &BoundDecode<'_>| -> Vec<String> {
        b.launches.iter().filter(|l| l.stage != Stage::Mtp { part: MtpPart::Qsa, rows: 1 }).map(|l| format!("{} {:?}", l.kernel.entry, l.args)).collect()
    };
    assert_eq!(others(&shared), others(&plain), "only the sparse attention differs");

    let st = |part, rows| Stage::Mtp { part, rows };
    let find = |entry: &str| shared.launches.iter().find(|l| l.kernel.entry == entry).unwrap();
    assert_eq!(find("qsa_draft_selection").args, [
        Buffer::Output(st(MtpPart::Qsa, 5), "selected"),
        Buffer::Output(st(MtpPart::Input, 5), "positions"),
        Buffer::Scratch("accepted"),
        Buffer::View(st(MtpPart::Input, 1), "positions", 0),
        Buffer::Output(st(MtpPart::Qsa, 1), "shared_selected"),
    ]);
    assert_eq!(find("qsa_sparse_attention_shared").args[2], Buffer::Output(st(MtpPart::Qsa, 1), "shared_selected"));

    let mut bound = program.bind(&g).unwrap();
    for part in [program.bind_mtp_load(&g).unwrap(), bind(&program, &g, 5), shared] {
        bound.extend(part);
    }
    let arena = program.arena(&bound, 4096, 1).unwrap();
    let bytes = |arg| { let r = arena.range(arg).unwrap(); assert_eq!(r.start % 16, 0, "{arg:?}"); r.end - r.start };
    // 2,051 selected positions and a tail of up to 4, padded to 16 bytes.
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Qsa, 1), "shared_selected")), 8_224);
    assert_eq!(bytes(Buffer::Output(st(MtpPart::Qsa, 5), "selected")), 5 * 8_208);
    assert_eq!(bytes(Buffer::Scratch("accepted")), 16);
}

/// A shared draft binds only with the MTP layer planned, and its arena sizes the catch-up's buffers
/// it reads even when the catch-up is bound elsewhere.
#[test]
fn index_sharing_is_for_a_draft() {
    let plan = flash_next(4, Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let mut bound = program.bind(&g).unwrap();
    bound.extend(program.bind_mtp_shared_from(&g, None).unwrap());
    // Without the catch-up the arena still sizes its buffers (it is the caller's to run it first).
    program.arena(&bound, 4096, 1).unwrap();
    let plain = plan::build(&plan.model, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    let program = DecodeProgram::build(&plain, 1).unwrap();
    assert!(program.bind_mtp_shared_from(&codegen::generate(&plain), None).unwrap_err().to_string().contains("no MTP layer"));
}

/// The tiny hybrid checkpoint's MTP layer through the decode load: its BF16 attention projections
/// and shared gate/up stack in checkpoint row order, once for both widths, every bound weight is
/// allocated, and the bytes loaded equal the plain load's (spec weight-loading).
#[test]
fn the_mtp_layers_bf16_stacks_load_once_in_checkpoint_order() {
    use sparkforge::engine::weights::assemble;
    use sparkforge::load_plan::{plan as load_plan, PleMode};
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    let config = common::tiny_config();
    let s = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let ts = common::hybrid_tensors(&s, "layers.1.ple", common::TINY_TABLE_ROWS);
    let dir = common::write_hybrid("mtp-stacks", &config, &ts, &common::TINY_VOCAB_SIZES);
    let resolved = resolve_checkpoint_dir(&dir).unwrap();
    let (spec, ck) = (spec_from_checkpoint(&resolved, None, None).unwrap(), Checkpoint::open_dir(&resolved).unwrap());
    let initial = load_plan(&ck, &spec, PleMode::Disk).unwrap();
    let total = initial.bytes;
    let st = |part, rows| Stage::Mtp { part, rows };
    let slots = [(MtpPart::Qsa, "in_proj.weight", "mtp.layers.0.self_attn", &["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"][..]),
        (MtpPart::Moe, "shared_gate_up.weight", "mtp.layers.0.mlp", &["shared_expert.gate_proj", "shared_expert.up_proj"][..])];
    let bindings = slots.iter().flat_map(|&(part, name, _, _)| [1, 3].map(|rows| Buffer::Packed(st(part, rows), name)));
    let packed = assemble(&ck, initial, bindings).unwrap();
    assert_eq!(packed.bytes, total);
    for (_, name, module, members) in slots {
        let dest = format!("{module}.{name}");
        let stacked: Vec<_> = packed.buffers.iter().filter(|b| b.name == dest).collect();
        assert_eq!(stacked.len(), 1, "{dest} once");
        let mut want = 0;
        for member in members {
            let tensor = &ck.tensors[&format!("{module}.{member}.weight")];
            assert_eq!(tensor.dtype, "BF16");
            want += tensor.len();
            assert!(packed.buffers.iter().all(|b| b.name != format!("{module}.{member}.weight")), "{member} is in the stack");
        }
        assert_eq!(stacked[0].bytes, want);
    }
    // An MXFP8-only component of a BF16 stack is refused.
    let refused = assemble(&ck, load_plan(&ck, &spec, PleMode::Disk).unwrap(), [Buffer::Packed(st(MtpPart::Qsa, 1), "in_proj.weight_scale")]);
    assert!(refused.unwrap_err().to_string().contains("no scales"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A draft fed straight from the decode step (`verify --mtp-prompt`): its input norm reads the
/// step's token header and the target's final-mixer streams in place of its own input buffers,
/// which the program then never binds, and the draft in front of the step lays out in one arena.
#[test]
fn a_draft_reads_the_steps_token_and_final_streams() {
    use sparkforge::engine::mtp::MtpInputs;
    let plan = flash_next(4, Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let inputs = MtpInputs::new(Buffer::Header("token"), Buffer::Output(Stage::MixFinal, "wide"));
    let mut bound = program.bind_mtp_load(&g).unwrap();
    bound.extend(program.bind_mtp_from(&g, 1, Some(inputs)).unwrap());
    let norm = bound.launches.iter().find(|l| l.kernel.entry == "mtp_input_norm").unwrap();
    let arg = |name: &str| norm.args[norm.kernel.args.iter().position(|&a| a == name).unwrap()];
    assert_eq!((arg("tokens"), arg("hidden")), (Buffer::Header("token"), Buffer::Output(Stage::MixFinal, "wide")));
    let own = |name| Buffer::Output(Stage::Mtp { part: MtpPart::Input, rows: 1 }, name);
    assert!(bound.launches.iter().all(|l| !l.args.contains(&own("tokens")) && !l.args.contains(&own("hidden"))));
    bound.extend(program.bind(&g).unwrap());
    bound.require_complete().unwrap();
    let arena = program.arena(&bound, 64, 1).unwrap();
    assert_eq!(arena.range(Buffer::Output(Stage::MixFinal, "wide")).unwrap().end - arena.range(Buffer::Output(Stage::MixFinal, "wide")).unwrap().start, 4 * 2560 * 2);
    assert_eq!(arena.range(own("positions")).unwrap().end - arena.range(own("positions")).unwrap().start, 16);
}

/// An input buffer a caller supplies must hold every row the MTP layer reads: a five-row program
/// on the step's one-row token and streams is refused when the arena is laid out, and the same
/// program on five-row buffers is accepted.
#[test]
fn a_wider_mtp_program_on_one_row_inputs_is_refused() {
    use sparkforge::engine::mtp::MtpInputs;
    let plan = flash_next(4, Bf16Storage::Auto);
    let g = codegen::generate(&plan);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let layout = |inputs: MtpInputs| {
        let mut bound = program.bind_mtp_load(&g).unwrap();
        bound.extend(program.bind_mtp_from(&g, 5, Some(inputs)).unwrap());
        bound.extend(program.bind(&g).unwrap());
        bound.extend(program.bind_verify_with(&g, 5, true).unwrap());
        program.arena(&bound, 64, 6).map(|_| ())
    };
    let err = layout(MtpInputs::new(Buffer::Header("token"), Buffer::Output(Stage::MixFinal, "wide"))).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("mtp_input_norm reads 20 bytes of tokens"), "{msg}");
    layout(MtpInputs::new(Buffer::Output(Stage::Mtp { part: MtpPart::Input, rows: 5 }, "tokens"), Buffer::Wide(Stage::MixFinal, "wide", 5))).unwrap();
}

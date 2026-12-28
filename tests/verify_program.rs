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
/// in row order: the GDN recurrence chained through the state slots, each QSA layer's indexer row
/// by row, then every row's K/V append before any row attends, and each PLE row's history saved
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
            [&["gemv_gdn_in_proj_m5"][..], &["gdn_recurrence"; 5], &["gemv_gdn_out_proj_m5"]].concat());
        let per_row = ["qsa_index_prep", "qsa_index_select"].repeat(5);
        assert_eq!(entries(&bound, Stage::Qsa { layer: qsa }), [&["gemv_qsa_in_proj_m5"][..], &per_row,
            &["qsa_qk_norm_rope_kv_append"; 5], &["qsa_sparse_attention"; 5], &["gemv_qsa_o_proj_m5"]].concat());
        assert_eq!(entries(&bound, Stage::Ple { layer: 1 }), [&["ple_ngram_gather"; 5][..], &["gemv_ple_key_proj_m5", "gemv_ple_value_proj_m5"],
            &["ple_conv_norm_apply", "ple_history_save"].repeat(5)].concat());
        assert_eq!(entries(&bound, Stage::Moe { layer: 0 }), ["moe_router_m5", "moe_mixed_gate_up_m5", "moe_mixed_down_m5"]);
        assert_eq!(entries(&bound, Stage::MixFinal), ["gemv_hc_down_final_m5", "gemv_hc_up_m5"]);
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

        // GDN row i reads state slot i and writes slot i + 1; the width projection writes the rows'
        // conv windows from conv slot 1 on, reading the committed one in slot 0.
        let st = Stage::Gdn { layer: gdn };
        let slot = h.gdn.state_bytes();
        let rec: Vec<_> = bound.launches.iter().filter(|l| l.stage == st && l.kernel.entry == "gdn_recurrence").collect();
        for (i, l) in rec.iter().enumerate() {
            assert_eq!((l.args[4], l.args[5]), (Buffer::LayerView(gdn, "gdn_state", i as u64 * slot), Buffer::LayerView(gdn, "gdn_state", (i as u64 + 1) * slot)));
        }
        let in_proj = bound.launches.iter().find(|l| l.stage == st).unwrap();
        assert_eq!(&in_proj.args[5..], [Buffer::Layer(gdn, "gdn_conv"), Buffer::LayerView(gdn, "gdn_conv", h.gdn.conv_state_bytes())]);

        // Row 3 of a QSA layer: its projection row, index query offset and selection.
        let st = Stage::Qsa { layer: qsa };
        let prep: Vec<_> = bound.launches.iter().filter(|l| l.stage == st && l.kernel.entry == "qsa_index_prep").collect();
        assert_eq!(prep[3].args[0], Buffer::RowView(st, "projection", 5, 3 * 27_904 + 26_624));
        assert_eq!(prep[3].args[5], Buffer::RowView(Stage::Embed, "positions", 5, 3 * 16));
        let attention: Vec<_> = bound.launches.iter().filter(|l| l.stage == st && l.kernel.entry == "qsa_sparse_attention").collect();
        assert_eq!(attention[2].args[2], Buffer::RowView(st, "selected", 5, 2 * 8_208));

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

/// The step, the verify pass and the state select share one arena: the verify pass needs
/// rows + 1 state slots and k + 1 PLE history blocks, and its rows sit at the strides the width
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
    assert_eq!(bytes(Buffer::Layer(0, "gdn_state")), 6 * h.gdn.state_bytes());
    assert_eq!(bytes(Buffer::Layer(0, "gdn_conv")), 6 * h.gdn.conv_state_bytes());
    assert_eq!(bytes(Buffer::Layer(1, "ple_history_blocks")), 5 * 184_320);
    assert_eq!(bytes(Buffer::Layer(3, "qsa_raw_ring")), 8 * 128 * 2);
    let w5 = plan.moe_mixed_widths.iter().find(|w| w.rows == 5).unwrap();
    assert!(bytes(Buffer::Scratch("moe_down_partials")) >= w5.dn_workspace_bytes.max(16));
    assert!(bytes(Buffer::Scratch("router_logits")) >= 5 * 512 * 4);

    // One slot short: the last row's GDN state has nowhere to go.
    let error = format!("{:#}", program.arena(&bound, 4096, 5).unwrap_err());
    assert!(error.contains("outside its buffer"), "{error}");

    // The select table: each GDN layer's state and conv window from slot j + 1, the PLE ring from block j.
    let copies = program.select_copies(&arena, 1 << 32).unwrap();
    let gdn_layers = h.schedule.iter().filter(|k| **k == sparkforge::config::LayerKind::LinearAttention).count();
    assert_eq!(copies.len(), 2 * gdn_layers + 1);
    let state = arena.range(Buffer::Layer(0, "gdn_state")).unwrap().start + (1 << 32);
    assert_eq!((copies[0].dst, copies[0].src, copies[0].stride), (state, state + h.gdn.state_bytes(), h.gdn.state_bytes()));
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
    let config = tiny_verify_config();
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
/// plain decode (`verify::verify_pass`): every accepted row's logits bit for bit, and plain steps
/// after the select for every accepted count bit for bit; the check also proves it sees a missing
/// rollback.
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
    // 40 tokens: the pass at 28 (a multiple of the compress ratio 4), steps after it to 36.
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % spec.vocab).collect();
    let rows = sparkforge::verify::verify_pass(&plan, &g, &e, &ck, &prompt).unwrap();
    for r in &rows {
        println!("{:<12} {} {}", r.kernel, r.case, r.err);
    }
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|r| r.err == 0.0), "{:#?}", rows.iter().map(|r| &r.case).collect::<Vec<_>>());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// On a GB10, index sharing across drafts (design D6) on the tiny checkpoint with random weights
/// (`verify::shared_drafts`): the catch-up over the prompt, then drafts 2..k for every accepted
/// count with `qsa_draft_selection` in place of the indexer. Each list equals the host model, no
/// indexer state changes, attention matches the f64 reference, and the plain draft's own selection
/// differs (the tiny indexer keeps 4 of the prompt's groups).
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
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % spec.vocab).collect();
    let rows = sparkforge::verify::shared_drafts(&plan, &g, &e, &ck, &prompt).unwrap();
    for r in &rows {
        println!("{:<18} {} {}", r.kernel, r.case, r.err);
    }
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.err < sparkforge::verify::TOL), "{:#?}", rows.iter().map(|r| &r.case).collect::<Vec<_>>());
    assert!(rows[2].case.contains("differs"), "the control could not tell sharing from not sharing: {}", rows[2].case);
    std::fs::remove_dir_all(&dir).unwrap();
}

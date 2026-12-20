//! `--bf16-storage bf12` in the planner, the generated source and the decode binding: which linear
//! is packed, the bytes it is budgeted at, and the kernel it gets.
use serde_json::{json, Value};
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, Bf16Storage, Plan, PlanOpts};
use sparkforge::{codegen, target::GB10};

mod common;

const OPTS: PlanOpts = PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![] };

fn flash_next() -> ModelSpec {
    ModelSpec::from_json(&common::raw().to_string(), None).unwrap()
}

fn stored(s: &ModelSpec, storage: Bf16Storage) -> anyhow::Result<Plan> {
    plan::build_stored(s, &GB10, &OPTS, storage)
}

fn json_of(p: &Plan) -> Value {
    serde_json::to_value(p).unwrap()
}

fn storage_notes(p: &Plan) -> Vec<&str> {
    p.notes.iter().map(String::as_str).filter(|n| n.starts_with("BF16 storage")).collect()
}

#[test]
fn checkpoint_storage_is_the_plan_and_the_source_without_the_option() {
    for s in [flash_next(), ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap()] {
        let (plain, checkpoint) = (plan::build(&s, &GB10, &OPTS), stored(&s, Bf16Storage::Checkpoint).unwrap());
        let text = serde_json::to_string(&plain).unwrap();
        assert_eq!(text, serde_json::to_string(&checkpoint).unwrap(), "{}", s.arch);
        assert!(!text.contains("bf12") && storage_notes(&plain).is_empty(), "{}: the default plan says nothing of 12-bit storage", s.arch);
        assert_eq!(codegen::generate(&plain).files, codegen::generate(&checkpoint).files, "{}", s.arch);
    }
}

/// The default plan and generated source of both shipped configs are main's from before this
/// change (`38ea9c2`, `sparkforge emit <config> --ctx 4096 --prefill-tokens 2048`): the cache key
/// (a digest of the source and tile header) and the first 16 hex digits of plan.json's SHA-256. A
/// later change to the planner or the templates changes these on purpose; update them then.
#[test]
fn the_default_plan_and_source_are_the_ones_from_before_the_option() {
    use sha2::Digest;
    for (config, key, plan_digest) in [
        ("configs/qwen3.8-flash-next-nvfp4.json", "235a58547fa3a8fc", "67a05767ff69c6f6"),
        ("configs/llama-3.1-8b.json", "372eee9e207d8b39", "38dd66a92c46ab05"),
    ] {
        let s = ModelSpec::from_json(&std::fs::read_to_string(config).unwrap(), None).unwrap();
        let p = plan::build(&s, &GB10, &OPTS);
        assert_eq!(codegen::generate(&p).cache_key, key, "{config}: generated source");
        let text = serde_json::to_string_pretty(&p).unwrap();
        let digest: String = sha2::Sha256::digest(text.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect();
        assert_eq!(digest, plan_digest, "{config}: plan.json");
    }
}

#[test]
fn the_flash_next_head_is_planned_at_its_packed_bytes_and_its_bf16_launch_shape() {
    let s = flash_next();
    let (bf16, bf12) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    let op = |p: &Plan| p.ops.iter().find(|o| o.name == "lm_head").unwrap().clone();
    // 248,320 rows of 3,840 packed bytes and 8 bytes of row table, in place of 2 bytes a weight.
    assert_eq!((op(&bf16).bytes_per_token, op(&bf12).bytes_per_token), (1_271_398_400.0, 955_535_360.0));
    assert_eq!(op(&bf12).format, op(&bf16).format, "the checkpoint's format is still BF16");
    let head = |p: &Plan| p.gemv.iter().find(|g| g.linear == "lm_head").unwrap().clone();
    let (a, b) = (head(&bf16), head(&bf12));
    assert!(b.bf12 && !a.bf12);
    assert_eq!((b.grid, b.warps_per_block, b.rows_per_warp, b.smem_bytes), (a.grid, a.warps_per_block, a.rows_per_warp, a.smem_bytes));
    assert_eq!((b.grid, b.rows_per_warp), (7760, 4));
    assert!((b.est_us / a.est_us - 955_535_360.0 / 1_271_398_400.0).abs() < 1e-12);
    // The decode estimate and the memory budget use the packed bytes; memory also counts the
    // escape table (one 4-byte entry per 512 weights) and the row table's closing entry.
    let saved = 1_271_398_400.0 - 955_535_360.0;
    let ctx_free = |p: &Plan| p.budget.decode_bytes_per_token_ctx_free_gb.unwrap() * 1e9;
    assert!((ctx_free(&bf16) - ctx_free(&bf12) - saved).abs() < 1.0);
    assert!(bf12.budget.decode_tok_s_ceiling > bf16.budget.decode_tok_s_ceiling);
    let resident = (bf16.budget.weight_gib - bf12.budget.weight_gib) * (1u64 << 30) as f64;
    assert!((resident - (saved - 8.0 - 4.0 * 1_241_600.0)).abs() < 64.0, "{resident}");
    // The plan lists what is packed, and nothing else changed.
    let notes = storage_notes(&bf12);
    assert!(notes.len() == 1 && notes[0].contains("lm_head is stored in the lossless 12-bit form") && notes[0].contains("955.5 MB per token in place of 1271.4 MB"), "{notes:?}");
    for (x, y) in bf16.gemv.iter().zip(&bf12.gemv).filter(|(x, _)| x.linear != "lm_head") {
        assert_eq!(serde_json::to_value(x).unwrap(), serde_json::to_value(y).unwrap(), "{}", x.linear);
    }
    for (x, y) in bf16.ops.iter().zip(&bf12.ops).filter(|(x, _)| x.name != "lm_head") {
        assert_eq!(serde_json::to_value(x).unwrap(), serde_json::to_value(y).unwrap(), "{}", x.name);
    }
}

/// `p` without its storage notes and with nothing else changed.
fn without_notes(p: &Plan) -> Value {
    let mut v = json_of(p);
    v["notes"].as_array_mut().unwrap().retain(|n| !n.as_str().unwrap().starts_with("BF16 storage"));
    v
}

#[test]
fn a_tied_head_keeps_its_stored_form_and_the_plan_says_why() {
    let mut v = common::raw();
    v["tie_word_embeddings"] = json!(true);
    v["text_config"]["tie_word_embeddings"] = json!(true);
    let s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    assert!(s.tie_embeddings);
    let (bf16, bf12) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    let notes = storage_notes(&bf12);
    assert!(notes.len() == 1 && notes[0].contains("tied to the embedding") && notes[0].contains("nothing is packed"), "{notes:?}");
    assert_eq!(without_notes(&bf12), json_of(&bf16));
    assert_eq!(codegen::generate(&bf12).files, codegen::generate(&bf16).files);
}

#[test]
fn a_model_with_no_eligible_linear_plans_as_stored_and_the_plan_says_so() {
    let s = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let (bf16, bf12) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    let notes = storage_notes(&bf12);
    assert!(notes.len() == 1 && notes[0].contains("no eligible linear") && notes[0].contains("nothing is packed"), "{notes:?}");
    assert_eq!(without_notes(&bf12), json_of(&bf16));
    assert!(bf12.gemv.iter().all(|g| !g.bf12));
}

#[test]
fn a_head_whose_width_has_no_12_bit_layout_fails_planning_by_name() {
    // The tiny hybrid config: hidden 64.
    let s = ModelSpec::from_json(&common::tiny_config().to_string(), None).unwrap();
    assert!(stored(&s, Bf16Storage::Checkpoint).is_ok());
    let e = format!("{:#}", stored(&s, Bf16Storage::Bf12).unwrap_err());
    assert!(e.contains("lm_head (K = 64)") && e.contains("multiple of 512"), "{e}");
}

#[test]
fn a_head_whose_activation_does_not_fit_a_block_fails_planning_with_both_sizes() {
    // Flash Next's head stages 5,120 B of BF16 activations; a target that allows 4,096 has no kernel for it.
    let mut small = GB10.clone();
    small.smem_per_block_optin = 4096;
    let s = flash_next();
    assert!(plan::build_stored(&s, &small, &OPTS, Bf16Storage::Checkpoint).is_ok());
    let e = format!("{:#}", plan::build_stored(&s, &small, &OPTS, Bf16Storage::Bf12).unwrap_err());
    assert!(e.contains("lm_head (K = 2560)") && e.contains("5120 B") && e.contains("4096 B"), "{e}");
    // At the limit it plans.
    small.smem_per_block_optin = 5120;
    assert!(plan::build_stored(&s, &small, &OPTS, Bf16Storage::Bf12).unwrap().gemv.iter().any(|g| g.bf12));
}

fn model_cu(g: &codegen::Generated) -> &str {
    &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1
}

#[test]
fn a_packed_head_gets_the_12_bit_gemv_and_no_bf16_gemv() {
    let s = flash_next();
    let (bf16, bf12) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    let (g16, g12) = (codegen::generate(&bf16), codegen::generate(&bf12));
    let entry = |g: &codegen::Generated| g.kernels.iter().find(|k| k.entry == "gemv_lm_head").unwrap().clone();
    let (k16, k12) = (entry(&g16), entry(&g12));
    assert_eq!((k16.args.as_slice(), k12.args.as_slice()), (&["W", "x", "y"][..], &["P", "table", "escapes", "x", "y"][..]));
    assert_eq!((k12.status, k12.grid, k12.block, k12.dyn_smem), ("generated", k16.grid, k16.block, k16.dyn_smem));
    // One definition of the entry, taking the packed rows and both tables; the BF16 GEMV's
    // weight pointer is gone from it, and the other BF16 GEMVs (the PLE projections) are untouched.
    let (src16, src12) = (model_cu(&g16), model_cu(&g12));
    assert_eq!(src12.matches("\ngemv_lm_head(").count(), 1);
    assert!(src12.contains("gemv_lm_head(const unsigned char* __restrict__ P, const unsigned* __restrict__ table, const unsigned* __restrict__ escapes,"));
    assert!(!src12.contains("gemv_lm_head(const bf16* __restrict__ W") && src16.contains("gemv_lm_head(const bf16* __restrict__ W"));
    let bf16_gemvs = |src: &str| src.matches("bf16 weights streamed with evict-first loads").count();
    assert_eq!(bf16_gemvs(src12) + 1, bf16_gemvs(src16));
    let body = codegen::kernel_body(src12, "gemv_lm_head").unwrap();
    assert!(body.contains("decode8(") && body.contains("pdl_entry();") && body.contains("prefetch_l2(P + (size_t)first * ROW"));
    assert!(src12.contains("constexpr int N = 248320, K = 2560, WARPS = 8, RPW = 4;\n// A row is STEPS steps"));
    // It waits for its predecessor like the kernel it replaces, so the graph keeps its PDL edge.
    assert_eq!(g12.pdl, g16.pdl);
    // Every other manifest entry is the same.
    let others = |g: &codegen::Generated| serde_json::to_value(g.kernels.iter().filter(|k| k.entry != "gemv_lm_head").collect::<Vec<_>>()).unwrap();
    assert_eq!(others(&g12), others(&g16));
    codegen::require_generated_for(&bf12, &g12).unwrap();
    assert!(codegen::require_generated_for(&bf16, &g12).is_err(), "a packed manifest is not the BF16 plan's");
}

#[test]
fn a_packed_plan_edited_past_the_staging_limit_stays_planned_with_no_bf16_source() {
    // Planning refuses this shape; a plan edited afterwards still never reaches the BF16 GEMV.
    let mut p = stored(&flash_next(), Bf16Storage::Bf12).unwrap();
    p.gemv.iter_mut().find(|g| g.linear == "lm_head").unwrap().smem_bytes = GB10.smem_per_block_optin + 2;
    let g = codegen::generate(&p);
    let k = g.kernels.iter().find(|k| k.entry == "gemv_lm_head").unwrap();
    assert_eq!((k.status, k.args.as_slice()), ("planned", &["P", "table", "escapes", "x", "y"][..]));
    assert!(!model_cu(&g).contains("\ngemv_lm_head("));
}

#[test]
fn the_decode_step_binds_the_packed_rows_and_both_tables() {
    use sparkforge::engine::binding::Buffer;
    use sparkforge::engine::program::{DecodeProgram, Stage};
    let s = flash_next();
    let (bf16, bf12) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    let (g16, g12) = (codegen::generate(&bf16), codegen::generate(&bf12));
    let head = |bound: &sparkforge::engine::binding::BoundDecode<'_>| {
        let l = bound.launches.iter().find(|l| l.kernel.entry == "gemv_lm_head").unwrap();
        (l.stage, l.args.clone(), l.pdl)
    };
    let (p16, p12) = (DecodeProgram::build(&bf16, 1).unwrap(), DecodeProgram::build(&bf12, 1).unwrap());
    let (b16, b12) = (p16.bind(&g16).unwrap(), p12.bind(&g12).unwrap());
    b12.require_complete().unwrap();
    assert_eq!(b12.launches.len(), b16.launches.len());
    let ((stage, args, pdl), (_, args16, pdl16)) = (head(&b12), head(&b16));
    assert_eq!((stage, pdl), (Stage::Head, pdl16));
    assert_eq!(args16[0], Buffer::Weight(Stage::Head, "lm_head.weight"));
    assert_eq!(args[..3], ["lm_head.weight.bf12", "lm_head.weight.bf12_table", "lm_head.weight.bf12_escapes"].map(|n| Buffer::Packed(Stage::Head, n)));
    assert_eq!(args[3..], args16[1..], "the same activation and logits");
    assert_eq!(args[0].checkpoint_name().as_deref(), Some("lm_head.weight.bf12"));
    // A manifest and a plan that disagree on the head's storage do not bind.
    assert!(p12.bind(&g16).unwrap_err().to_string().contains("gemv_lm_head"));
    assert!(p16.bind(&g12).unwrap_err().to_string().contains("gemv_lm_head"));
    // The arena is the same: only weights changed.
    assert_eq!(p12.arena(&b12, 4096, 1).unwrap().bytes(), p16.arena(&b16, 4096, 1).unwrap().bytes());
}

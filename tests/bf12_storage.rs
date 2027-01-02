//! `--bf16-storage bf12` in the planner, the generated source and the decode binding: which linear
//! is packed, the bytes it is budgeted at, and the kernel it gets.
use serde_json::{json, Value};
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, Bf16Storage, Plan, PlanOpts};
use sparkforge::{codegen, target::GB10};

mod common;

const OPTS: PlanOpts = PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None };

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
/// later change to the planner or the templates changes these on purpose; update them then. Flash
/// Next's were updated by `add-nvfp4-prefill-gemm` (SHA-759), whose grouped prefill plan joins the
/// plan and its generated kernels the source, by `add-moe-prefill-layer` (SHA-777), whose
/// MoE-layer prefill plan and kernels join them the same way, by SHA-1323, which changes the
/// grouped prefill GEMMs, by `add-mxfp8-prefill-gemm` (SHA-776), whose MXFP8 GEMM tiles and
/// kernels join both, by `add-input-prefill` (SHA-1364), whose token embedding and PLE prefill
/// plan and kernels join both, by `add-hc-prefill` (SHA-1360), whose mixer prefill plan and
/// kernels join both, by `add-gdn-prefill` (SHA-778), whose Gated DeltaNet prefill plan and
/// kernel join both, by SHA-1407, which changes the source of `qsa_prefill_attention`, and by
/// `run-shared-expert-mxfp8` (SHA-1349), which puts the MXFP8 GEMMs in the MoE-layer prefill plan and
/// takes that layer's BF16 shared-expert kernels out of the source, and by `fold-shared-expert-steps`
/// (SHA-1429), which adds the folded shared-expert kernels and takes its BF16 rows out of the plan's scratch, and by `add-mtp-speculative-decoding`
/// (SHA-775), whose QSA indexer ring takes a slot count of its own (`RING`, R in plain decode) and sums a group by position,
/// and whose QSA prefill reads and writes that ring at decode's slots (`RING` again): the source only, the same sums in the
/// same order, the index RoPE's rounding written out so that prefill's `rotate` matches decode's bits, the HyperConnection up's `down` and `normed` without `__restrict__`, and the plan unchanged;
/// by `keep-down-activations-stationary` (SHA-1455), which changes the routed experts' `down` prefill kernel and its plan;
/// by `default-hc-one-pass` (SHA-1430), which plans and generates the one-pass mixer; by SHA-1315, which runs Flash Next's
/// QSA sparse attention on tensor cores (the source only); by SHA-1466, whose waiting kernels read step data through plain
/// pointers and loads (both models' sources, the plans unchanged); and by `fold-prefill-quantizers` (SHA-1457), which adds
/// the forms of `gdn_prefill`, `hc_prefill_up` and `qsa_prefill_attention` that write MXFP8, and has the MoE layer's
/// quantizer write the routed experts' NVFP4 rows too; and by SHA-1458, which adds `ple_prefill_rows` to Flash Next's source
/// (the plans unchanged); and by `tile-hc-prefill-streams` (SHA-1597), whose prefill mixers take streams in tiles and down
/// weights in the order of their steps (Flash Next's source only); and by SHA-1588, which gives the grouped `gate_up` two gate/up
/// pairs a 512-thread block at BM 128 (its source, and the plan's `gate_up_pairs`, stages and shared memory); and by SHA-1621, whose prefill mixers can leave their
/// streams to the next one (Flash Next's source only). With the option for
/// the exact mixer, Flash Next's source is still the one from before SHA-1430, apart from the changes of SHA-775, SHA-1455,
/// SHA-1315, SHA-1466, SHA-1457, SHA-1458, SHA-1597, SHA-1588 and SHA-1621.
#[test]
fn the_default_plan_and_source_are_the_ones_from_before_the_option() {
    use sha2::Digest;
    for (config, key, plan_digest) in [
        ("configs/qwen3.8-flash-next-nvfp4.json", "5c5cee6607b1ff6a", "38846b4bedf30c72"),
        ("configs/llama-3.1-8b.json", "49adf2582b2c7199", "38dd66a92c46ab05"),
    ] {
        let s = ModelSpec::from_json(&std::fs::read_to_string(config).unwrap(), None).unwrap();
        let p = plan::build(&s, &GB10, &OPTS);
        assert_eq!(codegen::generate(&p).cache_key, key, "{config}: generated source");
        let text = serde_json::to_string_pretty(&p).unwrap();
        let digest: String = sha2::Sha256::digest(text.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect();
        assert_eq!(digest, plan_digest, "{config}: plan.json");
    }
    let exact = plan::build(&flash_next(), &GB10, &OPTS).with_hc_exact().unwrap();
    assert_eq!(codegen::generate(&exact).cache_key, "4c5e6c87d6a721c0", "the exact mixer's source (before SHA-1430, with SHA-775, SHA-1455, SHA-1315, SHA-1466, SHA-1457, SHA-1458, SHA-1597, SHA-1588 and SHA-1621)"); // a source digest, gitleaks:allow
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
    assert!((ctx_free(&bf16) - ctx_free(&bf12) - saved - DOWN_SAVING).abs() < 1.0);
    assert!(bf12.budget.decode_tok_s_ceiling > bf16.budget.decode_tok_s_ceiling);
    let resident = (bf16.budget.weight_gib - bf12.budget.weight_gib) * (1u64 << 30) as f64 - DOWN_RESIDENT_SAVING;
    assert!((resident - (saved - 8.0 - 4.0 * 1_241_600.0)).abs() < 64.0, "{resident}");
    // The plan says what the head reads, and nothing but the packed linears changed.
    let notes = storage_notes(&bf12);
    assert!(notes.iter().any(|n| n.contains("lm_head is stored in the lossless 12-bit form") && n.contains("955.5 MB per token in place of 1271.4 MB")), "{notes:?}");
    for (x, y) in bf16.gemv.iter().zip(&bf12.gemv).filter(|(x, _)| !PACKED.contains(&x.linear.as_str())) {
        assert_eq!(serde_json::to_value(x).unwrap(), serde_json::to_value(y).unwrap(), "{}", x.linear);
    }
    for (x, y) in bf16.ops.iter().zip(&bf12.ops).filter(|(x, _)| !PACKED.contains(&x.name.as_str())) {
        assert_eq!(serde_json::to_value(x).unwrap(), serde_json::to_value(y).unwrap(), "{}", x.name);
    }
}

/// The linears Flash Next packs under `bf12`.
const PACKED: [&str; 3] = ["lm_head", "hc_down_inject", "hc_down_final"];
/// Bytes per token the packed down linears save: 96 injecting mixers of 324 x 10,240 and the final
/// one of 320 x 10,240, each row 2 x 10,240 bytes as BF16 and 15,360 + 8 packed.
const DOWN_SAVING: f64 = 643_563_520.0 - 482_924_032.0;
/// Resident bytes they save: their packed rows, row tables and escape tables against BF16. An
/// injecting mixer loads as two matrices (320 down rows, 4 injection rows), each with its own row
/// table and closing entry: 321 + 5 = 326 table entries, and 6,400 + 80 escape entries.
const DOWN_RESIDENT_SAVING: f64 = 96.0 * (6_635_520.0 - (324.0 * 15_360.0 + 8.0 * 326.0 + 4.0 * (6400.0 + 80.0)))
    + (6_553_600.0 - (320.0 * 15_360.0 + 8.0 * 321.0 + 4.0 * 6400.0));

#[test]
fn flash_next_packs_the_head_and_both_down_linears_and_lists_them() {
    let s = flash_next();
    let (bf16, bf12) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    let packed: Vec<&str> = bf12.gemv.iter().filter(|g| g.bf12).map(|g| g.linear.as_str()).collect();
    assert_eq!(packed.iter().copied().collect::<std::collections::BTreeSet<_>>(), PACKED.into_iter().collect());
    let notes = storage_notes(&bf12);
    assert!(notes.contains(&"BF16 storage bf12: packed in the lossless 12-bit form: lm_head, hc_down_inject, hc_down_final"), "{notes:?}");
    assert!(notes.iter().any(|n| n.contains("HyperConnection down linears are stored in the lossless 12-bit form and read 482.9 MB per token in place of 643.6 MB")), "{notes:?}");
    // Per launch: 324 (or 320) rows of 15,360 packed bytes and 8 of row table, on top of the
    // 4-stream residual state the kernel reads and writes (4 bytes per residual element).
    let res = 4.0 * 10_240.0;
    for (name, launches, bf16_bytes, bf12_bytes) in [("hc_down_inject", 96.0, 6_635_520.0, 4_979_232.0), ("hc_down_final", 1.0, 6_553_600.0, 4_917_760.0)] {
        let op = |p: &Plan| p.ops.iter().find(|o| o.name == name).unwrap().clone();
        let (a, b) = (op(&bf16), op(&bf12));
        assert_eq!((a.bytes_per_token / launches - res, b.bytes_per_token / launches - res), (bf16_bytes, bf12_bytes), "{name}");
        assert!(b.shape.ends_with(" (12-bit rows)") && b.format == a.format, "{name}");
        let g = |p: &Plan| p.gemv.iter().find(|g| g.linear == name).unwrap().clone();
        let (x, y) = (g(&bf16), g(&bf12));
        assert!(y.bf12 && !x.bf12, "{name}");
        // The BF16 kernel's launch: one block of hidden / 8 = 320 threads per output row.
        assert_eq!((y.grid, y.warps_per_block, y.rows_per_warp, y.smem_bytes), (x.grid, x.warps_per_block, x.rows_per_warp, x.smem_bytes), "{name}");
        assert_eq!((y.warps_per_block, y.hc.as_ref().unwrap()), (10, x.hc.as_ref().unwrap()), "{name}");
        assert!((y.est_us / x.est_us - bf12_bytes / bf16_bytes).abs() < 1e-3, "{name}");
    }
    let total = |p: &Plan| p.ops.iter().filter(|o| o.name.starts_with("hc_down")).map(|o| o.bytes_per_token).sum::<f64>() - 97.0 * res;
    assert_eq!((total(&bf16), total(&bf12)), (643_563_520.0, 482_924_032.0));
    // The up kernel is unchanged.
    let up = |p: &Plan| serde_json::to_value(p.gemv.iter().find(|g| g.linear == "hc_up").unwrap()).unwrap();
    assert_eq!(up(&bf12), up(&bf16));
    let resident = (bf16.budget.weight_gib - bf12.budget.weight_gib) * (1u64 << 30) as f64;
    let head_saving = 1_271_398_400.0 - (955_535_360.0 + 8.0 + 4.0 * 1_241_600.0);
    assert!((resident - head_saving - DOWN_RESIDENT_SAVING).abs() < 64.0, "{resident}");
}

#[test]
fn a_mixer_with_another_stream_count_fails_planning_by_name() {
    let mut v = common::raw();
    v["text_config"]["hc_count"] = json!(2);
    let s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    assert!(stored(&s, Bf16Storage::Checkpoint).is_ok());
    let e = format!("{:#}", stored(&s, Bf16Storage::Bf12).unwrap_err());
    assert!(e.contains("hc_down_inject cannot be planned with BF16 storage bf12") && e.contains("4 streams, this one has 2") && e.contains("--bf16-storage checkpoint"), "{e}");
    // A tied head leaves the head ineligible; the unsupported mixer still fails planning, rather
    // than the plan succeeding with nothing packed (kernel-planning, "A tied head and an
    // unsupported mixer").
    v["tie_word_embeddings"] = json!(true);
    v["text_config"]["tie_word_embeddings"] = json!(true);
    let s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    let e = format!("{:#}", stored(&s, Bf16Storage::Bf12).unwrap_err());
    assert!(e.contains("hc_down_inject cannot be planned with BF16 storage bf12") && e.contains("4 streams, this one has 2"), "{e}");
}

#[test]
fn a_mixer_whose_shape_gets_no_down_kernel_fails_planning_by_name() {
    // Four streams of 128 (a 512-wide residual, which the by-thread layout holds) and a tied head,
    // so neither the stream count, the width nor the head check fails first: the down kernel needs
    // hidden a multiple of 256.
    let mut v = common::raw();
    v["text_config"]["hidden_size"] = json!(128);
    v["tie_word_embeddings"] = json!(true);
    v["text_config"]["tie_word_embeddings"] = json!(true);
    let s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    let e = format!("{:#}", stored(&s, Bf16Storage::Bf12).unwrap_err());
    assert!(e.contains("hc_down_inject cannot be planned with BF16 storage bf12") && e.contains("hidden a multiple of 256")
        && e.contains("this mixer has hidden 128") && e.contains("--bf16-storage checkpoint"), "{e}");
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
    assert!(notes.iter().any(|n| n.contains("lm_head is tied to the embedding") && n.contains("keeps its stored form")), "{notes:?}");
    assert!(notes.contains(&"BF16 storage bf12: packed in the lossless 12-bit form: hc_down_inject, hc_down_final"), "{notes:?}");
    // The head is planned as stored; only the down linears changed.
    let head = |p: &Plan| (serde_json::to_value(p.gemv.iter().find(|g| g.linear == "lm_head").unwrap()).unwrap(),
        serde_json::to_value(p.ops.iter().find(|o| o.name == "lm_head").unwrap()).unwrap());
    assert_eq!(head(&bf12), head(&bf16));
    assert!(bf12.gemv.iter().filter(|g| g.bf12).all(|g| g.linear.starts_with("hc_down")));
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
    // The BF16 GEMV stages the same activation, so checkpoint storage is not offered as the remedy.
    assert!(!e.contains("--bf16-storage"), "{e}");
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
    // Every manifest entry but the packed linears' is the same; the mixers at prefill rebuild their
    // packed down weights with one kernel and reorder their BF16 ones with another.
    let prepares = [codegen::HC_PREFILL_UNPACK_KERNEL, codegen::HC_PREFILL_REPACK_KERNEL];
    let has = |g: &codegen::Generated| prepares.map(|name| g.kernels.iter().any(|k| k.entry == name));
    assert_eq!((has(&g12), has(&g16)), ([true, false], [false, true]));
    let others = |g: &codegen::Generated| serde_json::to_value(g.kernels.iter().filter(|k| !prepares.contains(&k.entry.as_str()) && !PACKED.iter().any(|p| k.entry == format!("gemv_{p}"))).collect::<Vec<_>>()).unwrap();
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
    // A manifest and a plan that disagree on the head's storage alone do not bind.
    let mut head_only = bf12.clone();
    head_only.gemv.iter_mut().filter(|g| g.linear.starts_with("hc_down")).for_each(|g| g.bf12 = false);
    let g_head = codegen::generate(&head_only);
    assert!(DecodeProgram::build(&head_only, 1).unwrap().bind(&g16).unwrap_err().to_string().contains("gemv_lm_head"));
    assert!(p16.bind(&g_head).unwrap_err().to_string().contains("gemv_lm_head"));
    // The arena is the same: only weights changed.
    assert_eq!(p12.arena(&b12, 4096, 1).unwrap().bytes(), p16.arena(&b16, 4096, 1).unwrap().bytes());
}

#[test]
fn packed_down_linears_get_the_12_bit_down_kernel_and_no_bf16_down_kernel() {
    let s = flash_next();
    let (bf16, bf12) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    let (g16, g12) = (codegen::generate(&bf16), codegen::generate(&bf12));
    let entry = |g: &codegen::Generated, e: &str| g.kernels.iter().find(|k| k.entry == e).unwrap().clone();
    let (src16, src12) = (model_cu(&g16), model_cu(&g12));
    for e in ["gemv_hc_down_inject", "gemv_hc_down_final"] {
        let (k16, k12) = (entry(&g16, e), entry(&g12, e));
        assert_eq!(k16.args, codegen::HC_DOWN_ARGS.to_vec());
        assert_eq!(k12.args, ["P_down", "table_down", "escapes_down", "P_inject", "table_inject", "escapes_inject",
            "state", "block_output", "injection", "norm_weight", "state_out", "normalized", "y"]);
        // The BF16 kernel's launch: one block of 320 threads per output row.
        assert_eq!((k12.status, k12.grid, k12.block, k12.dyn_smem), ("generated", k16.grid, k16.block, k16.dyn_smem), "{e}");
        assert_eq!(src12.matches(&format!("\n{e}(")).count(), 1, "{e}");
        assert!(src12.contains(&format!("{e}(const unsigned char* __restrict__ Pd, const unsigned* __restrict__ Td, const unsigned* __restrict__ Ed,")), "{e}");
        assert!(src16.contains(&format!("{e}(const bf16* __restrict__ Wd")) && !src12.contains(&format!("{e}(const bf16* __restrict__ Wd")), "{e}");
        // Thread t's three packed loads and the row's base come before the wait, the step's data after it.
        let body = codegen::kernel_body(src12, e).unwrap();
        let wait = body.find("pdl_entry();").unwrap();
        for load in ["__ldcs(reinterpret_cast<const uint4*>(pr) + 2 * t)", "__ldcs(reinterpret_cast<const uint4*>(pr) + 2 * t + 1)",
            "__ldcs(reinterpret_cast<const uint4*>(pr + R) + t)", "__ldg(range + 1)"] {
            assert!(body.find(load).is_some_and(|i| i < wait), "{e}: {load}");
        }
        assert_eq!(body.matches("__ldcs(").count(), 3, "{e}: 3 loads of packed bytes where the BF16 kernel issues 4");
        for step in ["state)[", "block)[", "inj[s]"] {
            assert!(body.find(step).is_some_and(|i| i > wait), "{e}: {step} is read after the wait");
        }
        assert!(body.contains("decode8(") && body.contains("p = fmaf(we[j], __bfloat162float(v[j]), p);"), "{e}");
    }
    // The source holds no BF16 down kernel at all, and the 12-bit kernel's constants are Flash Next's.
    assert!(!src12.contains("const bf16* __restrict__ Wd") && src16.contains("const bf16* __restrict__ Wd"));
    assert!(src12.contains("constexpr int N = 324, H = 2560, S = 4, L = 320, R = S * H, HC = H / 8, NW = HC / 32, ROW = R + R / 2;"));
    // Both wait for their predecessor, as the BF16 kernels do.
    for e in ["gemv_hc_down_inject", "gemv_hc_down_final"] {
        assert!(g12.pdl.iter().any(|p| p == e) && g16.pdl.iter().any(|p| p == e), "{e}");
    }
    // The up kernel is unchanged, entry and source.
    assert_eq!(serde_json::to_value(entry(&g12, "gemv_hc_up")).unwrap(), serde_json::to_value(entry(&g16, "gemv_hc_up")).unwrap());
    assert_eq!(codegen::kernel_body(src12, "gemv_hc_up"), codegen::kernel_body(src16, "gemv_hc_up"));
    codegen::require_generated_for(&bf12, &g12).unwrap();
}

#[test]
fn a_packed_hyperconnection_linear_without_a_12_bit_kernel_stays_planned() {
    // hc_up is not eligible; a plan edited to pack it gets no kernel, never the BF16 up kernel.
    let mut p = stored(&flash_next(), Bf16Storage::Bf12).unwrap();
    p.gemv.iter_mut().find(|g| g.linear == "hc_up").unwrap().bf12 = true;
    let g = codegen::generate(&p);
    let k = g.kernels.iter().find(|k| k.entry == "gemv_hc_up").unwrap();
    assert_eq!(k.status, "planned");
    assert!(!model_cu(&g).contains("\ngemv_hc_up("));
}

#[test]
fn every_mixer_stage_binds_both_matrices_packed_by_thread() {
    use sparkforge::engine::binding::Buffer;
    use sparkforge::engine::program::{DecodeProgram, Stage};
    let s = flash_next();
    let (bf16, bf12) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    let (g16, g12) = (codegen::generate(&bf16), codegen::generate(&bf12));
    let (p16, p12) = (DecodeProgram::build(&bf16, 1).unwrap(), DecodeProgram::build(&bf12, 1).unwrap());
    let (b16, b12) = (p16.bind(&g16).unwrap(), p12.bind(&g12).unwrap());
    b12.require_complete().unwrap();
    let downs = |b: &sparkforge::engine::binding::BoundDecode<'_>| b.launches.iter().filter(|l| l.kernel.entry.starts_with("gemv_hc_down")).map(|l| (l.stage, l.kernel.entry.clone(), l.args.clone(), l.pdl)).collect::<Vec<_>>();
    let (d16, d12) = (downs(&b16), downs(&b12));
    // 96 injecting mixers and the final one, in the same stages and order, each still behind a PDL edge.
    assert_eq!(d12.len(), 97);
    assert_eq!(d12.iter().filter(|d| d.1 == "gemv_hc_down_final").count(), 1);
    for ((stage, e, args, pdl), (stage16, e16, args16, pdl16)) in d12.iter().zip(&d16) {
        assert_eq!((stage, e, pdl), (stage16, e16, pdl16));
        let p = |name| Buffer::Packed(*stage, name);
        assert_eq!(args[..3], [p("input_mix_weight_down.weight.bf12_by_thread"), p("input_mix_weight_down.weight.bf12_table"), p("input_mix_weight_down.weight.bf12_escapes")], "{stage:?}");
        if *stage == Stage::MixFinal {
            assert_eq!(args[3..6], [Buffer::Null; 3], "the final mixer has no injection matrix");
            assert_eq!(args16[1], Buffer::Null);
        } else {
            assert_eq!(args[3..6], [p("block_inject_weight.weight.bf12_by_thread"), p("block_inject_weight.weight.bf12_table"), p("block_inject_weight.weight.bf12_escapes")], "{stage:?}");
            assert_eq!(args16[1], Buffer::Weight(*stage, "block_inject_weight.weight"));
        }
        assert_eq!(args16[0], Buffer::Weight(*stage, "input_mix_weight_down.weight"));
        assert_eq!(args[6..], args16[2..], "{stage:?}: the same state, block, injection, norm and outputs");
    }
    assert_eq!(d12[0].2[0].checkpoint_name().as_deref(), Some("layers.0.attn_hyper_connection.input_mix_weight_down.weight.bf12_by_thread"));
    // The arena is the same: only weights changed.
    assert_eq!(p12.arena(&b12, 4096, 1).unwrap().bytes(), p16.arena(&b16, 4096, 1).unwrap().bytes());
    // A manifest and a plan that disagree on the down linears' storage do not bind.
    let mut head_only = bf12.clone();
    head_only.gemv.iter_mut().filter(|g| g.linear.starts_with("hc_down")).for_each(|g| g.bf12 = false);
    let e = DecodeProgram::build(&head_only, 1).unwrap().bind(&g12).unwrap_err().to_string();
    assert!(e.contains("gemv_hc_down"), "{e}");
    let mut down_only = bf16.clone();
    down_only.gemv.iter_mut().filter(|g| g.linear.starts_with("hc_down")).for_each(|g| g.bf12 = true);
    let e = DecodeProgram::build(&down_only, 1).unwrap().bind(&g16).unwrap_err().to_string();
    assert!(e.contains("gemv_hc_down"), "{e}");
}

/// `p`'s JSON with the storage name in its notes replaced by `bf12`.
fn as_bf12(p: &Plan) -> String {
    serde_json::to_string(p).unwrap().replace("BF16 storage auto:", "BF16 storage bf12:")
}

#[test]
fn flash_next_under_auto_is_flash_next_under_bf12_apart_from_the_notes() {
    let s = flash_next();
    let (auto, bf12) = (stored(&s, Bf16Storage::Auto).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    assert_eq!(as_bf12(&auto), serde_json::to_string(&bf12).unwrap());
    assert!(storage_notes(&auto).iter().all(|n| n.starts_with("BF16 storage auto: ")), "{:?}", storage_notes(&auto));
    assert!(storage_notes(&auto).contains(&"BF16 storage auto: packed in the lossless 12-bit form: lm_head, hc_down_inject, hc_down_final"));
    assert_eq!(codegen::generate(&auto).files, codegen::generate(&bf12).files);
}

#[test]
fn a_model_with_no_hybrid_mixer_plans_under_auto_as_stored_with_no_note() {
    for config in ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json"] {
        let s = ModelSpec::from_json(&std::fs::read_to_string(config).unwrap(), None).unwrap();
        assert!(s.hybrid.is_none(), "{config}");
        let (bf16, auto) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Auto).unwrap());
        assert_eq!(serde_json::to_string(&auto).unwrap(), serde_json::to_string(&bf16).unwrap(), "{config}");
        assert!(storage_notes(&auto).is_empty(), "{config}");
    }
}

#[test]
fn a_tied_dense_model_plans_under_auto_as_stored_with_no_note() {
    // A dense model has no hybrid mixer, so a tied head adds no note under `auto` (kernel-planning
    // "A model that is not hybrid keeps its plan by default"); `bf12` still says nothing is packed.
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap()).unwrap();
    v["tie_word_embeddings"] = json!(true);
    let s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    assert!(s.tie_embeddings && s.hybrid.is_none());
    let (bf16, auto, bf12) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Auto).unwrap(), stored(&s, Bf16Storage::Bf12).unwrap());
    assert_eq!(serde_json::to_string(&auto).unwrap(), serde_json::to_string(&bf16).unwrap());
    assert!(storage_notes(&auto).is_empty());
    assert!(storage_notes(&bf12).iter().any(|n| n.contains("nothing is packed")), "{:?}", storage_notes(&bf12));
}

#[test]
fn a_head_width_with_no_12_bit_layout_keeps_its_stored_form_under_auto() {
    // Four streams of 256: the down linears take the 12-bit down kernel, the head (K = 256) has no
    // by-lane layout.
    let mut v = common::raw();
    v["text_config"]["hidden_size"] = json!(256);
    let s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    let (bf16, auto) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Auto).unwrap());
    let notes = storage_notes(&auto);
    assert!(notes.iter().any(|n| n.starts_with("BF16 storage auto: lm_head (K = 256) keeps its stored form: ") && n.contains("multiple of 512")
        && !n.contains("--bf16-storage")), "{notes:?}");
    assert!(notes.contains(&"BF16 storage auto: packed in the lossless 12-bit form: hc_down_inject, hc_down_final"), "{notes:?}");
    let head = |p: &Plan| (serde_json::to_value(p.gemv.iter().find(|g| g.linear == "lm_head").unwrap()).unwrap(),
        serde_json::to_value(p.ops.iter().find(|o| o.name == "lm_head").unwrap()).unwrap());
    assert_eq!(head(&auto), head(&bf16), "the head keeps its BF16 GEMV and bytes");
    let packed: std::collections::BTreeSet<&str> = auto.gemv.iter().filter(|g| g.bf12).map(|g| g.linear.as_str()).collect();
    assert_eq!(packed, ["hc_down_inject", "hc_down_final"].into_iter().collect());
    let e = format!("{:#}", stored(&s, Bf16Storage::Bf12).unwrap_err());
    assert!(e.contains("lm_head (K = 256) cannot be planned with BF16 storage bf12") && e.contains("--bf16-storage checkpoint"), "{e}");
}

#[test]
fn a_mixer_with_another_stream_count_keeps_its_down_linears_under_auto() {
    let mut v = common::raw();
    v["text_config"]["hc_count"] = json!(2);
    let s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    let (bf16, auto) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Auto).unwrap());
    let notes = storage_notes(&auto);
    for name in ["hc_down_inject", "hc_down_final"] {
        assert!(notes.iter().any(|n| n.starts_with(&format!("BF16 storage auto: {name} keeps its stored form: ")) && n.contains("4 streams, this one has 2")), "{name}: {notes:?}");
    }
    assert!(notes.contains(&"BF16 storage auto: packed in the lossless 12-bit form: lm_head"), "{notes:?}");
    let downs = |p: &Plan| serde_json::to_value(p.gemv.iter().filter(|g| g.linear.starts_with("hc_down")).collect::<Vec<_>>()).unwrap();
    assert_eq!(downs(&auto), downs(&bf16), "the down linears keep the BF16 down kernel");
    assert!(stored(&s, Bf16Storage::Bf12).is_err());
}

#[test]
fn a_mixer_shape_with_no_down_kernel_keeps_its_down_linears_under_auto() {
    // Four streams of 128 and a tied head: nothing is eligible that a 12-bit kernel takes.
    let mut v = common::raw();
    v["text_config"]["hidden_size"] = json!(128);
    v["tie_word_embeddings"] = json!(true);
    v["text_config"]["tie_word_embeddings"] = json!(true);
    let s = ModelSpec::from_json(&v.to_string(), None).unwrap();
    let (bf16, auto) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Auto).unwrap());
    let notes = storage_notes(&auto);
    for name in ["hc_down_inject", "hc_down_final"] {
        assert!(notes.iter().any(|n| n.starts_with(&format!("BF16 storage auto: {name} keeps its stored form: ")) && n.contains("this mixer has hidden 128")), "{name}: {notes:?}");
    }
    assert!(notes.last().unwrap().ends_with("; nothing is packed"), "{notes:?}");
    assert_eq!(without_notes(&auto), without_notes(&bf16));
    assert!(auto.gemv.iter().all(|g| !g.bf12));
    assert!(stored(&s, Bf16Storage::Bf12).is_err());
}

#[test]
fn the_tiny_hybrid_plans_under_auto_with_nothing_packed() {
    // hidden 64: no head layout and no down kernel; the CLI's default plans it.
    let s = ModelSpec::from_json(&common::tiny_config().to_string(), None).unwrap();
    let (bf16, auto) = (stored(&s, Bf16Storage::Checkpoint).unwrap(), stored(&s, Bf16Storage::Auto).unwrap());
    assert_eq!(without_notes(&auto), without_notes(&bf16));
    let notes = storage_notes(&auto);
    assert!(notes.iter().any(|n| n.contains("lm_head (K = 64) keeps its stored form")) && notes.last().unwrap().ends_with("; nothing is packed"), "{notes:?}");
    assert!(stored(&s, Bf16Storage::Bf12).is_err());
}

fn plan_cli(args: &[&str]) -> String {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge")).arg("plan").args(args).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn the_cli_plans_flash_next_in_12_bits_by_default_and_as_stored_with_checkpoint() {
    let config = "configs/qwen3.8-flash-next-nvfp4.json";
    let default = plan_cli(&[config]);
    assert!(default.contains("note: BF16 storage auto: packed in the lossless 12-bit form: lm_head, hc_down_inject, hc_down_final"), "{default}");
    for name in PACKED {
        assert!(default.lines().any(|l| l.trim_start().starts_with(&format!("{name} ")) && l.contains("(12-bit rows)")), "{name}: {default}");
    }
    assert!(default.contains("(6.861 GB context-free)"), "{default}");
    let checkpoint = plan_cli(&[config, "--bf16-storage", "checkpoint"]);
    assert!(checkpoint.contains("(7.338 GB context-free)") && !checkpoint.contains("12-bit") && !checkpoint.contains("BF16 storage"), "{checkpoint}");
    // A dense model's default plan is its checkpoint plan.
    assert_eq!(plan_cli(&["configs/llama-3.1-8b.json"]), plan_cli(&["configs/llama-3.1-8b.json", "--bf16-storage", "checkpoint"]));
}

/// `generate --serve-steps` on a dense model refuses a packing storage option, which only Flash Next
/// decode takes, and accepts no option or an explicit `checkpoint`, as before `auto`. The checkpoint
/// holds one tensor, so an accepted option fails on the missing ones.
#[cfg(feature = "cuda")]
#[test]
fn serve_steps_refuses_a_packing_storage_option_for_a_dense_model() {
    let config: Value = serde_json::from_str(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap()).unwrap();
    let dir = common::write_hybrid("serve_steps_dense", &config, &[("model.embed_tokens.weight".into(), "BF16", vec![2, 2])], &[]);
    let run = |extra: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge"))
            .arg("generate").arg(&dir).arg("--serve-steps").args(extra).output().unwrap();
        assert!(!out.status.success());
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    for storage in ["bf12", "auto"] {
        let e = run(&["--bf16-storage", storage]);
        assert!(e.contains("--bf16-storage bf12 and auto apply to Flash Next decode"), "{storage}: {e}");
    }
    for extra in [&[][..], &["--bf16-storage", "checkpoint"][..]] {
        let e = run(extra);
        assert!(!e.contains("--bf16-storage") && e.contains("model."), "{extra:?}: {e}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

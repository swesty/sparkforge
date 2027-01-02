//! Verify widths (`PlanOpts::verify_rows`, `--verify-rows`): the option's normalization and range,
//! a plan without it unchanged, and the BF16 and MXFP8 width variants it plans and generates.
use sha2::Digest;
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, Plan, PlanOpts};
use sparkforge::{codegen, target::GB10};

const CONFIGS: [&str; 4] = [
    "configs/inkling-2-mini.json",
    "configs/llama-3.1-8b.json",
    "configs/qwen3-30b-a3b.json",
    "configs/qwen3.8-flash-next-nvfp4.json",
];

fn spec(config: &str) -> ModelSpec {
    ModelSpec::from_json(&std::fs::read_to_string(config).unwrap(), None).unwrap()
}

fn widths(config: &str, rows: &[u32]) -> anyhow::Result<Plan> {
    plan::build_stored(&spec(config), &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: rows.to_vec(), mtp: None }, plan::Bf16Storage::Checkpoint)
}

/// The width M of a width-variant entry `<kernel>_m<M>`, or `None` for any other entry.
fn width_of(entry: &str) -> Option<u32> {
    let (_, m) = entry.rsplit_once("_m")?;
    m.parse().ok()
}

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

#[test]
fn widths_are_sorted_and_deduplicated() {
    assert_eq!(plan::verify_widths(&[8, 5, 5, 4]).unwrap(), vec![4, 5, 8]);
    assert_eq!(widths(FLASH_NEXT, &[8, 5, 5, 4]).unwrap().verify_rows, vec![4, 5, 8]);
}

#[test]
fn a_width_outside_2_to_8_is_refused_by_name() {
    for bad in [0u32, 1, 9] {
        let e = widths(FLASH_NEXT, &[4, bad]).unwrap_err().to_string();
        assert!(e.contains(&format!("verify width {bad} ")) && e.contains("2..8"), "{e}");
    }
}

/// With no widths, every config's plan.json and generated source are main's from before the option
/// (`0aec3f1`, `sparkforge plan <config> --json --ctx 4096 --bf16-storage checkpoint` and
/// `sparkforge emit <config> --ctx 4096 --bf16-storage checkpoint`), plus the MoE-layer prefill plan
/// merged after it (SHA-777: Flash Next's `moe_layer_prefill` and its layer kernels, Inkling's note
/// that it gets none; the other two are unchanged), SHA-1323's change to the grouped prefill GEMMs
/// of both, the MXFP8 prefill GEMMs (SHA-776: Flash Next's `mx8_gemm` and their kernels; the
/// other three are unchanged), the token embedding and PLE prefill stages (SHA-1364: Flash Next's
/// `input_prefill` and its kernels; the other three are unchanged), the mixers at prefill
/// (SHA-1360: Flash Next's `hc_prefill` and its kernels; the other three are unchanged), QSA at
/// prefill (SHA-757: Flash Next's `qsa_prefill` and its kernels; the other three are unchanged), Gated DeltaNet
/// at prefill (SHA-778: Flash Next's `gdn_prefill` and its kernel; the other three are unchanged), and the MXFP8 shared expert in
/// the MoE-layer prefill plan (SHA-1349: Flash Next loses three BF16 kernels, and Inkling's note that it has no such plan is
/// reworded; the other two are unchanged). SHA-1407 changes only the source of `qsa_prefill_attention`. SHA-1429 adds
/// Flash Next's folded shared-expert kernels and changes its layer plan's scratch. SHA-1455 changes Flash Next's
/// grouped `down` and its plan, adds that plan's `down_stationary` to Inkling's, and moves Inkling's `down` output
/// code into a function both forms share; the other two are unchanged. SHA-1430 plans
/// and generates Flash Next's one-pass mixer. SHA-775 changes only Flash Next's source (its QSA indexer ring with a slot count
/// of its own, which QSA prefill indexes too: R slots and the same sums without a width, its index RoPE with both products'
/// rounding written out, as QSA prefill's, and the HyperConnection up's step inputs as plain pointers). SHA-1315 changes only
/// Flash Next's source (its QSA sparse attention on tensor cores). SHA-1466 makes the waiting kernels of every config read
/// step data through plain pointers and loads; no plan changes. SHA-1457 adds Flash Next's prefill kernels that write
/// MXFP8 and merges its MoE layer's two quantizers. SHA-1458 adds Flash Next's `ple_prefill_rows`; no plan changes. SHA-1597
/// changes only Flash Next's source (its prefill mixers take streams in tiles and reordered down weights). SHA-1588 gives the
/// grouped `gate_up` of Flash Next and Inkling at BM 128 two gate/up pairs a 512-thread block (the source, and the plans'
/// `gate_up_pairs`, stages and shared memory). SHA-1621 changes only Flash Next's source (a prefill mixer can leave its
/// streams to the next one). The digests are the first 16 hex digits of plan.json's SHA-256 and the cache key.
#[test]
fn no_widths_plans_and_generates_what_main_did() {
    for (config, key, plan_digest) in [
        ("configs/inkling-2-mini.json", "d773edc299a19163", "88a6c48f31163794"),
        ("configs/llama-3.1-8b.json", "49adf2582b2c7199", "38dd66a92c46ab05"),
        ("configs/qwen3-30b-a3b.json", "9a523785302552ea", "8952eb435e5c9855"),
        ("configs/qwen3.8-flash-next-nvfp4.json", "0342e92b3561218c", "38846b4bedf30c72"),
    ] {
        let p = widths(config, &[]).unwrap();
        let text = serde_json::to_string_pretty(&p).unwrap();
        assert!(!text.contains("verify_rows") && !text.contains("gemv_widths") && !text.contains("\"rows\""), "{config}: the plan names no width");
        let digest: String = sha2::Sha256::digest(text.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect();
        assert_eq!(digest, plan_digest, "{config}: plan.json");
        let g = codegen::generate(&p);
        assert_eq!(g.cache_key, key, "{config}: generated source");
        assert!(!g.kernels.iter().any(|k| width_of(&k.entry).is_some()), "{config}: no width entry");
    }
}

#[test]
fn every_config_plans_and_generates_at_every_width() {
    for config in CONFIGS {
        let p = widths(config, &[2, 3, 4, 5, 6, 7, 8]).unwrap();
        let g = codegen::generate(&p);
        let mut seen = 0;
        for k in g.kernels.iter().filter(|k| k.status == "generated") {
            let Some(m) = width_of(&k.entry) else { continue };
            seen += 1;
            let src = codegen::kernel_body(&g.files[0].1, &k.entry);
            assert!(src.is_some(), "{config}: {} has no source", k.entry);
            // The two F9 kernels of a width share one namespace; the recurrence takes M in its body.
            if k.entry.starts_with("gdn_recurrence_m") {
                assert!(src.unwrap().contains(&format!("constexpr int M = {m}, ")), "{config}: {}", k.entry);
                continue;
            }
            let name = if k.entry.starts_with("moe_mixed_") { format!("moe_mixed_m{m}") } else { k.entry.clone() };
            let ns = g.files[0].1.split(&format!("namespace {name}_ns {{\n")).nth(1).unwrap_or_else(|| panic!("{config}: {} has no namespace", k.entry));
            let consts = ns.split('}').next().unwrap();
            assert!(consts.contains(&format!(", M = {m};")) || consts.contains(&format!(", M = {m},")), "{config}: {}", k.entry);
            assert!((2..=8).contains(&m), "{}", k.entry);
        }
        assert!(seen > 0, "{config}: no width variant generated");
    }
}

fn variant<'a>(p: &'a Plan, linear: &str, rows: u32) -> &'a plan::GemvPlan {
    p.gemv_widths.iter().find(|g| g.linear == linear && g.rows == rows).unwrap_or_else(|| panic!("{linear} at width {rows}"))
}

fn one<'a>(p: &'a Plan, linear: &str) -> &'a plan::GemvPlan {
    p.gemv.iter().find(|g| g.linear == linear).unwrap()
}

#[test]
fn flash_next_lm_head_at_width_8_takes_2_rows_per_warp() {
    let p = widths(FLASH_NEXT, &[4, 5, 8]).unwrap();
    assert_eq!(one(&p, "lm_head").rows_per_warp, 4);
    // The first of 4, 2, 1 with rows per warp x M <= 16 that keeps 4 blocks per SM.
    assert_eq!([4, 5, 8].map(|m| variant(&p, "lm_head", m).rows_per_warp), [4, 2, 2]);
    assert_eq!(variant(&p, "lm_head", 8).grid, 248_320 / (8 * 2));
}

/// kernel-planning "An MXFP8 width variant with long rows computes 64 output rows a block": the two
/// projections with 6,144-long rows from width 3 (at 2 their rows fit whole), no other, every output row
/// covered once.
#[test]
fn flash_next_mxfp8_widths_over_long_rows_take_64_rows_a_block() {
    let all = [2, 3, 4, 5, 6, 7, 8];
    let p = widths(FLASH_NEXT, &all).unwrap();
    for w in p.gemv_widths.iter().filter(|w| w.mxfp8) {
        let long = ["gdn_out_proj", "qsa_o_proj"].contains(&w.linear.as_str()) && w.rows > 2;
        let want = if long { (16, 4, 40, plan::Staging::Chunked, w.rows * 1024) } else { (8, 1, w.n.div_ceil(8), w.staging, w.smem_bytes) };
        assert_eq!((w.warps_per_block, w.rows_per_warp, w.grid, w.staging, w.smem_bytes), want, "{} at {}", w.linear, w.rows);
        assert!(long || w.staging != plan::Staging::Chunked, "{} at {}", w.linear, w.rows);
    }
    assert_eq!((variant(&p, "gdn_out_proj", 2).staging, variant(&p, "gdn_out_proj", 2).smem_bytes), (plan::Staging::Whole, 24_576));
    let g = codegen::generate(&p);
    let k = g.kernels.iter().find(|k| k.entry == "gemv_gdn_out_proj_m8").unwrap();
    assert_eq!((k.status, k.grid, k.block, k.dyn_smem), ("generated", [40, 1, 1], 512, 8192));
    let body = codegen::kernel_body(&g.files[0].1, "gemv_gdn_out_proj_m8").unwrap();
    assert!(body.contains("for (int t = 0; t < K; t += KT)") && !body.contains("return;"), "every warp meets each tile's barriers");
}

/// The long-row shape is left to the rule for short rows where it does not fit the matrix: a fused
/// `gdn_in_proj`, K below the threshold or not whole tiles, N not whole warps, or too few blocks.
#[test]
fn a_long_row_projection_that_does_not_fit_the_64_row_block_keeps_one_row_per_warp() {
    let p = widths(FLASH_NEXT, &[]).unwrap();
    let shape = |edit: &dyn Fn(&mut plan::GemvPlan)| {
        let mut g = one(&p, "gdn_out_proj").clone();
        edit(&mut g);
        let w = plan::plan_gemv_width(&g, 8, &GB10, &mut vec![]).unwrap();
        (w.warps_per_block, w.rows_per_warp, w.staging)
    };
    let (long, short) = ((16, 4, plan::Staging::Chunked), (8, 1, plan::Staging::Direct));
    assert_eq!(shape(&|_| ()), long);
    assert_eq!(shape(&|g| g.k = 4096), long);
    assert_eq!(shape(&|g| g.linear = "gdn_in_proj".into()), short);
    assert_eq!(shape(&|g| g.k = 3584), short);
    assert_eq!(shape(&|g| g.k = 6176), short);
    assert_eq!(shape(&|g| g.n = 2562), short);
    assert_eq!(shape(&|g| g.n = 2496), short);
}

/// kernel-planning "A wide HyperConnection down computes two output rows a block": at width 8, for
/// both downs, with every row still covered once and the M = 1 grid below it.
#[test]
fn a_hyperconnection_down_takes_two_rows_a_block_at_width_8() {
    let p = widths(FLASH_NEXT, &[7, 8]).unwrap();
    let g = codegen::generate(&p);
    for l in ["hc_down_inject", "hc_down_final"] {
        let m1 = one(&p, l);
        for (m, rpb) in [(7, 1), (8, 2)] {
            let w = variant(&p, l, m);
            assert_eq!((w.rows_per_warp, w.grid, w.hc.as_ref().unwrap().grid), (rpb, m1.n / rpb, [m1.n / rpb, 1, 1]), "{l} at {m}");
            let k = g.kernels.iter().find(|k| k.entry == format!("gemv_{l}_m{m}")).unwrap();
            assert_eq!((k.status, k.grid), ("generated", [m1.n / rpb, 1, 1]), "{l} at {m}");
            let ns = g.files[0].1.split(&format!("namespace gemv_{l}_m{m}_ns {{\n")).nth(1).unwrap();
            assert!(ns.contains(&format!(", M = {m}, YS = 324, RB = {rpb}, ")), "{l} at {m}");
        }
    }
    assert_eq!(variant(&p, "hc_up", 8).grid, one(&p, "hc_up").grid);
    // A matrix with an odd number of rows keeps one row a block.
    let mut odd = one(&p, "hc_down_final").clone();
    odd.n -= 1;
    odd.hc.as_mut().unwrap().lowrank -= 1;
    assert_eq!(plan::plan_gemv_width(&odd, 8, &GB10, &mut vec![]).unwrap().rows_per_warp, 1);
}

/// kernel-planning "The GDN recurrence" at every width, "records its log bytes", and kernel-codegen
/// "The logged recurrence updates can be applied alone".
#[test]
fn flash_next_recurrence_has_width_variants_and_a_fold() {
    let p = widths(FLASH_NEXT, &[2, 5, 8]).unwrap();
    let d = p.gdn.as_ref().unwrap();
    assert_eq!(p.gdn_widths.iter().map(|w| w.rows).collect::<Vec<_>>(), [2, 5, 8]);
    for w in &p.gdn_widths {
        assert_eq!((w.log_token_bytes, w.log_bytes), (49_344, 8 * 49_344), "a decay, 128 keys and 128 gains for 48 heads, 8 tokens at every width");
        assert_eq!((w.ctas, w.warps, w.smem_bytes), (d.ctas, d.warps, 8 * d.warps));
    }
    let g = codegen::generate(&p);
    let entry = |e: &str| g.kernels.iter().find(|k| k.entry == e).unwrap_or_else(|| panic!("{e} missing"));
    let one = entry("gdn_recurrence");
    for m in [2, 5, 8] {
        let k = entry(&format!("gdn_recurrence_m{m}"));
        assert_eq!((k.status, k.grid, k.block, k.dyn_smem), ("generated", one.grid, one.block, 0));
        assert_eq!(k.args, ["in", "A_log", "dt_bias", "norm_w", "state", "log", "accepted", "y"]);
    }
    let f = entry("gdn_state_fold");
    assert_eq!((f.status, f.grid, f.args.clone()), ("generated", one.grid, vec!["state", "log", "accepted"]));
    let none = widths(FLASH_NEXT, &[]).unwrap();
    assert!(none.gdn_widths.is_empty() && !codegen::generate(&none).kernels.iter().any(|k| k.entry == "gdn_state_fold"));
}

/// kernel-planning "The width-M gate/up reserves shared memory for one block per SM".
#[test]
fn flash_next_width_gate_up_runs_one_block_per_sm_and_down_two() {
    let p = widths(FLASH_NEXT, &[2, 3, 4, 5, 6, 7, 8]).unwrap();
    let (l, fits) = (p.moe_layer.as_ref().unwrap(), |smem: u32| GB10.smem_per_sm / (smem + plan::SMEM_RESERVED_PER_BLOCK));
    assert_eq!(p.moe_mixed_widths.len(), 7);
    for w in &p.moe_mixed_widths {
        assert_eq!(fits(w.gu_smem_bytes), 1, "gate/up at {}", w.rows);
        assert!(fits(w.dn_smem_bytes) >= 2, "down at {}", w.rows);
        assert!(w.gu_smem_bytes >= 2 * w.rows * l.hidden && w.gu_smem_bytes <= GB10.smem_per_block_optin);
        assert_eq!(w.dn_smem_bytes, 2 * w.rows * l.inter);
    }
}

/// kernel-planning "Tiles that do not fill whole blocks": 4 tiles of 64 outputs per group, so 8
/// consecutive warps reach into at most 3 groups.
#[test]
fn a_width_down_reserves_every_group_and_split_its_block_reaches() {
    let mut c: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(FLASH_NEXT).unwrap()).unwrap();
    let t = c["text_config"].as_object_mut().unwrap();
    for (key, value) in [("hidden_size", 256), ("moe_intermediate_size", 64), ("shared_expert_intermediate_size", 64), ("num_experts", 128)] {
        t.insert(key.into(), value.into());
    }
    let s = ModelSpec::from_json(&c.to_string(), None).unwrap();
    let p = plan::build(&s, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![2], mtp: None });
    let (f, w) = (p.moe_layer.as_ref().unwrap().mixed.as_ref().unwrap(), &p.moe_mixed_widths[0]);
    assert_eq!(w.dn_smem_bytes, 3 * 32 * w.rows * f.dn_kt_per_split);
    assert!(w.dn_smem_bytes > 2 * w.rows * 64);
}

/// A row's region of the width router holds its activations, or its most possible candidates when
/// those take more (design D5).
#[test]
fn a_width_router_region_holds_a_row_and_its_candidates() {
    // Flash Next: 5,120 B of x against 8 x min(10 x 16, 512) = 1,280 B of candidates.
    assert_eq!([2, 5, 8].map(|m| plan::moe_router_width_smem(512, 2560, 10, m).0), [2 * 5120, 5 * 5120, 8 * 5120]);
    // A narrow model with many experts: 8 x min(10 x 32, 1,024) = 2,560 B against 512 B.
    assert_eq!(plan::moe_router_width_smem(1024, 256, 10, 5).0, 5 * 2560);
}

#[test]
fn a_width_variant_reads_its_m1_bytes_and_stages_m_rows() {
    let p = widths(FLASH_NEXT, &[5, 8]).unwrap();
    for w in &p.gemv_widths {
        let g = one(&p, &w.linear);
        assert_eq!((w.n, w.k, w.est_us, w.mxfp8), (g.n, g.k, g.est_us, g.mxfp8), "{} at {}", w.linear, w.rows);
        // A GEMV stages M activation rows, whole or 512 columns at a time, unless it reads them
        // through L1 and L2; a HyperConnection kernel's per-token scratch is static.
        let smem = match (w.hc.is_some(), w.staging) {
            (true, _) => g.smem_bytes,
            (false, plan::Staging::Direct) => 0,
            (false, plan::Staging::Chunked) => w.rows * 512 * 2,
            (false, plan::Staging::Whole) => w.rows * w.k * 2,
        };
        assert_eq!(w.smem_bytes, smem, "{} at {}", w.linear, w.rows);
    }
    // gdn_out_proj at width 8 would stage 98,304 B, one CTA per SM; its tiles take 8,192 B.
    assert_eq!(plan::Staging::Whole.smem_bytes(variant(&p, "gdn_out_proj", 8)), 98_304);
    assert_eq!((variant(&p, "gdn_out_proj", 8).staging, variant(&p, "gdn_out_proj", 8).smem_bytes), (plan::Staging::Chunked, 8192));
    assert!(!p.notes.iter().any(|n| n.contains("_m8 stages")), "no shared-memory note: {:?}", p.notes);
}

/// The leak control stages x whole even for a variant planned to stage it in tiles, and its module
/// records that shared memory, which `verify` launches it with.
#[test]
fn the_leak_control_of_a_tiled_variant_stages_x_with_its_own_shared_memory() {
    let p = widths(FLASH_NEXT, &[4]).unwrap();
    let w = variant(&p, "gdn_out_proj", 4);
    assert_eq!((w.staging, w.smem_bytes), (plan::Staging::Chunked, 4096));
    let leaky = codegen::leaky_width_module(&p, w, 3, 2);
    assert_eq!(leaky.kernels[0].dyn_smem, 4 * 6144 * 2);
    let body = codegen::kernel_body(&leaky.files[0].1, "gemv_gdn_out_proj_m4").unwrap();
    assert!(body.contains("extern __shared__ uint4 xs[];") && body.contains("xs[2 * (K / 8)] = xs[3 * (K / 8)]"));
}

/// Design D4: an MXFP8 variant reads x through L1 and L2 where its staged rows would fit fewer
/// than 3 CTAs per SM (102,400 B per SM, 1,024 B reserved a block), unless its rows are long enough
/// for the tiled block; BF16 variants always stage.
#[test]
fn an_mxfp8_width_reads_x_directly_where_staging_fits_fewer_than_3_ctas() {
    let p = widths(FLASH_NEXT, &[2, 3, 4, 5, 6, 7, 8]).unwrap();
    let direct = |linear: &str| -> Vec<u32> {
        (2..=8).filter(|&m| variant(&p, linear, m).staging == plan::Staging::Direct).collect()
    };
    // K = 6,144: 2 x 12,288 B fits 4 CTAs, and from 3 rows it is staged in tiles.
    assert!(direct("gdn_out_proj").is_empty() && direct("qsa_o_proj").is_empty());
    // K = 2,560: 6 x 5,120 B fits 3 CTAs, 7 x 5,120 B fits 2.
    assert_eq!(direct("gdn_in_proj"), [7, 8]);
    assert_eq!(direct("qsa_in_proj"), [7, 8]);
    assert_eq!(direct("shared_gate_up"), [7, 8]);
    // K = 640 always fits.
    assert!(direct("shared_down").is_empty());
    // BF16 variants stage whole at every width.
    for linear in ["lm_head", "ple_key_proj", "ple_value_proj"] {
        assert!(direct(linear).is_empty(), "{linear}");
    }
    let g = codegen::generate(&p);
    let src = &g.files.iter().find(|f| f.0 == "model.cu").unwrap().1;
    for (entry, direct) in [("gemv_gdn_out_proj_m5", false), ("gemv_gdn_in_proj_m8", true), ("gemv_gdn_in_proj_m6", false), ("gemv_lm_head_m8", false)] {
        let body = codegen::kernel_body(src, entry).unwrap();
        let k = g.kernels.iter().find(|k| k.entry == entry).unwrap();
        assert_eq!((k.status, body.contains("__shared__"), k.dyn_smem == 0), ("generated", !direct, direct), "{entry}");
    }
    // The plan JSON names the staging only where it is not whole.
    let text = serde_json::to_string(&p).unwrap();
    assert_eq!(text.matches("\"staging\":\"direct\"").count(), 2 + 2 + 2);
    assert_eq!(text.matches("\"staging\":\"chunked\"").count(), 6 + 6);
    assert!(!text.contains("\"staging\":\"whole\""));
}

#[test]
fn flash_next_width_5_entries_are_generated_beside_their_m1_kernels() {
    let p = widths(FLASH_NEXT, &[5]).unwrap();
    let g = codegen::generate(&p);
    let entry = |e: &str| g.kernels.iter().find(|k| k.entry == e).unwrap_or_else(|| panic!("{e} missing"));
    for (m1, m5, args) in [
        ("gemv_gdn_in_proj", "gemv_gdn_in_proj_m5", vec!["W", "S", "x", "y", "conv_w", "conv_in", "conv_out"]),
        ("gemv_lm_head", "gemv_lm_head_m5", vec!["W", "x", "y"]),
    ] {
        let (a, b) = (entry(m1), entry(m5));
        assert_eq!((a.status, b.status), ("generated", "generated"));
        assert_eq!(b.args, args);
        assert_eq!((b.block, b.dyn_smem), (a.block, 5 * a.dyn_smem), "{m5}");
    }
    let src = &g.files[0].1;
    assert!(src.contains("namespace gemv_lm_head_m5_ns {\nconstexpr int N = 248320, K = 2560, WARPS = 8, RPW = 2, M = 5;"));
    // The width variant of the fused GDN projection runs the conv token by token on its 10,240
    // q, k and v channels and writes the state after each token as its own block (D7).
    assert!(src.contains("namespace gemv_gdn_in_proj_m5_ns {\nconstexpr int QKV = 10240;\nconstexpr int N = 16480, K = 2560, WARPS = 8, RPW = 1, M = 5;"));
    let body = codegen::kernel_body(src, "gemv_gdn_in_proj_m5").unwrap();
    assert!(body.contains("for (int m = 0; m < M; ++m)") && body.contains("conv_out + ((size_t)m * QKV + row) * 3"), "{body}");
    assert!(body.contains("c0 = c1; c1 = c2; c2 = yv;"), "{body}");
    // The spec's width-5 manifest: the three HyperConnection kernels, the router, both F9 kernels and the recurrence.
    for e in ["gemv_hc_down_inject_m5", "gemv_hc_down_final_m5", "gemv_hc_up_m5", "moe_router_m5", "moe_mixed_gate_up_m5", "moe_mixed_down_m5", "gdn_recurrence_m5"] {
        assert_eq!(entry(e).status, "generated", "{e}");
    }
}

/// Widths add entries and change no M = 1 kernel (design D2a): for every config, every kernel of a
/// plan without widths is in the plan with widths 4, 5 and 8, with the same status and the same
/// body, and every added entry is a width variant.
#[test]
fn widths_leave_every_m1_kernel_unchanged() {
    for config in CONFIGS {
        let plain = codegen::generate(&widths(config, &[]).unwrap());
        let wide = codegen::generate(&widths(config, &[4, 5, 8]).unwrap());
        let (a, b) = (&plain.files[0].1, &wide.files[0].1);
        for k in &plain.kernels {
            let w = wide.kernels.iter().find(|w| w.entry == k.entry).unwrap_or_else(|| panic!("{config}: {} missing", k.entry));
            assert_eq!((w.status, &w.args, w.grid, w.block, w.dyn_smem), (k.status, &k.args, k.grid, k.block, k.dyn_smem), "{config}: {}", k.entry);
            assert_eq!(codegen::kernel_body(b, &k.entry), codegen::kernel_body(a, &k.entry), "{config}: {}", k.entry);
        }
        for w in wide.kernels.iter().filter(|w| !plain.kernels.iter().any(|k| k.entry == w.entry)) {
            // The tensor-core QSA attention's multi-row entry (SHA-1315) carries the widest width's rows.
            if w.entry == "qsa_sparse_attention_rows" {
                assert_eq!(w.grid[2], 8, "{config}: qsa_sparse_attention_rows at the widest width");
                continue;
            }
            // The fold of the width recurrence's log takes no width.
            assert!(matches!(width_of(&w.entry), Some(4 | 5 | 8)) || w.entry == "gdn_state_fold", "{config}: {} is not a width variant", w.entry);
        }
    }
}

#[test]
fn a_variant_over_the_shared_memory_limit_is_planned_with_a_note() {
    // Llama 3.1 8B's down projection (K = 14,336) stages 114,688 B at width 4.
    let p = widths("configs/llama-3.1-8b.json", &[4]).unwrap();
    let w = variant(&p, "down_proj", 4);
    assert_eq!(w.smem_bytes, 114_688);
    assert!(p.notes.iter().any(|n| n.starts_with("gemv_down_proj_m4 stages 114688 B")), "{:?}", p.notes);
    let g = codegen::generate(&p);
    let k = g.kernels.iter().find(|k| k.entry == "gemv_down_proj_m4").unwrap();
    assert_eq!(k.status, "planned");
    assert!(codegen::kernel_body(&g.files[0].1, "gemv_down_proj_m4").is_none());
    // Its M = 1 kernel and the narrower variants still fit.
    assert_eq!(g.kernels.iter().find(|k| k.entry == "gemv_down_proj").unwrap().status, "generated");
}

/// Under `--bf16-storage bf12`, `lm_head`'s width variants read the 12-bit form (design D8): the
/// 12-bit arguments, the packed bytes of the M = 1 kernel, rows per warp by D3 and the D8
/// register fallback, the M = 1 kernel's `decode8`, and a 12-bit M = 1 kernel unchanged by the
/// widths.
#[test]
fn a_12_bit_lm_head_has_12_bit_width_variants() {
    let stored = |rows: &[u32]| plan::build_stored(&spec(FLASH_NEXT), &GB10,
        &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: rows.to_vec(), mtp: None }, plan::Bf16Storage::Bf12).unwrap();
    let p = stored(&[4, 5, 8]);
    let m1 = one(&p, "lm_head");
    assert!(m1.bf12);
    for (m, rpw) in [(4, 2), (5, 2), (8, 2)] {
        let w = variant(&p, "lm_head", m);
        assert!(w.bf12, "width {m}");
        assert_eq!((w.rows_per_warp, w.est_us, w.smem_bytes), (rpw, m1.est_us, m * m1.k * 2), "width {m}");
    }
    let g = codegen::generate(&p);
    let src = &g.files[0].1;
    for m in [4, 5, 8] {
        let e = format!("gemv_lm_head_m{m}");
        let k = g.kernels.iter().find(|k| k.entry == e).unwrap();
        assert_eq!((k.status, k.args.clone()), ("generated", codegen::BF12_ARGS.to_vec()), "{e}");
        let ns = src.split(&format!("namespace {e}_ns {{\n")).nth(1).unwrap();
        assert!(ns.starts_with(&format!("constexpr int N = 248320, K = 2560, WARPS = 8, RPW = {}, M = {m};", variant(&p, "lm_head", m).rows_per_warp)), "{e}");
        assert!(ns.contains("__device__ __forceinline__ void decode8("), "{e}");
        assert!(codegen::kernel_body(src, &e).unwrap().contains("acc[r][m] += wf[r][j] * xf[j]"), "{e}");
    }
    let plain = codegen::generate(&stored(&[]));
    assert_eq!(codegen::kernel_body(src, "gemv_lm_head"), codegen::kernel_body(&plain.files[0].1, "gemv_lm_head"));
}

/// The HyperConnection kernels get width variants with their M = 1 grid and block (design D2), and
/// every width kernel uses `hc_down_inject`'s N as the token stride of the down output. The up keeps
/// the M = 1 arguments; a down takes only its weights, the normalized streams and its output, behind
/// the one `hc_down_pre_m<M>` both downs share.
#[test]
fn flash_next_hyperconnection_kernels_have_width_variants() {
    let p = widths(FLASH_NEXT, &[5]).unwrap();
    let g = codegen::generate(&p);
    let src = &g.files[0].1;
    for (m1, kind) in [("hc_down_inject", "down"), ("hc_down_final", "down"), ("hc_up", "up")] {
        let w = variant(&p, m1, 5);
        assert_eq!((w.hc.as_ref().unwrap().kind, w.grid), (kind, one(&p, m1).grid), "{m1}");
        let (a, b) = (g.kernels.iter().find(|k| k.entry == format!("gemv_{m1}")).unwrap(), g.kernels.iter().find(|k| k.entry == format!("gemv_{m1}_m5")).unwrap());
        let args = if kind == "down" { codegen::HC_DOWN_ROWS_ARGS.to_vec() } else { a.args.clone() };
        assert_eq!((b.status, &b.args, b.grid, b.block, b.dyn_smem), ("generated", &args, a.grid, a.block, a.dyn_smem), "{m1}");
        let ns = src.split(&format!("namespace gemv_{m1}_m5_ns {{\n")).nth(1).unwrap();
        assert!(ns.split('}').next().unwrap().contains(", M = 5, YS = 324"), "{m1}");
    }
    let pre: Vec<_> = g.kernels.iter().filter(|k| k.entry.starts_with("hc_down_pre")).collect();
    assert_eq!(pre.len(), 1, "both downs run behind one kernel");
    // One CTA per token and stream, 8 elements of the stream a thread.
    assert_eq!((pre[0].entry.as_str(), pre[0].status, pre[0].grid, pre[0].block, pre[0].dyn_smem), ("hc_down_pre_m5", "generated", [5 * 4, 1, 1], 2560 / 8, 0));
    assert_eq!(pre[0].args, codegen::HC_DOWN_PRE_ARGS.to_vec());
    assert!(src.contains("namespace hc_down_pre_m5_ns {\nconstexpr int H = 2560, S = 4, R = S * H, HC = H / 8, NW = HC / 32, M = 5, YS = 324;"));
    // No widths, no pre-pass: M = 1 keeps its one kernel.
    assert!(!codegen::generate(&widths(FLASH_NEXT, &[]).unwrap()).kernels.iter().any(|k| k.entry.starts_with("hc_down_pre")));
}

/// The parameters of kernel `entry` in `src`, one string each.
fn params(src: &str, entry: &str) -> Vec<String> {
    let at = src.find(&format!("\n{entry}(")).or_else(|| src.find(&format!(" void {entry}(")).map(|i| i + 5))
        .unwrap_or_else(|| panic!("{entry} has source")) + entry.len() + 2;
    let end = at + src[at..].find(") {").expect("a parameter list");
    src[at..end].split(',').map(|p| p.split_whitespace().collect::<Vec<_>>().join(" ")).collect()
}

/// Each of the width down's kernels reads only constants before its wait, and declares no buffer an
/// earlier kernel writes `__restrict__`: `ptxas` may move a load of such a parameter above the wait,
/// which the source order cannot show. Its weights stay `__restrict__`. Every width, both storages.
#[test]
fn a_width_down_reads_step_inputs_only_after_its_wait() {
    for storage in [plan::Bf16Storage::Auto, plan::Bf16Storage::Checkpoint] {
        let p = plan::build_stored(&spec(FLASH_NEXT), &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: (2..=8).collect(), mtp: None }, storage).unwrap();
        let g = codegen::generate(&p);
        let src = &g.files[0].1;
        for m in 2..=8 {
            for (entry, inputs, constants) in [
                (format!("hc_down_pre_m{m}"), vec!["state", "block", "inj"], 1),
                (format!("gemv_hc_down_inject_m{m}"), vec!["normed"], if storage == plan::Bf16Storage::Auto { 6 } else { 2 }),
                (format!("gemv_hc_down_final_m{m}"), vec!["normed"], if storage == plan::Bf16Storage::Auto { 6 } else { 2 }),
            ] {
                assert!(g.pdl.contains(&entry), "{entry} waits");
                let ps = params(src, &entry);
                for name in &inputs {
                    assert!(ps.contains(&format!("const bf16* {name}")), "{entry}: {name} is a plain pointer in {ps:?}");
                }
                assert_eq!(ps.iter().filter(|p| p.starts_with("const ") && p.contains("__restrict__")).count(), constants, "{entry}: {ps:?}");
                let body = codegen::kernel_body(src, &entry).unwrap();
                let before = &body[..codegen::first_wait(body).unwrap()];
                // Names, a vector's `.y` component left out.
                let names: Vec<&str> = before.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')).collect();
                for name in inputs.iter().chain(&["y", "state_out", "norm_out"]) {
                    assert!(!names.contains(name), "{entry} names {name} before its wait");
                }
            }
        }
    }
}

/// The HyperConnection up kernels, the target's and the MTP layer's at every width, declare neither
/// input the step's down kernel writes `__restrict__` (`down`, `normed`), for the reason above;
/// only `W` is.
#[test]
fn an_up_reads_its_step_inputs_through_plain_pointers() {
    let p = plan::build(&spec(FLASH_NEXT), &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: (2..=8).collect(), mtp: Some(4) });
    let g = codegen::generate(&p);
    let src = &g.files[0].1;
    let entries: Vec<String> = g.kernels.iter().map(|k| k.entry.clone())
        .filter(|e| e.starts_with("gemv_hc_up") || e.starts_with("gemv_mtp_hc_up")).collect();
    assert_eq!(entries.len(), 1 + 7 + 3, "{entries:?}");
    for entry in &entries {
        assert!(g.pdl.contains(entry), "{entry} waits");
        let ps = params(src, entry);
        assert_eq!(ps, ["const bf16* __restrict__ W", "const bf16* down", "const bf16* normed", "bf16* __restrict__ out"], "{entry}");
    }
}

/// The waiting kernels this change adds read what an earlier kernel of the round wrote through plain
/// pointers, as the up kernels do (codex-review fp:9e5c0e41313b; the shared GEMV and MoE templates are
/// SHA-1466's). Weights and tables written once before the graph may keep `__restrict__`.
#[test]
fn the_new_round_kernels_read_step_inputs_through_plain_pointers() {
    let p = plan::build(&spec(FLASH_NEXT), &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: (2..=8).collect(), mtp: Some(4) });
    let g = codegen::generate(&p);
    let src = &g.files[0].1;
    for (entry, step) in [
        ("qsa_draft_selection", &["rows", "anchors", "accepted", "pos_p"][..]),
        ("mtp_input_norm", &["tokens", "hidden"]),
        ("mtp_input_add", &["y", "e"]),
        ("ple_ngram_rows", &["history", "position"]),
        ("ple_history_save", &["history"]),
        ("verify_row_positions", &["pos"]),
        ("argmax_rows", &["logits"]),
        ("accept_greedy", &["drafts", "argmax", "stop_tokens"]),
        ("accept_sampled", &["drafts", "partials", "stop_tokens"]),
        ("state_select", &["accepted"]),
    ] {
        let ps = params(src, entry);
        for name in step {
            let decl = ps.iter().find(|d| d.rsplit(|c: char| c == ' ' || c == '*').next() == Some(*name))
                .unwrap_or_else(|| panic!("{entry} has no parameter {name}: {ps:?}"));
            assert!(!decl.contains("__restrict__"), "{entry}: {decl}");
        }
    }
}

/// A standalone MTP projection stored as MXFP8 has no generated GEMV, so speculative planning refuses
/// it by name (codex-review fp:dd0dd4ad0355); Flash Next's BF16 projections plan.
#[test]
fn an_mxfp8_standalone_mtp_projection_is_refused() {
    let opts = PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: Some(4) };
    let s = spec(FLASH_NEXT);
    assert!(plan::build_stored(&s, &GB10, &opts, plan::Bf16Storage::Checkpoint).is_ok());
    for (module, entry) in [("mtp.fc_embedding", "mtp_fc_embedding"), ("mtp.fc_hidden", "mtp_fc_hidden")] {
        let mut s = spec(FLASH_NEXT);
        s.formats.modules.insert(module.into(), sparkforge::config::WeightFormat::Mxfp8);
        let err = format!("{:#}", plan::build_stored(&s, &GB10, &opts, plan::Bf16Storage::Checkpoint).unwrap_err());
        assert!(err.contains(&format!("{entry} is Mxfp8")), "{err}");
    }
}

/// The width router (design D5): U_max = min(M x top-k, experts), 50 at M = 5 and 80 at M = 8 for
/// Flash Next (top 10 of 512), with its M = 1 namespace (`rank_key`) under its own name.
#[test]
fn flash_next_router_has_width_variants_with_u_max() {
    let p = widths(FLASH_NEXT, &[5, 8]).unwrap();
    let r = p.moe_router.as_ref().unwrap();
    let w: Vec<(u32, u32, u32)> = p.moe_router_widths.iter().map(|w| (w.rows, w.u_max, w.groups_len)).collect();
    assert_eq!(w, vec![(5, 50, 1 + 50 * 6), (8, 80, 1 + 80 * 9)]);
    let g = codegen::generate(&p);
    let src = &g.files[0].1;
    for w in &p.moe_router_widths {
        let e = format!("moe_router_m{}", w.rows);
        let k = g.kernels.iter().find(|k| k.entry == e).unwrap();
        assert_eq!((k.status, k.grid, k.block, k.dyn_smem), ("generated", [r.ctas, 1, 1], r.warps * 32, 2 * w.rows * r.hidden), "{e}");
        assert_eq!(k.args, codegen::MOE_ROUTER_ROWS_ARGS.to_vec());
        let ns = src.split(&format!("namespace {e}_ns {{\n")).nth(1).unwrap();
        assert!(ns.contains(&format!("THREADS = WARPS * 32, M = {}, UMAX = {};", w.rows, w.u_max)) && ns.contains("rank_key("), "{e}");
    }
    // No widths, no width router.
    assert!(widths(FLASH_NEXT, &[]).unwrap().moe_router_widths.is_empty());
}

/// The width F9 layer (design D5): a fixed grid for U_max groups (50 at M = 5, 80 at M = 8) with
/// the M = 1 layer's K splits, every row's x and shared activation staged, the router's `groups`
/// in place of `ids`, and the M = 1 namespace under its own name.
#[test]
fn flash_next_mixed_moe_has_width_variants_on_the_u_max_grid() {
    let p = widths(FLASH_NEXT, &[5, 8]).unwrap();
    let l = p.moe_layer.as_ref().unwrap();
    let f = l.mixed.as_ref().unwrap();
    let w: Vec<(u32, u32)> = p.moe_mixed_widths.iter().map(|w| (w.rows, w.u_max)).collect();
    assert_eq!(w, vec![(5, 50), (8, 80)]);
    let g = codegen::generate(&p);
    let src = &g.files[0].1;
    for w in &p.moe_mixed_widths {
        let (pairs, tiles) = (l.inter / 64, l.hidden / 64);
        assert_eq!(w.gu_routed_ctas, (f.gu_splits * w.u_max * pairs).div_ceil(8));
        assert_eq!(w.dn_routed_ctas, (f.dn_splits * w.u_max * tiles).div_ceil(8));
        // One distinct expert: gate/up and down in NVFP4 (4.5 bits a weight).
        assert_eq!(w.expert_bytes, 3 * u64::from(l.hidden * l.inter) * 9 / 16);
        for (kind, grid, smem, args) in [
            ("gate_up", w.gu_routed_ctas + f.gu_shared_ctas, w.gu_smem_bytes, codegen::MOE_MIXED_ROWS_GATE_UP_ARGS),
            ("down", w.dn_routed_ctas + f.dn_shared_ctas, 2 * w.rows * l.inter, codegen::MOE_MIXED_ROWS_DOWN_ARGS),
        ] {
            let e = format!("moe_mixed_{kind}_m{}", w.rows);
            let k = g.kernels.iter().find(|k| k.entry == e).unwrap_or_else(|| panic!("{e} missing"));
            assert_eq!((k.status, k.grid, k.block, k.dyn_smem), ("generated", [grid, 1, 1], 256, smem), "{e}");
            assert_eq!(k.args, args.to_vec(), "{e}");
            assert!(src.contains(&format!("\n{e}(const uint4* __restrict__ W")), "{e} has no definition");
        }
        let ns = src.split(&format!("namespace moe_mixed_m{}_ns {{\n", w.rows)).nth(1).unwrap();
        assert!(ns.contains(&format!("THREADS = WARPS * 32, M = {}, UMAX = {};", w.rows, w.u_max)) && ns.contains(&format!("GU_SPLITS = {}", f.gu_splits)));
    }
    assert!(widths(FLASH_NEXT, &[]).unwrap().moe_mixed_widths.is_empty());
}

/// A dense NVFP4 GEMV keeps its M = 1 launch and K splits at every width (design D3), with a split
/// partial per row; routed experts get no GEMV width variant (the MoE layer has its own).
#[test]
fn dense_nvfp4_widths_keep_the_m1_splits() {
    let p = widths("configs/inkling-2-mini.json", &[4, 5, 8]).unwrap();
    let g = codegen::generate(&p);
    let mut seen = 0;
    for m1 in p.gemv.iter().filter(|g| g.fp4.as_ref().is_some_and(|f| f.experts == 0)) {
        let f1 = m1.fp4.as_ref().unwrap();
        for rows in [4u32, 5, 8] {
            let v = variant(&p, &m1.linear, rows);
            let f = v.fp4.as_ref().unwrap();
            assert_eq!((f.splits, f.kt_per_split, f.grid, f.counter_bytes), (f1.splits, f1.kt_per_split, f1.grid, f1.counter_bytes), "{} at {rows}", m1.linear);
            assert_eq!(f.workspace_bytes, f1.workspace_bytes * u64::from(rows));
            let e = format!("gemv_{}_m{rows}", m1.linear);
            let k = g.kernels.iter().find(|k| k.entry == e).unwrap_or_else(|| panic!("{e} missing"));
            assert_eq!((k.status, k.grid, k.dyn_smem), ("generated", f1.grid, 0), "{e}");
            assert_eq!(k.args, codegen::FP4_ARGS.to_vec());
            seen += 1;
        }
    }
    assert!(seen >= 6, "inkling's dense NVFP4 GEMVs (qkv_proj, o_proj) at 3 widths: {seen}");
    // Flash Next's NVFP4 linears are all routed experts.
    let fl = widths(FLASH_NEXT, &[5]).unwrap();
    assert!(fl.gemv_widths.iter().all(|g| g.fp4.is_none()));
}

/// The per-width step estimate (gpu-verification "Per-step estimate"): Flash Next at widths 5 and
/// 8, each width variant's time times its launches per token, the width router and F9 layer per
/// MoE layer at the recorded routes' U (33 at 5 rows, 53 at 8), the recurrence per GDN layer, against M single-token steps of
/// the same kernels. A variant with no row (not generated) is skipped; a width with an untimed
/// one has no estimate.
#[test]
fn flash_next_prints_a_step_estimate_per_verify_width_with_its_u() {
    use sparkforge::estimate::{width_step_estimates, width_step_line, Row, WidthStep};
    let p = widths(FLASH_NEXT, &[5, 8]).unwrap();
    let row = |k: String, t: f64| Row { kernel: k, case: String::new(), err: 0.0, us: Some(t), gbs: None, covers: vec![], skipped: false };
    // Every M = 1 GEMV at 1 us and every width variant at 2 us, except lm_head: 100 and 150.
    let per_token: Vec<(String, f64)> = p.ops.iter().map(|o| (o.name.clone(), o.per_token as f64)).collect();
    let timed = ["gdn_in_proj", "gdn_out_proj", "qsa_in_proj", "qsa_o_proj", "hc_down_inject", "hc_down_final", "hc_up", "ple_key_proj", "ple_value_proj", "lm_head"];
    let mut rows = vec![row("moe layer".into(), 40.0), row("gdn_recurrence".into(), 3.0)];
    for l in timed {
        let (one, w) = if l == "lm_head" { (100.0, 150.0) } else { (1.0, 2.0) };
        rows.push(row(format!("gemv_{l}"), one));
        for m in [5, 8] { rows.push(row(format!("gemv_{l}_m{m}"), w)); }
    }
    for m in [5, 8] {
        rows.push(row(format!("moe_router_m{m}"), 5.0));
        rows.push(row(format!("moe_mixed_gate_up_m{m}"), 60.0));
        rows.push(row(format!("gdn_recurrence_m{m}"), 7.0));
    }
    // The shared expert's standalone GEMVs are timed too, but the F9 layer (and the `moe layer`
    // row) already computes the shared expert: they are in neither sum.
    for l in ["shared_gate_up", "shared_down"] {
        rows.push(row(format!("gemv_{l}"), 7.0));
        for m in [5, 8] { rows.push(row(format!("gemv_{l}_m{m}"), 9.0)); }
    }
    let pt = |l: &str| per_token.iter().find(|(n, _)| n == l).map_or(1.0, |x| x.1);
    let dense: f64 = timed.iter().filter(|&&l| l != "lm_head").map(|&l| pt(l)).sum();
    let est = width_step_estimates(&p, &rows);
    let want = |m: u32, u: u32| WidthStep { rows: m, u: Some(u), width_us: 2.0 * dense + 150.0 + 48.0 * 65.0 + 36.0 * 7.0,
        m1_us: m as f64 * (dense + 100.0 + 48.0 * 40.0 + 36.0 * 3.0), kernels: timed.len() + 2 };
    assert_eq!(est, vec![want(5, 33), want(8, 53)]);
    assert_eq!(est[0].kernels, 12);
    // Under the default `auto` storage the HyperConnection down kernels are 12-bit: their M = 1 rows
    // are timed with planted escapes and their width variants without, so the M = 1 side takes the
    // `escape-free` row. The planted-escape time changes neither sum, the escape-free time moves
    // the M = 1 side alone, and without the escape-free row the width has no estimate.
    let pa = plan::build_stored(&spec(FLASH_NEXT), &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![5, 8], mtp: None }, plan::Bf16Storage::Auto).unwrap();
    assert!(pa.gemv_widths.iter().any(|g| g.linear == "hc_down_inject" && g.bf12), "auto packs the HyperConnection down widths");
    let mut packed = rows.clone();
    for l in ["hc_down_inject", "hc_down_final"] {
        packed.push(row(format!("gemv_{l} escape-free"), 1.0));
        packed.iter_mut().find(|r| r.kernel == format!("gemv_{l}")).unwrap().us = Some(5.0);
    }
    assert_eq!(width_step_estimates(&pa, &packed), est, "the planted-escape M = 1 time changes neither sum");
    let missing: Vec<Row> = packed.iter().filter(|r| r.kernel != "gemv_hc_down_inject escape-free").cloned().collect();
    assert_eq!(width_step_estimates(&pa, &missing), vec![], "no escape-free M = 1 time, no estimate");
    let mut slower_free = packed.clone();
    slower_free.iter_mut().find(|r| r.kernel == "gemv_hc_down_inject escape-free").unwrap().us = Some(2.0);
    let moved = width_step_estimates(&pa, &slower_free);
    assert_eq!(moved.iter().map(|w| w.width_us).collect::<Vec<_>>(), est.iter().map(|w| w.width_us).collect::<Vec<_>>());
    for (a, b) in moved.iter().zip(&est) {
        assert!((a.m1_us - b.m1_us - a.rows as f64 * pt("hc_down_inject")).abs() < 1e-9, "{a:?} against {b:?}");
    }
    let mut slower = rows.clone();
    for r in slower.iter_mut().filter(|r| r.kernel.starts_with("gemv_shared_")) { r.us = r.us.map(|t| 10.0 * t); }
    assert_eq!(width_step_estimates(&p, &slower), est, "the standalone shared-expert times change neither sum");
    let line = width_step_line(&est[0]);
    assert!(line.starts_with("verify step at width 5,") && line.contains("U = 33 (recorded routes)") && line.contains("5 single-token steps"), "{line}");
    // An untimed variant drops its width.
    let mut partial = rows.clone();
    partial.iter_mut().find(|r| r.kernel == "gemv_lm_head_m8").unwrap().us = None;
    assert_eq!(width_step_estimates(&p, &partial).iter().map(|w| w.rows).collect::<Vec<_>>(), vec![5]);
    let untimed: Vec<Row> = rows.iter().filter(|r| r.kernel != "gdn_recurrence_m5").cloned().collect();
    assert_eq!(width_step_estimates(&p, &untimed).iter().map(|w| w.rows).collect::<Vec<_>>(), vec![8]);
}

#[test]
fn a_width_row_reports_its_gbs_as_a_share_of_its_m1_kernel() {
    use sparkforge::estimate::width_share;
    assert_eq!(width_share(206.4, "gemv_hc_up", Some(224.0)), ", 206 GB/s = 92.1% of gemv_hc_up's 224 GB/s in this run");
    assert_eq!(width_share(150.0, "gemv_o_proj", None), ", 150 GB/s (gemv_o_proj untimed)");
}

/// gpu-verification "Width variants are checked against f64": a failure names the row. Row 3 over
/// the tolerance is named even when every row has the M = 1 bits, which is the case the f64
/// reference is there to catch; a NaN error counts as over and as the worst.
#[test]
fn a_width_row_off_the_f64_reference_is_named() {
    use sparkforge::estimate::{rows_off_reference, rows_off_note};
    let tol = 1.0 / 64.0;
    let (worst, off) = rows_off_reference(&[1e-3, 2e-3, 3e-3, 0.5, 4e-3], tol);
    assert_eq!((worst, off.clone()), (0.5, vec![3]));
    assert_eq!(rows_off_note("ROWS", &off, 5), Some("ROWS [3] OFF THE f64 REFERENCE AT WIDTH 5".to_string()));
    let (worst, off) = rows_off_reference(&[1e-3, f64::NAN, tol], tol);
    assert!(worst.is_infinite(), "{worst}");
    assert_eq!(off, vec![1]);
    let (worst, off) = rows_off_reference(&[1e-3, tol], tol);
    assert_eq!((worst, off.clone()), (tol, vec![]));
    assert_eq!(rows_off_note("TOKENS", &off, 2), None);
}

/// D8's register fallback: at 4 rows per warp the 12-bit width kernel takes 108-116 registers at
/// M = 2..4 (nvcc 13.0), 2 CTAs per SM against the M = 1 kernel's 3, so every width takes 2 rows
/// per warp, and the plan says so. The BF16 `lm_head` keeps D3's choice.
#[test]
fn a_12_bit_lm_head_width_drops_rows_per_warp_where_registers_cost_a_cta() {
    let all = [2, 3, 4, 5, 6, 7, 8];
    let p = plan::build_stored(&spec(FLASH_NEXT), &GB10,
        &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: all.to_vec(), mtp: None }, plan::Bf16Storage::Bf12).unwrap();
    assert_eq!(all.map(|m| variant(&p, "lm_head", m).rows_per_warp), [2; 7]);
    for m in [2, 3, 4] {
        let note = format!("gemv_lm_head_m{m} takes 2 rows per warp in place of 4 (design D8)");
        assert!(p.notes.iter().any(|n| n.starts_with(&note)), "no note {note:?} in {:?}", p.notes);
    }
    assert!(!p.notes.iter().any(|n| n.starts_with("gemv_lm_head_m5 takes")), "width 5 keeps D3's 2 rows per warp");
    let bf16 = widths(FLASH_NEXT, &all).unwrap();
    assert_eq!(all.map(|m| variant(&bf16, "lm_head", m).rows_per_warp), [4, 4, 4, 2, 2, 2, 2]);
}

/// CTAs per SM of a 256-thread block on GB10, from registers (allocated in steps of 8 per thread),
/// shared memory (with the 1 KB the driver reserves per block) and threads.
#[test]
fn ctas_per_sm_counts_registers_shared_memory_and_threads() {
    // 65,536 / (256 x 80) = 3.2; the M = 1 12-bit lm_head.
    assert_eq!(plan::ctas_per_sm(256, 80, 5120, &GB10), 3);
    // 108 registers allocate as 112: 65,536 / (256 x 112) = 2.3.
    assert_eq!(plan::ctas_per_sm(256, 108, 2 * 5120, &GB10), 2);
    // 55 allocates as 56: 4.6 by registers, but 5 x 5,120 B + 1 KB = 26,624 B fits 3 times in 102,400 B.
    assert_eq!(plan::ctas_per_sm(256, 55, 5 * 5120, &GB10), 3);
    // Width 8 stages 40,960 B: 2 by shared memory whatever the registers.
    assert_eq!(plan::ctas_per_sm(256, 48, 8 * 5120, &GB10), 2);
    // 1,536 threads per SM cap a 256-thread block at 6.
    assert_eq!(plan::ctas_per_sm(256, 16, 0, &GB10), 6);
}

/// A width row records the kernel's NVRTC registers and CTAs per SM, and for a 12-bit row whether
/// they match what the plan assumed (design D8).
#[test]
fn a_width_row_records_its_registers_and_ctas_per_sm() {
    use sparkforge::estimate::width_occupancy;
    assert_eq!(width_occupancy(72, 3, None), "72 registers, 3 CTAs per SM");
    assert_eq!(width_occupancy(64, 4, Some(4)), "64 registers, 4 CTAs per SM as planned");
    assert_eq!(width_occupancy(96, 2, Some(4)), "96 registers, 2 CTAs per SM where the plan assumed 4 from nvcc's registers");
}

/// Task 3.2's stagings: a module per staging holds every generated BF16 and MXFP8 width variant
/// under the same entry, grid and block, with its own shared memory, and no 12-bit variant.
#[test]
fn each_staging_rebuilds_every_bf16_and_mxfp8_width_variant() {
    use codegen::Staging;
    let p = widths(FLASH_NEXT, &[2, 5, 8]).unwrap();
    let g = codegen::generate(&p);
    let dense: Vec<&codegen::KernelEntry> = g.kernels.iter().filter(|k| k.status == "generated" && width_of(&k.entry).is_some()
        && p.gemv_widths.iter().any(|w| format!("gemv_{}_m{}", w.linear, w.rows) == k.entry && !w.bf12 && w.hc.is_none() && w.fp4.is_none())).collect();
    assert!(dense.iter().any(|k| k.entry == "gemv_gdn_in_proj_m8") && dense.iter().any(|k| k.entry == "gemv_lm_head_m5"));
    for st in [Staging::Whole, Staging::Chunked, Staging::Direct] {
        let s = codegen::staged_width_module(&p, &g, st);
        assert_eq!(s.kernels.len(), dense.len(), "{st:?}");
        let src = &s.files[0].1;
        for k in &dense {
            let sk = s.kernels.iter().find(|x| x.entry == k.entry).unwrap();
            let w = p.gemv_widths.iter().find(|w| format!("gemv_{}_m{}", w.linear, w.rows) == k.entry).unwrap();
            assert_eq!((sk.grid, sk.block, sk.args.clone()), (k.grid, k.block, k.args.clone()), "{st:?} {}", k.entry);
            let smem = match st { Staging::Whole => w.rows * w.k * 2, Staging::Chunked => w.rows * codegen::staging_tile(w.k, w.mxfp8) * 2, Staging::Direct => 0 };
            assert_eq!(sk.dyn_smem, smem, "{st:?} {}", k.entry);
            let body = codegen::kernel_body(src, &k.entry).unwrap();
            match st {
                Staging::Direct => assert!(!body.contains("__shared__") && !body.contains("__syncthreads") && body.contains("xs = reinterpret_cast<const uint4*>(x)"), "{}", k.entry),
                Staging::Whole => assert!(body.contains("extern __shared__ uint4 xs[];") && !body.contains("for (int t = 0; t < K"), "{}", k.entry),
                Staging::Chunked => assert!(body.contains("for (int t = 0; t < K") && !body.contains("return;"), "{}", k.entry),
            }
            // The plan's own staging rebuilds the generated kernel byte for byte.
            if w.staging == st {
                assert_eq!(body, codegen::kernel_body(&g.files[0].1, &k.entry).unwrap(), "{st:?} {}", k.entry);
            }
        }
    }
    assert_eq!([640, 2560, 6144, 3072, 1600].map(|k| codegen::staging_tile(k, false)), [640, 512, 1024, 1024, 1024]);
    assert_eq!([640, 2560, 6144, 3072, 1600].map(|k| codegen::staging_tile(k, true)), [640, 512, 512, 512, 1024]);
    // gdn_out_proj at width 8: 98,304 B whole, 8,192 B in 512-column tiles.
    let s = codegen::staged_width_module(&p, &g, Staging::Chunked);
    assert_eq!(s.kernels.iter().find(|k| k.entry == "gemv_gdn_out_proj_m8").unwrap().dyn_smem, 8192);
}

#[test]
fn a_staging_clause_reports_bits_and_share_of_m1() {
    use sparkforge::estimate::staging_clause;
    assert_eq!(staging_clause("K-chunked staging", 16384, Some(150.0), Some(200.0), true), "; K-chunked staging (16384 B): 150 GB/s = 75.0% of M = 1, same bits");
    assert_eq!(staging_clause("x through L1/L2", 0, None, None, false), "; x through L1/L2 (0 B): ROWS DIFFER FROM M = 1");
}

/// The weight prologue of HyperConnection down width kernel `down` in `src`: its text from its
/// entry to its own dependency wait, which must come before its per-token loop. The search stops at
/// the next kernel, so another kernel's wait cannot stand in; `None` when `down` has no wait there.
fn hc_width_prologue<'a>(src: &'a str, down: &str) -> Option<&'a str> {
    let body = &src[src.find(&format!("\n{down}("))?..];
    let end = ["\nnamespace ", "\nextern \"C\""].iter().filter_map(|m| body[1..].find(m).map(|e| e + 1)).min().unwrap_or(body.len());
    let kernel = &body[..end];
    let wait = kernel.find("pdl_entry();")?;
    (wait < kernel.find("for (int m = 0; m < M; ++m)")?).then(|| &kernel[..wait])
}

/// Under `auto` storage Flash Next's HyperConnection down linears are stored in 12 bits, and their
/// width variants are generated with the 12-bit form's weight arguments: the 12-bit fill of the width
/// template, which decodes the row's weights before the dependency wait. The checkpoint storage's
/// BF16 down variants are generated with the BF16 arguments and no decode.
#[test]
fn a_12_bit_hyperconnection_down_width_is_generated() {
    let build = |storage| plan::build_stored(&spec(FLASH_NEXT), &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![5], mtp: None }, storage).unwrap();
    let source = |g: &codegen::Generated| g.files.iter().find(|(n, _)| n == "model.cu").expect("model.cu").1.clone();
    let prologue = |g: &codegen::Generated, down: &str| -> String {
        hc_width_prologue(&source(g), down).unwrap_or_else(|| panic!("{down} waits before its token loop")).to_string()
    };
    let auto = build(plan::Bf16Storage::Auto);
    let g = codegen::generate(&auto);
    for down in ["gemv_hc_down_inject_m5", "gemv_hc_down_final_m5"] {
        let k = g.kernels.iter().find(|k| k.entry == down).unwrap_or_else(|| panic!("{down} is in the manifest"));
        assert_eq!(k.status, "generated", "{down}");
        assert_eq!(k.args, codegen::HC_DOWN_ROWS_BF12_ARGS.to_vec(), "{down}");
        assert!(prologue(&g, down).contains("decode8("), "{down} decodes before the wait");
    }
    assert!(!auto.notes.iter().any(|n| n.contains("stays planned: hc_down")), "{:?}", auto.notes);
    // Without its own wait the kernel fails the check, though the kernels after it still wait.
    let src = source(&g);
    let at = src.find("\ngemv_hc_down_inject_m5(").expect("source");
    let cut = at + src[at..].find("  pdl_entry();\n").expect("waits");
    let no_wait = format!("{}{}", &src[..cut], &src[cut + "  pdl_entry();\n".len()..]);
    assert!(hc_width_prologue(&no_wait, "gemv_hc_down_inject_m5").is_none());
    assert!(no_wait[cut..].contains("pdl_entry();") && hc_width_prologue(&no_wait, "gemv_hc_down_final_m5").is_some());
    assert!(g.kernels.iter().any(|k| k.entry == "gemv_hc_up_m5" && k.status == "generated"));
    let checkpoint = build(plan::Bf16Storage::Checkpoint);
    let g = codegen::generate(&checkpoint);
    for down in ["gemv_hc_down_inject_m5", "gemv_hc_down_final_m5"] {
        let k = g.kernels.iter().find(|k| k.entry == down).unwrap_or_else(|| panic!("{down} is in the manifest"));
        assert_eq!((k.status, k.args.clone()), ("generated", codegen::HC_DOWN_ROWS_ARGS.to_vec()), "{down} under checkpoint storage");
        assert!(!prologue(&g, down).contains("decode8("), "{down}");
    }
}

/// A variant that does not stage x whole can be wider than whole staging allows: at width 8 and K =
/// 8,192, staging takes 131,072 B against a block's 101,376 B. Its whole-staging copy for
/// `--width-staging` is listed as planned with no source, and it cannot be the row check's leak
/// control (whose copy stages x whole); at K = 6,144 (98,304 B) both still fit.
#[test]
fn a_variant_too_wide_to_stage_whole_gets_no_whole_copy_and_no_leak_control() {
    let mut p = widths(FLASH_NEXT, &[8]).unwrap();
    let w = p.gemv_widths.iter().find(|w| w.linear == "gdn_out_proj" && w.rows == 8).unwrap().clone();
    assert_eq!((w.staging, w.k), (plan::Staging::Chunked, 6144));
    assert!(codegen::leak_control_fits(&p, &w));
    let wide = p.gemv_widths.iter_mut().find(|w| w.linear == "gdn_out_proj" && w.rows == 8).unwrap();
    wide.k = 8192;
    let wide = wide.clone();
    assert!(!codegen::leak_control_fits(&p, &wide), "131,072 B of whole staging does not fit");
    let g = codegen::generate(&p);
    let entry = "gemv_gdn_out_proj_m8";
    assert!(g.kernels.iter().any(|k| k.entry == entry && k.status == "generated" && k.dyn_smem == 8192));
    let whole = codegen::staged_width_module(&p, &g, codegen::Staging::Whole);
    let k = whole.kernels.iter().find(|k| k.entry == entry).unwrap();
    assert_eq!((k.status, k.dyn_smem), ("planned", 131_072));
    assert!(!whole.files[0].1.contains(&format!("{entry}(")), "no source for a staging that cannot launch");
    for st in [codegen::Staging::Chunked, codegen::Staging::Direct] {
        let m = codegen::staged_width_module(&p, &g, st);
        let k = m.kernels.iter().find(|k| k.entry == entry).unwrap();
        assert_eq!(k.status, "generated", "{st:?}");
        assert!(k.dyn_smem <= GB10.smem_per_block_optin, "{st:?}");
    }
    assert!(std::panic::catch_unwind(|| codegen::leaky_width_module(&p, &wide, 3, 2)).is_err(), "the leaky copy refuses a staging that does not fit");
}

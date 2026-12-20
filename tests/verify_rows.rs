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
    plan::build_stored(&spec(config), &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: rows.to_vec() }, plan::Bf16Storage::Checkpoint)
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
/// (`01f7f93`, `sparkforge plan <config> --json --ctx 4096` and `sparkforge emit <config> --ctx
/// 4096`): the first 16 hex digits of plan.json's SHA-256 and the cache key.
#[test]
fn no_widths_plans_and_generates_what_main_did() {
    for (config, key, plan_digest) in [
        ("configs/inkling-2-mini.json", "4678d59fddcfeec3", "bbed2d4c97ed1363"),
        ("configs/llama-3.1-8b.json", "372eee9e207d8b39", "38dd66a92c46ab05"),
        ("configs/qwen3-30b-a3b.json", "07fc3a4ed8b032be", "8952eb435e5c9855"),
        ("configs/qwen3.8-flash-next-nvfp4.json", "235a58547fa3a8fc", "67a05767ff69c6f6"),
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
            assert!(g.files[0].1.contains(&format!("namespace {}_ns {{\nconstexpr int N = ", k.entry)), "{config}: {}", k.entry);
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
    // MXFP8 keeps one row per warp.
    assert!([4, 5, 8].iter().all(|&m| variant(&p, "gdn_in_proj", m).rows_per_warp == 1));
}

#[test]
fn a_width_variant_reads_its_m1_bytes_and_stages_m_rows() {
    let p = widths(FLASH_NEXT, &[5, 8]).unwrap();
    for w in &p.gemv_widths {
        let g = one(&p, &w.linear);
        assert_eq!((w.n, w.k, w.est_us, w.mxfp8), (g.n, g.k, g.est_us, g.mxfp8), "{} at {}", w.linear, w.rows);
        assert_eq!(w.smem_bytes, w.rows * w.k * 2, "{} at {}", w.linear, w.rows);
    }
    // The largest Flash Next staging: K = 6,144 at width 8, under the 101,376 B per-block limit.
    assert_eq!(variant(&p, "gdn_out_proj", 8).smem_bytes, 98_304);
    assert!(!p.notes.iter().any(|n| n.contains("_m8 stages")), "no shared-memory note: {:?}", p.notes);
}

#[test]
fn flash_next_width_5_entries_are_generated_beside_their_m1_kernels() {
    let p = widths(FLASH_NEXT, &[5]).unwrap();
    let g = codegen::generate(&p);
    let entry = |e: &str| g.kernels.iter().find(|k| k.entry == e).unwrap_or_else(|| panic!("{e} missing"));
    for (m1, m5, args) in [
        ("gemv_gdn_in_proj", "gemv_gdn_in_proj_m5", vec!["W", "S", "x", "y"]),
        ("gemv_lm_head", "gemv_lm_head_m5", vec!["W", "x", "y"]),
    ] {
        let (a, b) = (entry(m1), entry(m5));
        assert_eq!((a.status, b.status), ("generated", "generated"));
        assert_eq!(b.args, args);
        assert_eq!((b.block, b.dyn_smem), (a.block, 5 * a.dyn_smem), "{m5}");
    }
    let src = &g.files[0].1;
    assert!(src.contains("namespace gemv_lm_head_m5_ns {\nconstexpr int N = 248320, K = 2560, WARPS = 8, RPW = 2, M = 5;"));
    // The width variant of the fused GDN projection stores the projection alone, and says so.
    let body = codegen::kernel_body(src, "gemv_gdn_in_proj_m5").unwrap();
    assert!(!body.contains("conv"), "{body}");
    assert!(src.contains("fused conv1d epilogue is not applied at width M"));
    // The M = 1 kernels are byte-identical to a plan without widths.
    let plain = codegen::generate(&widths(FLASH_NEXT, &[]).unwrap());
    for m1 in ["gemv_gdn_in_proj", "gemv_lm_head", "gemv_qsa_o_proj"] {
        assert_eq!(codegen::kernel_body(src, m1), codegen::kernel_body(&plain.files[0].1, m1), "{m1}");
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

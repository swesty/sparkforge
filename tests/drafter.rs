//! The DFlash2 drafter's config, plan and checkpoint (OpenSpec change `add-dflash2-drafter`).
mod common;

use serde_json::{json, Value};
use sparkforge::config::ModelSpec;
use sparkforge::drafter::plan::{linears, DrafterPlan};
use sparkforge::drafter::weights::{layout, DrafterCheckpoint};
use sparkforge::drafter::{BlockShape, DrafterSpec};
use sparkforge::plan::{self, Bf16Storage, Plan, PlanOpts, Staging};
use sparkforge::target::GB10;

const DRAFTER: &str = "configs/qwen3.8-flash-next-dflash2.json";
const TARGET: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn config() -> Value { serde_json::from_str(&std::fs::read_to_string(DRAFTER).unwrap()).unwrap() }

fn spec() -> DrafterSpec { DrafterSpec::from_json(&config().to_string()).unwrap() }

fn target(path: &str, storage: Bf16Storage) -> Plan {
    let m = ModelSpec::from_json(&std::fs::read_to_string(path).unwrap(), None).unwrap();
    plan::build_stored(&m, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: (2..=8).collect(), mtp: None }, storage).unwrap()
}

/// The error of the checkpoint's config with the value at `path` (keys joined by '/') replaced.
fn refusal(path: &str, v: Value) -> String {
    let mut c = config();
    let (parent, key) = path.rsplit_once('/').unwrap_or(("", path));
    let at = if parent.is_empty() { &mut c } else { c.pointer_mut(&format!("/{parent}")).unwrap() };
    at.as_object_mut().unwrap().insert(key.into(), v);
    format!("{:#}", DrafterSpec::from_json(&c.to_string()).expect_err(path))
}

/// A drafter small enough to write to disk: one layer, one head, a 32-token vocabulary.
fn small_config() -> Value {
    let mut c = config();
    for (k, v) in [("hidden_size", 64), ("intermediate_size", 32), ("num_hidden_layers", 2), ("num_attention_heads", 4), ("num_key_value_heads", 1), ("vocab_size", 32)] {
        c[k] = json!(v);
    }
    c["layer_types"] = json!(["sliding_attention", "sliding_attention"]);
    c["dflash_config"]["mask_token_id"] = json!(31);
    c["dflash_config"]["selector_rank"] = json!(16);
    c
}

fn small_tensors() -> Vec<common::Tensor> {
    let s = DrafterSpec::from_json(&small_config().to_string()).unwrap();
    let all: std::collections::BTreeMap<_, _> = layout(&s).into_iter().flat_map(|p| p.parts).collect();
    all.into_iter().map(|(n, shape)| (n, "BF16", shape)).collect()
}

#[test]
fn the_flash_next_drafter_is_read_from_its_config() {
    let s = spec();
    assert_eq!((s.hidden, s.intermediate, s.layers, s.heads, s.kv_heads, s.head_dim), (2560, 7680, 5, 32, 8, 128));
    assert_eq!((s.window, s.trained_block, s.top_k, s.selector_rank, s.mask_token), (2048, 8, 16, 256, 248_077));
    assert_eq!((s.taps.as_slice(), s.target_layers), (&[5, 15, 25, 35, 45][..], 48));
    assert_eq!((s.rope_theta, s.rms_eps, s.conv_groups(), s.conv_deltas()), (10_000.0, 1e-6, 160, 640));
}

/// Every setting the reference implementation reads and the kernels do not compute, and one nobody
/// has thought of, is refused with its name and value.
#[test]
fn a_setting_without_a_kernel_is_refused_by_name_and_value() {
    for (path, v) in [
        ("is_causal", json!(true)),
        ("is_causal", Value::Null),
        ("hidden_act", json!("gelu")),
        ("attention_bias", json!(true)),
        ("tie_word_embeddings", json!(true)),
        ("use_sliding_window", json!(false)),
        ("model_type", json!("qwen2")),
        ("dtype", json!("float16")),
        ("architectures", json!(["DFlashDraftModel"])),
        ("logit_scale", json!(2.0)),
        ("is_neox_style", json!(false)),
        ("quantization_config", json!({"quant_method": "modelopt"})),
        ("rope_parameters/rope_type", json!("yarn")),
        ("rope_parameters/factor", json!(4.0)),
        ("dflash_config/final_logit_softcapping", json!(30.0)),
        ("dflash_config/input_embedding_scale", json!(50.5)),
        ("dflash_config/output_multiplier", json!(0.5)),
        ("dflash_config/conv_kernel_size", json!(3)),
        ("dflash_config/causal", json!(false)),
        ("dflash_config/use_swa", json!(true)),
        ("dflash_config/sample_from_anchor", json!(true)),
        ("dflash_config/something_new", json!("x")),
        ("head_dim", json!(64)),
        ("num_key_value_heads", json!(4)),
        ("num_key_value_heads", json!(16)),
        ("num_key_value_heads", json!(32)),
        ("sliding_window", json!(4_000_000)),
        ("sliding_window", json!(7)),
        ("intermediate_size", json!(2_000_000_000)),
        ("dflash_config/mask_token_id", json!(248_320)),
    ] {
        let e = refusal(path, v.clone());
        assert!(e.contains(path.rsplit('/').next().unwrap()) || e.contains("query heads per KV head"), "{path}: {e}");
        // An absent `is_causal` is reported as what the reference takes it for.
        let shown = if v.is_null() { "true".into() } else { v.to_string() };
        assert!(e.contains(&shown), "{path} = {v}: {e}");
    }
    let mut kinds = vec!["sliding_attention"; 5];
    kinds[3] = "full_attention";
    let e = refusal("layer_types", json!(kinds));
    assert!(e.contains("layer_types[3]") && e.contains("full_attention"), "{e}");
    // The values that mean "off" are accepted, however they are written.
    let mut c = config();
    c["dflash_config"]["input_embedding_scale"] = json!(1.0);
    c["dflash_config"]["final_logit_softcapping"] = Value::Null;
    assert_eq!(DrafterSpec::from_json(&c.to_string()).unwrap(), spec());
}

#[test]
fn a_missing_setting_is_named() {
    for key in ["hidden_size", "sliding_window", "rms_norm_eps", "layer_types", "rope_parameters", "num_target_layers"] {
        let e = refusal(key, Value::Null);
        assert!(e.contains(key), "{key}: {e}");
    }
    let e = refusal("dflash_config/selector_rank", Value::Null);
    assert!(e.contains("dflash_config.selector_rank"), "{e}");
}

#[test]
fn a_drafter_that_does_not_fit_its_target_is_refused_with_both_values() {
    let e = format!("{:#}", DrafterPlan::new(&spec(), &target("configs/llama-3.1-8b.json", Bf16Storage::Checkpoint)).unwrap_err());
    assert!(e.contains("hidden size is 2560") && e.contains("4096"), "{e}");
    let t = target(TARGET, Bf16Storage::Auto);
    for (key, v, names) in [("vocab_size", 248_328, ["248328", "248320"]), ("num_target_layers", 40, ["40", "48"])] {
        let mut c = config();
        c[key] = json!(v);
        let e = format!("{:#}", DrafterPlan::new(&DrafterSpec::from_json(&c.to_string()).unwrap(), &t).unwrap_err());
        assert!(names.iter().all(|n| e.contains(n)), "{key}: {e}");
    }
    let mut c = config();
    c["dflash_config"]["target_layer_ids"] = json!([5, 15, 25, 35, 48]);
    let e = format!("{:#}", DrafterPlan::new(&DrafterSpec::from_json(&c.to_string()).unwrap(), &t).unwrap_err());
    assert!(e.contains("layer 48") && e.contains("0 to 47"), "{e}");
}

#[test]
fn drafts_and_block_rows_are_chosen_apart() {
    let shape = |d, r| BlockShape::new(d, r).map(|s| (s.rows, s.drafts));
    assert_eq!(shape(4, None).unwrap(), (5, 4));
    assert_eq!(shape(4, Some(8)).unwrap(), (8, 4));
    assert_eq!(shape(1, None).unwrap(), (2, 1));
    assert_eq!(shape(7, None).unwrap(), (8, 7));
    for (d, r) in [(8, None), (4, Some(4)), (0, None), (0, Some(2)), (4, Some(9)), (u32::MAX, None)] {
        let e = shape(d, r).unwrap_err().to_string();
        assert!(e.contains("2 to 8 rows") && e.contains("1 to 7 tokens"), "{d} drafts, {r:?} rows: {e}");
    }
}

/// 1,960 MB of weights with the 12-bit `lm_head`, the figure the ticket's estimate rests on, and 42
/// MB of window.
#[test]
fn a_draft_pass_reads_the_planned_bytes() {
    let p = DrafterPlan::new(&spec(), &target(TARGET, Bf16Storage::Auto)).unwrap();
    assert!((p.weight_bytes() / 1e6 - 1960.0).abs() < 2.0, "{} MB", p.weight_bytes() / 1e6);
    let window = p.window_bytes(BlockShape::new(4, None).unwrap()) / 1e6;
    assert!((window - 42.0).abs() < 0.2, "{window} MB");
    // The same drafter beside a target that keeps its head in BF16 reads that head's bytes.
    let plain = DrafterPlan::new(&spec(), &target(TARGET, Bf16Storage::Checkpoint)).unwrap();
    assert_eq!(plain.head_bytes, 2560.0 * 248_320.0 * 2.0);
    assert_eq!(plain.weight_bytes() - plain.head_bytes, p.weight_bytes() - p.head_bytes);
    // Beside a target with a 4-bit copy of its head, it reads the copy: 4 bits a weight and 8 per 16.
    let copy = DrafterPlan::new(&spec(), &target(TARGET, Bf16Storage::Auto).with_draft_head(&(2..=7).collect::<Vec<_>>()).unwrap()).unwrap();
    assert_eq!((copy.head, copy.head_bytes), ("lm_head_draft", 2560.0 * 248_320.0 * 0.5625));
    assert!((copy.weight_bytes() / 1e6 - 1362.0).abs() < 2.0, "{} MB", copy.weight_bytes() / 1e6);
    let e = DrafterPlan::new(&spec(), &target(TARGET, Bf16Storage::Auto).with_draft_head(&[2, 3]).unwrap()).unwrap_err().to_string();
    assert!(e.contains("4-row"), "{e}");
}

/// With a 4-bit head the pass launches the copy's kernels with all their arguments, and only the head changes.
#[test]
fn a_pass_scores_drafts_with_the_4_bit_head_when_the_target_has_one() {
    let t = target(TARGET, Bf16Storage::Auto).with_draft_head(&(2..=7).collect::<Vec<_>>()).unwrap();
    let p = DrafterPlan::new(&spec(), &t).unwrap();
    let (g, tg) = (dgen::generate(&p, &GB10), sparkforge::codegen::generate(&t));
    let pass = Pass::new(&p, &g, &tg, memory(&p)).unwrap();
    for drafts in 1..=7 {
        let v = pass.draft(BlockShape::new(drafts, None).unwrap(), 5000).unwrap();
        let head: Vec<&Launch> = v.iter().filter(|l| l.step == Step::Head).collect();
        let suffix = if drafts == 1 { String::new() } else { format!("_m{drafts}") };
        assert_eq!(head.len(), 1);
        assert_eq!(head[0].entry, format!("gemv_lm_head_draft{suffix}"));
        assert_eq!(head[0].args.len(), 8);
        assert_eq!(head[0].args[4..6], [Arg::Ptr(pass.memory().buffers["normed"].ptr + 2560 * 2), Arg::Ptr(pass.memory().buffers["logits"].ptr)]);
        assert!(tg.pdl.contains(&head[0].entry), "{} does not wait for the kernel before it", head[0].entry);
    }
    // ptxas may move a constant load above the wait, and the kernel before writes the activations.
    let bodies: Vec<&str> = tg.files[0].1.split("extern \"C\"").filter(|b| b.contains("\ngemv_lm_head_draft")).collect();
    assert_eq!(bodies.len(), 7);
    for body in bodies { assert!(body.contains("const bf16* x,") && !body.contains("__ldg(xr"), "{}", &body[..200]); }
    let (_, plain, _) = generated();
    assert_eq!(g.files, plain.files, "the drafter's own kernels do not depend on the head");
}

#[test]
fn every_kernel_fits_a_block_at_every_row_count() {
    let p = DrafterPlan::new(&spec(), &target(TARGET, Bf16Storage::Auto)).unwrap();
    let limit = GB10.smem_per_block_optin;
    for l in linears(&p.spec) {
        let rows = if l.name == "selector_hidden" { 1..=7 } else { 2..=8 };
        for m in rows {
            let g = p.gemv(&l.name, m).unwrap_or_else(|| panic!("{} at {m} rows", l.name));
            assert_eq!((g.n, g.k), (l.n, l.k));
            assert!(g.smem_bytes <= limit && g.smem_bytes == g.staging.smem_bytes(g), "{} at {m} rows: {} B, {:?}", l.name, g.smem_bytes, g.staging);
            assert!(g.grid * g.warps_per_block * g.rows_per_warp >= g.n);
        }
    }
    // Direct reads speed most of these up alone and slow the whole pass on GB10.
    assert!(p.gemvs.iter().all(|g| g.staging != Staging::Direct));
    for l in ["fc", "o_proj", "down"] {
        for m in 2..=8 {
            let g = p.gemv(l, m).unwrap();
            assert_eq!((g.rows_per_warp, g.grid), (2, 160), "{l} at {m} rows");
            // `fc`'s rows are 25,600 B, so only three fit whole.
            assert_eq!(g.staging == Staging::Whole, m <= if l == "fc" { 3 } else { 6 }, "{l} at {m} rows");
        }
    }
    for g in &p.context_gemms {
        assert!(g.smem_bytes <= limit && g.m == 2048 && g.k.is_multiple_of(g.bk) && g.n.is_multiple_of(g.bn), "{g:?}");
    }
    let a = &p.attn;
    assert!(a.smem_bytes <= limit && a.splits * a.keys_per_split >= 2048 + 7, "{a:?}");
    // Three blocks an SM, so 18 splits of each KV head are resident at once.
    assert_eq!((a.ctas_per_sm, a.splits), (3, 18), "{a:?}");
    assert!(a.splits * a.kv_heads <= a.ctas_per_sm * GB10.sm_count, "{a:?}");
    // The window behind the anchor, the block, and a block of rejected positions.
    assert_eq!(p.ring, 2064);
    assert_eq!(p.buffer("k_cache"), Some(2064 * 5 * 1024 * 2));
}

/// The shortest window accepted is a full block, and its plan still has a rotation for each row of one.
#[test]
fn a_window_of_one_block_is_planned() {
    let mut c = config();
    c["sliding_window"] = json!(8);
    let p = DrafterPlan::new(&DrafterSpec::from_json(&c.to_string()).unwrap(), &target(TARGET, Bf16Storage::Auto)).unwrap();
    assert_eq!((p.ring, p.buffer("rotary")), (24, Some(8 * 128 * 2)));
}

/// A check's context and block both lie inside the model, however few positions it has beyond the window.
#[test]
fn checked_rounds_fit_the_positions() {
    let target = target(TARGET, Bf16Storage::Auto);
    for (window, max_pos) in [(8, 16), (8, 17), (8, 262_144), (2048, 16), (2048, 2048), (2048, 2049), (2048, 2055), (2048, 3000), (2048, 4100), (2048, 262_144)] {
        let mut c = config();
        (c["sliding_window"], c["max_position_embeddings"]) = (json!(window), json!(max_pos));
        let p = DrafterPlan::new(&DrafterSpec::from_json(&c.to_string()).unwrap(), &target).unwrap();
        assert_eq!(p.max_pos, max_pos);
        assert!(p.check_start(p.longest_context()) + p.longest_context() <= max_pos);
        for rows in 2..=8 {
            let start = p.check_start(rows);
            assert!(rows <= start && start + rows <= max_pos, "{rows} rows at {start}, window {window}, {max_pos} positions");
            // The first row's lowest position is hidden from the others wherever the model has room for that.
            assert!(start + 1 >= window || max_pos < window + rows - 1, "{rows} rows at {start} hide nothing, {max_pos} positions");
        }
    }
    let p = DrafterPlan::new(&spec(), &target).unwrap();
    assert_eq!(p.check_start(8), 5000, "past the first wrap when there is room");
}

/// With the shortest window accepted, the last row of a full block still sees the first.
#[test]
fn the_anchor_reaches_the_last_of_eight_rows() {
    let (s, w) = small(8);
    let mut rng = Rng(15);
    let taps = rng.bf16(20 * s.tap_width() as usize);
    let mut x = rng.bf16(8 * 64);
    let last = |x: &[u16]| {
        let mut cache = Cache::new(&s, 24);
        dref::context(&s, &w, &taps, 0, &mut cache).unwrap();
        run(&s, &w, x, 20, &mut cache).0[0][7 * 64..].to_vec()
    };
    let before = last(&x);
    x[..64].copy_from_slice(&rng.bf16(64));
    assert_ne!(before, last(&x));
    assert_eq!(dref::visible(&s, 20, 8, 7), 20..28);
}

#[test]
fn the_real_config_calls_for_the_checkpoints_81_tensors() {
    let names: std::collections::BTreeSet<_> = layout(&spec()).into_iter().flat_map(|p| p.parts).map(|(n, _)| n).collect();
    assert_eq!(names.len(), 81);
    // Everything but the K and V rows is copied once: the file's tensor bytes plus `ctx_kv`.
    let bytes: u64 = layout(&spec()).iter().map(|p| p.bytes()).sum();
    assert_eq!(bytes, 1_206_140_008 - 8 - 8800 + 10_240 * 2560 * 2);
}

#[test]
fn a_drafter_checkpoint_is_matched_and_packed() {
    let ck = DrafterCheckpoint::open(&common::write_hybrid("drafter-ok", &small_config(), &small_tensors(), &[])).unwrap();
    assert_eq!(ck.tensors(), 6 + 2 * 15);
    // Packed rows are the parts' rows end to end.
    let find = |n: &str| ck.layout.iter().find(|p| p.name == n).unwrap();
    let qkv = ck.read(find("layers.1.qkv")).unwrap();
    let ctx = ck.read(find("ctx_kv")).unwrap();
    let kv_bytes = 128 * 64 * 2;
    assert_eq!(qkv.len(), 6 * kv_bytes);
    assert_eq!(ctx.len(), 4 * kv_bytes);
    assert_eq!(qkv[4 * kv_bytes..], ctx[2 * kv_bytes..], "layer 1's K and V rows, in both matrices");
    assert_ne!(ctx[..kv_bytes], ctx[2 * kv_bytes..3 * kv_bytes], "the fixture's layers differ");
}

#[test]
fn a_wrong_drafter_checkpoint_is_refused_naming_the_tensor() {
    let open = |name: &str, ts: &[common::Tensor]| format!("{:#}", DrafterCheckpoint::open(&common::write_hybrid(name, &small_config(), ts, &[])).unwrap_err());
    let ts = small_tensors();
    let at = |n: &str| ts.iter().position(|t| t.0 == n).unwrap();

    let mut missing = ts.clone();
    missing.remove(at("layers.1.mlp_conv.base_kernel"));
    let e = open("drafter-missing", &missing);
    assert!(e.contains("no tensor layers.1.mlp_conv.base_kernel"), "{e}");

    let mut misshapen = ts.clone();
    misshapen[at("fc.weight")].2 = vec![320, 64];
    let e = open("drafter-shape", &misshapen);
    assert!(e.contains("fc.weight") && e.contains("[320, 64]") && e.contains("[64, 320]"), "{e}");

    let mut dtype = ts.clone();
    dtype[at("norm.weight")].1 = "F16";
    let e = open("drafter-dtype", &dtype);
    assert!(e.contains("norm.weight is F16"), "{e}");

    let mut extra = ts.clone();
    extra.push(("lm_head.weight".into(), "BF16", vec![32, 64]));
    let e = open("drafter-extra", &extra);
    assert!(e.contains("lm_head.weight") && e.contains("does not use"), "{e}");
}

#[test]
fn drafter_memory_is_admitted_with_its_buffers() {
    let ck = DrafterCheckpoint::open(&common::write_hybrid("drafter-admit", &small_config(), &small_tensors(), &[])).unwrap();
    // The small drafter has no target to be planned for, so it borrows the real plan's buffers.
    let mut p = DrafterPlan::new(&spec(), &target(TARGET, Bf16Storage::Auto)).unwrap();
    let lock = common::dir("drafter-lock").join("admission.lock");
    let e = format!("{:#}", ck.admit_with(&p, &lock, || Some(u64::MAX)).err().unwrap());
    assert!(e.contains("another config"), "{e}");
    p.spec = ck.spec.clone();
    let need = ck.copy_bytes() + ck.overhead_bytes(&p) + sparkforge::weights::HEADROOM_BYTES;
    assert!(ck.overhead_bytes(&p) > p.buffer_bytes() && p.buffer_bytes() > 100_000_000);
    assert!(ck.admit_with(&p, &lock, || Some(need)).is_ok());
    let e = format!("{:#}", ck.admit_with(&p, &lock, || Some(need - 1)).err().unwrap());
    assert!(e.contains("refusing to copy") && e.contains("MemAvailable"), "{e}");
}

// ---- The host reference ----

use sparkforge::drafter::reference::{self as dref, Cache, Weights};
use sparkforge::reference::{bf2f, f2bf, Rng};

fn bf(v: &[f32]) -> Vec<u16> { v.iter().map(|&x| f2bf(x)).collect() }

/// The small drafter with a window short enough to fill, and random weights.
fn small(window: u32) -> (DrafterSpec, Weights) {
    let mut s = DrafterSpec::from_json(&small_config().to_string()).unwrap();
    s.window = window;
    let mut rng = Rng(7);
    let w = layout(&s).iter().map(|p| (p.name.clone(), rng.bf16_scaled(p.bytes() as usize / 2, 0.3))).collect();
    (s, Weights(w))
}

#[test]
fn the_first_row_of_a_convolution_uses_only_its_own_row() {
    let (s, _) = small(8);
    let (h, g) = (64usize, 4usize);
    // Row r holds r + 2 everywhere. Side 1: base 1 and 0.5, deltas 0.25 and 0.5 in group 2, else 0.
    let x: Vec<u16> = (0..3).flat_map(|r| bf(&vec![r as f32 + 2.0; h])).collect();
    let mut base = bf(&vec![100.0; 4 * h]);
    base[2 * h..3 * h].fill(f2bf(1.0));
    base[3 * h..].fill(f2bf(0.5));
    let mut deltas = vec![0u16; 3 * 4 * g];
    for r in 0..3 {
        deltas[r * 4 * g + 2 * g + 2] = f2bf(0.25);
        deltas[r * 4 * g + 3 * g + 2] = f2bf(0.5);
    }
    let y = dref::convolve(&s, 1, &x, &deltas, &base);
    let at = |r: usize, c: usize| bf2f(y[r * h + c]);
    // Outside group 2 (channels 32 to 47): x[r] + 0.5 x[r-1]. Inside: 1.25 x[r] + x[r-1].
    assert_eq!([at(0, 0), at(1, 0), at(2, 63)], [2.0, 4.0, 5.5]);
    assert_eq!([at(0, 32), at(1, 47), at(2, 40)], [2.5, 5.75, 8.0]);
}

#[test]
fn a_convolution_rounds_every_coefficient_product_and_sum() {
    let (s, _) = small(8);
    let h = 64;
    // 1 + 2^-8 rounds to 1 as a coefficient; kept exact it would carry into the product.
    let base: Vec<u16> = [bf(&vec![1.0; h]), bf(&vec![0.0; 3 * h])].concat();
    let deltas = bf(&[0.003_906_25; 16]);
    let y = dref::convolve(&s, 0, &bf(&vec![1.5; h]), &deltas, &base);
    assert!(y.iter().all(|&v| bf2f(v) == 1.5));
}

#[test]
fn block_rows_see_their_window_and_every_row_of_the_block() {
    let s = spec();
    assert_eq!(dref::visible(&s, 5000, 5, 0), 2953..5005);
    assert_eq!(dref::visible(&s, 5000, 5, 1), 2954..5005);
    assert_eq!(dref::visible(&s, 0, 2, 0), 0..2);
    assert_eq!(dref::visible(&s, 2047, 8, 1), 1..2055);
    // A value outside every row's window is never read, and one at a window's edge is.
    let (s, _) = small(8);
    let (ring, start, rows) = (24u32, 50u32, 3u32);
    let mut rng = Rng(3);
    let n = (ring * s.kv_dim()) as usize;
    let (k, v) = (rng.bf16(n), rng.bf16(n));
    let q = rng.bf16((rows * s.q_dim()) as usize);
    let poisoned = |pos: u32| {
        let mut v = v.clone();
        v[(pos % ring) as usize * 128..][..128].fill(0x7fc0);
        let out = dref::attention(&s, &q, &k, &v, ring, start);
        out.chunks(s.q_dim() as usize).map(|r| r.iter().any(|x| x.is_nan())).collect::<Vec<_>>()
    };
    assert_eq!(poisoned(42), [false, false, false]);
    assert_eq!(poisoned(43), [true, false, false]);
    assert_eq!(poisoned(44), [true, true, false]);
    assert_eq!(poisoned(52), [true, true, true]);
}

#[test]
fn ties_go_to_the_lowest_token() {
    assert_eq!(dref::top_k(&bf(&[1.0; 40]), 16).iter().map(|c| c.0).collect::<Vec<_>>(), (0..16).collect::<Vec<_>>());
    // Two above the rest, and a tie across the cutoff.
    let mut l = vec![0.0f32; 40];
    (l[39], l[20], l[7], l[30]) = (3.0, 2.0, 1.0, 1.0);
    assert_eq!(dref::top_k(&bf(&l), 3), [(39, 3.0), (20, 2.0), (7, 1.0)]);
    let (s, _) = small(8);
    let zero = vec![0u16; 32 * 16];
    let path = dref::select(&s, &[vec![(9, 1.0), (4, 1.0)]], &[0u16; 16], &zero, &zero, 3);
    assert_eq!((path[0].token, path[0].margin), (4, 0.0));
}

#[test]
fn the_selector_follows_the_token_it_chose() {
    let (s, _) = small(8);
    let (mut a, mut b) = (vec![0u16; 32 * 16], vec![0u16; 32 * 16]);
    // Token 9 is followed by 12, token 4 (the first position's loser) by 11.
    (a[9 * 16], b[12 * 16]) = (f2bf(1.0), f2bf(1.0));
    (a[4 * 16 + 1], b[11 * 16 + 1]) = (f2bf(1.0), f2bf(5.0));
    let candidates = [vec![(9, 2.0), (4, 1.0)], vec![(11, 0.5), (12, 0.5)]];
    let path = dref::select(&s, &candidates, &bf(&[1.0; 32]), &a, &b, 0);
    assert_eq!(path.iter().map(|c| c.token).collect::<Vec<_>>(), [9, 12]);
    assert_eq!(path[1].margin, 1.0);
    // An anchor that is no token leaves the logits alone.
    a.fill(f2bf(3.0));
    for anchor in [32, u32::MAX] {
        assert_eq!(dref::select(&s, &candidates[..1], &bf(&[1.0; 16]), &a, &b, anchor)[0], dref::Choice { token: 9, margin: 1.0 });
    }
}

/// The scores a draft count could be chosen from: every candidate's, best first, after the drafts that were made.
#[test]
fn scores_follow_the_drafts_made() {
    let (s, _) = small(8);
    let (mut a, mut b) = (vec![0u16; 32 * 16], vec![0u16; 32 * 16]);
    // Token 9 is followed by 12.
    (a[9 * 16], b[12 * 16]) = (f2bf(1.0), f2bf(1.0));
    let candidates = [vec![(4, 2.0), (9, 1.5)], vec![(11, 0.5), (12, 0.25)]];
    let hidden = bf(&[1.0; 32]);
    let ranked = |hidden: &[u16], got: &[u32]| dref::scores(&s, &candidates, hidden, &a, &b, 0, got);
    let after = |hidden: &[u16], got: &[u32]| ranked(hidden, got).into_iter().map(|r| r.scores).collect::<Vec<_>>();
    // Which score is the draft's, even when another is a little higher.
    let own = |got: &[u32]| ranked(&hidden, got).iter().map(|r| r.draft).collect::<Vec<_>>();
    assert_eq!((own(&[4, 11]), own(&[9, 12]), own(&[4, 7])), (vec![Some(0); 2], vec![Some(1), Some(0)], vec![Some(0), None]));
    assert_eq!(after(&hidden, &[4, 11]), [[2.0, 1.5], [0.5, 0.25]]);
    assert_eq!(after(&hidden, &[9, 12]), [[2.0, 1.5], [1.25, 0.5]]);
    // Another position's hidden states change the scores, and the draft is then no longer their choice.
    let other = bf(&[-1.0; 32]);
    assert_eq!(after(&other, &[9, 12])[1], [0.5, -0.75]);
    assert_eq!(dref::misselected(&s, &candidates[1..], &other[16..], &a, &b, 9, &[12], 1e-4), Some(0));
    assert_eq!(dref::misselected(&s, &candidates[1..], &hidden[16..], &a, &b, 9, &[12], 1e-4), None);
}

/// A record of three blocks of two drafts after the output 5, 6, 7, 8.
fn recorded() -> sparkforge::drafter::score_records::Recorded {
    use sparkforge::drafter::score_records::{Recorded, Scored};
    let near_tie = dref::Ranked { scores: vec![1.00008, 1.0], draft: Some(1) };
    let block = |drafts: [u32; 2]| Scored::new(drafts.to_vec(), vec![near_tie.clone(), dref::Ranked { scores: vec![2.0, 0.5], draft: Some(0) }]).unwrap();
    Recorded::new(vec![5, 6, 7, 8], vec![block([6, 9]), block([7, 8]), block([8, 1])])
}

/// A record says which score is the draft's, and which head scored it.
#[test]
fn a_record_marks_the_drafts_score_and_names_the_head() {
    use sparkforge::drafter::score_records::Scored;
    let r = recorded();
    assert_eq!(r.blocks[0].draft_ranks, [1, 0]);
    assert_eq!(r.blocks.iter().map(|b| (b.agreed, b.cut)).collect::<Vec<_>>(), [(1, false), (2, false), (1, true)]);
    assert!(Scored::new(vec![3], vec![dref::Ranked { scores: vec![1.0], draft: None }]).is_none(), "a draft that is no candidate has no score");
    let line = |head| r.clone().line(&"p1".into(), 8, head).unwrap();
    let (short, full) = (line(true), line(false));
    assert_eq!((&short["head"], &full["head"]), (&"4-bit".into(), &"full".into()));
    assert_eq!((&short["name"], &short["drafts"], &short["block_rows"]), (&"p1".into(), &2.into(), &8.into()));
    assert_eq!(short["recorded"]["blocks"][0]["draft_ranks"], serde_json::json!([1, 0]));
    assert_eq!(short["recorded"]["blocks"][0]["scores"][0], serde_json::json!([1.0001, 1.0]));
}

/// A round is compared with the record by the tokens it emits, not by their number.
#[test]
fn a_round_with_a_wrong_token_differs_from_the_record() {
    let r = recorded();
    assert_eq!(r.differs(0, &[6, 9], &[6, 7]), None);
    assert_eq!(r.differs(1, &[7, 8], &[7, 8]), None);
    assert_eq!(r.differs(2, &[8, 1], &[8]), None);
    let wrong = |at, drafts: &[u32], emitted: &[u32]| r.differs(at, drafts, emitted).unwrap();
    assert!(wrong(0, &[6, 8], &[6, 7]).contains("drafted [6, 8]"));
    assert!(wrong(0, &[6, 9], &[6]).contains("emitted [6]"));
    assert!(wrong(0, &[6, 9], &[6, 8]).contains("emitted [6, 8], recorded [6, 7]"));
    // One token of the budget left, and as many tokens as recorded.
    assert!(wrong(2, &[8, 1], &[9]).contains("emitted [9], recorded [8]"));
    // A record without that position's block agrees with no round there.
    let short = sparkforge::drafter::score_records::Recorded { blocks: r.blocks[..2].to_vec(), ..r.clone() };
    assert!(short.differs(2, &[8, 1], &[9]).unwrap().contains("has no recorded block"));
}

/// A draft's confidence is the logit of its softmax share of its row.
#[test]
fn confidence_weighs_a_draft_against_the_other_candidates() {
    let (s, _) = small(8);
    let zero = vec![0u16; 32 * 16];
    let of = |row: &[f32], draft| dref::confidences(&s, &[row.iter().zip(1..).map(|(&v, id)| (id, v)).collect()], &[0; 16], &zero, &zero, 0, &[draft])[0];
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} and {b}");
    let far = |best: [f32; 2]| best.into_iter().chain([-100.0; 14]).collect::<Vec<_>>();
    near(of(&far([0.0, 0.0]), 1), 0.0);
    near(of(&far([5.0, 0.0]), 1), 5.0);
    near(of(&far([5.0, 0.0]), 2), -5.0);
    // 100 above every other candidate: their sum is far below f32's smallest number.
    near(of(&[&[0.0][..], &[-120.0; 15]].concat(), 1), 120.0 - 15f64.ln());
    let share = |v: f64| (v / (1.0 - v)).ln();
    near(of(&[2.0, 1.0, 0.0], 1), share(2f64.exp() / (2f64.exp() + 1f64.exp() + 1.0)));
    assert!(of(&[2.0, 1.0], 9).is_nan());
}

/// Hidden states of another position can leave every draft the choice and still change its score.
#[test]
fn hidden_states_of_another_row_are_found_when_the_choice_stays() {
    let (s, w) = small(8);
    let projection = w.get("selector_hidden").unwrap();
    let rows = Rng(11).bf16_scaled(3 * 64, 1.0);
    let hidden = dref::round(&dref::project(projection, 16, &rows));
    let off = |hidden: &[u16]| dref::misprojected(&s, projection, &rows, hidden, 1.0 / 64.0);
    assert_eq!(off(&hidden), None);
    // Row 0's states at row 1. Without a pair term the candidates' logits alone choose, so the choice cannot show it.
    let mut other = hidden.clone();
    other.copy_within(..16, 16);
    let zero = vec![0u16; 32 * 16];
    let candidates = [vec![(4, 2.0), (9, 1.5)], vec![(11, 0.5), (12, 0.25)], vec![(3, 1.0), (5, 0.0)]];
    assert_eq!(dref::misselected(&s, &candidates, &other, &zero, &zero, 0, &[4, 11, 3], 1e-4), None);
    assert_eq!(off(&other), Some(1));
    // The right row at twice its size, and a NaN.
    let twice: Vec<u16> = hidden.iter().enumerate().map(|(i, &v)| if i >= 32 { f2bf(2.0 * bf2f(v)) } else { v }).collect();
    assert_eq!(off(&twice), Some(2));
    let mut nan = hidden;
    nan[5] = 0x7fc0;
    assert_eq!(off(&nan), Some(0));
}

#[test]
fn a_close_choice_excuses_only_the_other_close_candidate() {
    let (s, _) = small(8);
    let (mut a, mut b) = (vec![0u16; 32 * 16], vec![0u16; 32 * 16]);
    // Token 9 is followed by 12, any other by 11.
    (a[9 * 16], b[12 * 16]) = (f2bf(1.0), f2bf(1.0));
    let candidates = [vec![(4, 2.0), (9, 1.99995), (7, 0.5)], vec![(11, 0.5), (12, 0.0), (13, -1.0)]];
    let wrong = |got: &[u32]| dref::misselected(&s, &candidates, &bf(&[1.0; 32]), &a, &b, 0, got, 1e-4);
    assert_eq!(wrong(&[4, 11]), None);
    // The second best is excused, and what follows is judged after it.
    assert_eq!(wrong(&[9, 12]), None);
    assert_eq!(wrong(&[9, 11]), Some(1));
    assert_eq!(wrong(&[4, 12]), Some(1));
    assert_eq!(wrong(&[7, 11]), Some(0), "a distant third candidate");
    assert_eq!(wrong(&[20, 11]), Some(0), "not a candidate");
    assert_eq!(wrong(&[u32::MAX, 11]), Some(0), "never written");
    assert_eq!(wrong(&[4]), Some(1), "a missing draft");
    assert_eq!(wrong(&[4, 11, 7]), Some(2), "an extra draft");
    // Of two equal scores just below the best, only the lower id can have won.
    let near = [vec![(4, 2.0), (7, 1.99995), (9, 1.99995)]];
    let after = |got| dref::misselected(&s, &near, &[0; 16], &a, &b, 0, &[got], 1e-4);
    assert_eq!((after(4), after(7), after(9)), (None, None, Some(0)));
    // Zeros of either sign are equal. An anchor outside the vocabulary and successors of -1 leave the logits' signs.
    let zeros = [vec![(4, -0.0), (9, 0.0)]];
    let (hidden, minus) = (bf(&[1.0; 16]), bf(&[-1.0; 32 * 16]));
    let signed = |got| dref::misselected(&s, &zeros, &hidden, &a, &minus, u32::MAX, &[got], 1e-4);
    assert_eq!((signed(4), signed(9)), (None, Some(0)));
    assert_eq!(dref::select(&s, &zeros, &hidden, &a, &minus, u32::MAX)[0].token, 4);
    // Scores that are exactly equal leave no choice.
    let tied = [vec![(9, 1.0), (4, 1.0)]];
    let wrong = |got| dref::misselected(&s, &tied, &[0; 16], &a, &b, 0, &[got], 1e-4);
    assert_eq!((wrong(4), wrong(9)), (None, Some(0)));
}

#[test]
fn rotation_pairs_the_halves_of_a_head_with_bf16_sines() {
    let s = spec();
    let mut x = vec![0u16; 128];
    x[3] = f2bf(1.0);
    let y = dref::rotate(&s, &x, 1234);
    let angle = (1234f32 * sparkforge::qsa::inv_freq(10_000.0, 128)[3]) as f64;
    let bf16 = |v: f64| bf2f(sparkforge::reference::f64_to_bf16(v)) as f64;
    assert_eq!((y[3], y[67]), (bf16(angle.cos()), bf16(angle.sin())));
    assert!(y.iter().enumerate().all(|(i, &v)| v == 0.0 || i == 3 || i == 67));
    assert_ne!(y[3], angle.cos(), "a cosine kept in f64");
}

/// With fewer hidden rows than candidate rows, the drafts of the missing rows would go unjudged.
#[test]
#[should_panic(expected = "not one row per candidate row")]
fn a_choice_is_not_judged_without_its_hidden_row() {
    let (s, _) = small(8);
    let zero = vec![0u16; 32 * 16];
    dref::misselected(&s, &[vec![(4, 2.0)], vec![(11, 0.5)]], &[0; 16], &zero, &zero, 0, &[4, 12], 1e-4);
}

/// What a block computes, bit for bit.
fn run(s: &DrafterSpec, w: &Weights, x: &[u16], start: u32, cache: &mut Cache) -> (Vec<Vec<u16>>, Vec<u16>) {
    let b = dref::block(s, w, x, start, cache).unwrap();
    assert!(b.hidden.iter().all(|&v| bf2f(v).is_finite()), "a block read a position nothing wrote");
    (b.layers, b.hidden)
}

/// The anchor is at 12 after 5 verified positions from 10 on, of which 2 were committed: the block
/// must read nothing of positions 12 to 14 as the context left them.
#[test]
fn a_block_overwrites_rejected_positions_before_reading_them() {
    let (s, w) = small(8);
    let mut rng = Rng(11);
    let taps = rng.bf16(15 * s.tap_width() as usize);
    let upto = |n: usize| &taps[..n * s.tap_width() as usize];
    let x = rng.bf16(3 * 64);
    let mut clean = Cache::new(&s, 24);
    dref::context(&s, &w, upto(12), 0, &mut clean).unwrap();
    let mut used = Cache::new(&s, 24);
    dref::context(&s, &w, upto(10), 0, &mut used).unwrap();
    dref::context(&s, &w, &upto(15)[10 * s.tap_width() as usize..], 10, &mut used).unwrap();
    assert_eq!(run(&s, &w, &x, 12, &mut clean), run(&s, &w, &x, 12, &mut used));
}

#[test]
fn only_the_last_window_of_a_prompt_matters() {
    let (s, w) = small(8);
    let mut rng = Rng(12);
    let taps = rng.bf16(40 * s.tap_width() as usize);
    let x = rng.bf16(8 * 64);
    let mut all = Cache::new(&s, 24);
    dref::context(&s, &w, &taps, 0, &mut all).unwrap();
    let mut last = Cache::new(&s, 24);
    dref::context(&s, &w, &taps[32 * s.tap_width() as usize..], 32, &mut last).unwrap();
    assert_eq!(run(&s, &w, &x, 40, &mut all), run(&s, &w, &x, 40, &mut last));
}

#[test]
fn a_later_row_changes_the_first_rows_output() {
    let (s, w) = small(8);
    let mut rng = Rng(13);
    let mut x = rng.bf16(4 * 64);
    let first = |x: &[u16]| run(&s, &w, x, 0, &mut Cache::new(&s, 24)).0[0][..64].to_vec();
    let before = first(&x);
    x[3 * 64..].copy_from_slice(&rng.bf16(64));
    assert_ne!(before, first(&x));
}

#[test]
fn drafts_follow_the_rows_after_the_anchor() {
    let (s, w) = small(8);
    let mut rng = Rng(14);
    let x = rng.bf16(5 * 64);
    let head = rng.bf16(32 * 64);
    let b = dref::block(&s, &w, &x, 0, &mut Cache::new(&s, 24)).unwrap();
    let four = dref::drafts(&s, &w, &b, &head, 3, 4).unwrap();
    // Asking for fewer drafts of the same block returns the same first ones.
    assert_eq!(dref::drafts(&s, &w, &b, &head, 3, 2).unwrap(), four[..2]);
    // The first draft comes from the first mask row, not the anchor's.
    let logits = dref::round(&dref::project(&head, 32, &b.hidden[64..128]));
    assert!(dref::top_k(&logits, 16).iter().any(|c| c.0 == four[0].token));
}

#[test]
fn the_rotary_table_rounds_through_f32_as_the_reference_makes_it() {
    // The sine is -0.92773437..., whose f32 is the midpoint of two BF16 values: once from f64 it rounds
    // to -0.92578125, and through f32 to the even one.
    let (_, sin) = dref::cos_sin(&spec(), 5774)[50];
    assert_eq!(sin, -0.9296875);
}

use sparkforge::drafter::recorded::{check_drafts, compare, logit_error, swapped, taps, Compared, Comparison, Expected, Recording, Run, LOGIT_TOL, SCORE_TOL};

/// The first values are the ones `record.py` draws, so both sides feed the drafter the same taps.
#[test]
fn seeded_taps_do_not_depend_on_how_many_are_drawn() {
    let all = taps(884_000, 1000);
    assert_eq!(all[..4], [0.992_269_3f32, -0.735_204_8, 0.366_388_9, -0.986_259_7].map(f2bf));
    assert_eq!(taps(884_000, 10), all[..10]);
    assert_ne!(taps(884_001, 10), all[..10]);
    assert!(all.iter().all(|&v| (-1.0..=1.0).contains(&bf2f(v))) && all.iter().any(|&v| bf2f(v) < -0.9) && all.iter().any(|&v| bf2f(v) > 0.9));
}

#[test]
fn a_draft_may_differ_only_where_the_recorded_scores_nearly_tie() {
    let s = spec();
    let row = vec![f2bf(1.0); s.hidden as usize];
    let want = |margin| Expected {
        layers: vec![row.clone(); s.layers as usize],
        hidden: row.clone(),
        candidates: vec![],
        drafts: [(5, 1.0), (6, margin), (7, 1.0)].map(|(token, margin)| dref::Choice { token, margin }).to_vec(),
    };
    let got = |margin, drafts: &[u32]| compare(&s, &want(margin), &want(margin).layers, &row, drafts);
    let passes = |alone: &Comparison| Compared { alone: alone.clone(), swapped: Some(0), logits: 0.0, through: got(1.0, &[5, 6, 7]) }.passes();
    let same = got(1.0, &[5, 6, 7]);
    assert!(passes(&same) && (same.equal, same.changed, same.excepted) == (3, 0, 0));
    let near = got(SCORE_TOL, &[5, 9, 9]);
    assert!(passes(&near) && (near.equal, near.changed, near.excepted) == (1, 2, 2), "{near:?}");
    let wrong = got(2.0 * SCORE_TOL, &[5, 9, 7]);
    assert!(!passes(&wrong) && wrong.wrong == Some(1), "{wrong:?}");
    // Every changed draft is counted, and one that agrees again after it is not.
    assert_eq!((wrong.equal, wrong.changed), (1, 1));
    assert!(wrong.to_string().contains("1 drafts equal, 1 changed"), "{wrong}");
    let missing = got(1.0, &[5, 6]);
    assert!(!passes(&missing) && missing.changed == 1, "a missing draft passed");
    // Run through, rounding alone may change a draft, but a layer far off is an error either way.
    assert!(Compared { alone: same.clone(), swapped: Some(1), logits: 0.0, through: wrong }.passes());
    let off = |by: f32| { let mut c = same.clone(); c.layers[4] = by as f64; c };
    assert!(Compared { alone: same.clone(), swapped: Some(1), logits: 0.0, through: off(0.2) }.passes());
    // Candidates that are the recorded ones with other logits are an error too.
    assert!(!Compared { alone: same.clone(), swapped: Some(0), logits: 1.0, through: same.clone() }.passes());
    assert!(!Compared { alone: same.clone(), swapped: Some(1), logits: 0.0, through: off(0.3) }.passes() && !Compared { alone: off(0.2), swapped: Some(0), logits: 0.0, through: same.clone() }.passes());
}

#[test]
fn candidates_may_differ_only_at_the_cutoff() {
    // The recorded case: 256 and 313 tie for the last place, and torch.topk kept 313.
    let want = [(314, 11.5625), (25, 11.0), (440, 9.625), (313, 9.5625)];
    assert_eq!(swapped(&want, &want), Some(0));
    assert_eq!(swapped(&want, &[(314, 11.5625), (25, 11.0), (440, 9.625), (256, 9.5625)]), Some(1));
    assert_eq!(swapped(&want, &[(314, 11.5625), (25, 11.0), (440, 9.625), (256, 9.75)]), None);
    assert_eq!(swapped(&want, &[(314, 11.5625), (440, 9.625), (313, 9.5625), (256, 9.5625)]), None, "a high candidate went missing");
    assert_eq!(swapped(&want, &[(314, 11.5625), (25, 11.0), (440, 9.625), (256, 9.5)]), None, "one BF16 step under the cutoff");
    assert_eq!(swapped(&want, &want[..3]), None);
    let twice = [(314, 11.5625), (25, 11.0), (440, 9.625), (440, 9.625)];
    assert_eq!(swapped(&want, &twice), None, "a candidate twice in place of the one at the cutoff");
    assert_eq!(swapped(&twice, &twice), None);
}

/// A head that is wrong by a constant factor keeps every candidate.
#[test]
fn doubled_logits_fail_the_recorded_comparison() {
    let want = [(314, 11.5625), (25, 11.0), (440, 9.625), (313, 9.5625)];
    let doubled = want.map(|(id, v)| (id, 2.0 * v));
    assert_eq!(swapped(&want, &doubled), Some(0));
    assert_eq!(logit_error(&want, &doubled), 1.0);
    // One BF16 step of the largest passes, a token in only one list is not compared, and NaN fails.
    let step = [(314, 11.625), (25, 11.0), (440, 9.625), (256, 9.5625)];
    assert!(logit_error(&want, &step) > 0.0 && logit_error(&want, &step) <= LOGIT_TOL);
    assert_eq!(logit_error(&want, &[(314, f32::NAN)]), f64::INFINITY);
}

/// A recorded draft that no selector could have chosen is an error, not a near tie.
#[test]
fn a_recorded_draft_must_be_one_of_its_candidates() {
    let candidates = [314, 25, 440, 313];
    assert!(check_drafts(&[25, 440], &candidates, 2).is_ok());
    for (drafts, names) in [([248_320, 440], "draft 1 is token 248320"), ([25, 25], "draft 2 is token 25")] {
        let e = check_drafts(&drafts, &candidates, 2).unwrap_err().to_string();
        assert!(e.contains(names), "{e}");
    }
}

#[test]
fn a_recorded_block_the_drafter_cannot_run_is_refused() {
    let s = spec();
    let good = Run { rows: 8, start: 5000, context: 2048, seed: 1, anchor: 248_319 };
    assert!(good.check(&s).is_ok());
    for (bad, names) in [
        (Run { rows: 0, ..good }, "2 to 8 rows"),
        (Run { rows: 9, ..good }, "2 to 8 rows"),
        (Run { context: 0, ..good }, "1 to 2048 positions"),
        (Run { context: 2049, ..good }, "1 to 2048 positions"),
        (Run { start: 100, ..good }, "none before 0"),
        (Run { rows: 5, context: 100, ..good }, "reads the 2047 positions before 5000, and the context has 100"),
        (Run { context: 2046, ..good }, "the context has 2046"),
        (Run { start: 2000, context: 1999, ..good }, "reads the 2000 positions before 2000"),
        (Run { start: u32::MAX - 3, ..good }, "last position"),
        (Run { start: s.max_pos - 7, ..good }, "last position"),
        (Run { anchor: 248_320, ..good }, "248320 tokens"),
    ] {
        let e = bad.check(&s).expect_err(names).to_string();
        assert!(e.contains(names), "{bad:?}: {e}");
    }
    // Every position the window reaches is enough.
    for (start, context) in [(5000, 2047), (100, 100), (1, 1)] { assert!(Run { start, context, ..good }.check(&s).is_ok()); }
}

/// The error of a recording names the block. The fixture's bytes count up, so its table of runs has to be written over.
#[test]
fn a_recording_with_too_little_context_is_refused_naming_the_block() {
    let open = |context: i64| {
        let dir = common::write_hybrid("drafter-recording", &json!({}), &[("runs".into(), "I64", vec![5])], &[]);
        let file = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).find(|p| p.extension().is_some_and(|e| e == "safetensors")).unwrap();
        let mut b = std::fs::read(&file).unwrap();
        let at = b.len() - 40;
        b.truncate(at);
        b.extend([5, 5000, context, 1, 0].iter().flat_map(|v: &i64| v.to_le_bytes()));
        std::fs::write(&file, b).unwrap();
        Recording::open(&dir, &spec()).map(|r| r.runs)
    };
    assert_eq!(open(2048).unwrap(), [Run { rows: 5, start: 5000, context: 2048, seed: 1, anchor: 0 }]);
    let e = format!("{:#}", open(100).unwrap_err());
    assert!(e.contains("rows: 5, start: 5000, context: 100") && e.contains("the context has 100"), "{e}");
}

/// The context of the block compared last, for the next one if it has the same.
#[derive(Default)]
struct Kept(Option<((u64, u32, u32), Cache)>);

impl Kept {
    fn of(&mut self, run: &Run, build: impl FnOnce() -> Cache) -> &Cache {
        if self.0.as_ref().is_none_or(|(key, _)| *key != run.context_key()) { self.0 = Some((run.context_key(), build())); }
        &self.0.as_ref().unwrap().1
    }
}

#[test]
fn a_context_is_reused_only_for_the_same_seed_positions_and_length() {
    let (s, w) = small(8);
    let first = Run { rows: 5, start: 20, context: 12, seed: 7, anchor: 3 };
    let build = |r: &Run| {
        let mut c = Cache::new(&s, 24);
        dref::context(&s, &w, &taps(r.seed, (r.context * s.tap_width()) as usize), r.start - r.context, &mut c).unwrap();
        c
    };
    let mut kept = Kept::default();
    kept.of(&first, || build(&first));
    kept.of(&Run { rows: 8, anchor: 4, ..first }, || panic!("the same context was built twice"));
    for next in [Run { start: 21, ..first }, Run { context: 11, ..first }, Run { seed: 8, ..first }] {
        kept.of(&first, || build(&first));
        let own = build(&next);
        assert!(kept.of(&next, || build(&next)).k == own.k && own.k != build(&first).k, "{next:?}");
    }
}

/// The f64 reference against vLLM's functions on the real checkpoint. Reads about 4 GB of weights
/// and takes a minute, so it runs only when asked:
/// `DRAFTER=<dir> TARGET=<dir> RECORDING=<dir> cargo test --release --test drafter -- --ignored --nocapture recorded`.
#[test]
#[ignore = "needs the drafter, the target and the recording (see the comment)"]
fn the_reference_agrees_with_the_recorded_blocks() {
    let dir = |v: &str| std::path::PathBuf::from(std::env::var(v).unwrap_or_else(|_| panic!("set {v}")));
    let ck = DrafterCheckpoint::open(&dir("DRAFTER")).unwrap();
    let (s, w) = (&ck.spec, Weights::read(&ck).unwrap());
    let big = sparkforge::weights::Checkpoint::open(&dir("TARGET")).unwrap();
    let read = |name: &str| {
        let mut b = vec![];
        big.read_into(&big.tensors[name], &mut b).unwrap();
        b.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<u16>>()
    };
    let (embed, head) = (read("model.language_model.embed_tokens.weight"), read("lm_head.weight"));
    let rec = Recording::open(&dir("RECORDING"), s).unwrap();
    let ring = DrafterPlan::new(s, &target(TARGET, Bf16Storage::default())).unwrap().ring;
    let h = s.hidden as usize;
    let mut failed = vec![];
    let mut kept = Kept::default();
    for (i, run) in rec.runs.iter().enumerate() {
        let cache = kept.of(run, || {
            let mut cache = Cache::new(s, ring);
            dref::context(s, &w, &rec.taps(s, i).unwrap(), run.start - run.context, &mut cache).unwrap();
            cache
        });
        let mut cache = Cache { ring, k: cache.k.clone(), v: cache.v.clone() };
        let tokens = std::iter::once(run.anchor).chain((1..run.rows).map(|_| s.mask_token));
        let x: Vec<u16> = tokens.flat_map(|t| embed[t as usize * h..][..h].to_vec()).collect();
        let block = dref::block(s, &w, &x, run.start, &mut cache).unwrap();
        let drafts: Vec<u32> = dref::drafts(s, &w, &block, &head, run.anchor, run.rows - 1).unwrap().iter().map(|c| c.token).collect();
        let want = rec.expected(s, i).unwrap();
        // Each layer from the reference's own input to it, so no difference carries into the next one.
        let alone: Vec<Vec<u16>> = (0..s.layers).map(|l| {
            let input = if l == 0 { &x } else { &want.layers[l as usize - 1] };
            dref::layer(s, &w, l, input, run.start, &mut cache).unwrap()
        }).collect();
        let hidden = dref::round(&dref::rmsnorm(alone.last().unwrap(), w.get("norm").unwrap(), s.rms_eps));
        let rows = &want.hidden[h..];
        let own = dref::candidates(s, rows, &head);
        let swapped = want.candidates.iter().zip(&own).map(|(w, g)| swapped(w, g)).sum();
        let logits = want.candidates.iter().zip(&own).map(|(w, g)| logit_error(w, g)).fold(0.0, f64::max);
        let fed: Vec<u32> = dref::choose(s, &w, &want.candidates, rows, run.anchor).unwrap().iter().map(|c| c.token).collect();
        let c = Compared { alone: compare(s, &want, &alone, &hidden, &fed), swapped, logits, through: compare(s, &want, &block.layers, &block.hidden, &drafts) };
        println!("rows {} start {:>5} context {:>4}: each layer alone {}, {:?} candidates swapped, logits within {:.4}{}", run.rows, run.start, run.context, c.alone, c.swapped, c.logits, if c.passes() { "" } else { " FAIL" });
        println!("rows {} start {:>5} context {:>4}: run through      {}", run.rows, run.start, run.context, c.through);
        if !c.passes() { failed.push(i); }
    }
    assert!(failed.is_empty(), "runs {failed:?} differ from the recording");
}

use sparkforge::drafter::codegen as dgen;
use sparkforge::drafter::pass::{Arg, Half, Launch, Memory, Pass, Step};
use sparkforge::input_prefill::Span;

/// The Flash Next target planned for `lm_head` at every draft count, its kernels, and the drafter's.
fn generated() -> (DrafterPlan, sparkforge::codegen::Generated, sparkforge::codegen::Generated) {
    let t = target(TARGET, Bf16Storage::Auto);
    let p = DrafterPlan::new(&spec(), &t).unwrap();
    let g = dgen::generate(&p, &GB10);
    (p, g, sparkforge::codegen::generate(&t))
}

/// Addresses that a pass can be built on, one after another.
fn memory(p: &DrafterPlan) -> Memory {
    let mut at = 1u64 << 32;
    let mut span = |bytes: u64| { let s = Span { ptr: at, bytes }; at += bytes.next_multiple_of(256); s };
    Memory {
        weights: layout(&p.spec).iter().map(|l| (l.name.clone(), span(l.bytes()))).collect(),
        buffers: p.buffers.iter().map(|b| (b.name, span(b.bytes))).collect(),
        embedding: span(p.spec.vocab as u64 * p.spec.hidden as u64 * 2),
        head: p.head_args.iter().map(|&b| span(b.max(1))).collect(),
        head_scratch: p.head_scratch.iter().map(|&b| span(b.max(1))).collect(),
    }
}

#[test]
fn every_drafter_kernel_is_generated_whole_and_waits_for_the_one_before() {
    let (p, g, _) = generated();
    let src = &g.files[0].1;
    let unfilled: Vec<&str> = src.split('@').skip(1).step_by(2).filter(|s| s.chars().all(|c| c.is_ascii_uppercase() || c == '_')).collect();
    assert!(unfilled.is_empty(), "unfilled: {unfilled:?}");
    for k in &g.kernels {
        assert!(sparkforge::codegen::kernel_body(src, &k.entry).is_some(), "{} has no body", k.entry);
        assert!(k.entry.starts_with("dflash_") || k.entry.starts_with("gemm_dflash_"), "{}", k.entry);
        assert!(g.pdl.contains(&k.entry) || k.entry.starts_with("gemm_"), "{} does not wait", k.entry);
        // The signature has the arguments the manifest names.
        let at = src.find(&format!("\n{}(", k.entry)).unwrap();
        let signature = &src[at..at + src[at..].find('{').unwrap()];
        assert_eq!(signature.matches(',').count() + 1, k.args.len(), "{}", k.entry);
    }
    // Seven GEMVs at 2 to 8 rows, the selector's at 1 to 7, two GEMMs, attention at 2 to 8, 13 others.
    assert_eq!(g.kernels.len(), 7 * 7 + 7 + 2 + 7 + 13);
    assert_eq!(p.topk_slices(), 61);
}

/// ptxas may move a load through a `const T* __restrict__` parameter above the wait, so only weights are declared so.
#[test]
fn no_drafter_kernel_may_load_a_buffer_of_the_pass_before_it_waits() {
    const WEIGHTS: [&str; 9] = ["W", "w", "k_norms", "embedding", "norm_w", "base", "q_norm", "k_norm", "predecessors"];
    let (_, g, _) = generated();
    let src = &g.files[0].1;
    for k in g.kernels.iter().filter(|k| g.pdl.contains(&k.entry)) {
        let at = src.find(&format!("\n{}(", k.entry)).unwrap() + k.entry.len() + 2;
        let params = &src[at..at + src[at..].find(')').unwrap()];
        for p in params.split(',').map(str::trim).filter(|p| p.starts_with("const ") && p.contains("__restrict__")) {
            let name = p.rsplit(' ').next().unwrap();
            assert!(WEIGHTS.contains(&name) || name == "successors", "{}: {p}", k.entry);
        }
    }
    // Buffers a kernel reads and then writes in place.
    assert!(src.contains("\ndflash_block_append(bf16* qkv,") && src.contains(" bf16* residual, bf16* __restrict__ normed) {"));
}

/// A replayed graph is not checked on the host, so the kernels that index the cache check the position they read.
#[test]
fn the_kernels_that_index_the_cache_check_the_position_on_the_device() {
    let (p, g, _) = generated();
    let src = &g.files[0].1;
    assert!(src.contains(&format!("constexpr int MAX_POS = {};", p.max_pos)));
    for k in g.kernels.iter().filter(|k| k.args.contains(&"k_cache") && !k.entry.starts_with("dflash_attn_")) {
        let body = sparkforge::codegen::kernel_body(src, &k.entry).unwrap();
        let at = |s: &str| body.find(s).unwrap_or_else(|| panic!("{} has no {s}", k.entry));
        assert!(at("pdl_entry();") < at("if (!has_positions(*start, gridDim.y)) return;"), "{}", k.entry);
        assert!(at("has_positions") < at("(k_cache)[at]"), "{}", k.entry);
    }
    for rows in 2..=8 {
        let body = sparkforge::codegen::kernel_body(src, &format!("dflash_attn_m{rows}")).unwrap();
        let at = |s: &str| body.find(s).unwrap_or_else(|| panic!("attention at {rows} rows has no {s}"));
        let check = at("if (!has_positions(*start, ROWS)) return;");
        assert!(at("pdl_entry();") < check && check < at("qkv +") && check < at("_cache"), "{rows} rows");
    }
}

/// Every load from a table the anchor indexes is behind a test of the token.
#[test]
fn the_kernels_that_look_up_the_anchor_check_it_on_the_device() {
    let (p, g, _) = generated();
    let src = &g.files[0].1;
    assert!(src.contains(&format!("VOCAB = {};\nconstexpr float EPS", p.spec.vocab)));
    let body = |e: &str| sparkforge::codegen::kernel_body(src, e).unwrap();
    assert_eq!(body("dflash_embed").matches("(embedding)").count(), 1);
    assert!(body("dflash_embed").contains("if (has_token(token)) e = reinterpret_cast<const uint4*>(embedding)"));
    assert_eq!(body("dflash_select").matches("(predecessors").count(), 1);
    assert!(body("dflash_select").contains("bool known = has_token(before);") && body("dflash_select").contains("if (known) unpack8(reinterpret_cast<const uint4*>(predecessors"));
}

#[test]
fn a_pass_launches_only_generated_kernels_with_their_arguments() {
    let (p, g, t) = generated();
    let pass = Pass::new(&p, &g, &t, memory(&p)).unwrap();
    for rows in 2..=8 {
        for drafts in 1..rows {
            let v = pass.draft(BlockShape::new(drafts, Some(rows)).unwrap(), 5000).unwrap();
            assert_eq!(v.len(), 2 + 14 * 5 + 5);
            assert_eq!(v.iter().filter(|l| l.step == Step::Head).map(|l| l.entry.clone()).collect::<Vec<_>>(), [p.head_entry(drafts)]);
        }
        assert_eq!(pass.context(rows, 5000).unwrap().len(), 5);
    }
    let v = pass.draft(BlockShape::new(4, None).unwrap(), 5000).unwrap();
    let find = |s: Step| -> &Launch { v.iter().find(|l| l.step == s).unwrap() };
    let m = pass.memory();
    // The head reads the rows after the anchor's.
    assert!(find(Step::Head).args.contains(&Arg::Ptr(m.buffers["normed"].ptr + 2560 * 2)));
    // A layer's cache, key norm, and the norm its last convolution feeds.
    let layer = 2 * 2064 * 1024 * 2;
    assert_eq!(find(Step::BlockAppend(2)).args[2..], [Arg::Ptr(m.weights["k_norms"].ptr + 512), Arg::Ptr(m.buffers["rotary"].ptr), Arg::Ptr(m.buffers["position"].ptr),
        Arg::Ptr(m.buffers["k_cache"].ptr + layer), Arg::Ptr(m.buffers["v_cache"].ptr + layer)]);
    assert_eq!(find(Step::ConvOut(3, Half::Mlp)).args[3], Arg::Ptr(m.weights["layers.4.input_norm"].ptr));
    assert_eq!(find(Step::ConvOut(4, Half::Mlp)).args[3], Arg::Ptr(m.weights["norm"].ptr));
    // A prompt goes through the GEMMs, a round through the GEMVs.
    assert_eq!(pass.context(2048, 0).unwrap()[0].entry, "gemm_dflash_fc");
    assert_eq!(pass.context(5, 0).unwrap()[0].entry, "dflash_gemv_fc_m5");
}

#[test]
fn unusable_drafter_calls_are_refused_before_any_launch() {
    let (p, g, t) = generated();
    let build = |m: Memory| Pass::new(&p, &g, &t, m).map(|_| ()).unwrap_err().to_string();
    let with = |f: &dyn Fn(&mut Memory)| { let mut m = memory(&p); f(&mut m); build(m) };
    assert!(with(&|m| m.buffers.get_mut("k_cache").unwrap().bytes -= 2).contains("k_cache holds"));
    assert!(with(&|m| m.buffers.get_mut("normed").unwrap().ptr += 8).contains("normed at"));
    assert!(with(&|m| { m.buffers.remove("drafts"); }).contains("drafts"));
    assert!(with(&|m| { m.weights.remove("layers.3.down"); }).contains("layers.3.down"));
    assert!(with(&|m| m.embedding.bytes = 16).contains("embedding"));
    assert!(with(&|m| { let k = m.buffers["k_cache"]; m.buffers.insert("v_cache", k); }).contains("overlap"));
    // Each part of the head, and in every form it is stored in.
    for i in 0..3 { assert!(with(&|m| m.head[i].bytes -= 4).contains(&format!("head argument {i}"))); }
    assert!(with(&|m| m.head[1].ptr += 4).contains("head argument 1"));
    assert!(with(&|m| { m.head.pop(); }).contains("takes 3 head arguments, not 2"));
    assert!(with(&|m| m.head[0].ptr = m.buffers["logits"].ptr).contains("overlap"));
    let n = 2560 * 248_320u64;
    assert_eq!(p.head_args, [n * 3 / 2, 8 * 248_321, 4 * sparkforge::bf12::escape_slots(248_320, 2560)]);
    assert_eq!(DrafterPlan::new(&spec(), &target(TARGET, Bf16Storage::Checkpoint)).unwrap().head_args, [2 * n]);
    let copy = DrafterPlan::new(&spec(), &target(TARGET, Bf16Storage::Auto).with_draft_head(&(2..=7).collect::<Vec<_>>()).unwrap()).unwrap();
    assert_eq!((copy.head_args, copy.head_scratch), (vec![n / 2, n / 16, 4, 0], vec![0, 0]));

    let pass = Pass::new(&p, &g, &t, memory(&p)).unwrap();
    let four = BlockShape::new(4, None).unwrap();
    assert!(pass.draft(four, p.max_pos - 5).is_ok());
    let past = pass.draft(four, p.max_pos - 4).unwrap_err().to_string();
    assert!(past.contains(&(p.max_pos - 4).to_string()) && past.contains("last position"), "{past}");
    assert!(pass.draft(BlockShape { rows: 9, drafts: 4 }, 0).is_err());
    assert!(pass.draft(BlockShape { rows: 4, drafts: 4 }, 0).is_err());
    assert!(pass.context(0, 0).is_err() && pass.context(2049, 0).is_err() && pass.context(5, p.max_pos - 4).is_err());
    let state = Span { ptr: 1 << 50, bytes: 5 * 4 * 2560 * 2 };
    assert!(pass.tap(state, 4, 5).is_ok());
    assert!(pass.tap(state, 5, 5).is_err() && pass.tap(state, 0, 6).is_err());
}

#[test]
fn only_wide_blocks_run_attention_on_the_tensor_cores() {
    let p = DrafterPlan::new(&spec(), &target(TARGET, Bf16Storage::Auto)).unwrap();
    let g = dgen::generate(&p, &GB10);
    let src = &g.files[0].1;
    for rows in 2..=8 {
        let start = src.find(&format!("\ndflash_attn_m{rows}(")).unwrap_or_else(|| panic!("no attention at {rows} rows"));
        let body = &src[start..start + src[start..].find("\n}\n").unwrap()];
        assert_eq!(body.contains("mma16("), rows >= 7, "{rows} rows");
        assert!(body.contains("pdl_entry();"), "{rows} rows");
    }
}

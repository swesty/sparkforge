//! The MTP layer's generated kernels (OpenSpec change `add-mtp-speculative-decoding`, task 3.1):
//! the input fusion's two kernels and the layer's standalone BF16 GEMVs with their widths, only when
//! the MTP layer is planned, leaving every other kernel as it was. `verify_rows.rs` pins the source
//! and cache key without MTP.
use sparkforge::codegen::{self, Generated, KernelEntry, MTP_INPUT_ADD_ARGS, MTP_INPUT_NORM_ARGS, PLE_NGRAM_ROWS_ARGS};
use sparkforge::config::ModelSpec;
use sparkforge::plan::{self, Bf16Storage, Plan, PlanOpts};
use sparkforge::target::GB10;

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn build(rows: &[u32], mtp: Option<u32>, storage: Bf16Storage) -> Plan {
    let spec = ModelSpec::from_json(&std::fs::read_to_string(FLASH_NEXT).unwrap(), None).unwrap();
    plan::build_stored(&spec, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: rows.to_vec(), mtp }, storage).unwrap()
}

fn entry<'a>(g: &'a Generated, name: &str) -> &'a KernelEntry {
    g.kernels.iter().find(|k| k.entry == name).unwrap_or_else(|| panic!("{name} is not in the manifest"))
}

/// The kernels besides the MTP layer's that only speculation runs.
/// `moe_router_m8` is the target's router kernel at the MTP prefill's 8 rows (design D7), which the
/// target's own widths lack, and `hc_down_pre_m8` the pre-pass its mixers' 8-row downs run behind (SHA-1336).
const SPECULATION_ONLY: [&str; 14] = ["ple_ngram_rows", "verify_row_positions", "argmax_rows", "sample_rows_partials", "accept_greedy",
    "accept_sampled", "state_select", "ple_history_save", "qsa_sparse_attention_shared", "qsa_draft_selection", "moe_router_m8",
    "hc_down_pre_m8", "hc_prefill_combine", "hc_prefill_down"];

fn source(g: &Generated) -> &str {
    &g.files[0].1
}

#[test]
fn without_mtp_no_mtp_kernel_is_generated() {
    let g = codegen::generate(&build(&[5], None, Bf16Storage::Auto));
    assert!(g.kernels.iter().all(|k| !k.entry.contains("mtp")), "an MTP kernel without --mtp");
    assert!(!source(&g).contains("mtp_in_ns"));
    for name in SPECULATION_ONLY {
        assert!(g.kernels.iter().all(|k| k.entry != name), "{name} without --mtp");
    }
    assert!(!source(&g).contains("ple_rows_ns") && !source(&g).contains("verify_rows_ns") && !source(&g).contains("accept_ns")
        && !source(&g).contains("select_ns") && !source(&g).contains("SHARED_WIDTH"));
}

/// The device PLE hash (design D5) is generated with the config's PLE shape: 16 heads of 8 per
/// n-gram order, NVFP4 rows of 80 weight and 10 scale bytes, EOS 248044, and the table padded to a
/// multiple of 128 over 128 shards.
#[test]
fn flash_next_generates_the_device_ple_hash_with_mtp() {
    let g = codegen::generate(&build(&[], Some(4), Bf16Storage::Auto));
    let k = entry(&g, "ple_ngram_rows");
    assert_eq!((k.status, k.grid, k.block, k.args.as_slice()), ("generated", [1, 1, 1], 128, PLE_NGRAM_ROWS_ARGS.as_slice()));
    assert!(source(&g).contains("constexpr int HEADS = 16, PER = 8, ORDERS = 2, RBW = 80, RBS = 10, LANES = 8, BLOCK = HEADS * (RBW + RBS);\n\
        constexpr long long EOS = 248044;\nconstexpr unsigned long long MULT = 128, PARTS = 128;"));
    assert!(g.pdl.iter().any(|n| n == "ple_ngram_rows"));
}

#[test]
fn flash_next_generates_the_mtp_input_and_its_gemvs() {
    for storage in [Bf16Storage::Auto, Bf16Storage::Checkpoint] {
        let g = codegen::generate(&build(&[], Some(4), storage));
        let norm = entry(&g, "mtp_input_norm");
        assert_eq!((norm.status, norm.grid, norm.block, norm.args.as_slice()), ("generated", [2, 1, 1], 320, MTP_INPUT_NORM_ARGS.as_slice()));
        let add = entry(&g, "mtp_input_add");
        assert_eq!((add.status, add.grid, add.block, add.args.as_slice()), ("generated", [5, 1, 1], 256, MTP_INPUT_ADD_ARGS.as_slice()));
        // One norm over 4 x 2,560 values, rms_norm_eps 1e-6.
        assert!(source(&g).contains("constexpr int H = 2560, S = 4, HC = H / 8, NW = HC / 32;\nconstexpr float EPS = 1e-6;"));
        // The standalone BF16 GEMVs at M = 1, and their widths: fc_hidden at one token's 4 streams
        // and 8, the others at the catch-up's 5 rows and 8.
        let generated = |name: &str| {
            let k = entry(&g, name);
            assert_eq!((k.status, k.args.as_slice()), ("generated", ["W", "x", "y"].as_slice()), "{name} under {storage:?}");
        };
        for name in ["mtp_fc_embedding", "mtp_fc_hidden", "mtp_qsa_in_proj", "mtp_qsa_o_proj"] {
            generated(&format!("gemv_{name}"));
        }
        for name in ["gemv_mtp_fc_hidden_m4", "gemv_mtp_fc_hidden_m8", "gemv_mtp_fc_embedding_m5", "gemv_mtp_fc_embedding_m8",
            "gemv_mtp_qsa_in_proj_m5", "gemv_mtp_qsa_in_proj_m8", "gemv_mtp_qsa_o_proj_m5", "gemv_mtp_qsa_o_proj_m8"] {
            generated(name);
        }
        assert!(g.kernels.iter().all(|k| !k.entry.starts_with("gemv_mtp_fc_hidden_m5")), "fc_hidden has no catch-up width of its own");
        assert!(g.pdl.iter().any(|n| n == "mtp_input_norm") && g.pdl.iter().any(|n| n == "mtp_input_add"), "both wait on their predecessor");
    }
}

/// MTP adds kernels and changes no other entry: the manifest without the MTP entries equals the
/// manifest of the plan with the same verify width and no MTP.
#[test]
fn mtp_changes_no_other_kernel_entry() {
    let on = codegen::generate(&build(&[], Some(4), Bf16Storage::Auto));
    let off = codegen::generate(&build(&[5], None, Bf16Storage::Auto));
    let json = |k: Vec<&KernelEntry>| serde_json::to_string(&k).unwrap();
    // The kernels only speculation runs: the MTP layer's, the device PLE hash and the exact mixer of its blocks.
    let mtp_only = |k: &&KernelEntry| k.entry.contains("mtp") || SPECULATION_ONLY.contains(&k.entry.as_str());
    assert_eq!(json(on.kernels.iter().filter(|k| !mtp_only(k)).collect()), json(off.kernels.iter().collect()));
}

/// The verify pass's header and per-row results (designs D2 and D4) at k + 1 = 5 rows: the header
/// one thread per row, the argmax one block per row, the sampling partials the step sampler's 48
/// blocks per row.
#[test]
fn flash_next_generates_the_verify_row_kernels_at_k_plus_one_rows() {
    use sparkforge::codegen::{ARGMAX_ROWS_ARGS, SAMPLE_ROWS_PARTIALS_ARGS, VERIFY_ROW_POSITIONS_ARGS};
    let g = codegen::generate(&build(&[], Some(4), Bf16Storage::Auto));
    let k = entry(&g, "verify_row_positions");
    assert_eq!((k.status, k.grid, k.block, k.args.as_slice()), ("generated", [1, 1, 1], 5, VERIFY_ROW_POSITIONS_ARGS.as_slice()));
    let k = entry(&g, "argmax_rows");
    assert_eq!((k.status, k.grid, k.block, k.args.as_slice()), ("generated", [5, 1, 1], 1024, ARGMAX_ROWS_ARGS.as_slice()));
    let k = entry(&g, "sample_rows_partials");
    assert_eq!((k.status, k.grid, k.block, k.args.as_slice()), ("generated", [48, 5, 1], 256, SAMPLE_ROWS_PARTIALS_ARGS.as_slice()));
    assert_eq!(entry(&g, "sample_temperature_partials").grid[0], 48, "the same block count as the step sampler");
    // The verify rows come after the step's sampler, whose helpers they use.
    let src = source(&g);
    assert!(src.find("namespace sampler_ns").unwrap() < src.find("namespace verify_rows_ns").unwrap());
    let rows = codegen::generate(&build(&[], Some(2), Bf16Storage::Auto));
    assert_eq!(entry(&rows, "argmax_rows").grid, [3, 1, 1], "k + 1 rows at k = 2");
}

#[test]
fn flash_next_generates_the_accept_kernels_for_k_drafts() {
    use sparkforge::codegen::{ACCEPT_GREEDY_ARGS, ACCEPT_SAMPLED_ARGS, STOP_TOKEN_SLOTS};
    let g = codegen::generate(&build(&[], Some(4), Bf16Storage::Auto));
    let k = entry(&g, "accept_greedy");
    assert_eq!((k.status, k.grid, k.block, k.args.as_slice()), ("generated", [1, 1, 1], 32, ACCEPT_GREEDY_ARGS.as_slice()));
    let k = entry(&g, "accept_sampled");
    assert_eq!((k.status, k.grid, k.block, k.args.as_slice()), ("generated", [1, 1, 1], 160, ACCEPT_SAMPLED_ARGS.as_slice()), "a warp per row");
    let src = source(&g);
    assert!(src.contains(&format!("constexpr int K = 4, STOPS = {STOP_TOKEN_SLOTS},")));
    // The accept kernels read the verify rows' partial records.
    assert!(src.find("namespace verify_rows_ns").unwrap() < src.find("namespace accept_ns").unwrap());
    let two = codegen::generate(&build(&[], Some(2), Bf16Storage::Auto));
    assert_eq!(entry(&two, "accept_sampled").block, 96, "k + 1 warps at k = 2");
    assert!(source(&two).contains("constexpr int K = 2,"));
}

#[test]
fn flash_next_generates_state_select_for_k_drafts() {
    use sparkforge::codegen::{STATE_SELECT_ARGS, STATE_SELECT_THREADS};
    let g = codegen::generate(&build(&[], Some(4), Bf16Storage::Auto));
    let k = entry(&g, "state_select");
    assert_eq!((k.status, k.grid, k.block, k.args.as_slice()), ("generated", [144, 1, 1], STATE_SELECT_THREADS, STATE_SELECT_ARGS.as_slice()),
        "three blocks of 512 threads per SM fill GB10's 1,536 threads");
    assert!(source(&g).contains("namespace select_ns {\nconstexpr int K = 4;"));
}

#[test]
fn flash_next_generates_the_mtp_f9_with_its_bf16_shared_expert() {
    use sparkforge::codegen::{MOE_MIXED_BF16_DOWN_ARGS, MOE_MIXED_BF16_GATE_UP_ARGS, MOE_MIXED_BF16_ROWS_DOWN_ARGS, MOE_MIXED_BF16_ROWS_GATE_UP_ARGS};
    let g = codegen::generate(&build(&[], Some(4), Bf16Storage::Auto));
    let (main_gu, main_dn) = (entry(&g, "moe_mixed_gate_up"), entry(&g, "moe_mixed_down"));
    let gu = entry(&g, "mtp_moe_mixed_gate_up");
    assert_eq!((gu.status, gu.args.as_slice()), ("generated", MOE_MIXED_BF16_GATE_UP_ARGS.as_slice()), "no Ss for a BF16 shared expert");
    let dn = entry(&g, "mtp_moe_mixed_down");
    assert_eq!((dn.status, dn.args.as_slice()), ("generated", MOE_MIXED_BF16_DOWN_ARGS.as_slice()));
    // The same F9 geometry as the main layers: the shapes are the same, only the shared format differs.
    assert_eq!((gu.grid, gu.block, gu.dyn_smem, dn.grid, dn.dyn_smem), (main_gu.grid, main_gu.block, main_gu.dyn_smem, main_dn.grid, main_dn.dyn_smem));
    for rows in [5, 8] {
        let k = entry(&g, &format!("mtp_moe_mixed_gate_up_m{rows}"));
        assert_eq!((k.status, k.args.as_slice()), ("generated", MOE_MIXED_BF16_ROWS_GATE_UP_ARGS.as_slice()), "width {rows}");
        let k = entry(&g, &format!("mtp_moe_mixed_down_m{rows}"));
        assert_eq!((k.status, k.args.as_slice()), ("generated", MOE_MIXED_BF16_ROWS_DOWN_ARGS.as_slice()), "width {rows}");
    }
    let src = source(&g);
    // From the MTP F9 namespace to the end of its last width kernel.
    let mtp = &src[src.find("namespace mtp_moe_mixed_ns {").expect("the MTP F9 namespace")..];
    let last = mtp.find("mtp_moe_mixed_down_m8(").unwrap();
    let mtp = &mtp[..last + mtp[last..].find("\n}\n").unwrap()];
    assert!(mtp.contains("bf16_dot<2, H>(w, xs, lane, d);") && mtp.contains("bf16_dot<1, I>(w, as, lane, d);"));
    assert!(mtp.contains("bf16_dot_rows<2, M, H>(w, xs, lane, d);") && mtp.contains("namespace mtp_moe_mixed_m5_ns {"));
    for bad in ["mx8_dot<", "mx8_dot_rows<", "Ss"] { if let Some(at) = mtp.find(bad) { panic!("{bad} at {}", &mtp[at.saturating_sub(300)..at + 50]); } }
    assert!(src.find("void bf16_dot_rows(").unwrap() > src.find("void mx8_dot(").unwrap(), "the BF16 dots use MXFP8's f32 helpers");
    // The main layers' F9 keeps its MXFP8 shared expert.
    assert!(src[..src.find("namespace mtp_moe_mixed_ns {").unwrap()].contains("mx8_dot<2, H>(w, sr, xs, lane, d);"));
}

/// The MTP prefill's blocks (SHA-1433): one GEMM for both hidden x hidden products, planned for a
/// block's four streams a position, and one for the stacked attention input, whose rows are what the
/// target's cache writes read. Everything else a block runs is the target's.
#[test]
fn flash_next_generates_the_mtp_prefill_s_gemms() {
    let p = build(&[], Some(4), Bf16Storage::Auto);
    let x = p.mtp.as_ref().unwrap().prefill.as_ref().expect("Flash Next's MTP prefill runs in blocks");
    assert_eq!(x.tokens, plan::MTP_PREFILL_BLOCK);
    assert_eq!((x.fc.m, x.fc.n, x.fc.k), (4 * 2048, 2560, 2560));
    assert_eq!((x.qsa_in_proj.m, x.qsa_in_proj.n, x.qsa_in_proj.k), (2048, p.qsa_prefill.as_ref().unwrap().projection_width, 2560));
    let g = codegen::generate(&p);
    for (t, name) in [(&x.fc, "gemm_mtp_fc"), (&x.qsa_in_proj, "gemm_mtp_qsa_in_proj")] {
        let k = entry(&g, name);
        assert_eq!((k.status, k.grid, k.args.as_slice()), ("generated", [t.grid(t.m), 1, 1], ["A", "W", "C", "M"].as_slice()));
        assert_eq!(t.n % t.bn, 0);
        assert!(source(&g).contains(&format!("{name}(")));
    }
    assert_eq!(p.bf16_gemms().map(|t| t.linear.as_str()).collect::<Vec<_>>(), ["mtp_fc", "mtp_qsa_in_proj"]);
    // A chunk smaller than a block bounds it.
    let spec = ModelSpec::from_json(&std::fs::read_to_string(FLASH_NEXT).unwrap(), None).unwrap();
    let small = plan::build(&spec, &GB10, &PlanOpts { prefill_tokens: 512, ctx: 4096, verify_rows: vec![], mtp: Some(4) });
    assert_eq!(small.mtp.unwrap().prefill.unwrap().tokens, 512);
}

/// The blocks' caches are held to one position at a time's, so they run the mixer that rounds where
/// decode does. The target keeps the one pass, and a plan without the blocks has no exact kernels.
#[test]
fn the_mtp_blocks_have_the_exact_mixer_beside_the_target_s_one_pass() {
    let mixers = |p: &plan::Plan| -> Vec<(String, u32)> {
        codegen::generate(p).kernels.iter().filter(|k| ["hc_prefill_combine", "hc_prefill_down", "hc_prefill_combine_down"].contains(&k.entry.as_str()))
            .map(|k| (k.entry.clone(), k.dyn_smem)).collect()
    };
    let with = build(&[], Some(4), Bf16Storage::Auto);
    let x = with.hc_prefill.as_ref().unwrap();
    assert!(x.one_pass && x.exact_too);
    assert_eq!(codegen::hc_prefill_launches(x), ["hc_prefill_combine_down", "hc_prefill_up"]);
    let made = mixers(&with);
    let one_pass = ("hc_prefill_combine_down".to_string(), x.down.smem_bytes);
    let plain = build(&[], None, Bf16Storage::Auto);
    assert!(!plain.hc_prefill.as_ref().unwrap().exact_too);
    assert_eq!(mixers(&plain), std::slice::from_ref(&one_pass));
    // The exact two are the ones of the exact plan, which has no use for a second set.
    let exact = with.with_hc_exact().unwrap();
    assert!(!exact.hc_prefill.as_ref().unwrap().exact_too);
    assert_eq!(made, [mixers(&exact), vec![one_pass]].concat());
}

/// A block's scratch: parts in order, each aligned, none overlapping, within the bytes admission counts.
#[test]
fn a_block_s_scratch_parts_do_not_overlap() {
    use sparkforge::engine::mtp_blocks::{block_bytes, BlockScratch};
    let p = build(&[], Some(4), Bf16Storage::Auto);
    let layout = BlockScratch::new(&p, 2048).unwrap();
    let mut end = 0;
    for name in ["a", "b", "embedding", "e", "factors", "partials", "activated", "mixed", "projection", "index_queries", "rope"] {
        let s = layout.span(0, name).unwrap();
        assert!(s.ptr >= end && s.ptr % 16 == 0 && s.bytes > 0, "{name}");
        end = s.ptr + s.bytes;
    }
    assert!(end <= layout.bytes() && layout.bytes() < 200 << 20);
    assert_eq!(layout.span(0, "b").unwrap().bytes, 2048 * 4 * 2560 * 2);
    // A long prompt needs one block's scratch; a one-token prompt has no MTP position.
    assert_eq!(block_bytes(&p, 16_384).unwrap(), layout.bytes() + 16_384 * 4);
    assert_eq!(block_bytes(&p, 1).unwrap(), 0);
    assert_eq!(block_bytes(&build(&[], None, Bf16Storage::Auto), 16_384).unwrap(), 0);
}

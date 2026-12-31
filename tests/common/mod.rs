//! Hybrid (`qwen4_exp`) checkpoint fixtures shared by the planning and loading tests, and the
//! fresh scratch directories every test uses ([`dir`]).
//!
//! `hybrid_tensors` writes out, by hand, the tensor layout of the reference checkpoint
//! (`local-inference-lab/Qwen3.8-Flash-Next-NVFP4` revision 6909a5bed089, from its 40 shard
//! headers): names, dtypes and shapes, with the reference's formats. It deliberately doesn't use
//! `sparkforge::inventory`, so the loader's inventory is checked against an independent copy.
#![allow(dead_code)]
use serde_json::{json, Value};
use sparkforge::config::{LayerKind, ModelSpec};
use std::path::PathBuf;

pub const CFG: &str = "configs/qwen3.8-flash-next-nvfp4.json";

pub fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(CFG).unwrap()).unwrap()
}

/// One tensor: name, dtype, shape.
pub type Tensor = (String, &'static str, Vec<usize>);

/// Every tensor of a checkpoint for `s` laid out like the reference: the text model under
/// `model.language_model.`, the PLE under `ple` (a canonical path such as `layers.1.ple`), PLE
/// table shards of `table_rows` rows, the MTP layer under `mtp.`, and two vision-tower tensors.
/// Formats are the reference's: MXFP8 attention, GDN and shared-expert projections, NVFP4 routed
/// experts and PLE table, W4A16 NVFP4 MTP experts, and BF16 for everything else.
pub fn hybrid_tensors(s: &ModelSpec, ple: &str, table_rows: usize) -> Vec<Tensor> {
    let h = s.hybrid.as_ref().unwrap();
    let e = s.moe.as_ref().unwrap();
    let (hd, res, lr) = (s.hidden as usize, (h.hc.streams * s.hidden) as usize, h.hc.lowrank as usize);
    let mut v: Vec<Tensor> = vec![];
    let t = |rest: &str| format!("model.language_model.{rest}");
    let bf16 = |v: &mut Vec<Tensor>, name: String, shape: Vec<usize>| v.push((format!("{name}.weight"), "BF16", shape));
    let mxfp8 = |v: &mut Vec<Tensor>, name: String, n: usize, k: usize| {
        v.push((format!("{name}.weight"), "F8_E4M3", vec![n, k]));
        v.push((format!("{name}.weight_scale"), "U8", vec![n, k / 32]));
    };
    let nvfp4 = |v: &mut Vec<Tensor>, name: String, n: usize, k: usize, input_scale: bool| {
        v.push((format!("{name}.weight"), "U8", vec![n, k / 2]));
        v.push((format!("{name}.weight_scale"), "F8_E4M3", vec![n, k / 16]));
        v.push((format!("{name}.weight_scale_2"), "F32", vec![]));
        if input_scale {
            v.push((format!("{name}.input_scale"), "F32", vec![]));
        }
    };
    let mixer = |v: &mut Vec<Tensor>, p: String, inject: bool, norm: &'static str| {
        if inject {
            v.push((format!("{p}.block_inject_weight.weight"), "BF16", vec![h.hc.streams as usize, res]));
        }
        v.push((format!("{p}.hc_norm.weight"), norm, vec![res]));
        v.push((format!("{p}.input_mix_weight_down.weight"), "BF16", vec![lr, res]));
        v.push((format!("{p}.input_mix_weight_up.weight"), "BF16", vec![res, lr]));
    };
    let (q, kv, ei, si, ne) = (s.q_dim() as usize, s.kv_dim() as usize, e.expert_intermediate as usize, e.shared_intermediate as usize, e.num_experts as usize);
    let iqk = h.qsa.index_qk_dim() as usize;
    // A layer: attention (MXFP8 in the main model, BF16 in the MTP layer), router, experts, shared
    // expert, and two mixers.
    let block = |v: &mut Vec<Tensor>, p: String, kind: LayerKind, mtp: bool| {
        let quant = |v: &mut Vec<Tensor>, name: String, n: usize, k: usize| if mtp { bf16(v, name, vec![n, k]) } else { mxfp8(v, name, n, k) };
        match kind {
            LayerKind::LinearAttention => {
                let g = &h.gdn;
                let a = format!("{p}.linear_attn");
                let (qkv, vd, vh) = (g.qkv_dim() as usize, g.value_dim() as usize, g.value_heads as usize);
                for (rel, n, k) in [("in_proj_qkv", qkv, hd), ("in_proj_z", vd, hd), ("in_proj_a", vh, hd), ("in_proj_b", vh, hd), ("out_proj", hd, vd)] {
                    quant(v, format!("{a}.{rel}"), n, k);
                }
                v.push((format!("{a}.A_log"), "BF16", vec![vh]));
                v.push((format!("{a}.dt_bias"), "BF16", vec![vh]));
                bf16(v, format!("{a}.conv1d"), vec![qkv, 1, g.conv_kernel as usize]);
                bf16(v, format!("{a}.norm"), vec![g.value_head_dim as usize]);
            }
            LayerKind::FullAttention => {
                let a = format!("{p}.self_attn");
                for (rel, n, k) in [("q_proj", 2 * q, hd), ("k_proj", kv, hd), ("v_proj", kv, hd), ("o_proj", hd, q), ("indexer.index_qk_proj", iqk, hd)] {
                    quant(v, format!("{a}.{rel}"), n, k);
                }
                bf16(v, format!("{a}.q_norm"), vec![s.head_dim as usize]);
                bf16(v, format!("{a}.k_norm"), vec![s.head_dim as usize]);
                bf16(v, format!("{a}.indexer.q_layernorm"), vec![h.qsa.indexer_head_dim as usize]);
                bf16(v, format!("{a}.indexer.k_layernorm"), vec![h.qsa.indexer_head_dim as usize]);
            }
        }
        bf16(v, format!("{p}.mlp.gate"), vec![ne, hd]);
        for x in 0..ne {
            for (rel, n, k) in [("gate_proj", ei, hd), ("up_proj", ei, hd), ("down_proj", hd, ei)] {
                nvfp4(v, format!("{p}.mlp.experts.{x}.{rel}"), n, k, !mtp);
            }
        }
        for (rel, n, k) in [("gate_proj", si, hd), ("up_proj", si, hd), ("down_proj", hd, si)] {
            quant(v, format!("{p}.mlp.shared_expert.{rel}"), n, k);
        }
        bf16(v, format!("{p}.mlp.shared_expert_gate"), vec![1, hd]);
        let norm = if mtp { "BF16" } else { "F32" };
        mixer(v, format!("{p}.attn_hyper_connection"), true, norm);
        mixer(v, format!("{p}.mlp_hyper_connection"), true, norm);
    };
    bf16(&mut v, t("embed_tokens"), vec![s.vocab as usize, hd]);
    if !s.tie_embeddings {
        bf16(&mut v, "lm_head".into(), vec![s.vocab as usize, hd]);
    }
    mixer(&mut v, t("hyper_connection_mixer"), false, "F32");
    for (i, &k) in h.schedule.iter().enumerate() {
        block(&mut v, t(&format!("layers.{i}")), k, false);
    }
    let p = &h.ple;
    let ple = t(ple);
    bf16(&mut v, format!("{ple}.key_proj"), vec![res, p.embed_dim as usize]);
    bf16(&mut v, format!("{ple}.value_proj"), vec![hd, p.embed_dim as usize]);
    bf16(&mut v, format!("{ple}.conv1d"), vec![res, 1, p.conv_kernel as usize]);
    for n in ["norm_conv", "norm_key", "norm_query"] {
        v.push((format!("{ple}.{n}.weight"), "F32", vec![res]));
    }
    let heads = p.heads() as usize;
    v.push((format!("{ple}.ple_embedding.layer_multipliers"), "I64", vec![p.ngram_size as usize]));
    v.push((format!("{ple}.ple_embedding.ngram_heads_offsets"), "I64", vec![heads]));
    v.push((format!("{ple}.ple_embedding.ngram_heads_vocab_sizes"), "I64", vec![heads]));
    let table = format!("{ple}.ple_embedding.ngram_embedding");
    v.push((format!("{table}.weight_scale_2"), "F32", vec![1]));
    let hdim = p.head_dim() as usize;
    for j in 0..p.split_parts.unwrap() as usize {
        v.push((format!("{table}.shard_{j}.weight"), "U8", vec![table_rows, hdim / 2]));
        v.push((format!("{table}.shard_{j}.weight_scale"), "F8_E4M3", vec![table_rows, hdim / 16]));
    }
    if h.mtp_layers > 0 {
        bf16(&mut v, "mtp.fc_embedding".into(), vec![hd, hd]);
        bf16(&mut v, "mtp.fc_hidden".into(), vec![hd, hd]);
        bf16(&mut v, "mtp.pre_fc_norm_embedding".into(), vec![hd]);
        bf16(&mut v, "mtp.pre_fc_norm_hidden".into(), vec![res]);
        mixer(&mut v, "mtp.hyper_connection_mixer".into(), false, "BF16");
    }
    for i in 0..h.mtp_layers {
        block(&mut v, format!("mtp.layers.{i}"), LayerKind::FullAttention, true);
    }
    v.push(("model.visual.blocks.0.attn.qkv.weight".into(), "BF16", vec![12, 4]));
    v.push(("model.visual.blocks.0.attn.qkv.bias".into(), "BF16", vec![12]));
    v
}

/// A Flash Next config scaled down to a checkpoint a test can write: 4 layers (3 GDN, 1 sparse
/// attention), hidden 64, 4 experts, a 4-head PLE table in 4 shards, one MTP layer, and the
/// reference's `quantized_layers` scheme for those modules.
pub fn tiny_config() -> Value {
    let mut v = raw();
    let t = v["text_config"].as_object_mut().unwrap();
    for (k, x) in [
        ("hidden_size", json!(64)), ("num_hidden_layers", json!(4)), ("num_attention_heads", json!(2)), ("num_key_value_heads", json!(1)),
        ("head_dim", json!(32)), ("vocab_size", json!(128)), ("num_experts", json!(4)), ("num_experts_per_tok", json!(2)),
        ("moe_intermediate_size", json!(32)), ("shared_expert_intermediate_size", json!(32)), ("linear_num_key_heads", json!(2)),
        ("linear_num_value_heads", json!(2)), ("linear_key_head_dim", json!(16)), ("linear_value_head_dim", json!(16)),
        ("indexer_n_heads", json!(1)), ("indexer_head_dim", json!(16)), ("hc_lowrank", json!(8)), ("ple_embed_dim", json!(64)),
        ("heads_per_ngram", json!(2)), ("ngram_vocab_size_base", json!(10)), ("split_ngram_parts", json!(4)),
        ("make_ngram_vocab_size_divisible_by", json!(4)),
        ("layer_types", json!(["linear_attention", "linear_attention", "linear_attention", "full_attention"])),
    ] {
        t.insert(k.into(), x);
    }
    t.get_mut("rope_parameters").unwrap()["mrope_section"] = json!([2, 1, 1]);
    let mut q = serde_json::Map::new();
    let fmt = |algo: &str, g: u32| json!({"quant_algo": algo, "group_size": g});
    for l in 0..4 {
        let p = format!("model.language_model.layers.{l}");
        q.insert(format!("{p}.mlp.experts"), fmt("NVFP4", 16));
        let attn: &[&str] = if l == 3 {
            &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.indexer.index_qk_proj"]
        } else {
            &["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj"]
        };
        for m in attn.iter().chain(&["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"]) {
            q.insert(format!("{p}.{m}"), fmt("MXFP8", 32));
        }
    }
    q.insert("model.language_model.layers.1.ple.ple_embedding.ngram_embedding".into(), fmt("NVFP4", 16));
    q.insert("mtp.layers.0.mlp.experts".into(), fmt("W4A16_NVFP4", 16));
    v["quantization_config"]["quantized_layers"] = Value::Object(q);
    v
}

/// The tiny hybrid config at the shapes the fused decode program takes (hidden 256: four streams
/// of 256 for the HyperConnection down kernel, a 256-wide head).
pub fn decodable_tiny_config() -> serde_json::Value {
    let mut config = tiny_config();
    let text = config["text_config"].as_object_mut().unwrap();
    for (name, value) in [
        ("hidden_size", 256), ("head_dim", 128), ("moe_intermediate_size", 64),
        ("shared_expert_intermediate_size", 64), ("linear_key_head_dim", 128),
        ("linear_value_head_dim", 128), ("indexer_head_dim", 128),
        ("hc_lowrank", 16), ("eos_token_id", 0),
    ] {
        text.insert(name.into(), json!(value));
    }
    text.get_mut("rope_parameters").unwrap()["mrope_section"] = json!([8, 4, 4]);
    config
}

/// The tiny decodable config with rows the verify pass can view at 16-byte strides: a PLE of four
/// heads of 64 (144 bytes a row: `ple_ngram_rows` needs whole 16-byte blocks) and four GDN value
/// heads (a projection row of 1,544 values, where two give 1,028). Its indexer selects 4 groups of
/// 4 (a budget of 16 positions), so a 40-token prompt selects among up to 9 groups and a wrong
/// compressed key can change which positions a query attends to.
pub fn tiny_verify_config() -> serde_json::Value {
    let mut config = decodable_tiny_config();
    config["text_config"]["ple_embed_dim"] = json!(256);
    config["text_config"]["linear_num_value_heads"] = json!(4);
    config["text_config"]["indexer_budget"] = json!(16);
    config
}

/// [`tiny_verify_config`] at the shapes the prompt-chunk kernels take (`tests/prefill_chunk.rs`'s
/// model), so the speculative run can also take its prompt in chunks (task 5.5).
pub fn tiny_chunk_config() -> serde_json::Value {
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
        text.insert(key.into(), json!(value));
    }
    text.get_mut("rope_parameters").unwrap()["mrope_section"] = json!([16, 8, 8]);
    config
}

/// The tiny config's per-head PLE table sizes (each at least `ngram_vocab_size_base` 10): 60 rows,
/// already a multiple of 4, in 4 shards of 15 rows.
pub const TINY_VOCAB_SIZES: [i64; 4] = [11, 13, 17, 19];
pub const TINY_TABLE_ROWS: usize = 15;

/// Creates `path` as a new directory only this user can enter. Non-recursive `mkdir` fails with
/// `AlreadyExists` on any existing entry, including a directory or symlink another local user
/// planted, so a fixture can never be written through someone else's path.
pub fn fresh_private_dir(path: &std::path::Path) -> std::io::Result<()> {
    let mut b = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
    b.create(path)
}

/// A fresh private directory per call, for any test's scratch files. The name is unpredictable
/// (PID, time and a counter), and a collision with any existing entry picks a new name instead of
/// reusing it ([`dir_from`]), so a test never writes into or deletes a directory it didn't create.
/// The directory is removed when the thread that created it ends, which for a test's own thread is
/// when the test ends, passed or failed ([`Owner`]). A worker thread that makes a directory the test
/// still needs after the worker ends makes it with [`Owner::dir`] on the test thread's [`owner`].
pub fn dir(name: &str) -> PathBuf {
    dir_from(names(name))
}

/// Unpredictable candidate paths for [`dir`].
fn names(name: &str) -> impl FnMut() -> PathBuf + '_ {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    move || {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!(
            "sparkforge-test-{}-{nanos}-{}-{name}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ))
    }
}

/// Creates the first candidate from `next` that does not exist yet ([`fresh_private_dir`]),
/// skipping and leaving alone any that do. The one it creates is removed when the creating thread
/// ends ([`Owner`]).
pub fn dir_from(next: impl FnMut() -> PathBuf) -> PathBuf {
    let s = create(next);
    let d = s.path.clone();
    // After thread-local destruction has begun there is no list to join; the directory is then
    // left behind, as every directory was before SHA-1373.
    let _ = CREATED.try_with(|o| o.push(s));
    d
}

fn create(mut next: impl FnMut() -> PathBuf) -> Scratch {
    loop {
        let d = next();
        match fresh_private_dir(&d) {
            Ok(()) => {
                let id = identity(&std::fs::symlink_metadata(&d).unwrap_or_else(|e| panic!("reading {}: {e}", d.display())));
                return Scratch { path: d, id };
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("creating {}: {e}", d.display()),
        }
    }
}

/// Set to `1` to keep every scratch directory for inspection: each is then printed instead of
/// removed when its test ends.
pub const KEEP_TEST_DIRS: &str = "SPARKFORGE_KEEP_TEST_DIRS";

/// Whether [`KEEP_TEST_DIRS`] is set to `1` in this process.
pub fn keep_test_dirs() -> bool {
    std::env::var_os(KEEP_TEST_DIRS).is_some_and(|v| v == "1")
}

/// A directory [`dir_from`] created, with what identifies it: device, inode and creation time,
/// where the file system records one (the time tells a new directory from an old one whose freed
/// inode number it reuses).
struct Scratch {
    path: PathBuf,
    id: (u64, u64, Option<std::time::SystemTime>),
}

fn identity(m: &std::fs::Metadata) -> (u64, u64, Option<std::time::SystemTime>) {
    use std::os::unix::fs::MetadataExt;
    (m.dev(), m.ino(), m.created().ok())
}

/// The scratch directories one or more threads made for a test, removed when the last handle is
/// dropped (SHA-1373). Every thread holds one in a thread-local, and libtest runs every test on a
/// thread of its own and runs that thread's thread-local destructors when the test ends, whether
/// it passed or panicked, so a scratch directory lives as long as its test. A list rather than a
/// guard returned by [`dir`]: a guard in a temporary such as `dir("x").join("lock")` would be
/// dropped, and the directory removed, at the end of that statement.
///
/// [`owner`] hands the current thread's list to a worker thread: [`Owner::dir`] there adds to it,
/// so the directory outlives the worker and goes when the test does.
#[derive(Clone)]
pub struct Owner(std::sync::Arc<List>);

struct List(std::sync::Mutex<Vec<Scratch>>);

thread_local! {
    static CREATED: Owner = Owner(std::sync::Arc::new(List(std::sync::Mutex::new(Vec::new()))));
}

/// The current thread's scratch list, for a worker thread to add to ([`Owner`]).
pub fn owner() -> Owner {
    CREATED.with(Owner::clone)
}

impl Owner {
    /// [`dir`], removed with this owner's other directories rather than when the calling thread
    /// ends.
    pub fn dir(&self, name: &str) -> PathBuf {
        let s = create(names(name));
        let d = s.path.clone();
        self.push(s);
        d
    }

    fn push(&self, s: Scratch) {
        self.0 .0.lock().unwrap_or_else(|p| p.into_inner()).push(s);
    }
}

impl Drop for List {
    fn drop(&mut self) {
        let keep = keep_test_dirs();
        for s in self.0.get_mut().unwrap_or_else(|p| p.into_inner()).drain(..) {
            if keep {
                note(format_args!("{KEEP_TEST_DIRS}=1: kept {}", s.path.display()));
            } else {
                remove_scratch(&s, || {});
            }
        }
    }
}

/// Whether `p` is still the directory `s` records: a directory, not a symlink, with the same
/// identity. Anything else at that path, such as a replacement, is not this test's to remove.
fn still_ours(p: &std::path::Path, id: (u64, u64, Option<std::time::SystemTime>)) -> std::io::Result<bool> {
    let m = std::fs::symlink_metadata(p)?;
    Ok(m.file_type().is_dir() && identity(&m) == id)
}

/// Removes the scratch directory `s` and everything in it, never panicking (it runs in a
/// destructor). It touches the path only while it is still the directory `s` created, and checks
/// again before each step: a path that is gone is fine, and one that now holds something else is
/// left alone. `remove_dir_all` removes a symlink inside it without following it. A directory
/// inside it that a test made read-only is made writable again, without following symlinks, and
/// the removal retried. `after_failed_try` runs after a failed first removal, for tests of the
/// retry ([`Tracked`]). (Between a check and the step after it another thread could still swap
/// the path; nothing in these tests does.)
fn remove_scratch(s: &Scratch, after_failed_try: impl FnOnce()) {
    let d = &s.path;
    if !ours_now(s) {
        return;
    }
    match std::fs::remove_dir_all(d) {
        Ok(()) => return,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(_) => {}
    }
    after_failed_try();
    // Only real directories: the root is checked first, and each entry's type comes from the
    // directory listing, which does not follow symlinks.
    fn writable(d: &std::path::Path) {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700));
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                writable(&e.path());
            }
        }
    }
    if !ours_now(s) {
        return;
    }
    writable(d);
    if !ours_now(s) {
        return;
    }
    if let Err(e) = std::fs::remove_dir_all(d) {
        note(format_args!("could not remove test directory {}: {e}", d.display()));
    }
}

/// [`still_ours`], saying why when the answer is no. A path that is gone is not ours, silently.
fn ours_now(s: &Scratch) -> bool {
    match still_ours(&s.path, s.id) {
        Ok(true) => true,
        Ok(false) => {
            note(format_args!("left {}: it is no longer the directory this test created", s.path.display()));
            false
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => {
            note(format_args!("could not check test directory {}: {e}", s.path.display()));
            false
        }
    }
}

/// Writes a cleanup message to stderr, ignoring a failed write: `eprintln!` would panic, and a
/// panic in a thread-local destructor aborts the whole test binary.
fn note(m: std::fmt::Arguments) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{m}");
}

/// For tests of the cleanup itself (`tests/scratch_dirs.rs`): a directory made the way
/// [`dir_from`] makes one, but registered nowhere and removed only by [`Tracked::remove`].
pub struct Tracked(Scratch);

/// A [`Tracked`] directory at the first new path from `next`.
pub fn tracked_dir(next: impl FnMut() -> PathBuf) -> Tracked {
    Tracked(create(next))
}

impl Tracked {
    pub fn path(&self) -> &std::path::Path {
        &self.0.path
    }

    /// Removes the directory as the end of its test would, running `after_failed_try` if the
    /// first removal fails.
    pub fn remove(self, after_failed_try: impl FnOnce()) {
        remove_scratch(&self.0, after_failed_try);
    }
}

/// Writes a single-file hybrid checkpoint with `config` and the tensors `ts`. Tensor bytes are a
/// pattern, except the PLE table sizes and offsets, which hold `vocab_sizes` and their running sum.
pub fn write_hybrid(name: &str, config: &serde_json::Value, ts: &[Tensor], vocab_sizes: &[i64]) -> PathBuf {
    let d = dir(name);
    std::fs::write(d.join("config.json"), config.to_string()).unwrap();
    let offsets: Vec<i64> = vocab_sizes.iter().scan(0i64, |acc, &s| { let o = *acc; *acc = acc.wrapping_add(s); Some(o) }).collect();
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = vec![];
    for (n, dtype, shape) in ts {
        let elem = match *dtype { "I64" => 8, "F32" => 4, "F8_E4M3" | "U8" => 1, _ => 2 };
        let bytes = shape.iter().product::<usize>() * elem;
        let b = data.len();
        if n.ends_with("ngram_heads_vocab_sizes") || n.ends_with("ngram_heads_offsets") {
            let vals = if n.ends_with("sizes") { vocab_sizes } else { &offsets[..] };
            let mut raw: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
            raw.resize(bytes, 0);
            data.extend(raw);
        } else {
            // Bytes that differ between tensors (from the running offset). E4M3 values stay
            // finite and not negative (below 0x7f), as NVFP4 scales must be to load.
            let modulus = if *dtype == "F8_E4M3" { 127 } else { 251 };
            data.extend((0..bytes).map(|i| ((b + i) % modulus) as u8));
        }
        header.insert(n.clone(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [b, b + bytes]}));
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    std::fs::write(d.join("model.safetensors"), out).unwrap();
    d
}

/// A DFlash2 drafter for [`tiny_chunk_config`]'s model: 2 layers, taps after layers 1 and 2, and a window of 32
/// positions, half a prompt chunk.
pub fn tiny_drafter_config() -> Value {
    let mut c: Value = serde_json::from_str(&std::fs::read_to_string("configs/qwen3.8-flash-next-dflash2.json").unwrap()).unwrap();
    for (k, v) in [("hidden_size", 512), ("intermediate_size", 512), ("num_hidden_layers", 2), ("vocab_size", 1024), ("num_target_layers", 4), ("sliding_window", 32)] {
        c[k] = json!(v);
    }
    c["layer_types"] = json!(["sliding_attention", "sliding_attention"]);
    for (k, v) in [("mask_token_id", json!(1023)), ("selector_rank", json!(16)), ("target_layer_ids", json!([1, 2]))] {
        c["dflash_config"][k] = v;
    }
    c
}

/// Writes a drafter checkpoint of `config` with random values.
pub fn random_drafter(name: &str, config: &Value) -> PathBuf {
    let s = sparkforge::drafter::DrafterSpec::from_json(&config.to_string()).unwrap();
    let all: std::collections::BTreeMap<_, _> = sparkforge::drafter::weights::layout(&s).into_iter().flat_map(|p| p.parts).collect();
    let ts: Vec<Tensor> = all.into_iter().map(|(n, shape)| (n, "BF16", shape)).collect();
    let dir = write_hybrid(name, config, &ts, &[]);
    randomize(&dir, &ts);
    dir
}

/// A small xorshift generator for the fixture's weights.
struct Rng(u64);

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
pub fn random_checkpoint(name: &str) -> std::path::PathBuf {
    random_checkpoint_of(name, tiny_verify_config())
}

/// [`random_checkpoint`] of `config`.
pub fn random_checkpoint_of(name: &str, config: serde_json::Value) -> std::path::PathBuf {
    let spec = ModelSpec::from_json(&config.to_string(), None).unwrap();
    let ts = hybrid_tensors(&spec, "layers.1.ple", TINY_TABLE_ROWS);
    let dir = write_hybrid(name, &config, &ts, &TINY_VOCAB_SIZES);
    randomize(&dir, &ts);
    dir
}

/// Replaces the tensors `ts` of the checkpoint [`write_hybrid`] wrote to `dir` with random values.
pub fn randomize(dir: &std::path::Path, ts: &[Tensor]) {
    let file = dir.join("model.safetensors");
    let mut bytes = std::fs::read(&file).unwrap();
    let header_end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end]).unwrap();
    let mut rng = Rng(0x5eed_7750_0000_0001);
    for (name, dtype, _) in ts {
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
}

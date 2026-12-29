//! What a hybrid (`qwen4_exp`) checkpoint becomes in GPU memory, and the host side of the copy:
//! the buffers, the bytes of each, how they are produced from the checkpoint, and the check that
//! reads them back. No CUDA here; `device_weights` drives it against the GPU through `Device`,
//! and the tests drive it against host memory.
//!
//! - **Routed experts.** Each layer's experts in NVFP4 become a few buffers holding every expert,
//!   indexed by expert number, in the layout the decode GEMV reads (`repack`):
//!   - `<experts>.gate_up.weight`: per expert, the gate rows then the up rows (one `2I` x `H`
//!     GEMV), tile-packed;
//!   - `<experts>.gate_up.scale`: their per-16 scales as S0E5M3, `(H/16, 2I)` per expert;
//!   - `<experts>.down.weight` and `<experts>.down.scale`: the `H` x `I` down projection the same way;
//!   - `<experts>.weight_scale_2`: the F32 global scales, `[E, 3]` (gate, up, down);
//!   - `<experts>.input_scale`: the F32 activation scales, `[E, 3]`, when activations are quantized.
//!
//!   Repacking moves bytes and changes no count, so each buffer holds exactly the bytes of the
//!   tensors it replaces.
//! - **A BF16 matrix stored in 12 bits** (`crate::bf12`, the engine's `--bf16-storage bf12`)
//!   becomes three buffers in place of its own (`bf12_buffers`): the packed rows (in pieces of a
//!   few megabytes packed in parallel), named `<tensor>.bf12` in the 12-bit GEMV's layout (by
//!   lane) or `<tensor>.bf12_by_thread` in the HyperConnection down kernel's (by thread),
//!   `<tensor>.bf12_table` (the row table) and `<tensor>.bf12_escapes` (the escape table). Their
//!   sizes come from the tensor's shape alone; the tables are the same in both layouts.
//! - **The 4-bit copy of a BF16 matrix** (`nvfp4_buffers`, for draft kernels) is three buffers
//!   beside its own: `<tensor>.nvfp4` (codes, tile-packed like the experts'), `<tensor>.nvfp4_scale`
//!   (S0E5M3) and `<tensor>.nvfp4_gscale` (one F32), quantized here from the checkpoint's values.
//! - **Everything else** is copied as stored, one buffer per tensor, named by its canonical name.
//! - **The PLE n-gram table** (28.8 GB in the reference) is either resident (its shards copied as
//!   stored) or left on disk, where `PleTable::gather` reads the rows a token needs. The table's
//!   global scale and the small PLE tensors are resident in both modes.
use crate::config::{ModelSpec, WeightFormat};
use crate::repack::{check_fp4_shape, pack_fp4, pack_fp4_tiles, scales_s0e5m3, scales_s0e5m3_tiles, unpack_fp4, TILE_K};
use crate::weights::{check_hybrid, text_tensors, Checkpoint, HybridCheck, TensorInfo};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;

/// Where the PLE n-gram table lives during inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleMode {
    /// Rows are read from the checkpoint as tokens need them.
    Disk,
    /// Every shard is copied into GPU memory.
    Resident,
}

/// One contiguous run of a buffer and how to produce its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// A whole tensor as stored (checkpoint name).
    Tensor(String),
    /// NVFP4 weights of one GEMV: the rows of `parts` stacked in order, `n` x `k` in all, packed
    /// with `repack::pack_fp4`.
    PackedFp4 { parts: Vec<String>, n: usize, k: usize },
    /// The per-16 E4M3 scales of the same stacked rows, as `(k/16, n)` S0E5M3 bytes.
    Scales { parts: Vec<String>, n: usize, k: usize },
    /// Rows `first .. first + rows` of BF16 tensor `tensor` (`k` wide) in the 12-bit form, laid
    /// out for the kernel that reads them.
    Bf12Rows { tensor: String, layout: crate::bf12::Layout, k: usize, first: usize, rows: usize },
    /// The row table of the `n` x `k` BF16 tensor `tensor` in the 12-bit form.
    Bf12Table { tensor: String, n: usize, k: usize },
    /// Its escape table, at the size the shape fixes.
    Bf12Escapes { tensor: String, n: usize, k: usize },
    /// K tiles `first .. first + tiles` of the `n` x `k` BF16 tensor `tensor` quantized to NVFP4,
    /// packed with `repack::pack_fp4_tiles`.
    Nvfp4Tiles { tensor: String, n: usize, k: usize, first: usize, tiles: usize },
    /// The block scales of the same K tiles, as `(tiles, n)` S0E5M3 bytes.
    Nvfp4Scales { tensor: String, n: usize, k: usize, first: usize, tiles: usize },
    /// Its global scale, the F32 the GEMV multiplies by (1 / g).
    Nvfp4GlobalScale { tensor: String, n: usize, k: usize },
}

impl Piece {
    fn len(&self, ck: &Checkpoint) -> u64 {
        match self {
            Piece::Tensor(t) => ck.tensors[t].len(),
            Piece::PackedFp4 { n, k, .. } => (n * k / 2) as u64,
            Piece::Scales { n, k, .. } => (n * k / 16) as u64,
            Piece::Bf12Rows { k, rows, .. } => crate::bf12::rows_bytes(*rows, *k),
            Piece::Bf12Table { n, .. } => crate::bf12::table_bytes(*n),
            Piece::Bf12Escapes { n, k, .. } => crate::bf12::escape_bytes(*n, *k),
            Piece::Nvfp4Tiles { n, tiles, .. } => (tiles * n * TILE_K / 2) as u64,
            Piece::Nvfp4Scales { n, tiles, .. } => (n * tiles) as u64,
            Piece::Nvfp4GlobalScale { .. } => 4,
        }
    }
}

/// Packed bytes one `Piece::Bf12Rows` piece aims for: small enough that a staging buffer holds
/// several, so the fill threads pack them in parallel.
pub const BF12_PIECE_BYTES: usize = 4 << 20;

/// The suffix of the packed-rows buffer in `layout`: `.bf12` by lane, `.bf12_by_thread` by thread.
pub fn bf12_rows_suffix(layout: crate::bf12::Layout) -> &'static str {
    match layout {
        crate::bf12::Layout::ByLane => ".bf12",
        crate::bf12::Layout::ByThread => ".bf12_by_thread",
    }
}

/// The three buffers that replace BF16 matrix `tensor` (a checkpoint name) when it is stored in
/// the 12-bit form in `layout`, named `<name>` with `bf12_rows_suffix(layout)`,
/// `<name>.bf12_table` and `<name>.bf12_escapes`. Fails unless the tensor is a 2-D BF16 matrix
/// whose width has that layout.
pub fn bf12_buffers(ck: &Checkpoint, name: &str, tensor: &str, group: &'static str, layout: crate::bf12::Layout) -> Result<[Buffer; 3]> {
    let t = ck.tensors.get(tensor).with_context(|| format!("{tensor} is not in the checkpoint"))?;
    ensure!(t.dtype == "BF16" && t.shape.len() == 2, "{tensor} is {} {:?}; 12-bit storage packs a 2-D BF16 matrix", t.dtype, t.shape);
    let (n, k) = (t.shape[0], t.shape[1]);
    layout.check(k).with_context(|| format!("{tensor} cannot be stored in 12 bits"))?;
    let per = (BF12_PIECE_BYTES / crate::bf12::row_bytes(k)).max(1);
    let rows = (0..n).step_by(per).map(|first| Piece::Bf12Rows { tensor: tensor.into(), layout, k, first, rows: per.min(n - first) }).collect();
    Ok([
        buffer(ck, format!("{name}{}", bf12_rows_suffix(layout)), group, rows),
        buffer(ck, format!("{name}.bf12_table"), group, vec![Piece::Bf12Table { tensor: tensor.into(), n, k }]),
        buffer(ck, format!("{name}.bf12_escapes"), group, vec![Piece::Bf12Escapes { tensor: tensor.into(), n, k }]),
    ])
}

/// The three buffers of a 4-bit NVFP4 copy of BF16 matrix `tensor` (a checkpoint name), named
/// `<name>.nvfp4`, `<name>.nvfp4_scale` and `<name>.nvfp4_gscale`: the `W`, `SF` and `gscale` of a
/// dense NVFP4 GEMV. The copy is lossy, so it stands beside the matrix's own buffer, never in its
/// place. Fails unless the tensor is a 2-D BF16 matrix that tiles.
pub fn nvfp4_buffers(ck: &Checkpoint, name: &str, tensor: &str, group: &'static str) -> Result<[Buffer; 3]> {
    let t = ck.tensors.get(tensor).with_context(|| format!("{tensor} is not in the checkpoint"))?;
    ensure!(t.dtype == "BF16" && t.shape.len() == 2, "{tensor} is {} {:?}; a 4-bit copy is quantized from a 2-D BF16 matrix", t.dtype, t.shape);
    let (n, k) = (t.shape[0], t.shape[1]);
    check_fp4_shape(n, k).with_context(|| format!("{tensor} cannot be copied to NVFP4"))?;
    // Runs of K tiles that take about a piece's bytes, `each` bytes a K tile over every row.
    let runs = |each: usize| {
        let (all, per) = (k / TILE_K, (NVFP4_PIECE_BYTES / each).max(1));
        (0..all).step_by(per).map(move |first| (first, per.min(all - first)))
    };
    let tiles = runs(n * TILE_K / 2).map(|(first, tiles)| Piece::Nvfp4Tiles { tensor: tensor.into(), n, k, first, tiles }).collect();
    let scales = runs(n).map(|(first, tiles)| Piece::Nvfp4Scales { tensor: tensor.into(), n, k, first, tiles }).collect();
    Ok([
        buffer(ck, format!("{name}.nvfp4"), group, tiles),
        buffer(ck, format!("{name}.nvfp4_scale"), group, scales),
        buffer(ck, format!("{name}.nvfp4_gscale"), group, vec![Piece::Nvfp4GlobalScale { tensor: tensor.into(), n, k }]),
    ])
}

/// Bytes one `Nvfp4Tiles` or `Nvfp4Scales` piece aims for (at least one K tile over every row).
pub const NVFP4_PIECE_BYTES: usize = 4 << 20;

/// One GPU allocation.
#[derive(Debug, Clone)]
pub struct Buffer {
    /// Canonical tensor name, or `<experts>.gate_up.weight` and the like for a grouped buffer.
    pub name: String,
    /// Inventory group the bytes count toward (`routed_experts`, `ple_table`, ...).
    pub group: &'static str,
    pub bytes: u64,
    pub pieces: Vec<Piece>,
    /// Byte offset of each piece in the buffer.
    pub offsets: Vec<u64>,
}

/// The PLE n-gram table's shards, for reading rows from the checkpoint.
#[derive(Debug, Clone)]
pub struct PleTable {
    pub rows_per_shard: usize,
    /// Checkpoint names of each shard's tensors, in a fixed order (`weight`, then `weight_scale`
    /// when the table is quantized).
    pub shards: Vec<Vec<String>>,
    /// Bytes per row of each of those tensors (80 and 10 in the reference).
    pub row_bytes: Vec<usize>,
    /// Each n-gram head's table as (first global row, rows), in table order (16 in the reference).
    pub heads: Vec<(u64, u64)>,
}

impl PleTable {
    /// Rows across all shards (the padded table).
    pub fn rows(&self) -> u64 {
        (self.rows_per_shard * self.shards.len()) as u64
    }

    /// Bytes `gather` writes per row.
    pub fn bytes_per_row(&self) -> usize {
        self.row_bytes.iter().sum()
    }

    /// Rows and bytes `gather` reads for `tokens` tokens (one row per head each), or an error when
    /// the count is zero or the products overflow.
    pub fn gather_size(&self, tokens: usize) -> Result<(usize, u64)> {
        ensure!(tokens > 0, "a PLE gather needs at least one token");
        let rows = tokens.checked_mul(self.heads.len()).with_context(|| format!("{tokens} tokens x {} PLE heads overflow a row count", self.heads.len()))?;
        let bytes = (rows as u64).checked_mul(self.bytes_per_row() as u64).with_context(|| format!("{rows} PLE rows x {} bytes overflow a byte count", self.bytes_per_row()))?;
        Ok((rows, bytes))
    }

    /// Host bytes a timed gather of `tokens` tokens holds at its peak: the gathered bytes twice
    /// (pinned on the host and in a device buffer, which share GB10's memory) and the row IDs that
    /// `sample_rows` keeps alive alongside them, one `u64` per token and head (codex-review
    /// fp:44b41fc11198 on #19).
    pub fn gather_peak_bytes(&self, tokens: usize) -> Result<u64> {
        let (rows, bytes) = self.gather_size(tokens)?;
        (rows as u64).checked_mul(std::mem::size_of::<u64>() as u64)
            .and_then(|ids| bytes.checked_mul(2)?.checked_add(ids))
            .with_context(|| format!("the peak of a {tokens}-token PLE gather overflows a byte count"))
    }

    /// The rows of `tokens` tokens for timing a gather: per token, one row inside each head's own
    /// range (token-major, heads in order), drawn uniformly by a 64-bit LCG seeded with `seed`, as
    /// distinct n-grams spread over each head's table.
    pub fn sample_rows(&self, tokens: usize, seed: u64) -> Result<Vec<u64>> {
        let (rows, _) = self.gather_size(tokens)?;
        let mut x = seed;
        let mut out = Vec::with_capacity(rows);
        for _ in 0..tokens {
            for &(first, n) in &self.heads {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                out.push(first + (x >> 11) % n);
            }
        }
        Ok(out)
    }

    /// Reads table rows `rows` (global row `r` is row `r % rows_per_shard` of shard
    /// `r / rows_per_shard`) into `out`, one region per shard tensor: `rows.len()` x 80 weight
    /// bytes, then `rows.len()` x 10 scale bytes in the reference.
    pub fn gather(&self, ck: &Checkpoint, rows: &[u64], out: &mut [u8]) -> Result<()> {
        ensure!(out.len() == rows.len() * self.bytes_per_row(), "gathering {} PLE rows needs {} bytes, got {}", rows.len(), rows.len() * self.bytes_per_row(), out.len());
        let mut region = 0;
        for (j, &rb) in self.row_bytes.iter().enumerate() {
            let dst = &mut out[region..region + rows.len() * rb];
            for (i, &r) in rows.iter().enumerate() {
                ensure!(r < self.rows(), "PLE row {r} is outside the table's {} rows", self.rows());
                let (shard, row) = ((r / self.rows_per_shard as u64) as usize, r % self.rows_per_shard as u64);
                let t = &ck.tensors[&self.shards[shard][j]];
                ck.read_range(t, row * rb as u64, &mut dst[i * rb..(i + 1) * rb])?;
            }
            region += rows.len() * rb;
        }
        Ok(())
    }
}

/// A reusable disk PLE reader. Depth zero selects serial reads explicitly.
pub struct PleReader {
    /// One per reader thread, each used by one thread at a time; empty on the serial path.
    #[cfg(target_os = "linux")]
    rings: Vec<crate::ple_io::Reader>,
    /// Reads per batch: a gather of at most this many runs on the caller's thread.
    #[cfg(target_os = "linux")]
    depth: usize,
    fallback_reason: Option<String>,
}

impl PleReader {
    pub const MAX_DEPTH: u32 = 256;
    /// Bounds one ring, its per-read metadata and the owned staging of the parallel path. A reader
    /// of N threads holds N of them ([`PleReader::workspace_bytes`]).
    pub const WORKSPACE_BYTES: u64 = 128 << 10;
    /// Reader threads for a prefill chunk. Cold, 16,384 tokens (524,288 reads) on spark-5 took
    /// 1.33 to 1.37 s with 1 thread, 0.55 s with 4, 0.38 s with 8, 0.35 to 0.36 s with 12 and
    /// 0.35 s with 16 (sparkforge-probes `SHA-1361-flash-next-prefill/ple-threads.log`).
    pub const CHUNK_THREADS: u32 = 12;
    pub const MAX_THREADS: u32 = 16;

    /// A reader for decode-sized gathers: one ring, on the caller's thread.
    pub fn new(depth: u32) -> Result<Self> {
        Self::with_threads(depth, 1)
    }

    /// A reader that splits a gather of more than `depth` reads over up to `threads` threads, each
    /// with its own ring of `depth`. It keeps the rings it could set up when a later one fails.
    pub fn with_threads(depth: u32, threads: u32) -> Result<Self> {
        ensure!(depth <= Self::MAX_DEPTH, "PLE gather queue depth exceeds {}", Self::MAX_DEPTH);
        ensure!((1..=Self::MAX_THREADS).contains(&threads), "{threads} PLE reader threads is not 1..={}", Self::MAX_THREADS);
        #[cfg(target_os = "linux")]
        {
            let (mut rings, mut fallback_reason) = (vec![], None);
            for _ in 0..if depth == 0 { 0 } else { threads } {
                match crate::ple_io::Reader::new(depth) {
                    Ok(ring) => rings.push(ring),
                    Err(err) => {
                        fallback_reason = Some(format!("ring {} of {threads}: {err}", rings.len() + 1));
                        break;
                    }
                }
            }
            Ok(Self { rings, depth: depth as usize, fallback_reason })
        }
        #[cfg(not(target_os = "linux"))]
        Ok(Self { fallback_reason: (depth != 0).then(|| "io_uring requires Linux".into()) })
    }

    /// Host bytes a reader made with these arguments holds at most: none on the serial path.
    pub fn workspace_bytes(depth: u32, threads: u32) -> u64 {
        if depth == 0 { 0 } else { u64::from(threads) * Self::WORKSPACE_BYTES }
    }

    /// Reads each thread runs of a gather of `reads`: whole batches, so a split gather submits no
    /// more batches than one thread would. At least `reads` when one thread runs them all.
    #[cfg(target_os = "linux")]
    fn reads_per_thread(&self, reads: usize) -> usize {
        let batches = reads.div_ceil(self.depth).max(1);
        batches.div_ceil(self.rings.len().min(batches)) * self.depth
    }

    /// Threads that a gather of `rows` rows of `table` runs on: 1 on the serial path and for a
    /// gather of one batch.
    pub fn threads_for(&self, table: &PleTable, rows: usize) -> usize {
        #[cfg(target_os = "linux")]
        if !self.rings.is_empty() {
            let reads = rows * table.row_bytes.len();
            return reads.div_ceil(self.reads_per_thread(reads)).max(1);
        }
        let _ = (table, rows);
        1
    }

    /// io_uring rings the reader set up, the most threads a gather can use: 0 on the serial path.
    pub fn rings(&self) -> usize {
        #[cfg(target_os = "linux")]
        return self.rings.len();
        #[cfg(not(target_os = "linux"))]
        0
    }

    pub fn backend(&self) -> &'static str {
        #[cfg(target_os = "linux")]
        if !self.rings.is_empty() {
            return "io_uring";
        }
        "pread"
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Reads table rows `rows` into `out`, laid out as [`PleTable::gather`] does. The bytes do not
    /// depend on the number of threads.
    pub fn gather(&mut self, table: &PleTable, ck: &Checkpoint, rows: &[u64], out: &mut [u8]) -> Result<()> {
        #[cfg(target_os = "linux")]
        if !self.rings.is_empty() {
            return self.gather_rings(table, ck, rows, out);
        }
        table.gather(ck, rows, out)
    }

    #[cfg(target_os = "linux")]
    fn gather_rings(&mut self, table: &PleTable, ck: &Checkpoint, rows: &[u64], out: &mut [u8]) -> Result<()> {
        let bytes = rows.len().checked_mul(table.bytes_per_row()).context("PLE gather size overflows")?;
        ensure!(out.len() == bytes, "gathering {} PLE rows needs {bytes} bytes, got {}", rows.len(), out.len());
        for &row in rows {
            ensure!(row < table.rows(), "PLE row {row} is outside the table's {} rows", table.rows());
        }
        let reads = rows.len() * table.row_bytes.len();
        if reads == 0 {
            return Ok(());
        }
        let per = self.reads_per_thread(reads);
        if per >= reads {
            return self.rings[0].gather(table, ck, rows, 0..reads, out);
        }
        std::thread::scope(|scope| {
            let mut rest = out;
            let mut threads = vec![];
            for (ring, start) in self.rings.iter_mut().zip((0..reads).step_by(per)) {
                let range = start..(start + per).min(reads);
                // Reads are in output order, so a run of them owns one contiguous piece of `out`.
                let len = range.clone().map(|i| table.row_bytes[i / rows.len()]).sum();
                let (piece, tail) = std::mem::take(&mut rest).split_at_mut(len);
                rest = tail;
                threads.push(std::thread::Builder::new().name("sparkforge-ple-read".into())
                    .spawn_scoped(scope, move || ring.gather(table, ck, rows, range, piece)).context("starting a PLE reader thread")?);
            }
            // Every thread is joined before the first error is returned.
            let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap_or_else(|_| Err(anyhow::anyhow!("a PLE reader thread panicked")))).collect();
            results.into_iter().collect()
        })
    }
}

/// Every buffer a hybrid checkpoint becomes on the GPU in one PLE mode.
#[derive(Debug)]
pub struct LoadPlan {
    pub mode: PleMode,
    pub buffers: Vec<Buffer>,
    /// Bytes copied into GPU memory (the sum of `buffers`).
    pub bytes: u64,
    /// Bytes of PLE table shards left on disk (0 when resident).
    pub on_disk_bytes: u64,
    pub ple_table: PleTable,
    /// The tensor check the plan was built on.
    pub check: HybridCheck,
}

impl LoadPlan {
    /// Host staging bytes `load` needs: `base`, or the largest packed or scale piece when that is
    /// larger (those are produced whole; stored tensors go in parts of any staging size).
    pub fn staging_bytes(&self, ck: &Checkpoint, base: u64) -> u64 {
        self.buffers.iter().flat_map(|b| &b.pieces).filter(|p| !matches!(p, Piece::Tensor(_))).map(|p| p.len(ck)).fold(base, u64::max)
    }

    /// The checkpoint name of the tensor `lm_head.weight` is stored as, when the plan copies it.
    pub fn head_tensor(&self) -> Option<&str> {
        let b = self.buffers.iter().find(|b| b.name == "lm_head.weight")?;
        match b.pieces.as_slice() {
            [Piece::Tensor(t)] => Some(t),
            _ => None,
        }
    }

    /// This plan with only the 4-bit copy of `lm_head` (`nvfp4_buffers`, named after
    /// `lm_head.weight`) to load.
    pub fn draft_head_only(self, ck: &Checkpoint) -> Result<LoadPlan> {
        let tensor = self.head_tensor().context("the checkpoint has no untied lm_head.weight to copy")?;
        let buffers = nvfp4_buffers(ck, "lm_head.weight", tensor, "lm_head")?.to_vec();
        Ok(LoadPlan { bytes: buffers.iter().map(|b| b.bytes).sum(), buffers, ..self })
    }
}

/// Builds the load plan for a hybrid checkpoint. `m` must be resolved onto `ck`
/// (`ModelSpec::resolve_modules`); every tensor is checked against the plan first
/// (`weights::check_hybrid`), so the buffers cover exactly the checked tensors.
pub fn plan(ck: &Checkpoint, m: &ModelSpec, mode: PleMode) -> Result<LoadPlan> {
    let check = check_hybrid(ck, m)?;
    let (Some(h), Some(r)) = (&m.hybrid, &m.resolved) else { bail!("{} is not a hybrid model resolved onto this checkpoint", m.arch) };
    let names = text_tensors(ck)?.by_name;
    let actual = |canonical: &str| -> String { names[canonical].name.clone() };
    let ple = crate::inventory::ple_paths(&r.table, h)?;
    let f = crate::plan::Formats::new(m);
    let wants = crate::inventory::hybrid(m, &f, &crate::inventory::Layout { ple: ple.clone(), table_rows: Some(check.table_rows) })?;

    // Expert groups packed for the GEMV: every layer's (and MTP layer's) NVFP4 experts.
    let mut groups: Vec<(String, WeightFormat)> = (0..h.schedule.len() as u32).map(|l| (format!("layers.{l}.mlp.experts"), f.layer_group(l, "mlp.experts"))).collect();
    groups.extend((0..h.mtp_layers).map(|l| (format!("mtp.layers.{l}.mlp.experts"), f.mtp_group(l, "mlp.experts"))));
    groups.retain(|(_, fmt)| matches!(fmt, WeightFormat::Nvfp4 | WeightFormat::Nvfp4WeightOnly));
    let packed: HashMap<String, WeightFormat> = groups.into_iter().collect();
    let shard_prefix = format!("{}.shard_", ple.table());

    let mut buffers = vec![];
    let mut on_disk_bytes = 0;
    let mut emitted = std::collections::HashSet::new();
    for w in &wants {
        let group_path = w.name.split_once(".mlp.experts.").map(|(p, _)| format!("{p}.mlp.experts"));
        if let Some((g, fmt)) = group_path.as_ref().and_then(|g| packed.get_key_value(g)) {
            if emitted.insert(g.clone()) {
                buffers.extend(expert_buffers(ck, m, g, *fmt, w.group, &actual)?);
            }
            continue;
        }
        if mode == PleMode::Disk && w.name.starts_with(&shard_prefix) {
            on_disk_bytes += names[w.name.as_str()].len();
            continue;
        }
        buffers.push(buffer(ck, w.name.clone(), w.group, vec![Piece::Tensor(actual(&w.name))]));
    }
    let bytes = buffers.iter().map(|b| b.bytes).sum();
    ensure!(bytes + on_disk_bytes == check.bytes, "the load plan covers {} bytes, but the checked tensors hold {}", bytes + on_disk_bytes, check.bytes);
    let ple_table = ple_table(&names, &ple.table(), h.ple.split_parts.unwrap_or(0) as usize, check.table_rows, &check.table_heads)?;
    Ok(LoadPlan { mode, buffers, bytes, on_disk_bytes, ple_table, check })
}

pub(crate) fn buffer(ck: &Checkpoint, name: String, group: &'static str, pieces: Vec<Piece>) -> Buffer {
    let mut offsets = Vec::with_capacity(pieces.len());
    let mut bytes = 0;
    for p in &pieces {
        offsets.push(bytes);
        bytes += p.len(ck);
    }
    Buffer { name, group, bytes, pieces, offsets }
}

/// The grouped buffers of one layer's NVFP4 experts at `g` (see the module comment).
fn expert_buffers(ck: &Checkpoint, m: &ModelSpec, g: &str, fmt: WeightFormat, group: &'static str, actual: &dyn Fn(&str) -> String) -> Result<Vec<Buffer>> {
    let e = m.moe.as_ref().context("a hybrid model has experts")?;
    let (n_exp, i, h) = (e.num_experts as usize, e.expert_intermediate as usize, m.hidden as usize);
    check_fp4_shape(2 * i, h).with_context(|| format!("{g}: fused gate and up projections"))?;
    check_fp4_shape(h, i).with_context(|| format!("{g}: down projection"))?;
    let t = |x: usize, proj: &str, leaf: &str| actual(&format!("{g}.{x}.{proj}.{leaf}"));
    let per = |f: &dyn Fn(usize) -> Vec<Piece>| (0..n_exp).flat_map(f).collect::<Vec<_>>();
    let mut out = vec![
        buffer(ck, format!("{g}.gate_up.weight"), group, per(&|x| vec![Piece::PackedFp4 { parts: vec![t(x, "gate_proj", "weight"), t(x, "up_proj", "weight")], n: 2 * i, k: h }])),
        buffer(ck, format!("{g}.gate_up.scale"), group, per(&|x| vec![Piece::Scales { parts: vec![t(x, "gate_proj", "weight_scale"), t(x, "up_proj", "weight_scale")], n: 2 * i, k: h }])),
        buffer(ck, format!("{g}.down.weight"), group, per(&|x| vec![Piece::PackedFp4 { parts: vec![t(x, "down_proj", "weight")], n: h, k: i }])),
        buffer(ck, format!("{g}.down.scale"), group, per(&|x| vec![Piece::Scales { parts: vec![t(x, "down_proj", "weight_scale")], n: h, k: i }])),
    ];
    let mut leaves = vec!["weight_scale_2"];
    if fmt == WeightFormat::Nvfp4 {
        leaves.push("input_scale");
    }
    for leaf in leaves {
        out.push(buffer(ck, format!("{g}.{leaf}"), group,
            per(&|x| ["gate_proj", "up_proj", "down_proj"].iter().map(|p| Piece::Tensor(t(x, p, leaf))).collect())));
    }
    Ok(out)
}

fn ple_table(names: &HashMap<&str, &TensorInfo>, table: &str, parts: usize, rows: usize, head_rows: &[u64]) -> Result<PleTable> {
    let mut shards = vec![];
    let mut row_bytes = vec![];
    for j in 0..parts {
        let mut ts = vec![];
        for (k, leaf) in ["weight", "weight_scale"].iter().enumerate() {
            let Some(t) = names.get(format!("{table}.shard_{j}.{leaf}").as_str()) else { continue };
            let rb = usize::try_from(t.len())? / rows.max(1);
            if j == 0 {
                row_bytes.push(rb);
            }
            ensure!(row_bytes.get(k) == Some(&rb), "PLE table shard {j}: {} has {rb} bytes per row, unlike shard 0", t.name);
            ts.push(t.name.clone());
        }
        shards.push(ts);
    }
    let mut heads = Vec::with_capacity(head_rows.len());
    let mut first = 0u64;
    for (i, &n) in head_rows.iter().enumerate() {
        ensure!(n > 0, "PLE head {i} has no rows");
        heads.push((first, n));
        first += n;
    }
    let total = (rows as u64).checked_mul(parts as u64).context("the PLE table's row count overflows")?;
    ensure!(first <= total, "the PLE heads hold {first} rows, more than the table's {total}");
    Ok(PleTable { rows_per_shard: rows, shards, row_bytes, heads })
}

/// Produces the bytes of `piece` into `out` (exactly its length). A `Tensor` piece may be filled in
/// parts: `off` is where `out` starts within it; other pieces are produced whole (`off` 0).
pub fn fill(ck: &Checkpoint, piece: &Piece, off: u64, out: &mut [u8]) -> Result<()> {
    fill_in(ck, piece, off, out, &Bf12Pass::default())
}

/// What one pass over the checkpoint has learned about its 12-bit matrices: each packed piece's
/// row bases and escapes, kept so the row table and the escape table are built from the same read
/// that packed the rows (one read of the matrix per load, and all three buffers from one
/// snapshot of it), and the checkpoint bytes read for them.
#[derive(Default)]
pub struct Bf12Pass {
    /// Per tensor, the first row of each piece seen and that piece's rows as (base, escapes).
    rows: std::sync::Mutex<HashMap<String, std::collections::BTreeMap<usize, Vec<(u8, Vec<u32>)>>>>,
    source_bytes: std::sync::atomic::AtomicU64,
    /// Escape entries found so far, kept or about to be: a matrix past its table's size fails at
    /// that row, so the pass never holds more entries than the tables it builds.
    escapes: std::sync::Mutex<HashMap<String, u64>>,
    /// Tensors whose rows came from a scan (a table filled before its rows): complete already, so
    /// rows packed afterwards are neither recorded nor counted again.
    scanned: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Per routed-expert group (`layers.<l>.mlp.experts`), the `gate_up.scale` and `down.scale`
    /// bytes whose E4M3 value is zero or subnormal (weight-loading "The loader counts routed-expert
    /// scales that are not normal E4M3"). Every group whose scales were loaded has an entry.
    nonnormal_scales: std::sync::Mutex<std::collections::BTreeMap<String, u64>>,
    /// Per BF16 tensor with a 4-bit copy, that copy in the checkpoint's NVFP4 format: quantized by
    /// the first of its pieces, since every packed piece holds K tiles of all rows.
    nvfp4: std::sync::Mutex<HashMap<String, std::sync::Arc<Nvfp4Copy>>>,
}

/// A BF16 matrix quantized to NVFP4 in the checkpoint's format.
pub struct Nvfp4Copy {
    /// `[n, k/2]` E2M1 code bytes and `[n, k/16]` E4M3 scales.
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    /// What the GEMV multiplies by: 1 / g.
    pub gscale: f32,
}

impl Bf12Pass {
    /// Per routed-expert group the load filled, its scale bytes that are zero or subnormal E4M3:
    /// what the grouped prefill launch checks before reading the scales as `byte - 0x40`.
    pub fn nonnormal_scales(&self) -> std::collections::BTreeMap<String, u64> {
        self.nonnormal_scales.lock().map(|m| m.clone()).unwrap_or_default()
    }

    /// Adds the non-normal bytes of `scales`, the S0E5M3 contents of buffer `buffer`, to its group.
    fn count_scales(&self, buffer: &str, scales: &[u8]) -> Result<()> {
        let Some(group) = buffer.strip_suffix(".gate_up.scale").or_else(|| buffer.strip_suffix(".down.scale")) else { return Ok(()) };
        let found = scales.iter().filter(|&&b| !crate::repack::s0e5m3_is_normal(b)).count() as u64;
        let mut m = self.nonnormal_scales.lock().map_err(|_| anyhow::anyhow!("scale counts poisoned"))?;
        *m.entry(group.to_string()).or_default() += found;
        Ok(())
    }

    /// Checkpoint bytes read so far to pack rows or to scan for tables.
    pub fn source_bytes(&self) -> u64 {
        self.source_bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Escape entries the pass holds for rows it has recorded.
    pub fn retained_escapes(&self) -> u64 {
        self.rows.lock().map_or(0, |r| r.values().flat_map(|p| p.values()).flatten().map(|(_, e)| e.len() as u64).sum())
    }

    /// The 4-bit copy of `tensor`, quantized on the first call. Other callers wait for it.
    fn nvfp4(&self, ck: &Checkpoint, tensor: &str, n: usize, k: usize) -> Result<std::sync::Arc<Nvfp4Copy>> {
        let mut copies = self.nvfp4.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?;
        if let Some(c) = copies.get(tensor) {
            return Ok(c.clone());
        }
        let c = std::sync::Arc::new(quantize_in(ck, tensor, n, k, self)?);
        copies.insert(tensor.to_string(), c.clone());
        Ok(c)
    }

    /// Counts `found` more escapes of the `n` x `k` matrix `tensor`, and fails by name once the
    /// matrix holds more than its escape table does.
    fn count(&self, tensor: &str, found: usize, n: usize, k: usize) -> Result<()> {
        if found == 0 || self.is_scanned(tensor)? {
            return Ok(());
        }
        let mut totals = self.escapes.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?;
        let total = totals.entry(tensor.to_string()).or_default();
        *total += found as u64;
        crate::bf12::check_total(tensor, usize::try_from(*total)?, n, k, true)
    }

    fn is_scanned(&self, tensor: &str) -> Result<bool> {
        Ok(self.scanned.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?.contains(tensor))
    }

    /// Rows `first .. first + rows` as the scan for the tables found them, when the tensor's tables
    /// were built before its rows were packed.
    fn scanned_rows(&self, tensor: &str, first: usize, rows: usize) -> Result<Option<Vec<(u8, Vec<u32>)>>> {
        if !self.is_scanned(tensor)? {
            return Ok(None);
        }
        let all = self.rows.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?;
        Ok(all.get(tensor).and_then(|p| p.get(&0)).and_then(|r| r.get(first..first + rows)).map(<[_]>::to_vec))
    }

    fn record(&self, tensor: &str, first: usize, rows: Vec<(u8, Vec<u32>)>) -> Result<()> {
        if self.is_scanned(tensor)? {
            return Ok(());
        }
        self.rows.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?.entry(tensor.to_string()).or_default().insert(first, rows);
        Ok(())
    }

    /// The row table and the escape table of `tensor`: from the rows this pass packed when they
    /// cover the matrix, else from one scan of the checkpoint, which is kept for the other table.
    fn tables(&self, ck: &Checkpoint, tensor: &str, n: usize, k: usize) -> Result<(Vec<u32>, Vec<u32>)> {
        let covered = |pieces: &std::collections::BTreeMap<usize, Vec<(u8, Vec<u32>)>>| {
            let mut next = 0;
            pieces.iter().all(|(&first, rows)| first == std::mem::replace(&mut next, first + rows.len())) && next == n
        };
        let lock = || self.rows.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"));
        if !lock()?.get(tensor).is_some_and(covered) {
            // The scan sees every row and keeps its own count; from here the tensor is complete.
            let scanned = bf12_scan(ck, tensor, n, k, self)?;
            lock()?.insert(tensor.to_string(), std::collections::BTreeMap::from([(0, scanned)]));
            self.scanned.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?.insert(tensor.to_string());
        }
        // Built from the rows in place: the only copies are the two tables themselves.
        let rows = lock()?;
        crate::bf12::tables(tensor, n, k, rows[tensor].values().flatten().map(|(base, escapes)| (*base, escapes)))
    }
}

/// Host bytes a [`Bf12Pass`] holds for `plan` at its peak. For a 12-bit matrix: 32 per row, the
/// escape entries (at most the table's size, in vectors that may have grown to twice it) and the two
/// tables while they are built. For a 4-bit copy: its codes and scales.
fn bf12_pass_bytes(plan: &LoadPlan) -> u64 {
    plan.buffers.iter().flat_map(|b| &b.pieces).map(|p| match p {
        Piece::Bf12Table { n, k, .. } => 32 * *n as u64 + 3 * crate::bf12::escape_bytes(*n, *k) + crate::bf12::table_bytes(*n),
        Piece::Nvfp4GlobalScale { n, k, .. } => (n * k / 2 + n * k / 16) as u64,
        _ => 0,
    }).sum()
}

/// `fill` within `pass`, which carries what the 12-bit pieces share.
fn fill_in(ck: &Checkpoint, piece: &Piece, off: u64, out: &mut [u8], pass: &Bf12Pass) -> Result<()> {
    match piece {
        Piece::Tensor(t) => ck.read_range(&ck.tensors[t], off, out),
        Piece::PackedFp4 { parts, n, k } => {
            ensure!(off == 0, "a packed piece is produced whole");
            pack_fp4(&stacked(ck, parts)?, *n, *k, out)
        }
        Piece::Scales { parts, n, k } => {
            ensure!(off == 0, "a scale piece is produced whole");
            scales_s0e5m3(&stacked(ck, parts)?, *n, *k, out)
        }
        Piece::Bf12Rows { tensor, layout, k, first, rows } => {
            ensure!(off == 0, "a packed piece is produced whole");
            let rb = crate::bf12::row_bytes(*k);
            let mut found = Vec::with_capacity(*rows);
            // Tables already built from a scan (a table filled before these rows): the rows are
            // packed against the bases the tables hold, and must give the escapes they hold, so
            // the three buffers describe one matrix even if the checkpoint's bytes changed between
            // the two reads without tripping the file check.
            let scanned = pass.scanned_rows(tensor, *first, *rows)?;
            bf12_rows(ck, tensor, *k, *first..first + rows, pass, |row, w| {
                let base = scanned.as_ref().map_or_else(|| crate::bf12::window_base(w), |s| s[row - first].0);
                crate::bf12::pack_row_in(*layout, w, base, &mut out[(row - first) * rb..(row - first + 1) * rb]);
                let mut escapes = vec![];
                crate::bf12::row_escapes(w, base, &mut escapes);
                if let Some(s) = &scanned {
                    ensure!(crate::bf12::window_base(w) == base && escapes == s[row - first].1,
                        "{tensor}: row {row} differs from the scan its tables were built from; the checkpoint changed during the load");
                }
                // A row over the limit, or a matrix over its table, fails here, before more is kept.
                crate::bf12::check_row(tensor, row, escapes.len())?;
                pass.count(tensor, escapes.len(), ck.tensors[tensor].shape[0], *k)?;
                found.push((base, escapes));
                Ok(())
            })?;
            pass.record(tensor, *first, found)
        }
        Piece::Bf12Table { tensor, n, k } => {
            ensure!(off == 0, "a row table is produced whole");
            write_u32s(&pass.tables(ck, tensor, *n, *k)?.0, out)
        }
        Piece::Bf12Escapes { tensor, n, k } => {
            ensure!(off == 0, "an escape table is produced whole");
            write_u32s(&pass.tables(ck, tensor, *n, *k)?.1, out)
        }
        Piece::Nvfp4Tiles { tensor, n, k, first, tiles } => {
            ensure!(off == 0, "a packed piece is produced whole");
            pack_fp4_tiles(&pass.nvfp4(ck, tensor, *n, *k)?.codes, *n, *k, *first..first + tiles, out)
        }
        Piece::Nvfp4Scales { tensor, n, k, first, tiles } => {
            ensure!(off == 0, "a scale piece is produced whole");
            scales_s0e5m3_tiles(&pass.nvfp4(ck, tensor, *n, *k)?.scales, *n, *k, *first..first + tiles, out)
        }
        Piece::Nvfp4GlobalScale { tensor, n, k } => write_u32s(&[pass.nvfp4(ck, tensor, *n, *k)?.gscale.to_bits()], out),
    }
}

/// The `n` x `k` BF16 tensor `tensor` quantized to NVFP4 on the host, as `nvfp4_buffers` loads it.
pub fn quantize_nvfp4(ck: &Checkpoint, tensor: &str, n: usize, k: usize) -> Result<Nvfp4Copy> {
    quantize_in(ck, tensor, n, k, &Bf12Pass::default())
}

/// `quantize_nvfp4` on the fill threads within `pass`. The matrix is read twice: the global scale
/// comes from the largest magnitude of the whole matrix, before any code can be written.
fn quantize_in(ck: &Checkpoint, tensor: &str, n: usize, k: usize, pass: &Bf12Pass) -> Result<Nvfp4Copy> {
    let per = n.div_ceil(4 * FILL_THREADS).max(1);
    let largest = std::sync::Mutex::new(0f32);
    run_parallel((0..n).step_by(per).collect(), FILL_THREADS, |first: usize| {
        // BF16 magnitudes order as their bits do.
        let mut most = 0u16;
        bf12_rows(ck, tensor, k, first..(first + per).min(n), pass, |row, w| {
            let m = w.iter().fold(0, |m, &v| m.max(v & 0x7fff));
            ensure!(m < 0x7f80, "{tensor}: row {row} holds a value that is not finite, so it has no 4-bit copy");
            most = most.max(m);
            Ok(())
        })?;
        let mut l = largest.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?;
        *l = l.max(f32::from_bits(u32::from(most) << 16));
        Ok(())
    }, |_| true)?;
    let amax = largest.into_inner().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?;
    let g = crate::fp4::weight_global_scale(amax);
    ensure!(g.is_finite() && (1.0 / g).is_normal(), "{tensor}: its largest magnitude {amax:e} gives no usable NVFP4 global scale");
    let (mut codes, mut scales) = (vec![0u8; n * k / 2], vec![0u8; n * k / 16]);
    let shares: Vec<_> = codes.chunks_mut(per * k / 2).zip(scales.chunks_mut(per * k / 16)).enumerate().collect();
    run_parallel(shares, FILL_THREADS, |(share, (codes, scales)): (usize, (&mut [u8], &mut [u8]))| {
        let first = share * per;
        bf12_rows(ck, tensor, k, first..(first + per).min(n), pass, |row, w| {
            // The two reads must see one matrix: a value above the first read's largest would saturate.
            ensure!(w.iter().all(|&v| f32::from_bits(u32::from(v & 0x7fff) << 16) <= amax), "{tensor}: row {row} changed during the load");
            let r = row - first;
            crate::fp4::quantize_weight_rows(w, k, g, &mut codes[r * k / 2..(r + 1) * k / 2], &mut scales[r * k / 16..(r + 1) * k / 16]);
            Ok(())
        })
    }, |_| true)?;
    Ok(Nvfp4Copy { codes, scales, gscale: 1.0 / g })
}

fn write_u32s(words: &[u32], out: &mut [u8]) -> Result<()> {
    ensure!(out.len() == 4 * words.len(), "{} words for {} bytes", words.len(), out.len());
    for (o, w) in out.chunks_exact_mut(4).zip(words) {
        o.copy_from_slice(&w.to_le_bytes());
    }
    Ok(())
}

/// Checkpoint bytes one thread reads at a time while packing or scanning a 12-bit matrix.
const BF12_READ_BYTES: usize = 256 << 10;

/// Calls `each(row, weights)` for rows `rows` of BF16 tensor `tensor` (`k` wide), in order, reading
/// the checkpoint `BF12_READ_BYTES` at a time.
fn bf12_rows(ck: &Checkpoint, tensor: &str, k: usize, rows: std::ops::Range<usize>, pass: &Bf12Pass, mut each: impl FnMut(usize, &[u16]) -> Result<()>) -> Result<()> {
    let t = &ck.tensors[tensor];
    let batch = (BF12_READ_BYTES / (2 * k)).max(1);
    let mut bytes = vec![0u8; batch.min(rows.len()) * 2 * k];
    let mut w = vec![0u16; k];
    let mut row = rows.start;
    while row < rows.end {
        let n = batch.min(rows.end - row);
        ck.read_range(t, (row * 2 * k) as u64, &mut bytes[..n * 2 * k])?;
        pass.source_bytes.fetch_add((n * 2 * k) as u64, std::sync::atomic::Ordering::Relaxed);
        for r in bytes[..n * 2 * k].chunks_exact(2 * k) {
            for (v, b) in w.iter_mut().zip(r.as_chunks::<2>().0) {
                *v = u16::from_le_bytes(*b);
            }
            each(row, &w)?;
            row += 1;
        }
    }
    Ok(())
}

/// Every row's base and escapes of BF16 tensor `tensor`, in row order: one scan of the checkpoint
/// on the fill threads, each taking a share of the rows.
fn bf12_scan(ck: &Checkpoint, tensor: &str, n: usize, k: usize, pass: &Bf12Pass) -> Result<Vec<(u8, Vec<u32>)>> {
    let per = n.div_ceil(4 * FILL_THREADS).max(1);
    let found = std::sync::Mutex::new(vec![vec![]; n.div_ceil(per)]);
    // The scan's own count of escapes, so it stops at the first one past the table.
    let total = std::sync::atomic::AtomicUsize::new(0);
    run_parallel((0..n).step_by(per).enumerate().collect(), FILL_THREADS, |(share, first): (usize, usize)| {
        let mut rows = Vec::with_capacity(per);
        bf12_rows(ck, tensor, k, first..(first + per).min(n), pass, |_, w| {
            let base = crate::bf12::window_base(w);
            let mut escapes = vec![];
            crate::bf12::row_escapes(w, base, &mut escapes);
            crate::bf12::check_row(tensor, first + rows.len(), escapes.len())?;
            let so_far = total.fetch_add(escapes.len(), std::sync::atomic::Ordering::Relaxed) + escapes.len();
            crate::bf12::check_total(tensor, so_far, n, k, true)?;
            rows.push((base, escapes));
            Ok(())
        })?;
        found.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?[share] = rows;
        Ok(())
    }, |_| true)?;
    // Into a vector of its final size: collecting the shares would grow it by doubling.
    let mut rows = Vec::with_capacity(n);
    for share in found.into_inner().map_err(|_| anyhow::anyhow!("a fill thread panicked"))? {
        rows.extend(share);
    }
    Ok(rows)
}

/// The parts' bytes back to back: their rows stacked in order, in one allocation of exactly their
/// length (what `host_scratch_bytes` counts per piece).
fn stacked(ck: &Checkpoint, parts: &[String]) -> Result<Vec<u8>> {
    let total = parts.iter().map(|p| ck.tensors[p].len()).sum::<u64>();
    let mut out = vec![0u8; usize::try_from(total)?];
    let mut at = 0;
    for p in parts {
        let t = &ck.tensors[p];
        let n = usize::try_from(t.len())?;
        ck.read_range(t, 0, &mut out[at..at + n])?;
        at += n;
    }
    Ok(out)
}

/// GPU memory as the loader sees it: allocations it fills and reads back. `device_weights`
/// implements it with CUDA; tests implement it with host vectors.
pub trait Device {
    type Buf;
    fn alloc(&mut self, bytes: usize) -> Result<Self::Buf>;
    /// Copies `src` to `buf` at `off`. `src` may be reused as soon as this returns.
    fn write(&mut self, buf: &mut Self::Buf, off: usize, src: &[u8]) -> Result<()>;
    /// Copies `dst.len()` bytes of `buf` at `off` into `dst`, complete when this returns.
    fn read(&mut self, buf: &Self::Buf, off: usize, dst: &mut [u8]) -> Result<()>;
}

/// Threads producing pieces in parallel (pread and repack); reading and repacking 68 GB of experts
/// on one thread would dominate the load.
pub const FILL_THREADS: usize = 16;

/// Allocates and fills every buffer of `plan`, staging at most `staging` bytes on the host at a time.
/// Fails before allocating anything when `staging` is zero or smaller than a packed or scale piece
/// (see `LoadPlan::staging_bytes`).
pub fn load<D: Device>(dev: &mut D, ck: &Checkpoint, plan: &LoadPlan, staging: usize) -> Result<Vec<D::Buf>> {
    load_prefetching(dev, ck, plan, staging, PREFETCH_BYTES)
}

/// `load` asking the kernel to read the checkpoint `prefetch` bytes ahead of the copy.
pub fn load_prefetching<D: Device>(dev: &mut D, ck: &Checkpoint, plan: &LoadPlan, staging: usize, prefetch: u64) -> Result<Vec<D::Buf>> {
    load_in(dev, ck, plan, staging, prefetch, &mut Bf12Pass::default())
}

/// `load_prefetching` within `pass`, which afterwards says how many checkpoint bytes the 12-bit
/// matrices were packed from. The pass is borrowed exclusively for the whole load and emptied
/// first, so two loads can never mix one checkpoint's packed rows with another's tables.
pub fn load_in<D: Device>(dev: &mut D, ck: &Checkpoint, plan: &LoadPlan, staging: usize, prefetch: u64, pass: &mut Bf12Pass) -> Result<Vec<D::Buf>> {
    *pass = Bf12Pass::default();
    let pass = &*pass;
    ensure!(staging > 0, "the staging buffer must hold at least one byte");
    let need = plan.staging_bytes(ck, 0);
    ensure!(need <= staging as u64, "a packed or scale piece of {need} bytes does not fit the {staging}-byte staging buffer (pieces of that kind are produced whole)");
    let mut stage = vec![0u8; staging];
    let mut ahead = Ahead::new(ck, prefetch, plan.buffers.iter().flat_map(|b| &b.pieces).flat_map(|p| sources(ck, p, false)));
    let copied = copy_all(dev, ck, plan, &mut stage, &mut ahead, pass);
    // `fill_buffer` drops what it copied as it goes, except folios a tensor's edge cuts through;
    // this drops those, and after a failure whatever was read or read ahead.
    ck.release_all();
    copied
}

fn copy_all<D: Device>(dev: &mut D, ck: &Checkpoint, plan: &LoadPlan, stage: &mut [u8], ahead: &mut Ahead, pass: &Bf12Pass) -> Result<Vec<D::Buf>> {
    let mut out = Vec::with_capacity(plan.buffers.len());
    for b in &plan.buffers {
        let mut dst = dev.alloc(usize::try_from(b.bytes)?).with_context(|| format!("allocating {} ({} bytes)", b.name, b.bytes))?;
        fill_buffer(dev, ck, b, &mut dst, stage, ahead, pass).with_context(|| format!("copying {}", b.name))?;
        out.push(dst);
    }
    Ok(out)
}

fn fill_buffer<D: Device>(dev: &mut D, ck: &Checkpoint, b: &Buffer, dst: &mut D::Buf, stage: &mut [u8], ahead: &mut Ahead, pass: &Bf12Pass) -> Result<()> {
    let mut i = 0;
    while i < b.pieces.len() {
        let len = b.pieces[i].len(ck) as usize;
        if len > stage.len() {
            // A tensor larger than the staging buffer goes in parts.
            let Piece::Tensor(_) = &b.pieces[i] else { bail!("piece {i} of {} ({len} bytes) does not fit the {}-byte staging buffer", b.name, stage.len()) };
            let mut done = 0;
            while done < len {
                let n = (len - done).min(stage.len());
                ahead.advance(n as u64);
                fill_in(ck, &b.pieces[i], done as u64, &mut stage[..n], pass)?;
                dev.write(dst, b.offsets[i] as usize + done, &stage[..n])?;
                done += n;
                // From the tensor's start: a part smaller than a page (or folio) may hold no whole
                // one, and the pages it shares with earlier parts go once all of them are copied.
                if let Piece::Tensor(t) = &b.pieces[i] {
                    ck.release(&ck.tensors[t], 0, done as u64);
                }
            }
            i += 1;
            continue;
        }
        // As many consecutive pieces as fit, produced in parallel into disjoint parts of the stage.
        let start = i;
        let mut used = 0;
        while i < b.pieces.len() && used + b.pieces[i].len(ck) as usize <= stage.len() {
            used += b.pieces[i].len(ck) as usize;
            i += 1;
        }
        let mut slots: Vec<(&Piece, &mut [u8])> = vec![];
        let mut rest = &mut stage[..used];
        for p in &b.pieces[start..i] {
            let (head, tail) = rest.split_at_mut(p.len(ck) as usize);
            slots.push((p, head));
            rest = tail;
        }
        ahead.advance(b.pieces[start..i].iter().flat_map(|p| sources(ck, p, false)).map(|r| r.2).sum());
        fill_parallel(ck, slots, pass)?;
        let mut at = 0;
        for p in &b.pieces[start..i] {
            let len = p.len(ck) as usize;
            if matches!(p, Piece::Scales { .. }) {
                pass.count_scales(&b.name, &stage[at..at + len])?;
            }
            at += len;
        }
        dev.write(dst, b.offsets[start] as usize, &stage[..used])?;
        for p in &b.pieces[start..i] {
            release(ck, p);
        }
    }
    Ok(())
}

/// The checkpoint ranges `piece` is produced from, as `(tensor, offset, length)`: whole tensors,
/// except for a 12-bit matrix. A piece of its rows reads its own rows. Its tables read nothing
/// during a load, where they come from the rows just packed (`Bf12Pass`); in a read-back
/// (`scanning`) the row table stands for the one scan both tables are checked against.
fn sources<'a>(ck: &'a Checkpoint, piece: &'a Piece, scanning: bool) -> Vec<(&'a TensorInfo, u64, u64)> {
    let whole = |t: &String| {
        let t = &ck.tensors[t];
        (t, 0, t.len())
    };
    match piece {
        Piece::Tensor(t) => vec![whole(t)],
        Piece::Bf12Table { tensor, .. } if scanning => vec![whole(tensor)],
        // The first packed piece of a 4-bit copy stands for the read that quantizes it.
        Piece::Nvfp4Tiles { tensor, first: 0, .. } => vec![whole(tensor)],
        Piece::Nvfp4Tiles { .. } | Piece::Nvfp4Scales { .. } | Piece::Nvfp4GlobalScale { .. } => vec![],
        Piece::Bf12Table { .. } | Piece::Bf12Escapes { .. } => vec![],
        Piece::PackedFp4 { parts, .. } | Piece::Scales { parts, .. } => parts.iter().map(whole).collect(),
        Piece::Bf12Rows { tensor, k, first, rows, .. } => vec![(&ck.tensors[tensor], (first * 2 * k) as u64, (rows * 2 * k) as u64)],
    }
}

/// Lets the page cache drop every checkpoint byte `piece` was produced from: the copy reads each
/// once, and on GB10 the cache it would leave competes with the GPU allocations (SHA-1269).
fn release(ck: &Checkpoint, piece: &Piece) {
    for (t, off, len) in sources(ck, piece, false) {
        // A piece of 12-bit rows ends inside a page (or folio) the next piece starts in, and only
        // whole ones can be dropped: release from the tensor's start, as for a tensor copied in
        // parts, so each boundary page goes once the piece after it is written.
        let from = if matches!(piece, Piece::Bf12Rows { .. }) { 0 } else { off };
        ck.release(t, from, off + len - from);
    }
}

/// How far ahead of the copy and the read-back the kernel is asked to read the checkpoint.
pub const PREFETCH_BYTES: u64 = 1 << 30;

/// Keeps the kernel reading the checkpoint up to `window` bytes ahead of a pass over it, in the
/// pass's order. With the checkpoint no longer left in the page cache (SHA-1269) the copy and the
/// read-back find it on disk, and without this they wait on each read in turn.
struct Ahead<'a> {
    /// `(tensor, offset, length)` not yet asked for, in the order the pass reads them, at most
    /// `PREFETCH_CHUNK` each; the first may be what is left of a range asked for in part.
    ranges: Vec<(&'a TensorInfo, u64, u64)>,
    next: usize,
    window: u64,
    /// Bytes asked for so far, and bytes the pass has started reading. `asked` never passes
    /// `used + window`.
    asked: u64,
    used: u64,
    ask: Ask<'a>,
}

/// What `Ahead` does with each range it asks for.
type Ask<'a> = Box<dyn FnMut(&TensorInfo, u64, u64) + 'a>;

/// The largest range one prefetch asks for, so the window advances in steps much smaller than it.
const PREFETCH_CHUNK: u64 = 64 << 20;

impl<'a> Ahead<'a> {
    fn new(ck: &'a Checkpoint, window: u64, ranges: impl Iterator<Item = (&'a TensorInfo, u64, u64)>) -> Self {
        Self::asking(window, ranges, Box::new(move |t, off, len| ck.prefetch(t, off, len)))
    }

    /// `new` calling `ask` for each range instead of advising the kernel.
    fn asking(window: u64, ranges: impl Iterator<Item = (&'a TensorInfo, u64, u64)>, ask: Ask<'a>) -> Self {
        let ranges = ranges
            .flat_map(|(t, off, len)| (0..len.div_ceil(PREFETCH_CHUNK)).map(move |i| (t, off + i * PREFETCH_CHUNK, PREFETCH_CHUNK.min(len - i * PREFETCH_CHUNK))))
            .collect();
        let mut a = Ahead { ranges, next: 0, window, asked: 0, used: 0, ask };
        a.advance(0);
        a
    }

    /// The pass is about to read `bytes` more: ask for what fits in the window past them, cutting
    /// the last range at the window's end (its rest is asked for by a later advance).
    fn advance(&mut self, bytes: u64) {
        self.used += bytes;
        while let Some(&(t, off, len)) = self.ranges.get(self.next) {
            let room = (self.used + self.window).saturating_sub(self.asked);
            if room == 0 {
                break;
            }
            let n = len.min(room);
            (self.ask)(t, off, n);
            self.asked += n;
            if n == len {
                self.next += 1;
            } else {
                self.ranges[self.next] = (t, off + n, len - n);
            }
        }
    }
}

fn fill_parallel(ck: &Checkpoint, slots: Vec<(&Piece, &mut [u8])>, pass: &Bf12Pass) -> Result<()> {
    run_parallel(slots, FILL_THREADS, |(p, out)| fill_in(ck, p, 0, out, pass), |_| true)
}

/// Runs `work` on every item, on the calling thread and up to `threads - 1` helpers drawing from
/// one queue, so at most `threads` items are in progress at once. Helper `i` is started only if
/// `may_spawn(i)`; a helper the OS refuses to start (or `may_spawn` declines) just leaves its
/// share to the threads that did start. Returns the first error, after every thread has stopped.
fn run_parallel<T: Send>(items: Vec<T>, threads: usize, work: impl Fn(T) -> Result<()> + Sync, may_spawn: impl Fn(usize) -> bool) -> Result<()> {
    let helpers = threads.min(items.len()).saturating_sub(1);
    let queue = std::sync::Mutex::new(items.into_iter());
    let failed = std::sync::atomic::AtomicBool::new(false);
    let run = || -> Result<()> {
        loop {
            if failed.load(std::sync::atomic::Ordering::Relaxed) {
                return Ok(());
            }
            let Some(item) = queue.lock().map_err(|_| anyhow::anyhow!("a fill thread panicked"))?.next() else { return Ok(()) };
            if let Err(e) = work(item) {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                return Err(e);
            }
        }
    };
    std::thread::scope(|sc| {
        let mut handles = vec![];
        for i in 1..=helpers {
            if !may_spawn(i) {
                break;
            }
            match std::thread::Builder::new().name(format!("fill-{i}")).spawn_scoped(sc, &run) {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        let mut first = run().err();
        for h in handles {
            let r = h.join().map_err(|_| anyhow::anyhow!("a fill thread panicked")).and_then(|r| r);
            if first.is_none() {
                first = r.err();
            }
        }
        first.map_or(Ok(()), Err)
    })
}

/// Host bytes a load and its read-back of `samples` hold at their peak, besides the copied weights
/// and the gather: the larger of the copy phase (the `staging` buffer plus one stacked checkpoint
/// copy of a packed or scale piece per fill thread) and the read-back phase, each with the row
/// bases and escapes a 12-bit matrix's pass holds (`Bf12Pass`). The read-back phase is the GPU bytes and the
/// checkpoint bytes of the largest sample, plus the unpacked rows for a packed one).
pub fn host_scratch_bytes(plan: &LoadPlan, ck: &Checkpoint, staging: u64, samples: &[(usize, usize, u64, u64)]) -> u64 {
    let largest_built = plan.staging_bytes(ck, 0);
    let copy = staging + FILL_THREADS as u64 * largest_built + bf12_pass_bytes(plan);
    let read_back = samples.iter().map(|&(bi, pi, _, len)| match plan.buffers[bi].pieces[pi] {
        Piece::PackedFp4 { .. } | Piece::Nvfp4Tiles { .. } => 3 * len,
        // The packed rows read back, the rows unpacked from them and the checkpoint's rows (each
        // 4/3 of the packed bytes), and the rows' share of both tables.
        Piece::Bf12Rows { .. } => 4 * len,
        _ => 2 * len,
    }).max().unwrap_or(0);
    copy.max(read_back + bf12_pass_bytes(plan))
}

/// Host bytes `load-weights` reserves besides the copied weights: the largest of its phases, which
/// run one after another and free their buffers before the next starts. `scratch` is the copy and
/// read-back peak (`host_scratch_bytes`); in disk mode the timed gather of `gather_tokens` tokens
/// follows (`PleTable::gather_peak_bytes`). Summing the phases instead would count the scratch
/// while the gather runs, when it is already freed, and still miss the row IDs whenever they
/// outgrow the scratch (codex-review fp:44b41fc11198 on #19).
pub fn hybrid_overhead_bytes(plan: &LoadPlan, scratch: u64, gather_tokens: usize) -> Result<u64> {
    let gather = match plan.mode {
        PleMode::Disk => plan.ple_table.gather_peak_bytes(gather_tokens)?,
        PleMode::Resident => 0,
    };
    Ok(scratch.max(gather))
}

/// Buffers up to this size are read back whole; larger ones by their first and last piece, and a
/// stored tensor among those by its two ends.
pub const VERIFY_WHOLE_BYTES: u64 = 64 << 20;
/// A stored tensor longer than this is read back by its first and last this many bytes.
pub const VERIFY_EDGE_BYTES: u64 = 4 << 20;

/// What `verify` read back and compared.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Verified {
    pub buffers: usize,
    pub pieces: usize,
    pub bytes: u64,
}

/// The ranges `verify` reads back: `(buffer, piece, offset in the piece, length)`. Every byte of
/// a buffer up to `VERIFY_WHOLE_BYTES`; the first and last piece of a larger one (experts 0 and
/// E-1 of a grouped expert buffer), with a long stored tensor there read by its two ends.
pub fn samples(plan: &LoadPlan, ck: &Checkpoint) -> Vec<(usize, usize, u64, u64)> {
    samples_with(plan, ck, VERIFY_WHOLE_BYTES, VERIFY_EDGE_BYTES)
}

/// `samples` with the two thresholds given.
pub fn samples_with(plan: &LoadPlan, ck: &Checkpoint, whole: u64, edge: u64) -> Vec<(usize, usize, u64, u64)> {
    let mut out = vec![];
    for (bi, b) in plan.buffers.iter().enumerate() {
        let sampled = b.bytes > whole;
        let pieces: Vec<usize> = if !sampled || b.pieces.len() == 1 {
            (0..b.pieces.len()).collect()
        } else {
            vec![0, b.pieces.len() - 1]
        };
        for pi in pieces {
            let p = &b.pieces[pi];
            let len = p.len(ck);
            match p {
                Piece::Tensor(_) if sampled && len > 2 * edge => {
                    out.push((bi, pi, 0, edge));
                    out.push((bi, pi, len - edge, edge));
                }
                _ => out.push((bi, pi, 0, len)),
            }
        }
    }
    out
}

/// Reads back the `samples` of every buffer and compares them with the checkpoint: a stored tensor
/// byte for byte; packed weights after unpacking them back to the checkpoint's `[n, k/2]` rows;
/// scales against the S0E5M3 conversion of the checkpoint's scale bytes.
pub fn verify<D: Device>(dev: &mut D, ck: &Checkpoint, plan: &LoadPlan, bufs: &[D::Buf]) -> Result<Verified> {
    verify_samples(dev, ck, plan, bufs, &samples(plan, ck))
}

/// `verify` over the given samples (see `samples_with`).
pub fn verify_samples<D: Device>(dev: &mut D, ck: &Checkpoint, plan: &LoadPlan, bufs: &[D::Buf], samples: &[(usize, usize, u64, u64)]) -> Result<Verified> {
    let compared = compare_samples(dev, ck, plan, bufs, samples);
    // `compare_samples` drops each sample once compared, except folios a sample's edge cuts
    // through; this drops those, and after a mismatch whatever was read or read ahead.
    ck.release_all();
    compared
}

fn compare_samples<D: Device>(dev: &mut D, ck: &Checkpoint, plan: &LoadPlan, bufs: &[D::Buf], samples: &[(usize, usize, u64, u64)]) -> Result<Verified> {
    let mut v = Verified::default();
    let mut last_buffer = None;
    // The checkpoint bytes each sample is compared with: a stored tensor's sampled range, or every
    // part of a packed or scale piece (produced whole).
    let read = |&(bi, pi, off, len): &(usize, usize, u64, u64)| -> Vec<(&TensorInfo, u64, u64)> {
        match &plan.buffers[bi].pieces[pi] {
            Piece::Tensor(t) => vec![(&ck.tensors[t], off, len)],
            p => sources(ck, p, true),
        }
    };
    let mut ahead = Ahead::new(ck, PREFETCH_BYTES, samples.iter().flat_map(read));
    // One scan of a 12-bit matrix checks both of its tables.
    let pass = Bf12Pass::default();
    for sample @ &(bi, pi, off, len) in samples {
        let b = &plan.buffers[bi];
        let p = &b.pieces[pi];
        let ranges = read(sample);
        ahead.advance(ranges.iter().map(|r| r.2).sum());
        // Buffers of exactly this sample's length, freed before the next (`host_scratch_bytes`).
        let mut got = vec![0u8; usize::try_from(len)?];
        dev.read(&bufs[bi], (b.offsets[pi] + off) as usize, &mut got)?;
        let want;
        match p {
            Piece::Tensor(_) | Piece::Scales { .. } | Piece::Bf12Table { .. } | Piece::Bf12Escapes { .. }
            | Piece::Nvfp4Scales { .. } | Piece::Nvfp4GlobalScale { .. } => {
                let mut w = vec![0u8; got.len()];
                fill_in(ck, p, off, &mut w, &pass)?;
                want = w;
            }
            Piece::Bf12Rows { tensor, layout, k, first, rows } => {
                // Unpacked with the row table and the escapes as the GPU holds them, and compared
                // with the checkpoint's rows, so an error in any of the three buffers shows here.
                let mut w = vec![0u8; rows * 2 * k];
                ck.read_range(&ck.tensors[tensor], (first * 2 * k) as u64, &mut w)?;
                want = w;
                got = bf12_read_back(dev, plan, bufs, tensor, *layout, *k, *first, *rows, &got)?;
            }
            Piece::Nvfp4Tiles { tensor, n, k, first, tiles } => {
                // Compared as codes quantized again from the checkpoint, so a packing error shows too.
                let copy = pass.nvfp4(ck, tensor, *n, *k)?;
                let (row, at, len) = (k / 2, first * TILE_K / 2, tiles * TILE_K / 2);
                want = copy.codes.chunks_exact(row).flat_map(|r| &r[at..at + len]).copied().collect();
                let mut unpacked = vec![0u8; got.len()];
                unpack_fp4(&got, *n, tiles * TILE_K, &mut unpacked)?;
                got = unpacked;
            }
            Piece::PackedFp4 { parts, n, k } => {
                // Compared in the checkpoint's own layout, so a repack error shows here too.
                want = stacked(ck, parts)?;
                let mut unpacked = vec![0u8; got.len()];
                unpack_fp4(&got, *n, *k, &mut unpacked)?;
                got = unpacked;
            }
        }
        if let Some(at) = got.iter().zip(&want).position(|(a, b)| a != b) {
            bail!("{} piece {pi} differs from the checkpoint at byte {} of the compared range (GPU {:#04x}, checkpoint {:#04x})", b.name, off + at as u64, got[at], want[at]);
        }
        for (t, off, len) in ranges {
            ck.release(t, off, len);
        }
        v.pieces += 1;
        v.bytes += len;
        if last_buffer != Some(bi) {
            v.buffers += 1;
            last_buffer = Some(bi);
        }
    }
    Ok(v)
}

/// Rows `first .. first + rows` of 12-bit tensor `tensor` as BF16 bytes, unpacked from their
/// packed bytes `packed` (laid out in `layout`) with the row table and escape entries read back from `bufs`.
#[allow(clippy::too_many_arguments)]
fn bf12_read_back<D: Device>(dev: &mut D, plan: &LoadPlan, bufs: &[D::Buf], tensor: &str, layout: crate::bf12::Layout, k: usize, first: usize, rows: usize, packed: &[u8]) -> Result<Vec<u8>> {
    let find = |is: &dyn Fn(&Piece) -> bool| plan.buffers.iter().position(|b| b.pieces.first().is_some_and(is))
        .with_context(|| format!("the load plan has the 12-bit rows of {tensor} without their tables"));
    let table = find(&|p| matches!(p, Piece::Bf12Table { tensor: t, .. } if t == tensor))?;
    let escapes = find(&|p| matches!(p, Piece::Bf12Escapes { tensor: t, .. } if t == tensor))?;
    let words = |dev: &mut D, buf: usize, at: usize, n: usize| -> Result<Vec<u32>> {
        let mut bytes = vec![0u8; 4 * n];
        dev.read(&bufs[buf], 4 * at, &mut bytes)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect())
    };
    let t = words(dev, table, 2 * first, 2 * rows + 2)?;
    let (e0, e1) = (t[0] as usize, t[2 * rows] as usize);
    let slots = usize::try_from(plan.buffers[escapes].bytes / 4)?;
    ensure!(e0 <= e1 && e1 <= slots, "{tensor}: the row table gives rows {first}..{} escapes {e0}..{e1} of a table of {slots}", first + rows);
    let e = words(dev, escapes, e0, e1 - e0)?;
    let rb = crate::bf12::row_bytes(k);
    let mut out = vec![0u8; rows * 2 * k];
    let mut w = vec![0u16; k];
    for (r, (p, o)) in packed.chunks_exact(rb).zip(out.chunks_exact_mut(2 * k)).enumerate() {
        let (a, b) = (t[2 * r] as usize, t[2 * r + 2] as usize);
        ensure!(e0 <= a && a <= b && b <= e1, "{tensor}: row {}'s escapes {a}..{b} are out of order in the row table", first + r);
        crate::bf12::unpack_row_in(layout, p, (t[2 * r + 1] >> 23) as u8, &e[a - e0..b - e0], &mut w).with_context(|| format!("{tensor} row {}", first + r))?;
        for (o, v) in o.chunks_exact_mut(2).zip(&w) {
            o.copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{run_parallel, Ahead, PREFETCH_BYTES, PREFETCH_CHUNK};
    use crate::weights::TensorInfo;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    fn tensor(name: &str, start: u64, len: u64) -> TensorInfo {
        TensorInfo { name: name.into(), shard: 0, dtype: "U8".into(), shape: vec![len as usize], start, end: start + len }
    }

    #[test]
    fn read_ahead_never_asks_past_its_window_and_asks_for_everything() {
        // A first tensor larger than a prefetch chunk, then a 2 GiB one read 1 MiB at a time.
        let ts = [tensor("a", 0, PREFETCH_CHUNK + 3), tensor("b", PREFETCH_CHUNK + 3, 2 << 30), tensor("c", (2 << 30) + PREFETCH_CHUNK + 3, 5)];
        let total: u64 = ts.iter().map(TensorInfo::len).sum();
        for window in [1 << 20, PREFETCH_BYTES] {
            let asked = Cell::new(0u64);
            let mut ahead = Ahead::asking(window, ts.iter().map(|t| (t, 0, t.len())), Box::new(|_, _, n| asked.set(asked.get() + n)));
            assert!(asked.get() <= window, "{window}: {} asked before reading", asked.get());
            let mut used = 0;
            while used < total {
                let n = (total - used).min(1 << 20);
                ahead.advance(n);
                used += n;
                assert!(asked.get() <= used + window, "{window}: {} asked with {used} read", asked.get());
            }
            drop(ahead);
            assert_eq!(asked.get(), total, "{window}: every byte is asked for once");
        }
    }

    #[test]
    fn work_finishes_when_helper_threads_cannot_start() {
        // No helper, one helper then a refusal, and every helper: each item runs exactly once.
        for allowed in [0, 1, 15] {
            let done = Mutex::new(vec![0u32; 200]);
            run_parallel((0..200).collect(), 16, |i: usize| {
                done.lock().unwrap()[i] += 1;
                Ok(())
            }, |h| h <= allowed).unwrap();
            assert!(done.into_inner().unwrap().iter().all(|&n| n == 1), "{allowed} helpers allowed");
        }
    }

    #[test]
    fn at_most_threads_items_run_at_once_and_the_first_error_is_returned() {
        let (now, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        run_parallel((0..64).collect(), 4, |_: usize| {
            peak.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            now.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        }, |_| true).unwrap();
        assert!((1..=4).contains(&peak.load(Ordering::SeqCst)), "peak {}", peak.load(Ordering::SeqCst));
        let err = run_parallel((0..64).collect(), 4, |i: usize| {
            anyhow::ensure!(i != 7, "item {i} failed");
            Ok(())
        }, |_| true).unwrap_err();
        assert_eq!(err.to_string(), "item 7 failed");
    }
}

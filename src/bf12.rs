//! Lossless 12-bit storage of a BF16 matrix (host side, no CUDA): the packer the weight loader
//! runs, and the unpacker its read-back check and the tests use.
//!
//! A BF16 weight is a sign bit, 8 exponent bits and 7 mantissa bits. Inside one row of a trained
//! matrix nearly every exponent falls in a narrow range, so a packed weight keeps its sign and
//! mantissa as one byte and its exponent as a 4-bit code against a per-row base: codes 0 to 14
//! are `exponent - base`, and code 15 is an escape whose exact BF16 bits sit in a side table. The
//! format idea is DGPP's bf12 (github.com/HawkBearPig/dgpp, Apache-2.0); the layout below is
//! sparkforge's own, built so each lane of the decode GEMV reads exactly the elements it owns in
//! the BF16 GEMV (`codegen` `GEMV_BF12`), which keeps the outputs bitwise equal.
//!
//! Three buffers hold an `n` x `k` matrix:
//!
//! - **Packed rows**, `1.5 k` bytes per row. A row is `k / 256` steps; in step `s`, lane `L` of a
//!   warp owns the 8 elements at columns `8 (L + 32 s) ..`. The row holds, in order:
//!   - one 512-byte segment per pair of steps with the sign-and-mantissa bytes: lane `L`'s 16
//!     bytes at offset `16 L` (8 of the first step, then 8 of the second);
//!   - one 512-byte segment per four steps with the exponent codes: lane `L`'s 16 bytes at
//!     `16 L`, 4 per step, element `j` in bits `4 j` of the step's little-endian word. A last
//!     group of two steps takes 256 bytes, 8 per lane.
//! - **Row table**, two little-endian u32 per row, the index of the row's first escape and its
//!   base shifted to the f32 exponent position (`base << 23`), then one closing entry holding
//!   the escape count.
//! - **Escape table**, one little-endian u32 per escape, `(column << 16) | BF16 bits`, rows in
//!   order and columns ascending inside a row. Its size is fixed by the shape (one entry per 512
//!   weights), so a load budget never depends on the data; unused entries are zero.
use anyhow::{ensure, Result};

/// Exponent values a row's codes cover (codes 0 to 14; 15 is the escape).
pub const WINDOW: usize = 15;
/// The escape code.
pub const ESCAPE: u8 = 15;
/// Most escapes one row may hold, which bounds the GEMV's scan of a row's escapes.
pub const ROW_ESCAPES: usize = 64;
/// The escape table holds one entry per this many weights.
pub const WEIGHTS_PER_ESCAPE: usize = 512;
/// Columns one warp covers per step (32 lanes of 8 elements).
pub const STEP: usize = 256;
/// What an error tells the caller to run with instead.
pub const FALLBACK: &str = "--bf16-storage checkpoint";

/// Fails unless a row of `k` weights has the 12-bit layout: a whole number of step pairs, and
/// columns that fit an escape entry's 16 bits.
pub fn check_width(k: usize) -> Result<()> {
    ensure!(k > 0 && k.is_multiple_of(2 * STEP), "12-bit BF16 storage needs K to be a multiple of {}, got {k}", 2 * STEP);
    ensure!(k <= 1 << 16, "12-bit BF16 storage holds a column in 16 bits, so K is at most {}, got {k}", 1 << 16);
    Ok(())
}

/// Bytes of one packed row.
pub fn row_bytes(k: usize) -> usize {
    k + k / 2
}

/// Bytes of the packed rows of an `n` x `k` matrix.
pub fn rows_bytes(n: usize, k: usize) -> u64 {
    n as u64 * row_bytes(k) as u64
}

/// Bytes of the row table: 8 per row and a closing entry.
pub fn table_bytes(n: usize) -> u64 {
    8 * (n as u64 + 1)
}

/// Entries the escape table of an `n` x `k` matrix holds.
pub fn escape_slots(n: usize, k: usize) -> u64 {
    n as u64 * k as u64 / WEIGHTS_PER_ESCAPE as u64
}

/// Bytes of the escape table.
pub fn escape_bytes(n: usize, k: usize) -> u64 {
    4 * escape_slots(n, k)
}

/// Bytes a decode GEMV reads per token: the packed rows and 8 bytes of row table per row.
pub fn decode_bytes(n: usize, k: usize) -> u64 {
    rows_bytes(n, k) + 8 * n as u64
}

/// Bytes the three buffers take in memory.
pub fn resident_bytes(n: usize, k: usize) -> u64 {
    rows_bytes(n, k) + table_bytes(n) + escape_bytes(n, k)
}

fn exponent(v: u16) -> usize {
    ((v >> 7) & 0xff) as usize
}

/// The row's base: the start of the window of [`WINDOW`] consecutive exponent values that holds
/// the most of its weights, the lowest such start on a tie.
pub fn window_base(row: &[u16]) -> u8 {
    let mut hist = [0u32; 256];
    for &v in row {
        hist[exponent(v)] += 1;
    }
    let mut run: u32 = hist[..WINDOW].iter().sum();
    let (mut best, mut base) = (run, 0);
    for b in 1..=256 - WINDOW {
        run = run + hist[b + WINDOW - 1] - hist[b - 1];
        if run > best {
            (best, base) = (run, b);
        }
    }
    base as u8
}

/// Appends `row`'s escapes against `base`, columns ascending.
///
/// # Panics
/// If the row's width has no 12-bit layout (`check_width`): an entry holds its column in 16 bits.
pub fn row_escapes(row: &[u16], base: u8, escapes: &mut Vec<u32>) {
    if let Err(e) = check_width(row.len()) {
        panic!("{e}");
    }
    let base = base as usize;
    for (col, &v) in row.iter().enumerate() {
        if !(base..base + WINDOW).contains(&exponent(v)) {
            escapes.push((col as u32) << 16 | v as u32);
        }
    }
}

/// Byte offsets in a packed row of the 8 sign-and-mantissa bytes and the 4 exponent bytes that
/// lane `lane` owns in step `s`, for a row of `steps` steps.
fn offsets(steps: usize, s: usize, lane: usize) -> (usize, usize) {
    let sm = (s / 2) * 512 + 16 * lane + 8 * (s & 1);
    let (quad, exp0) = (s / 4, (steps / 2) * 512);
    // The last group holds two steps when `steps` is not a multiple of 4: 8 bytes a lane.
    let per_lane = if quad == steps / 4 { 8 } else { 16 };
    (sm, exp0 + quad * 512 + per_lane * lane + 4 * (s & 3))
}

/// Packs `row` against `base` into `out` (`row_bytes(row.len())` bytes). A weight outside the
/// window gets the escape code; its bits are in `row_escapes`.
///
/// # Panics
/// If the row's width has no 12-bit layout (`check_width`) or `out` is not `row_bytes` long.
pub fn pack_row(row: &[u16], base: u8, out: &mut [u8]) {
    let k = row.len();
    if let Err(e) = check_width(k) {
        panic!("{e}");
    }
    assert_eq!(out.len(), row_bytes(k), "a packed row of {k} weights");
    out.fill(0);
    let (steps, base) = (k / STEP, base as usize);
    for s in 0..steps {
        for lane in 0..32 {
            let (sm, ex) = offsets(steps, s, lane);
            let col = 8 * (lane + 32 * s);
            for j in 0..8 {
                let v = row[col + j];
                let e = exponent(v);
                let code = if (base..base + WINDOW).contains(&e) { (e - base) as u8 } else { ESCAPE };
                out[sm + j] = ((v >> 8) & 0x80) as u8 | (v & 0x7f) as u8;
                out[ex + j / 2] |= code << (4 * (j & 1));
            }
        }
    }
}

/// Unpacks one row into `out` (its `k` weights): `packed` is the row's bytes, `base` its base and
/// `escapes` its own escape entries. Fails when the width has no 12-bit layout, an escape code has
/// no entry, or an entry no code.
pub fn unpack_row(packed: &[u8], base: u8, escapes: &[u32], out: &mut [u16]) -> Result<()> {
    let k = out.len();
    check_width(k)?;
    ensure!(packed.len() == row_bytes(k), "a packed row of {k} weights is {} bytes, got {}", row_bytes(k), packed.len());
    let steps = k / STEP;
    let mut used = 0;
    for s in 0..steps {
        for lane in 0..32 {
            let (sm, ex) = offsets(steps, s, lane);
            let col = 8 * (lane + 32 * s);
            for j in 0..8 {
                let (b, code) = (packed[sm + j] as u16, (packed[ex + j / 2] >> (4 * (j & 1))) & 15);
                out[col + j] = if code == ESCAPE {
                    let entry = escapes.iter().find(|&&e| (e >> 16) as usize == col + j);
                    used += 1;
                    *entry.ok_or_else(|| anyhow::anyhow!("column {} has the escape code but no escape entry", col + j))? as u16
                } else {
                    (b & 0x80) << 8 | (base as u16 + code as u16) << 7 | (b & 0x7f)
                };
            }
        }
    }
    ensure!(used == escapes.len(), "the row has {} escape entries but {used} escape codes", escapes.len());
    Ok(())
}

/// Fails when a row holds more escapes than [`ROW_ESCAPES`], naming the tensor, the row and what
/// to run with instead.
pub fn check_row(tensor: &str, row: usize, escapes: usize) -> Result<()> {
    ensure!(escapes <= ROW_ESCAPES,
        "{tensor}: row {row} has {escapes} weights outside its window of {WINDOW} exponents, above the limit of {ROW_ESCAPES} a row for 12-bit BF16 storage; run with {FALLBACK}");
    Ok(())
}

/// Fails when a matrix holds more escapes than its table, naming the tensor, the count and what to
/// run with instead. `at_least` says the count stopped at the first escape past the table.
pub fn check_total(tensor: &str, escapes: usize, n: usize, k: usize, at_least: bool) -> Result<()> {
    let slots = escape_slots(n, k);
    ensure!(escapes as u64 <= slots,
        "{tensor}: {}{escapes} weights fall outside their rows' exponent windows, above the {slots} the 12-bit escape table holds (one per {WEIGHTS_PER_ESCAPE} weights); run with {FALLBACK}",
        if at_least { "at least " } else { "" });
    Ok(())
}

/// The row table and the escape table of an `n` x `k` matrix from each row's base and escapes, in
/// row order. Fails, naming `tensor`, when a row is over [`ROW_ESCAPES`] or the matrix holds more
/// escapes than its table.
pub fn tables<E: AsRef<[u32]>>(tensor: &str, n: usize, k: usize, rows: impl IntoIterator<Item = (u8, E)>) -> Result<(Vec<u32>, Vec<u32>)> {
    let slots = usize::try_from(escape_slots(n, k))?;
    let mut table = Vec::with_capacity(2 * (n + 1));
    let mut escapes = Vec::with_capacity(slots);
    let mut count = 0;
    // Entries past the table's size are counted, not kept, so an over-full matrix costs no
    // more memory than one that fits.
    let mut total = 0usize;
    for (row, (base, esc)) in rows.into_iter().enumerate() {
        let esc = esc.as_ref();
        check_row(tensor, row, esc.len())?;
        table.extend([total as u32, (base as u32) << 23]);
        escapes.extend(&esc[..esc.len().min(slots - escapes.len())]);
        total += esc.len();
        count += 1;
    }
    ensure!(count == n, "{tensor}: {count} rows were packed, of {n}");
    check_total(tensor, total, n, k, false)?;
    table.extend([total as u32, 0]);
    escapes.resize(slots, 0);
    Ok((table, escapes))
}

/// The row whose base `verify` moves by one to check that a wrong base is caught: the middle row,
/// or the last one when the middle row is the one [`plant_escapes`] filled with large escapes,
/// whose sum those escapes dominate (a doubled remainder could round away).
pub fn probe_row(n: usize, planted: &Planted) -> usize {
    if planted.limit_row == Some(n / 2) { n - 1 } else { n / 2 }
}

/// What [`plant_escapes`] planted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Planted {
    /// The row filled to `limit` escapes, if the matrix has room for one.
    pub limit_row: Option<usize>,
    /// Escapes in that row: [`ROW_ESCAPES`] when the escape table has room, else what is left of it.
    pub limit: usize,
    /// Whether every weight was first moved into one exponent window (a small matrix).
    pub windowed: bool,
}

/// Escape slots below which [`plant_escapes`] leaves no escapes to chance.
pub const PLANT_EXACT_BELOW: u64 = 4096;

/// Plants the escapes `verify` checks into the row-major `n` x `k` BF16 matrix `w` (random values
/// on entry) without exceeding what the matrix's escape table holds: a zero in the first column
/// of row 0, a subnormal in the last column of the last row, the same two in the other corners,
/// and one row (row 1 of three or more) with [`ROW_ESCAPES`] escapes: zeros and subnormals at the
/// even ones, and at the odd ones (the row's last escape included) normal values of 2^10 to 2^14
/// with distinct mantissas, far above the row's window, so a lookup that returns the wrong entry,
/// or none, changes the row's output. A matrix whose table holds fewer than [`PLANT_EXACT_BELOW`] entries first has every
/// exponent moved into 120..=126, so the only escapes are the planted ones and their number is
/// known: the corners in the order above while there is room, then the limit row with what is
/// left (fewer than the limit for a very small matrix, none at all when nothing is left).
///
/// # Panics
/// If the matrix has no rows, its width has no 12-bit layout, or `w` is not `n * k` long.
pub fn plant_escapes(w: &mut [u16], n: usize, k: usize) -> Planted {
    const SMALL: [u16; 4] = [0x0000, 0x8000, 0x0001, 0x807f];
    assert!(n > 0 && check_width(k).is_ok(), "a {n} x {k} matrix has no 12-bit form");
    assert_eq!(w.len(), n * k, "a {n} x {k} matrix");
    let slots = escape_slots(n, k);
    let windowed = slots < PLANT_EXACT_BELOW;
    let window = |row: &mut [u16]| {
        for (c, v) in row.iter_mut().enumerate() {
            *v = (*v & 0x807f) | ((120 + (c % 7) as u16) << 7);
        }
    };
    if windowed {
        window(w);
    }
    // With random weights about 3 in 100,000 are escapes already (2% of the table); a small
    // matrix has none, so the budget is exact.
    let mut room = if windowed { usize::try_from(slots).unwrap_or(usize::MAX) } else { usize::MAX };
    let mut corners = vec![(0, 0, SMALL[0]), (n - 1, k - 1, SMALL[3]), (0, k - 1, SMALL[3]), (n - 1, 0, SMALL[0])];
    corners.dedup_by_key(|c| (c.0, c.1));
    let mut seen = std::collections::BTreeSet::new();
    for (row, col, v) in corners {
        if room > 0 && seen.insert((row, col)) {
            w[row * k + col] = v;
            room -= 1;
        }
    }
    let limit = ROW_ESCAPES.min(room);
    let limit_row = (n > 2 && limit > 0).then_some(1);
    if let Some(row) = limit_row {
        window(&mut w[row * k..(row + 1) * k]);
        for i in 0..limit {
            // Odd escapes: sign from i, exponent 137..=140, mantissa i (distinct for each).
            let large = ((i as u16 / 2) % 2) << 15 | (137 + (i as u16 / 4) % 4) << 7 | i as u16;
            w[row * k + i * (k / ROW_ESCAPES) + 1] = if i % 2 == 1 { large } else { SMALL[(i / 2) % 4] };
        }
    }
    Planted { limit_row, limit: if limit_row.is_some() { limit } else { 0 }, windowed }
}

/// An `n` x `k` matrix in the 12-bit form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packed {
    pub n: usize,
    pub k: usize,
    pub rows: Vec<u8>,
    pub table: Vec<u32>,
    pub escapes: Vec<u32>,
}

impl Packed {
    /// Escapes the matrix holds.
    pub fn escape_count(&self) -> usize {
        self.table[2 * self.n] as usize
    }

    /// Row `r`'s base and its escape entries.
    pub fn row(&self, r: usize) -> (u8, &[u32]) {
        let (first, last) = (self.table[2 * r] as usize, self.table[2 * r + 2] as usize);
        ((self.table[2 * r + 1] >> 23) as u8, &self.escapes[first..last])
    }
}

/// Packs the row-major `n` x `k` matrix `w`, rows in parallel. `tensor` names it in errors.
pub fn pack(tensor: &str, w: &[u16], n: usize, k: usize) -> Result<Packed> {
    check_width(k)?;
    ensure!(w.len() == n * k, "{tensor}: {} weights for a {n} x {k} matrix", w.len());
    let rb = row_bytes(k);
    let mut rows = vec![0u8; n * rb];
    let mut found: Vec<(u8, Vec<u32>)> = vec![(0, vec![]); n];
    let per = n.div_ceil(std::thread::available_parallelism().map_or(1, |t| t.get())).max(1);
    std::thread::scope(|sc| {
        for ((out, found), w) in rows.chunks_mut(per * rb).zip(found.chunks_mut(per)).zip(w.chunks(per * k)) {
            sc.spawn(move || {
                for ((out, found), row) in out.chunks_mut(rb).zip(found).zip(w.chunks(k)) {
                    found.0 = window_base(row);
                    pack_row(row, found.0, out);
                    row_escapes(row, found.0, &mut found.1);
                }
            });
        }
    });
    let (table, escapes) = tables(tensor, n, k, found)?;
    Ok(Packed { n, k, rows, table, escapes })
}

/// The row-major BF16 matrix `p` holds.
pub fn unpack(p: &Packed) -> Result<Vec<u16>> {
    check_width(p.k)?;
    let rb = row_bytes(p.k);
    ensure!(p.rows.len() == p.n * rb && p.table.len() == 2 * (p.n + 1), "a packed {} x {} matrix with {} row bytes and {} table words", p.n, p.k, p.rows.len(), p.table.len());
    let mut out = vec![0u16; p.n * p.k];
    for (r, (packed, row)) in p.rows.chunks(rb).zip(out.chunks_mut(p.k)).enumerate() {
        let (first, last) = (p.table[2 * r] as usize, p.table[2 * r + 2] as usize);
        ensure!(first <= last && last <= p.escapes.len(), "row {r}'s escapes {first}..{last} are outside the table's {} entries", p.escapes.len());
        unpack_row(packed, (p.table[2 * r + 1] >> 23) as u8, &p.escapes[first..last], row)?;
    }
    Ok(out)
}

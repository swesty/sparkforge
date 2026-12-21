//! The lossless 12-bit BF16 storage form on the host: every bit pattern survives a round trip, the
//! row's base is its fullest exponent window, and a matrix that does not fit is refused by name.
use sparkforge::bf12::{self, pack, unpack, window_base, ROW_ESCAPES, WINDOW};

fn bits(sign: u16, exponent: u16, mantissa: u16) -> u16 {
    sign << 15 | exponent << 7 | mantissa
}

/// Zero, negative zero, the smallest and largest subnormals, both infinities and three NaNs.
const SPECIALS: [u16; 9] = [0x0000, 0x8000, 0x0001, 0x007f, 0x7f80, 0xff80, 0x7fc0, 0xffff, 0x7f81];

/// `row` followed by `rows` rows with no escapes, so the matrix's escape table (one entry per 512
/// weights) has room for the first row's.
fn padded(row: &[u16], rows: usize) -> Vec<u16> {
    let mut w = row.to_vec();
    w.resize(row.len() * (rows + 1), bits(0, 120, 5));
    w
}

/// Row `r` of the first 243 holds exponents `r .. r + 15` (every exponent value across the rows),
/// every mantissa and both signs, with the specials planted from column `r` on. Rows with no
/// escapes follow, so the escape table has room.
fn every_exponent(k: usize) -> Vec<u16> {
    let n = 256 - WINDOW + 2;
    let mut w = Vec::with_capacity(n * k);
    for r in 0..n {
        let base = r.min(256 - WINDOW) as u16;
        for c in 0..k {
            w.push(bits(((c / 7 + r) % 2) as u16, base + (c % WINDOW) as u16, ((c * 37 + r) % 128) as u16));
        }
        for (i, &v) in SPECIALS.iter().enumerate() {
            w[r * k + (r * 11 + i * 53) % k] = v;
        }
    }
    w.resize(10 * n * k, bits(0, 120, 5));
    w
}

#[test]
fn every_exponent_and_the_special_values_round_trip_at_each_row_layout() {
    // 2 steps (one pair), 4 (one full group), 6 and 10 (full groups and a last group of two).
    for k in [512, 1024, 1536, 2560] {
        let w = every_exponent(k);
        let n = w.len() / k;
        let p = pack("t", &w, n, k).unwrap();
        assert_eq!(p.rows.len() as u64, bf12::rows_bytes(n, k), "K {k}");
        assert_eq!((p.table.len() as u64 * 4, p.escapes.len() as u64 * 4), (bf12::table_bytes(n), bf12::escape_bytes(n, k)), "K {k}");
        assert!(p.escape_count() > 0, "K {k}: the specials outside a row's window are escapes");
        assert!(unpack(&p).unwrap() == w, "K {k}: unpacked bits differ");
    }
}

#[test]
fn a_row_of_nothing_but_specials_round_trips() {
    // Zeros and subnormals share exponent 0, infinities and NaNs exponent 255: each row has a
    // window that holds all of it.
    let k = 512;
    let low: Vec<u16> = (0..k).map(|c| [0x0000, 0x8000, 0x0001, 0x807f][c % 4]).collect();
    let high: Vec<u16> = (0..k).map(|c| [0x7f80, 0xff80, 0x7fc0, 0xffff][c % 4]).collect();
    let w = [low, high].concat();
    let p = pack("t", &w, 2, k).unwrap();
    assert_eq!(p.escape_count(), 0);
    assert_eq!((p.row(0).0, p.row(1).0), (0, (256 - WINDOW) as u8));
    assert!(unpack(&p).unwrap() == w);
}

#[test]
fn the_base_starts_the_window_that_holds_the_most_weights() {
    let k = 512;
    // 400 weights at exponents 100..115, 60 at 90, 52 at 120: the fullest window starts at 100.
    let mut row: Vec<u16> = (0..400).map(|c| bits(0, 100 + (c % 15) as u16, 1)).collect();
    row.extend(std::iter::repeat_n(bits(0, 90, 1), 60));
    row.extend(std::iter::repeat_n(bits(1, 120, 1), 52));
    assert_eq!(window_base(&row), 100);
    let p = pack("t", &padded(&row, 200), 201, k).unwrap_err().to_string();
    assert!(p.contains("row 0 has 112 weights"), "{p}");
    // With the weights at 120 moved to 114, only the 60 at 90 are outside it, and they are the escapes.
    row[460..].fill(bits(1, 114, 1));
    let p = pack("t", &padded(&row, 200), 201, k).unwrap();
    assert_eq!(p.row(0).0, 100);
    assert_eq!(p.row(0).1.iter().map(|e| e >> 16).collect::<Vec<_>>(), (400..460).collect::<Vec<u32>>());
    assert!(p.row(0).1.iter().all(|e| *e as u16 == bits(0, 90, 1)));
    // A tie goes to the lowest start: a window ending at the lowest occupied exponent and one
    // starting there hold the same weights.
    assert_eq!(window_base(&vec![bits(0, 50, 0); k]), 50 - (WINDOW as u8 - 1));
}

#[test]
fn a_row_at_the_escape_limit_packs_and_one_over_is_refused_by_name() {
    let (n, k) = (100, 512);
    let row = |escapes: usize| -> Vec<u16> { (0..k).map(|c| if c < escapes { 0 } else { bits(0, 120, 5) }).collect() };
    let mut w: Vec<u16> = (0..n).flat_map(|_| row(0)).collect();
    w[3 * k..4 * k].copy_from_slice(&row(ROW_ESCAPES));
    let p = pack("lm_head.weight", &w, n, k).unwrap();
    assert_eq!((p.escape_count(), p.row(3).1.len()), (ROW_ESCAPES, ROW_ESCAPES));
    assert!(unpack(&p).unwrap() == w);
    w[3 * k..4 * k].copy_from_slice(&row(ROW_ESCAPES + 1));
    let e = pack("lm_head.weight", &w, n, k).unwrap_err().to_string();
    assert!(e.contains("lm_head.weight: row 3 has 65 weights") && e.contains("limit of 64") && e.contains("--bf16-storage checkpoint"), "{e}");
}

#[test]
fn more_escapes_than_the_table_holds_are_refused_by_name() {
    // 4 rows of 512 weights: 4 table entries. Two rows of 3 escapes are over it, each under the row limit.
    let (n, k) = (4, 512);
    assert_eq!(bf12::escape_slots(n, k), 4);
    let mut w = vec![bits(0, 120, 5); n * k];
    w[..2].fill(0);
    w[k..k + 2].fill(0);
    assert_eq!(pack("head", &w, n, k).unwrap().escape_count(), 4);
    w[2 * k] = 0;
    let e = pack("head", &w, n, k).unwrap_err().to_string();
    assert!(e.contains("head: 5 weights") && e.contains("above the 4 the 12-bit escape table holds") && e.contains("--bf16-storage checkpoint"), "{e}");
}

#[test]
fn a_width_the_layout_cannot_hold_is_refused() {
    for k in [0, 64, 256, 768, 2560 + 256] {
        assert!(bf12::check_width(k).is_err(), "K {k}");
    }
    assert!(bf12::check_width(65536).is_ok() && bf12::check_width(65536 + 512).is_err());
    assert!(pack("t", &[0; 256], 1, 256).unwrap_err().to_string().contains("multiple of 512"));
}

#[test]
fn an_escape_code_without_its_entry_fails_to_unpack() {
    let k = 512;
    let mut w = vec![bits(0, 120, 5); k];
    w[7] = 0;
    let mut p = pack("t", &w, 1, k).unwrap();
    assert_eq!(p.escape_count(), 1);
    assert!(unpack(&p).unwrap() == w);
    p.escapes[0] = 8 << 16;
    assert!(unpack(&p).unwrap_err().to_string().contains("column 7 has the escape code but no escape entry"));
}

#[test]
fn the_flash_next_head_packs_to_its_planned_bytes() {
    let (n, k) = (248_320, 2560);
    assert_eq!(bf12::decode_bytes(n, k), 955_535_360);
    assert_eq!(bf12::resident_bytes(n, k), 248_320 * 3840 + 8 * 248_321 + 4 * 1_241_600);
}

/// Random BF16 bits in [-1, 1), as `verify` draws its weights.
fn random(len: usize, seed: u64) -> Vec<u16> {
    let mut x = seed | 1;
    (0..len).map(|_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0).to_bits() >> 16) as u16
    }).collect()
}

#[test]
fn planted_escapes_fit_every_matrix_the_format_holds() {
    use sparkforge::bf12::{escape_slots, plant_escapes};
    // (rows, columns, escapes expected in the limit row, corners planted)
    for (n, k, limit, corners) in [
        (1, 512, 0, 1),        // one slot: the zero in the first column
        (2, 512, 0, 2),        // two slots: that and the subnormal in the last column of the last row
        (3, 512, 0, 3),        // no room left for a limit row
        (32, 512, 28, 4),      // 32 slots: four corners and 28 in row 1
        (68, 512, 64, 4),      // exactly room for the limit
        (3, 2560, 11, 4),      // 15 slots at the Flash Next width
        (4095, 512, 64, 4),    // the largest table that is planted exactly
    ] {
        let mut w = random(n * k, 0x5eed + n as u64);
        let planted = plant_escapes(&mut w, n, k);
        assert!(planted.windowed, "{n} x {k}");
        let p = pack("verify", &w, n, k).unwrap_or_else(|e| panic!("{n} x {k}: {e:#}"));
        assert_eq!((planted.limit, planted.limit_row), (limit, (limit > 0).then_some(1)), "{n} x {k}");
        assert_eq!(p.escape_count(), corners + limit, "{n} x {k}: only the planted weights are escapes");
        assert!(p.escape_count() as u64 <= escape_slots(n, k));
        if limit > 0 {
            assert_eq!(p.row(1).1.len(), limit, "{n} x {k}");
        }
        assert_eq!(p.row(0).1.first().copied(), Some(0), "{n} x {k}: a zero in the first column");
        if corners >= 2 {
            assert_eq!(p.row(n - 1).1.last().copied(), Some(((k - 1) as u32) << 16 | 0x807f), "{n} x {k}: a subnormal in the last column");
        }
        assert!(unpack(&p).unwrap() == w);
    }
    // A matrix with a large table keeps its random weights (some escape on their own) and gets
    // the full limit row.
    let (n, k) = (4096, 1024);
    let mut w = random(n * k, 7);
    let before = w.clone();
    let planted = plant_escapes(&mut w, n, k);
    assert_eq!((planted.windowed, planted.limit_row, planted.limit), (false, Some(1), ROW_ESCAPES));
    assert!(w[2 * k..(n - 1) * k] == before[2 * k..(n - 1) * k]);
    let p = pack("verify", &w, n, k).unwrap();
    assert_eq!(p.row(1).1.len(), ROW_ESCAPES);
    assert!(p.escape_count() > ROW_ESCAPES + 4 && (p.escape_count() as u64) < escape_slots(n, k) / 4);
}

#[test]
fn the_limit_rows_last_escape_is_a_large_normal_value_with_its_own_bits() {
    use sparkforge::bf12::plant_escapes;
    for (n, k) in [(68, 512), (4096, 1024), (300, 2560)] {
        let mut w = random(n * k, 11);
        plant_escapes(&mut w, n, k);
        let p = pack("verify", &w, n, k).unwrap();
        let (base, escapes) = p.row(1);
        assert_eq!(escapes.len(), ROW_ESCAPES, "{n} x {k}");
        // Half are zeros or subnormals, half normal values of 2^10 to 2^14, each with its own bits.
        let large: Vec<u16> = escapes.iter().map(|e| *e as u16).filter(|v| (v >> 7) & 0xff >= 137).collect();
        assert_eq!(large.len(), ROW_ESCAPES / 2, "{n} x {k}");
        assert!(large.iter().all(|v| (137..=140).contains(&((v >> 7) & 0xff))) && large.iter().collect::<std::collections::BTreeSet<_>>().len() == large.len());
        assert!((escapes[ROW_ESCAPES - 1] as u16 >> 7) & 0xff >= 137, "{n} x {k}: the last escape of the row is one of them");
        assert!(base as usize + WINDOW <= 137, "{n} x {k}: far above the row's window");
    }
}

#[test]
fn a_row_width_with_no_layout_cannot_round_trip_with_a_weight_missing() {
    let mut out = vec![0u16; 513];
    let e = bf12::unpack_row(&[0u8; 769], 120, &[], &mut out).unwrap_err().to_string();
    assert!(e.contains("multiple of 512, got 513"), "{e}");
    let packing = std::panic::catch_unwind(|| bf12::pack_row(&[0x3f80; 513], 120, &mut [0u8; 769]));
    assert!(packing.is_err(), "pack_row accepted 513 columns");
}

#[test]
fn all_65536_bit_patterns_round_trip() {
    // One row per exponent value: both signs and all 128 mantissas, so no row has an escape.
    for k in [512, 2560] {
        let w: Vec<u16> = (0..256u16).flat_map(|e| (0..k as u16).map(move |c| bits((c >> 7) & 1, e, c & 127))).collect();
        let seen: std::collections::BTreeSet<u16> = w.iter().copied().collect();
        assert_eq!(seen.len(), 65536, "K {k}: every pattern is in the matrix");
        let p = pack("t", &w, 256, k).unwrap();
        assert_eq!(p.escape_count(), 0);
        assert!(unpack(&p).unwrap() == w, "K {k}");
    }
}

#[test]
fn the_wrong_base_probe_avoids_the_row_with_large_escapes() {
    use sparkforge::bf12::{plant_escapes, probe_row};
    // Three rows: the middle row is the planted one, so the probe moves to the last row.
    for (n, k) in [(3, 1024), (3, 2560), (2, 512), (1, 512), (68, 512), (4096, 1024)] {
        let mut w = random(n * k, 3);
        let planted = plant_escapes(&mut w, n, k);
        let probe = probe_row(n, &planted);
        assert!(probe < n && Some(probe) != planted.limit_row, "{n} x {k}: probe {probe}");
        // No escape in the probe row is a normal value: its sum is its ordinary weights'.
        let p = pack("verify", &w, n, k).unwrap();
        assert!(p.row(probe).1.iter().all(|e| (e >> 7) & 0xff < 127 || !planted.windowed), "{n} x {k}");
    }
    let mut w = random(3 * 1024, 3);
    assert_eq!(probe_row(3, &plant_escapes(&mut w, 3, 1024)), 2);
}

// The by-thread layout (the HyperConnection down kernel's): thread t of K / 32 owns the chunks t,
// t + K/32, t + 2K/32 and t + 3K/32.
use sparkforge::bf12::{pack_in, Layout};

/// Every exponent and the specials, as [`every_exponent`], padded with escape-free rows until the
/// escape table holds every row's escapes at any width.
fn every_exponent_padded(k: usize) -> Vec<u16> {
    let mut w = every_exponent(k);
    let rows = (256 - WINDOW + 2) * (SPECIALS.len() + 1) * bf12::WEIGHTS_PER_ESCAPE / k;
    if w.len() < rows * k {
        w.resize(rows * k, bits(0, 120, 5));
    }
    w
}

#[test]
fn every_exponent_and_the_special_values_round_trip_by_thread() {
    for k in [32, 1024, 10_240] {
        let w = every_exponent_padded(k);
        let n = w.len() / k;
        let p = pack_in(Layout::ByThread, "t", &w, n, k).unwrap();
        assert_eq!(p.rows.len() as u64, bf12::rows_bytes(n, k), "K {k}");
        assert!(p.escape_count() > 0, "K {k}: the specials outside a row's window are escapes");
        assert!(unpack(&p).unwrap() == w, "K {k}: unpacked bits differ");
    }
}

#[test]
fn all_65536_bit_patterns_round_trip_by_thread() {
    for k in [32, 1024, 10_240] {
        // Every row holds one exponent value, so no row has an escape.
        let n = if k < 256 { 256 * 256 / k } else { 256 };
        let w: Vec<u16> = (0..n).flat_map(|r| (0..k).map(move |c| {
            let (e, p) = if k < 256 { (r * k / 256, (r * k) % 256 + c) } else { (r, c) };
            bits(((p >> 7) & 1) as u16, e as u16, (p & 127) as u16)
        })).collect();
        assert_eq!(w.iter().copied().collect::<std::collections::BTreeSet<u16>>().len(), 65536, "K {k}");
        let p = pack_in(Layout::ByThread, "t", &w, n, k).unwrap();
        assert_eq!(p.escape_count(), 0, "K {k}");
        assert!(unpack(&p).unwrap() == w, "K {k}");
    }
}

#[test]
fn one_threads_bytes_are_contiguous_by_thread() {
    let k = 10_240;
    assert_eq!(bf12::row_bytes(k), 15_360);
    // Column c holds exponent 120 + c % 15 and mantissa c % 128, with the sign of c / 128.
    let row: Vec<u16> = (0..k).map(|c| bits(((c / 128) % 2) as u16, 120 + (c % WINDOW) as u16, (c % 128) as u16)).collect();
    let base = window_base(&row);
    let mut out = vec![0u8; bf12::row_bytes(k)];
    bf12::pack_row_in(Layout::ByThread, &row, base, &mut out);
    for t in [0, 1, 17, 319] {
        for c in 0..4 {
            for j in 0..8 {
                let col = 8 * t + 2560 * c + j;
                let v = row[col];
                assert_eq!(out[32 * t + 8 * c + j], ((v >> 8) & 0x80) as u8 | (v & 0x7f) as u8, "thread {t} chunk {c} element {j}");
                let code = (out[k + 16 * t + 4 * c + j / 2] >> (4 * (j & 1))) & 15;
                assert_eq!(code as usize, ((v >> 7) & 0xff) as usize - base as usize, "thread {t} chunk {c} element {j}");
            }
        }
    }
}

#[test]
fn both_layouts_give_the_same_tables() {
    for k in [1024, 10_240] {
        let w = every_exponent_padded(k);
        let n = w.len() / k;
        let (lane, thread) = (pack("t", &w, n, k).unwrap(), pack_in(Layout::ByThread, "t", &w, n, k).unwrap());
        assert_eq!((lane.layout, thread.layout), (Layout::ByLane, Layout::ByThread));
        assert!(lane.table == thread.table && lane.escapes == thread.escapes, "K {k}");
        assert!(lane.rows != thread.rows, "K {k}: the layouts place bytes differently");
    }
}

#[test]
fn rows_packed_by_thread_do_not_read_back_by_lane() {
    for k in [1024, 10_240] {
        let w = every_exponent_padded(k);
        let n = w.len() / k;
        let mut p = pack_in(Layout::ByThread, "t", &w, n, k).unwrap();
        p.layout = Layout::ByLane;
        assert!(unpack(&p).map_or(true, |u| u != w), "K {k}: rows packed by thread read back by lane");
    }
    // At K = 32 there is no by-lane layout at all.
    let w = vec![bits(0, 120, 5); 32 * 16];
    let mut p = pack_in(Layout::ByThread, "t", &w, 16, 32).unwrap();
    p.layout = Layout::ByLane;
    assert!(unpack(&p).unwrap_err().to_string().contains("multiple of 512"));
}

#[test]
fn a_width_with_no_by_thread_layout_is_refused_by_name() {
    for k in [0, 16, 48, 10_240 + 16] {
        let e = Layout::ByThread.check(k).unwrap_err().to_string();
        assert!(e.contains("by thread") && e.contains(&format!("got {k}")), "{e}");
    }
    assert!(Layout::ByThread.check(65536).is_ok() && Layout::ByThread.check(65536 + 32).is_err());
    let e = pack_in(Layout::ByThread, "w", &[0; 48], 1, 48).unwrap_err().to_string();
    assert!(e.contains("multiple of 32, got 48"), "{e}");
    assert!(std::panic::catch_unwind(|| bf12::pack_row_in(Layout::ByThread, &[0x3f80; 48], 120, &mut [0u8; 72])).is_err());
}

#[test]
fn stream_escapes_sit_in_every_streams_first_and_last_columns() {
    use sparkforge::bf12::{escape_slots, plant_stream_escapes};
    // The Flash Next down matrix (320 x 10,240, random weights kept) and injection matrix (4 x
    // 10,240, a table of 80: windowed, so every escape is a planted one).
    for (n, k) in [(320, 10_240), (4, 10_240)] {
        let mut w = random(n * k, 0xd0 + n as u64);
        let planted = plant_stream_escapes(&mut w, n, k, 4);
        let p = pack_in(Layout::ByThread, "verify", &w, n, k).unwrap_or_else(|e| panic!("{n} x {k}: {e:#}"));
        assert!(unpack(&p).unwrap() == w);
        assert_eq!((planted.limit_row, planted.limit), (Some(1), ROW_ESCAPES), "{n} x {k}");
        assert_eq!(p.row(1).1.len(), ROW_ESCAPES, "{n} x {k}");
        let cols = |r: usize| p.row(r).1.iter().map(|e| (e >> 16) as usize).collect::<Vec<_>>();
        for s in 0..4 {
            assert!(cols(0).contains(&(2560 * s)), "{n} x {k}: stream {s}'s first column");
            assert!(cols(n - 1).contains(&(2560 * (s + 1) - 1)), "{n} x {k}: stream {s}'s last column");
        }
        // Stream 0 starts on the zero corner; streams 1 to 3 start on a nonzero normal escape of
        // 2^10, so dropping it changes the row (a zero there would decode the same either way).
        let first = |s: usize| w[2560 * s];
        assert_eq!(first(0), 0x0000, "{n} x {k}");
        for s in 1..4 {
            assert_eq!((first(s) >> 7) & 0xff, 137, "{n} x {k}: stream {s}'s first column is 2^10");
            assert_ne!(first(s) & 0x7f, 0, "{n} x {k}: stream {s}'s escape has its own mantissa");
        }
        assert!(p.escape_count() as u64 <= escape_slots(n, k));
        if planted.windowed {
            // Four corners, six more stream edges, the limit row.
            assert_eq!(p.escape_count(), 4 + 6 + ROW_ESCAPES, "{n} x {k}");
        }
    }
}

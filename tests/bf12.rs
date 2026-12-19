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
fn every_bit_pattern_survives_a_round_trip_at_each_row_layout() {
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

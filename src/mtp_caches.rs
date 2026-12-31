//! How the MTP layer's caches after one prefill compare with those after another from the same target
//! streams (OpenSpec `gpu-verification`, "The MTP prefill in blocks and in groups is checked against one
//! position at a time"). It works on the caches' bytes, so it is tested without a GPU; `verify`'s
//! speculative run reads them from one.

/// The most that any 128 values in a row of a BF16 cache after the blocks may differ from one row at a time's, as a part of
/// their rms or the cache's, whichever is larger. It is the limit of a prompt chunk's first layer
/// (`tests/prefill_chunk.rs`, `MAX_FIRST`), whose inputs are the same to the bit too: only the order
/// of the products' sums differs.
pub const MAX_CACHE: f64 = 0.01;

/// One cache's form: FP8 (E4M3) keys or values, or BF16 index keys, and the values of one position (of
/// one key for the index).
#[derive(Debug, Clone, Copy)]
pub struct Form {
    pub fp8: bool,
    pub row: usize,
}

impl Form {
    fn values(self, bytes: &[u8]) -> Vec<f32> {
        if self.fp8 {
            bytes.iter().map(|&b| crate::mx8::e4m3(b) as f32).collect()
        } else {
            bytes.as_chunks::<2>().0.iter().map(|&b| crate::reference::bf2f(u16::from_le_bytes(b))).collect()
        }
    }

    fn differ(self, got: &[u8], want: &[u8]) -> usize {
        let size = if self.fp8 { 1 } else { 2 };
        got.chunks(size).zip(want.chunks(size)).filter(|(a, b)| a != b).count()
    }
}

/// The rows the MTP prefill of a `prompt`-token prompt writes to the key, value, raw index key and compressed index key
/// caches, each from its row 0: the layer runs at positions 0..prompt - 2, a raw key goes to slot position mod `ring`,
/// and every `ratio` positions complete one compressed key.
pub fn written(prompt: usize, ring: usize, ratio: usize) -> [usize; 4] {
    let positions = prompt.saturating_sub(1);
    [positions, positions, positions.min(ring), positions / ratio.max(1)]
}

/// Whether the cache `got` passes against the reference `want`, both holding `rows` written rows ([`written`]),
/// and the text of its report. `exact` asks for the same bytes (the groups of 8); otherwise 128 BF16 values stay
/// under [`MAX_CACHE`] and an FP8 value within a code step and [`MAX_CACHE`] of the rms (the blocks). The rms is
/// that of the reference's `rows` rows, zeros included.
///
/// Neither cache passes with a written row whose values are all zero, a value that is not finite, or a byte
/// past the rows that is not zero: the arena starts zeroed, and the prefill writes no other row. With no row
/// due that is the whole check.
///
/// The control is the reference one row later: each row in the place of the next (one row alone against
/// the zeros it would leave), judged as `got` is. More than a tenth of it must be over the limit.
pub fn compare(form: Form, rows: usize, got: &[u8], want: &[u8], exact: bool) -> (bool, String) {
    let (size, used) = (if form.fp8 { 1 } else { 2 }, rows * form.row);
    if got.len() != want.len() || form.row == 0 || form.row % 128 != 0 || used * size > want.len() {
        return (false, format!("{} bytes against {}, for {rows} rows of {}", got.len(), want.len(), form.row));
    }
    let stray = [got, want].map(|x| x[used * size..].iter().filter(|&&b| b != 0).count());
    if rows == 0 {
        return (stray == [0, 0], format!("no row is due ({} and {} bytes are written)", stray[0], stray[1]));
    }
    let differ = form.differ(got, want);
    let (a, b) = (form.values(&got[..used * size]), form.values(&want[..used * size]));
    let empty = [&a, &b].map(|v| v.chunks(form.row).filter(|r| r.iter().all(|&x| x == 0.0)).count());
    let finite = a.iter().chain(&b).all(|x| x.is_finite());
    let whole = rms(&b);
    let zeros = vec![0f32; form.row];
    let (moved, beside) = if rows == 1 { (&zeros[..], &b[..]) } else { (&b[..used - form.row], &b[form.row..]) };
    let (near, far) = (form.over(&a, &b, whole), form.over(moved, beside, whole));
    let within = if exact { differ == 0 } else { near.0 == 0 };
    let caught = far.0 * 10 > far.1;
    let apart = apart(&a, &b, whole).into_iter().fold(0.0, f64::max);
    let further = if form.fp8 { format!(", {} by more than a code{}", near.0, nearest(&a, &b, &past_a_code(&a, &b, whole), whole)) } else { String::new() };
    let wrong = if stray == [0, 0] && empty == [0, 0] && finite { String::new() } else {
        format!("; {} and {} bytes past the rows, {} and {} rows of zeros, {}", stray[0], stray[1], empty[0], empty[1], if finite { "all finite" } else { "not all finite" })
    };
    (within && caught && wrong.is_empty(),
        format!("{apart:.5} ({differ} of {} values differ{further}; {rows} rows, moved by one {} of {} over the limit{wrong})", used, far.0, far.1))
}

impl Form {
    /// How many of the parts that the limit applies to are over it, and how many there are: every 128 values of
    /// a BF16 cache, every value of an FP8 one.
    fn over(self, got: &[f32], want: &[f32], whole: f64) -> (usize, usize) {
        if self.fp8 {
            (far_codes(&past_a_code(got, want, whole)).len(), want.len())
        } else {
            let parts = apart(got, want, whole);
            (parts.iter().filter(|&&d| d >= MAX_CACHE).count(), parts.len())
        }
    }
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// The difference of `got` from `want` over each 128 values in a row, as [`MAX_CACHE`] takes it: a part of
/// their rms or of `whole`, the cache's, whichever is larger. A NaN is far from everything.
fn apart(got: &[f32], want: &[f32], whole: f64) -> Vec<f64> {
    got.chunks(128).zip(want.chunks(128)).map(|(a, b)| {
        let differ = (a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
        let d = if differ == 0.0 { 0.0 } else { differ / whole.max(rms(b)) };
        if d.is_nan() { f64::INFINITY } else { d }
    }).collect()
}

/// The distance from the E4M3 value `from` to the next code towards `to`. Codes are an eighth of their power of
/// two apart, and half that just below a power of two; under 2^-6 they are 2^-9 apart.
fn step(from: f32, to: f32) -> f64 {
    let (size, least) = (f64::from(from).abs(), 2f64.powi(-6));
    let power = size.max(least).log2().floor().exp2();
    let inward = f64::from(to) * f64::from(from).signum() < size;
    if inward && size == power && size > least { power / 16.0 } else { power / 8.0 }
}

/// How far each value of an FP8 (E4M3) cache is from `want`'s past one code step, as a part of the
/// cache's rms: at most [`MAX_CACHE`] passes. A BF16 value that differs in its last bit can round to
/// the next code, a step of up to an eighth of the value, which alone puts 128 values past
/// [`MAX_CACHE`].
fn past_a_code(got: &[f32], want: &[f32], whole: f64) -> Vec<f64> {
    let rms = whole.max(f64::MIN_POSITIVE);
    got.iter().zip(want).map(|(&a, &b)| {
        let past = ((f64::from(a) - f64::from(b)).abs() - step(b, a)) / rms;
        // A NaN is far from everything.
        if past.is_nan() { f64::INFINITY } else { past }
    }).collect()
}

/// The indices of `past` ([`past_a_code`]) over the limit.
fn far_codes(past: &[f64]) -> Vec<usize> {
    past.iter().enumerate().filter(|&(_, &x)| x > MAX_CACHE).map(|(i, _)| i).collect()
}

/// The values nearest to the limit or past it, each with the rms of its 128 values as a part of the
/// cache's: chunked prompts differ from run to run, so a pass alone does not show the room left.
fn nearest(got: &[f32], want: &[f32], past: &[f64], whole: f64) -> String {
    let whole = whole.max(f64::MIN_POSITIVE);
    let mut order: Vec<usize> = (0..past.len()).filter(|&i| got[i] != want[i]).collect();
    order.sort_by(|&a, &b| past[b].total_cmp(&past[a]));
    order.iter().take(4).map(|&i| {
        let at = i / 128 * 128;
        format!(" [{i}: {} for {}, {:.4} past a code, its 128 at {:.2}]", got[i], want[i], past[i], rms(&want[at..(at + 128).min(want.len())]) / whole)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEYS: Form = Form { fp8: true, row: 256 };
    const INDEX: Form = Form { fp8: false, row: 128 };
    /// E4M3 1.0; its neighbours are 0x37 (0.9375) and 0x39 (1.125).
    const ONE: u8 = 0x38;

    fn index(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|&v| crate::reference::f2bf(v).to_le_bytes()).collect()
    }

    /// `rows` written rows of +-1.0, no row like the one before it, then `room` empty rows.
    fn keys(rows: usize, room: usize) -> Vec<u8> {
        let mut v: Vec<u8> = (0..rows * KEYS.row).map(|i| if (i * 2_654_435_761 >> 13) & 1 == 0 { ONE } else { ONE | 0x80 }).collect();
        v.resize((rows + room) * KEYS.row, 0);
        v
    }

    #[test]
    fn an_fp8_cache_may_move_by_one_code() {
        let want = [1.0f32, -1.125, 0.5, 2.0, 0.001953125, 0.0];
        let far = |got: &[f32]| far_codes(&past_a_code(got, &want, rms(&want)));
        assert_eq!(far(&want), [0usize; 0]);
        // One code up, down across a power of two, and a small value by less than 1% of the rms.
        assert_eq!(far(&[1.125, -1.0, 0.46875, 1.875, 0.00390625, 0.0]), [0usize; 0]);
        assert_eq!(far(&[1.25, -1.125, 0.5, 2.0, 0.001953125, 0.0]), [0]);
        assert_eq!(far(&[1.0, 1.125, 0.5, f32::NAN, 0.001953125, 0.0]), [1, 3]);
    }

    #[test]
    fn two_codes_below_a_power_of_two_are_too_far() {
        for (code, ok) in [(0x37u8, true), (0x36, false), (0x39, true), (0x3a, false)] {
            let want = keys(40, 0);
            for i in [want.iter().position(|&b| b == ONE).unwrap(), want.iter().position(|&b| b == ONE | 0x80).unwrap()] {
                let mut got = want.clone();
                got[i] = code | want[i] & 0x80;
                assert_eq!(compare(KEYS, 40, &got, &want, false).0, ok, "{code:#x} at {i}");
            }
        }
        // Every code's neighbours are one step away, and the codes past them are not.
        let v = |c: u8| crate::mx8::e4m3(c) as f32;
        for c in 1..0x7e_u8 {
            for (near, next) in [(c - 1, c.checked_sub(2)), (c + 1, Some(c + 2).filter(|&n| n < 0x7f))] {
                for sign in [1.0, -1.0] {
                    let past = |n: u8| f64::from((v(n) - v(c)).abs()) - step(sign * v(c), sign * v(n));
                    assert_eq!(past(near), 0.0, "{c:#x} to {near:#x}");
                    assert!(next.is_none_or(|n| past(n) > 0.0), "{c:#x} to {next:x?}");
                }
            }
        }
    }

    #[test]
    fn the_rows_of_a_prompt() {
        // Keys, values, raw index keys (a ring of 8) and compressed keys (one for every 4 positions).
        for (prompt, rows) in [(0, [0; 4]), (1, [0; 4]), (2, [1, 1, 1, 0]), (4, [3, 3, 3, 0]), (5, [4, 4, 4, 1]), (9, [8, 8, 8, 2]),
            (10, [9, 9, 8, 2]), (40, [39, 39, 8, 9]), (4096, [4095, 4095, 8, 1023])] {
            assert_eq!(written(prompt, 8, 4), rows, "{prompt} tokens");
        }
        // Plain decode's ring is one group.
        assert_eq!(written(4, 4, 4), [3, 3, 3, 0]);
        assert_eq!(written(7, 4, 4), [6, 6, 4, 1]);
    }

    #[test]
    fn the_control_covers_only_the_written_rows() {
        // 39 positions of a 40-token prompt, and room for 1,087 more; then prompts of 2 and 3 tokens.
        for rows in [1, 2, 39] {
            let want = keys(rows, 1_087);
            assert!(compare(KEYS, rows, &want, &want, false).0, "{rows} rows: {}", compare(KEYS, rows, &want, &want, false).1);
            let mut moved = want.clone();
            moved.rotate_right(KEYS.row);
            assert!(!compare(KEYS, rows, &moved, &want, false).0, "{rows} rows moved by one");
        }
        // Rows that are all alike cannot show a move, so they prove nothing.
        for rows in [2, 5, 40] {
            assert!(!compare(KEYS, rows, &vec![ONE; rows * 256], &vec![ONE; rows * 256], false).0, "{rows} rows alike");
        }
        let alike: Vec<u8> = index(&[0.5; 3 * 128]);
        assert!(!compare(INDEX, 3, &alike, &alike, false).0);
    }

    #[test]
    fn rows_that_are_due_must_be_written_by_both() {
        // The same omission in both prefills: nothing written, the first row, a middle row, the last row.
        let empty = vec![0u8; 8 * 256];
        assert!(!compare(INDEX, 8, &empty, &empty, false).0);
        assert!(!compare(INDEX, 8, &empty, &empty, true).0);
        assert!(!compare(KEYS, 8, &empty, &empty, false).0);
        for missing in [0, 3, 38] {
            let mut want = keys(39, 2);
            want[missing * 256..(missing + 1) * 256].fill(0);
            assert!(!compare(KEYS, 39, &want, &want, false).0, "row {missing} of both");
            assert!(!compare(KEYS, 39, &want, &want, true).0, "row {missing} of both, exact");
            assert!(!compare(KEYS, 39, &want, &keys(39, 2), false).0, "row {missing} of the blocks");
        }
        // More rows than the caches hold.
        assert!(!compare(KEYS, 42, &keys(39, 2), &keys(39, 2), false).0);
        assert!(!compare(INDEX, 2, &empty[..256], &empty, false).0);
    }

    #[test]
    fn a_cache_with_no_row_due_must_be_left_alone() {
        // The compressed keys of a prompt of 2 to 4 tokens.
        let empty = vec![0u8; 512];
        for exact in [false, true] {
            assert!(compare(INDEX, 0, &empty, &empty, exact).0);
            assert!(compare(KEYS, 0, &empty, &empty, exact).0);
            let mut got = empty.clone();
            got[257] = 0x3f;
            assert!(!compare(INDEX, 0, &got, &empty, exact).0);
            assert!(!compare(INDEX, 0, &empty, &got, exact).0);
            assert!(!compare(INDEX, 0, &got, &got, exact).0);
        }
    }

    #[test]
    fn nothing_is_written_past_the_rows() {
        for exact in [false, true] {
            let want = keys(39, 3);
            assert!(compare(KEYS, 39, &want, &want, exact).0);
            // One byte two rows on, in the blocks' cache, the reference's, and both.
            let mut got = want.clone();
            got[40 * 256 + 7] = ONE;
            assert!(!compare(KEYS, 39, &got, &want, exact).0);
            assert!(!compare(KEYS, 39, &want, &got, exact).0);
            assert!(!compare(KEYS, 39, &got, &got, exact).0);
            // A negative zero is a byte too.
            let mut got = want.clone();
            got[39 * 256] = 0x80;
            assert!(!compare(KEYS, 39, &got, &got, exact).0);
        }
    }

    #[test]
    fn zeros_in_a_written_row_count_towards_the_rms() {
        // Two values of 128: the row's rms is 0.125, and a sixteenth of one value is 4% of it.
        let mut row = vec![0f32; 128];
        (row[0], row[1]) = (1.0, 1.0);
        let want = index(&row);
        assert!(compare(INDEX, 1, &want, &want, false).0, "{}", compare(INDEX, 1, &want, &want, false).1);
        row[0] = 1.0625;
        assert!(!compare(INDEX, 1, &index(&row), &want, false).0);
        // The same after empty room, and in the last of several rows.
        let room = |v: &[u8]| [v, &[0u8; 1024][..]].concat();
        assert!(!compare(INDEX, 1, &room(&index(&row)), &room(&want), false).0);
        let full: Vec<f32> = (0..3 * 128).map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0).collect();
        let (want, got) = (index(&[&full[..], &[1.0, 1.0][..], &[0.0; 126][..]].concat()), index(&[&full[..], &row[..]].concat()));
        assert!(compare(INDEX, 4, &want, &want, false).0);
        assert!(!compare(INDEX, 4, &got, &want, false).0);
        // FP8: 32 values of 0.25 and 224 zeros have an rms of 0.088, of which two of the smallest codes pass 1%
        // (and would not pass 1% of 0.25).
        let mut want = vec![0u8; 256];
        for (i, b) in want[..32].iter_mut().enumerate() {
            *b = 0x28 | (i as u8 & 1) << 7;
        }
        assert!(compare(KEYS, 1, &want, &want, false).0, "{}", compare(KEYS, 1, &want, &want, false).1);
        let mut got = want.clone();
        got[40] = 0x01;
        assert!(compare(KEYS, 1, &got, &want, false).0);
        got[40] = 0x02;
        assert!(!compare(KEYS, 1, &got, &want, false).0);
    }

    #[test]
    fn a_full_ring_shows_a_slot_out_of_place() {
        // Positions 31..=38 of a 40-token prompt in a ring of 8: every slot is written, and there is no room.
        let want: Vec<u8> = index(&(0..8 * 128).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect::<Vec<_>>());
        assert!(compare(INDEX, 8, &want, &want, false).0);
        let mut got = want.clone();
        got.rotate_right(256);
        assert!(!compare(INDEX, 8, &got, &want, false).0);
        // One slot left from the group before.
        let mut got = want.clone();
        got[3 * 256..4 * 256].copy_from_slice(&index(&[0.25; 128]));
        assert!(!compare(INDEX, 8, &got, &want, false).0);
    }

    #[test]
    fn a_value_that_is_not_finite_fails_in_either_cache() {
        for exact in [false, true] {
            let mut want = keys(4, 1);
            want[300] = 0x7f;
            assert!(!compare(KEYS, 4, &want, &want, exact).0);
            assert!(!compare(KEYS, 4, &keys(4, 1), &want, exact).0);
            for bad in [f32::NAN, f32::INFINITY] {
                let mut v: Vec<f32> = (0..4 * 128).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
                let good = index(&v);
                v[200] = bad;
                assert!(!compare(INDEX, 4, &index(&v), &index(&v), exact).0);
                assert!(!compare(INDEX, 4, &index(&v), &good, exact).0);
                assert!(!compare(INDEX, 4, &good, &index(&v), exact).0);
            }
        }
    }

    #[test]
    fn groups_must_have_the_same_bytes_down_to_a_zeros_sign() {
        let mut want: Vec<u8> = (0..4 * INDEX.row).flat_map(|i| crate::reference::f2bf(((i * 37 % 101) as f32 - 50.0) / 50.0).to_le_bytes()).collect();
        want[..2].copy_from_slice(&0u16.to_le_bytes());
        assert!(compare(INDEX, 4, &want, &want, true).0);
        let mut got = want.clone();
        got[..2].copy_from_slice(&0x8000u16.to_le_bytes());
        assert!(!compare(INDEX, 4, &got, &want, true).0);
        assert!(compare(INDEX, 4, &got, &want, false).0);
        let (mut got, mut want) = (keys(4, 0), keys(4, 0));
        (got[5], want[5]) = (0x80, 0);
        assert!(!compare(KEYS, 4, &got, &want, true).0);
    }
}

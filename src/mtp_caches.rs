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

/// Whether the cache `got` passes against the reference `want`, and the text of its report. `exact` asks for
/// the same bytes (the groups of 8); otherwise 128 BF16 values stay under [`MAX_CACHE`] and an FP8 value within a
/// code step and [`MAX_CACHE`] of the rms (the blocks).
///
/// The control is the reference one row later. It covers only the rows the prefill wrote: a cache also holds room
/// for the tokens to come, whose zeros the control leaves as they are. A reference with no written row
/// has no control: only an index cache may be that empty, and `got` must then be the same bytes.
pub fn compare(form: Form, got: &[u8], want: &[u8], exact: bool) -> (bool, String) {
    if got.len() != want.len() {
        return (false, format!("{} bytes against {}", got.len(), want.len()));
    }
    let differ = form.differ(got, want);
    let (a, b) = (form.values(got), form.values(want));
    let used = b.iter().rposition(|&v| v != 0.0).map_or(0, |i| (i / form.row + 1) * form.row).min(b.len());
    if used == 0 {
        return (!form.fp8 && differ == 0, format!("no row written by the reference ({differ} of {} values differ)", b.len()));
    }
    let mut moved = vec![0f32; used];
    let shift = form.row.min(used);
    moved[shift..].copy_from_slice(&b[..used - shift]);
    let (near, far) = (apart(&a, &b), apart(&moved, &b[..used]));
    let past = if form.fp8 { past_a_code(&a, &b) } else { vec![] };
    let codes = far_codes(&past);
    let within = if exact { differ == 0 } else if form.fp8 { codes.is_empty() } else { near < MAX_CACHE };
    let caught = far > 10.0 * MAX_CACHE && (!form.fp8 || far_codes(&past_a_code(&moved, &b[..used])).len() > used / 10);
    let further = if form.fp8 { format!(", {} by more than a code{}", codes.len(), nearest(&a, &b, &past)) } else { String::new() };
    (within && caught, format!("{near:.5} ({differ} of {} values differ{further}; {} rows moved by one {far:.3})", b.len(), used / form.row))
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// The rms of the values up to the last that is not zero.
fn whole(v: &[f32]) -> f64 {
    rms(&v[..v.iter().rposition(|&x| x != 0.0).map_or(0, |i| i + 1)])
}

/// The largest difference of `got` from `want` over 128 values in a row, as [`MAX_CACHE`] takes it.
fn apart(got: &[f32], want: &[f32]) -> f64 {
    let whole = whole(want);
    got.chunks(128).zip(want.chunks(128)).map(|(a, b)| {
        let differ = (a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
        if differ == 0.0 { 0.0 } else { differ / whole.max(rms(b)) }
    }).fold(0.0, |m, d| if d.is_nan() { f64::INFINITY } else { m.max(d) })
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
fn past_a_code(got: &[f32], want: &[f32]) -> Vec<f64> {
    let rms = whole(want).max(f64::MIN_POSITIVE);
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
fn nearest(got: &[f32], want: &[f32], past: &[f64]) -> String {
    let whole = whole(want).max(f64::MIN_POSITIVE);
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

    /// `rows` written rows of +-1.0, no row like the one before it, then `room` empty rows.
    fn keys(rows: usize, room: usize) -> Vec<u8> {
        let mut v: Vec<u8> = (0..rows * KEYS.row).map(|i| if (i * 2_654_435_761 >> 13) & 1 == 0 { ONE } else { ONE | 0x80 }).collect();
        v.resize((rows + room) * KEYS.row, 0);
        v
    }

    #[test]
    fn an_fp8_cache_may_move_by_one_code() {
        let want = [1.0f32, -1.125, 0.5, 2.0, 0.001953125, 0.0];
        assert_eq!(far_codes(&past_a_code(&want, &want)), [0usize; 0]);
        // One code up, down across a power of two, and a small value by less than 1% of the rms.
        assert_eq!(far_codes(&past_a_code(&[1.125, -1.0, 0.46875, 1.875, 0.00390625, 0.0], &want)), [0usize; 0]);
        assert_eq!(far_codes(&past_a_code(&[1.25, -1.125, 0.5, 2.0, 0.001953125, 0.0], &want)), [0]);
        assert_eq!(far_codes(&past_a_code(&[1.0, 1.125, 0.5, f32::NAN, 0.001953125, 0.0], &want)), [1, 3]);
    }

    #[test]
    fn two_codes_below_a_power_of_two_are_too_far() {
        for (code, ok) in [(0x37u8, true), (0x36, false), (0x39, true), (0x3a, false)] {
            let want = keys(40, 0);
            for i in [want.iter().position(|&b| b == ONE).unwrap(), want.iter().position(|&b| b == ONE | 0x80).unwrap()] {
                let mut got = want.clone();
                got[i] = code | want[i] & 0x80;
                assert_eq!(compare(KEYS, &got, &want, false).0, ok, "{code:#x} at {i}");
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
    fn the_control_covers_only_the_written_rows() {
        // 39 positions of a 40-token prompt, and room for 1,087 more.
        for rows in [1, 2, 39] {
            let want = keys(rows, 1_087);
            assert!(compare(KEYS, &want, &want, false).0, "{rows} rows: {}", compare(KEYS, &want, &want, false).1);
            let mut moved = want.clone();
            moved.rotate_right(KEYS.row);
            assert!(!compare(KEYS, &moved, &want, false).0, "{rows} rows moved by one");
        }
        // Rows that are all alike cannot show a move, so they prove nothing.
        assert!(!compare(KEYS, &[ONE; 40 * 256], &[ONE; 40 * 256], false).0);
    }

    #[test]
    fn an_unwritten_reference_passes_only_for_an_index_cache_left_alike() {
        let empty = vec![0u8; 512];
        assert!(compare(INDEX, &empty, &empty, false).0);
        assert!(!compare(KEYS, &empty, &empty, false).0);
        let mut got = empty.clone();
        got[1] = 0x3f;
        assert!(!compare(INDEX, &got, &empty, false).0);
        assert!(!compare(INDEX, &empty[..256], &empty, false).0);
    }

    #[test]
    fn groups_must_have_the_same_bytes_down_to_a_zeros_sign() {
        let mut want: Vec<u8> = (0..4 * INDEX.row).flat_map(|i| crate::reference::f2bf(((i * 37 % 101) as f32 - 50.0) / 50.0).to_le_bytes()).collect();
        want[..2].copy_from_slice(&0u16.to_le_bytes());
        assert!(compare(INDEX, &want, &want, true).0);
        let mut got = want.clone();
        got[..2].copy_from_slice(&0x8000u16.to_le_bytes());
        assert!(!compare(INDEX, &got, &want, true).0);
        assert!(compare(INDEX, &got, &want, false).0);
        let (mut got, mut want) = (keys(4, 0), keys(4, 0));
        (got[5], want[5]) = (0x80, 0);
        assert!(!compare(KEYS, &got, &want, true).0);
    }
}

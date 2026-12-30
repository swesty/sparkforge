//! The verify pass's per-row header and result kernels (OpenSpec change
//! `add-mtp-speculative-decoding`, task 3.3; designs D2 and D4) against host models:
//! `verify_row_positions` exactly; `argmax_rows` against `argmax_advance`'s order on rows with ties,
//! NaN and infinities; `sample_rows_partials` by reducing its block records on the host with the
//! device's own candidate order and comparing the winners with the Philox Gumbel-max reference over
//! every token and without the row's draft, and its softmax terms with f64.
use super::{bf2f, cfg, f2bf, kernel, temperature_reference_excluding, time_us, Ctx};
use anyhow::Result;
use cudarc::driver::PushKernelArg;

/// `sampler_ns::Candidate` as the device lays it out.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    logit: f32,
    noise: f32,
    id: i32,
}

/// `sampler_ns::better` on the host: the candidate with the larger logit + T x noise, compared by
/// differences in f64 with a fused multiply-add as the device does, infinities by logit then noise,
/// the lower id on ties; `vocab` marks no candidate.
fn better(a: Candidate, b: Candidate, temp: f64, vocab: i32) -> Candidate {
    if a.id == vocab {
        return b;
    }
    if b.id == vocab {
        return a;
    }
    let delta = if a.logit.is_infinite() || b.logit.is_infinite() {
        if a.logit > b.logit { 1.0 } else if a.logit < b.logit { -1.0 } else if a.logit > 0.0 { f64::from(a.noise) - f64::from(b.noise) } else { 0.0 }
    } else {
        temp.mul_add(f64::from(a.noise) - f64::from(b.noise), f64::from(a.logit) - f64::from(b.logit))
    };
    if delta > 0.0 || (delta == 0.0 && a.id < b.id) { a } else { b }
}

/// One `verify_rows_ns::RowPartial` record.
struct Partial {
    all: Candidate,
    other: Candidate,
    max: f64,
    sum: f64,
    inf: i32,
    draft: f32,
}

fn parse(b: &[u8]) -> Partial {
    let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let i = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let d = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    Partial {
        all: Candidate { logit: f(0), noise: f(4), id: i(8) },
        other: Candidate { logit: f(12), noise: f(16), id: i(20) },
        max: d(24),
        sum: d(32),
        inf: i(40),
        draft: f(44),
    }
}

/// The host model of `argmax_advance`'s choice: the lowest index of the largest non-NaN logit, 0
/// when every logit is NaN.
fn argmax_reference(row: &[u16]) -> i32 {
    let mut best: Option<(f32, usize)> = None;
    for (i, &v) in row.iter().enumerate() {
        let v = bf2f(v);
        if !v.is_nan() && best.is_none_or(|(b, _)| v > b) {
            best = Some((v, i));
        }
    }
    best.map_or(0, |(_, i)| i as i32)
}

/// A row of `vocab` logits for the argmax and sampling cases.
fn mixed_row(vocab: usize) -> Vec<u16> {
    let mut row = vec![f2bf(4.0); vocab];
    row[..4].copy_from_slice(&[0xff80, 0x7f80, 0x7fc0, 0x7f80]);
    row
}

/// Whether a row's combined softmax max and sum match the reference's, and the sum's relative
/// error. Fails closed: a NaN or infinite max or sum where the reference's is finite is a mismatch
/// (relative error +inf), never a pass by a comparison that is false for NaN.
pub(super) fn softmax_terms_match(m: f64, sum: f64, want_m: f64, want_s: f64) -> (bool, f64) {
    let rel = if want_s == 0.0 {
        if sum == 0.0 { 0.0 } else { f64::INFINITY }
    } else if sum.is_finite() {
        (sum - want_s).abs() / want_s
    } else {
        f64::INFINITY
    };
    let rel = if rel.is_nan() { f64::INFINITY } else { rel };
    let m_ok = if want_m == f64::NEG_INFINITY { m == want_m } else { m.is_finite() && (m - want_m).abs() <= 1e-12 * want_m.abs().max(1.0) };
    (m_ok, rel)
}

#[cfg(test)]
mod softmax_tests {
    use super::softmax_terms_match;

    #[test]
    fn a_nan_or_infinite_sum_or_max_never_matches_a_finite_reference() {
        assert_eq!(softmax_terms_match(3.0, 2.0, 3.0, 2.0), (true, 0.0));
        let (_, rel) = softmax_terms_match(3.0, f64::NAN, 3.0, 2.0);
        assert!(rel.is_infinite());
        assert!(softmax_terms_match(3.0, f64::INFINITY, 3.0, 2.0).1.is_infinite());
        assert!(!softmax_terms_match(f64::NAN, 2.0, 3.0, 2.0).0);
        // An empty row: the reference sum is 0 and its max -inf.
        assert_eq!(softmax_terms_match(f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY, 0.0), (true, 0.0));
        assert!(softmax_terms_match(f64::NEG_INFINITY, f64::NAN, f64::NEG_INFINITY, 0.0).1.is_infinite());
    }
}

impl Ctx<'_> {
    pub(super) fn verify_rows(&mut self) -> Result<()> {
        let s = self.e.stream().clone();
        let vocab = self.p.model.vocab as usize;

        if let Some((k, f)) = kernel(self.g, self.e, "verify_row_positions") {
            let rows = k.block as usize;
            let start = 1_048_573i32;
            let dpos = s.memcpy_stod(&[start])?;
            // Each row's position in its own 16-byte slot; the slots' other words stay as they were.
            let mut dout = s.memcpy_stod(&vec![-7i32; 4 * rows])?;
            unsafe { s.launch_builder(f).arg(&dpos).arg(&mut dout).launch(cfg([1, 1, 1], k.block, 0))? };
            let slots = s.memcpy_dtov(&dout)?;
            let got: Vec<i32> = slots.iter().step_by(4).copied().collect();
            let ok = got.iter().enumerate().all(|(i, &p)| p == start + i as i32)
                && slots.iter().enumerate().all(|(i, &v)| i % 4 == 0 || v == -7);
            let us = if self.o.bench {
                Some(time_us(&s, 200, |_| {
                    unsafe { s.launch_builder(f).arg(&dpos).arg(&mut dout).launch(cfg([1, 1, 1], k.block, 0))? };
                    Ok(())
                })?)
            } else { None };
            self.push("verify_row_positions", format!("{rows} rows from position {start}: {got:?}"), if ok { 0.0 } else { f64::INFINITY }, us, 0.0);
        }

        // The MTP mixer norm widening (design D11), over the residual's streams x hidden values: BF16
        // patterns spread over the whole range, with both zeros, both infinities and a NaN, each of
        // which must arrive with the same bits in F32; the grid's tail past them stays untouched.
        if let Some((k, f)) = kernel(self.g, self.e, "mtp_norm_widen") {
            let h = self.p.model.hybrid.as_ref().map_or(1, |h| h.hc.streams) as usize;
            let n = h * self.p.model.hidden as usize;
            let total = k.grid[0] as usize * k.block as usize;
            let mut inp: Vec<u16> = (0..total).map(|i| (i as u16).wrapping_mul(40_503)).collect();
            inp[..5].copy_from_slice(&[0x0000, 0x8000, 0x7f80, 0xff80, 0x7fc1]);
            let din = s.memcpy_stod(&inp)?;
            let sentinel = f32::from_bits(0x7fbf_ffff);
            let mut dout = s.memcpy_stod(&vec![sentinel; total])?;
            unsafe { s.launch_builder(f).arg(&din).arg(&mut dout).launch(cfg(k.grid, k.block, 0))? };
            let got = s.memcpy_dtov(&dout)?;
            let differ = (0..n).filter(|&i| got[i].to_bits() != u32::from(inp[i]) << 16).count();
            let touched = (n..total).filter(|&i| got[i].to_bits() != sentinel.to_bits()).count();
            // Timed although it runs once, after the weights load, not per token.
            let us = if self.o.bench {
                Some(time_us(&s, 200, |_| {
                    unsafe { s.launch_builder(f).arg(&din).arg(&mut dout).launch(cfg(k.grid, k.block, 0))? };
                    Ok(())
                })?)
            } else { None };
            self.push("mtp_norm_widen", format!("{n} values: {differ} differ from their BF16 bits; {touched} of the {} past them written (runs once at load)", total - n),
                if differ == 0 && touched == 0 { 0.0 } else { f64::INFINITY }, us, (n * 6) as f64);
        }

        if let Some((k, f)) = kernel(self.g, self.e, "argmax_rows") {
            let rows = k.grid[0] as usize;
            // Random, all equal (lowest index), NaN beside a later maximum, all NaN (0), all -inf (0),
            // and the mixed infinities, cycled over the rows.
            let mut nan_then_max = self.rng.bf16(vocab);
            nan_then_max[..16].fill(0x7fc0);
            nan_then_max[vocab - 2] = f2bf(100.0);
            let cases = [self.rng.bf16(vocab), vec![f2bf(1.5); vocab], nan_then_max, vec![0x7fc0; vocab], vec![0xff80; vocab], mixed_row(vocab)];
            let mut ok = true;
            for first in (0..cases.len()).step_by(rows) {
                let logits: Vec<u16> = (0..rows).flat_map(|r| cases[(first + r) % cases.len()].iter().copied()).collect();
                let dl = s.memcpy_stod(&logits)?;
                let mut dout = s.alloc_zeros::<i32>(rows)?;
                unsafe { s.launch_builder(f).arg(&dl).arg(&mut dout).launch(cfg(k.grid, k.block, 0))? };
                let got = s.memcpy_dtov(&dout)?;
                ok &= (0..rows).all(|r| got[r] == argmax_reference(&logits[r * vocab..(r + 1) * vocab]));
            }
            let us = if self.o.bench {
                let dl = s.memcpy_stod(&(0..rows).flat_map(|_| self.rng.bf16(vocab)).collect::<Vec<_>>())?;
                let mut dout = s.alloc_zeros::<i32>(rows)?;
                Some(time_us(&s, 200, |_| {
                    unsafe { s.launch_builder(f).arg(&dl).arg(&mut dout).launch(cfg(k.grid, k.block, 0))? };
                    Ok(())
                })?)
            } else { None };
            self.push("argmax_rows", format!("{rows} rows of vocab {vocab}: random, ties, NaN, all NaN, all -inf, mixed infinities"),
                if ok { 0.0 } else { f64::INFINITY }, us, (rows * vocab * 2) as f64);
        }

        let Some((k, f)) = kernel(self.g, self.e, "sample_rows_partials") else { return Ok(()) };
        let (blocks, rows) = (k.grid[0] as usize, k.grid[1] as usize);
        let seed = self.o.seed ^ 0x7f4a_7c15_9e37_79b9;
        let offset = u64::from(u32::MAX) - 2;
        let (dseed, doff) = (s.memcpy_stod(&[seed])?, s.memcpy_stod(&[offset])?);
        // Row contents and drafts: a random row whose draft is its greedy token, a random row with a
        // random draft, the mixed infinities with a +inf draft, all NaN, and a last row with no draft.
        let random_a = self.rng.bf16(vocab);
        let greedy_a = argmax_reference(&random_a);
        let rows_in: Vec<(Vec<u16>, i32)> = vec![
            (random_a, greedy_a),
            (self.rng.bf16(vocab), (self.rng.next_u64() % vocab as u64) as i32),
            (mixed_row(vocab), 1),
            (vec![0x7fc0; vocab], 5),
            (self.rng.bf16_scaled(vocab, 8.0), -1),
        ];
        let mut worst_sum = 0f64;
        let mut failures = vec![];
        for temp in [0.5, 2.0] {
            let picked: Vec<&(Vec<u16>, i32)> = (0..rows).map(|r| &rows_in[r % rows_in.len()]).collect();
            let logits: Vec<u16> = picked.iter().flat_map(|(l, _)| l.iter().copied()).collect();
            let drafts: Vec<i32> = picked.iter().map(|(_, d)| *d).collect();
            let (dl, dd, dt) = (s.memcpy_stod(&logits)?, s.memcpy_stod(&drafts)?, s.memcpy_stod(&[temp])?);
            let mut dp = s.alloc_zeros::<u8>(rows * blocks * crate::codegen::ROW_PARTIAL_BYTES)?;
            unsafe { s.launch_builder(f).arg(&dl).arg(&dt).arg(&dseed).arg(&doff).arg(&dd).arg(&mut dp).launch(cfg(k.grid, k.block, 0))? };
            let bytes = s.memcpy_dtov(&dp)?;
            let v = vocab as i32;
            for (r, (row, draft)) in picked.iter().enumerate() {
                let recs: Vec<Partial> = (0..blocks).map(|b| parse(&bytes[(r * blocks + b) * 48..(r * blocks + b + 1) * 48])).collect();
                let none = Candidate { logit: 0.0, noise: 0.0, id: v };
                let (all, other) = recs.iter().fold((none, none), |(a, o), p| (better(a, p.all, temp, v), better(o, p.other, temp, v)));
                let id = |c: Candidate| if c.id == v { 0 } else { c.id as usize };
                let excluded = usize::try_from(*draft).ok().filter(|&d| d < vocab);
                let step = offset + r as u64;
                if id(all) != temperature_reference_excluding(row, temp, seed, step, None) {
                    failures.push(format!("T {temp} row {r}: candidate {}", id(all)));
                }
                if id(other) != temperature_reference_excluding(row, temp, seed, step, excluded) {
                    failures.push(format!("T {temp} row {r}: candidate without draft {}", id(other)));
                }
                // The softmax terms, combined across blocks as the device combines warps.
                let (mut m, mut sum, mut inf) = (f64::NEG_INFINITY, 0f64, 0);
                for p in &recs {
                    let nm = m.max(p.max);
                    sum = (if sum == 0.0 { 0.0 } else { sum * (m - nm).exp() }) + (if p.sum == 0.0 { 0.0 } else { p.sum * (p.max - nm).exp() });
                    m = nm;
                    inf += p.inf;
                }
                let finite: Vec<f64> = row.iter().map(|&x| f64::from(bf2f(x))).filter(|x| x.is_finite()).map(|x| x / temp).collect();
                let want_m = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let want_s: f64 = finite.iter().map(|&x| (x - want_m).exp()).sum();
                let want_inf = row.iter().filter(|&&x| bf2f(x) == f32::INFINITY).count() as i32;
                let (m_ok, rel) = softmax_terms_match(m, sum, want_m, want_s);
                worst_sum = worst_sum.max(rel);
                if !m_ok || !(rel <= 1e-5) || inf != want_inf {
                    failures.push(format!("T {temp} row {r}: max {m} (want {want_m}), sum {sum} (want {want_s}), +inf {inf} (want {want_inf})"));
                }
                let want_draft = excluded.map_or(f32::NAN, |d| bf2f(row[d]));
                if recs[0].draft.to_bits() != want_draft.to_bits() && !(recs[0].draft.is_nan() && want_draft.is_nan()) {
                    failures.push(format!("T {temp} row {r}: draft logit {} (want {want_draft})", recs[0].draft));
                }
            }
        }
        let us = if self.o.bench {
            let dl = s.memcpy_stod(&(0..rows).flat_map(|_| self.rng.bf16(vocab)).collect::<Vec<_>>())?;
            let (dd, dt) = (s.memcpy_stod(&vec![7i32; rows])?, s.memcpy_stod(&[0.8f64])?);
            let mut dp = s.alloc_zeros::<u8>(rows * blocks * crate::codegen::ROW_PARTIAL_BYTES)?;
            Some(time_us(&s, 64, |_| {
                unsafe { s.launch_builder(f).arg(&dl).arg(&dt).arg(&dseed).arg(&doff).arg(&dd).arg(&mut dp).launch(cfg(k.grid, k.block, 0))? };
                Ok(())
            })?)
        } else { None };
        let err = if failures.is_empty() { 0.0 } else { f64::INFINITY };
        self.push("sample_rows_partials", format!("{rows} rows x {blocks} blocks, T 0.5 and 2, steps from {offset}: candidates with and without the draft, \
            softmax sum within {worst_sum:.1e}; {}", if failures.is_empty() { "all match".to_string() } else { failures.join("; ") }),
            err, us, (rows * vocab * 2) as f64);
        Ok(())
    }
}

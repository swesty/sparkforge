//! Index sharing across drafts (OpenSpec change `add-mtp-speculative-decoding`, task 4.3; design
//! D6): `qsa_draft_selection` exactly against a host model of b12x 1.5.0's draft-selection reuse,
//! and `qsa_sparse_attention_shared`, the sparse attention over the longer list it writes, against
//! the f64 reference and bit for bit against `qsa_sparse_attention` on a list both can hold.
use super::{cfg, kernel, max_err_scaled, time_us, to_f32, Ctx, Rng};
use anyhow::{ensure, Context, Result};
use cudarc::driver::PushKernelArg;

/// Sentinel for padding the kernel must not read and output past the list it must not write.
const UNREAD: i32 = 0x5a5a_5a5a;

/// The draft-selection rule (design D6, b12x's `_prepare_kernel`): row `j`'s live prefix (up to
/// its first -1 or `width`), then `anchor + 1 ..= pos`, then -1, for `width + tail` entries; nothing
/// (all -1) when `j` is not a recorded row, its anchor is negative, or `pos` is outside
/// `anchor + 1 .. anchor + 1 + tail`.
pub(super) fn draft_selection(rows: &[i32], anchors: &[i32], j: i32, pos: i32, width: usize, row: usize, tail: usize) -> Vec<i32> {
    let sources = anchors.len() / 4;
    let mut out = vec![-1; width + tail];
    if j < 0 || j as usize >= sources {
        return out;
    }
    let (j, anchor) = (j as usize, anchors[4 * j as usize]);
    if anchor < 0 || pos < anchor + 1 || pos >= anchor + 1 + tail as i32 {
        return out;
    }
    let src = &rows[j * row..j * row + width];
    let n = src.iter().position(|&x| x < 0).unwrap_or(width);
    out[..n].copy_from_slice(&src[..n]);
    for (c, t) in (anchor + 1..=pos).enumerate() {
        out[n + c] = t;
    }
    out
}

impl Ctx<'_> {
    /// `qsa_draft_selection` over the catch-up's k + 1 rows: every row j in turn with a live prefix
    /// cut short, the full width (no -1) and empty; every query position from the anchor (outside)
    /// through anchor + k + 1 (outside); j = -1 and j = k + 1; and a negative anchor. The output must
    /// equal the host model and nothing past its `width + k` entries may change; the row padding
    /// holds a sentinel the result must not contain. With `--bench`, microseconds for a full row.
    pub(super) fn qsa_draft_selection(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "qsa_draft_selection") else { return Ok(()) };
        let s = self.e.stream().clone();
        let qi = self.p.qsa_indexer.clone().context("qsa_draft_selection without an indexer plan")?;
        let tail = self.p.mtp.as_ref().map_or(0, |m| m.drafts as usize);
        ensure!(tail > 0, "qsa_draft_selection without an MTP plan");
        let (width, sources) = (qi.width as usize, tail + 1);
        let row = width.next_multiple_of(4);
        let mut rng = Rng(self.rng.next_u64() | 1);
        // Row i: a full-width list of distinct earlier positions; row 0 cut at width / 3, row 1
        // full, row 2 empty, the others cut at random. Anchors 5000 + i (the catch-up's positions).
        let mut rows = vec![UNREAD; sources * row];
        let mut anchors = vec![UNREAD; sources * 4];
        for i in 0..sources {
            let anchor = 5000 + i as i32;
            anchors[4 * i] = anchor;
            let live = match i { 0 => width / 3, 1 => width, 2 => 0, _ => (rng.next_u64() % width as u64) as usize };
            for c in 0..width {
                rows[i * row + c] = if c < live { (rng.next_u64() % anchor as u64) as i32 } else { -1 };
            }
        }
        let mut cases: Vec<(i32, i32, &str)> = vec![];
        for j in 0..sources as i32 {
            for d in 0..=tail as i32 + 1 {
                cases.push((j, 5000 + j + d, "row"));
            }
        }
        let last_row = sources as i32 - 1;
        cases.extend([(-1, 5001, "j -1"), (sources as i32, 5000 + sources as i32 + 1, "j k + 1"), (last_row, 5000 + last_row + 1, "negative anchor")]);
        let total = width + tail;
        let mut failures = vec![];
        let (drows, dpos) = (s.memcpy_stod(&rows)?, s.alloc_zeros::<i32>(1)?);
        let mut dpos = dpos;
        for &(j, pos, what) in &cases {
            let mut a = anchors.clone();
            if what == "negative anchor" {
                a[4 * last_row as usize] = -1;
            }
            let (danchors, dj) = (s.memcpy_stod(&a)?, s.memcpy_stod(&[j])?);
            s.memcpy_htod(&[pos], &mut dpos)?;
            let mut dout = s.memcpy_stod(&vec![UNREAD; total + 64])?;
            unsafe { s.launch_builder(f).arg(&drows).arg(&danchors).arg(&dj).arg(&dpos).arg(&mut dout).launch(cfg(k.grid, k.block, 0))? };
            let got = s.memcpy_dtov(&dout)?;
            let want = draft_selection(&rows, &a, j, pos, width, row, tail);
            if got[..total] != want[..] {
                let at = got.iter().zip(&want).position(|(x, y)| x != y).unwrap_or(0);
                failures.push(format!("{what} j {j} pos {pos}: entry {at} is {} not {}", got[at], want[at]));
            } else if got[total..].iter().any(|&x| x != UNREAD) {
                failures.push(format!("{what} j {j} pos {pos}: wrote past {total} entries"));
            }
        }
        let us = if self.o.bench {
            let (danchors, dj) = (s.memcpy_stod(&anchors)?, s.memcpy_stod(&[1i32])?);
            s.memcpy_htod(&[5001 + tail as i32 - 1], &mut dpos)?;
            let mut dout = s.alloc_zeros::<i32>(total)?;
            Some(time_us(&s, 200, |_| {
                unsafe { s.launch_builder(f).arg(&drows).arg(&danchors).arg(&dj).arg(&dpos).arg(&mut dout).launch(cfg(k.grid, k.block, 0))? };
                Ok(())
            })?)
        } else { None };
        let err = if failures.is_empty() { 0.0 } else { f64::INFINITY };
        self.push("qsa_draft_selection", format!("width {width} + tail {tail}, {} cases (every row j, positions anchor..anchor + {}, cut, full and empty rows, j -1 and k + 1, negative anchor): {}",
            cases.len(), tail + 1, if failures.is_empty() { "exact, nothing else written".to_string() } else { failures.join("; ") }),
            err, us, (2 * total * 4) as f64);
        Ok(())
    }

    /// `qsa_sparse_attention_shared` over lists up to `width + k` long: against
    /// `qsa::sparse_attention` in f64 at the full shared width (longer than the plain kernel's
    /// list) and at a reused selection with its tail, and bit for bit against `qsa_sparse_attention`
    /// on a list of the plain width. Keys and values are random E4M3 of magnitude at most 2, as in
    /// the plain check. With `--bench`, microseconds at the full shared width, K/V warm in L2.
    pub(super) fn qsa_attention_shared(&mut self) -> Result<()> {
        use crate::qsa;
        let Some((k, f)) = kernel(self.g, self.e, "qsa_sparse_attention_shared") else { return Ok(()) };
        let (kp, fp) = kernel(self.g, self.e, "qsa_sparse_attention").context("qsa_sparse_attention_shared without the plain kernel")?;
        let s = self.e.stream().clone();
        let qi = self.p.qsa_indexer.clone().context("qsa_sparse_attention_shared without an indexer plan")?;
        let tail = self.p.mtp.as_ref().map_or(0, |m| m.drafts as usize);
        let m = &self.p.model;
        let (h, kv, d, width) = (m.heads as usize, m.kv_heads as usize, m.head_dim as usize, qi.width as usize);
        let shared = width + tail;
        let positions = 2 * shared;
        let mut rng = Rng(self.rng.next_u64() | 1);
        let small = |n: usize, rng: &mut Rng| -> Vec<u8> {
            (0..n).map(|_| loop {
                let b = rng.next_u64() as u8;
                if crate::fp4::e4m3(b).abs() <= 2.0 { break b; }
            }).collect()
        };
        let (keys, values) = (small(positions * kv * d, &mut rng), small(positions * kv * d, &mut rng));
        let q = self.rng.bf16(h * d);
        let projection = self.rng.bf16((2 * h + 2 * kv) * d);
        let (dk, dv, dq, dp) = (s.memcpy_stod(&keys)?, s.memcpy_stod(&values)?, s.memcpy_stod(&q)?, s.memcpy_stod(&projection)?);
        let mut shuffled: Vec<i32> = (0..positions as i32 - tail as i32).collect();
        for i in (1..shuffled.len()).rev() {
            shuffled.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        let pad = |mut v: Vec<i32>, n: usize| { v.resize(n, -1); v };
        let last = positions as i32 - 1;
        // A reused selection as the draft selection writes it: a full row, then the tail.
        let reused: Vec<i32> = shuffled[..width].iter().copied().chain(last - tail as i32 + 1..=last).collect();
        // The tensor-core form (SHA-1315) also takes its split partials and counters.
        let part_bytes = crate::codegen::qsa_tc_partial_bytes(1, kv as u32, h as u32, d as u32, shared as u32) as usize;
        let run = |entry: (&crate::codegen::KernelEntry, &cudarc::driver::CudaFunction), list: &[i32], pos: i32| -> Result<Vec<u16>> {
            let (dsel, dpos) = (s.memcpy_stod(list)?, s.memcpy_stod(&[pos])?);
            let mut dout = s.alloc_zeros::<u16>(h * d)?;
            let (mut dpart, mut dcnt) = (s.alloc_zeros::<u8>(part_bytes)?, s.alloc_zeros::<u32>(kv)?);
            let mut b = s.launch_builder(entry.1);
            b.arg(&dq).arg(&dp).arg(&dsel).arg(&dpos).arg(&dk).arg(&dv).arg(&mut dout);
            if entry.0.args == crate::codegen::QSA_TC_ARGS { b.arg(&mut dpart).arg(&mut dcnt); }
            unsafe { b.launch(cfg(entry.0.grid, entry.0.block, entry.0.dyn_smem))? };
            Ok(s.memcpy_dtov(&dout)?)
        };
        let mut what = vec![];
        let mut err = 0f64;
        for (name, list) in [("full shared width", shuffled[..shared].to_vec()), ("reused selection + tail", reused.clone())] {
            let got = run((k, f), &list, last)?;
            let e = max_err_scaled(&to_f32(&got), &qsa::sparse_attention(&q, &projection, &list, last as usize, &keys, &values, h, kv, d));
            what.push(format!("{name} ({}) {e:.1e}", list.len()));
            err = err.max(e);
        }
        // The plain width: the same bits as the plain kernel.
        let plain_list = shuffled[..width].to_vec();
        let same = run((k, f), &pad(plain_list.clone(), shared), last)? == run((kp, fp), &plain_list, last)?;
        what.push(format!("plain width ({width}) {}", if same { "bit for bit as qsa_sparse_attention" } else { "DIFFERS FROM qsa_sparse_attention" }));
        if !same {
            err = f64::INFINITY;
        }
        let us = if self.o.bench {
            let (dsel, dpos) = (s.memcpy_stod(&shuffled[..shared])?, s.memcpy_stod(&[last])?);
            let mut dout = s.alloc_zeros::<u16>(h * d)?;
            let (mut dpart, mut dcnt) = (s.alloc_zeros::<u8>(part_bytes)?, s.alloc_zeros::<u32>(kv)?);
            Some(time_us(&s, 200, |_| {
                let mut b = s.launch_builder(f);
                b.arg(&dq).arg(&dp).arg(&dsel).arg(&dpos).arg(&dk).arg(&dv).arg(&mut dout);
                if k.args == crate::codegen::QSA_TC_ARGS { b.arg(&mut dpart).arg(&mut dcnt); }
                unsafe { b.launch(cfg(k.grid, k.block, k.dyn_smem))? };
                Ok(())
            })?)
        } else { None };
        self.push("qsa_sparse_attention_shared", format!("{h} q / {kv} kv heads x {d}, list {shared}: {}", what.join(", ")), err, us,
            (shared * kv * d * 2 + h * d * 2 * 3 + shared * 4) as f64);
        Ok(())
    }
}

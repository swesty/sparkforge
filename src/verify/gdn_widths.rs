//! `gdn_recurrence_m<M>` and `gdn_state_fold` against chained `gdn_recurrence` launches (gpu-verification
//! "The width-M GDN recurrence is checked for every accepted count"): every output row, and the state
//! after every accepted count, must have the chain's bits.
use super::{cfg, kernel, time_us_rotated, Ctx};
use crate::codegen::Generated;
use crate::fp4::Rng;
use crate::gdn::{crafted, random_input, same_bits, Params, Shape, SENTINEL};
use crate::plan::{GdnPlan, GdnWidth, MAX_VERIFY_ROWS};
use crate::runtime::Engine;
use anyhow::{Context, Result};
use cudarc::driver::{CudaSlice, DevicePtr, PushKernelArg};

const LOG: usize = MAX_VERIFY_ROWS as usize;

pub fn shape(d: &GdnPlan) -> Shape {
    Shape { key_heads: d.key_heads as usize, value_heads: d.value_heads as usize, key_head_dim: d.key_head_dim as usize, value_head_dim: d.value_head_dim as usize }
}

/// A layer's parameters, its state before a pass, and the raw rows (`gemv_gdn_in_proj_m<M>`'s layout, no
/// padding) of the pass's tokens and of the next pass's, `MAX_VERIFY_ROWS` each.
pub struct Operands {
    pub name: String,
    pub params: Params,
    pub state: Vec<f32>,
    pub tokens: [Vec<u16>; 2],
}

pub fn random(sh: &Shape, rng: &mut Rng) -> Operands {
    let params = Params::random(sh, rng);
    let state = (0..sh.state_len()).map(|_| ((rng.next() >> 40) as f64 / (1u64 << 24) as f64 * 0.2 - 0.1) as f32).collect();
    let mut rows = || (0..LOG).flat_map(|_| random_input(sh, rng)).collect();
    Operands { name: "random".into(), params, state, tokens: [rows(), rows()] }
}

/// The one-token check's crafted states and tokens, each token repeated over both passes.
pub fn edges(sh: &Shape) -> Vec<Operands> {
    crafted(sh).into_iter().map(|c| {
        let rows = c.input.repeat(LOG);
        Operands { name: c.name.into(), params: c.params, state: c.state, tokens: [rows.clone(), rows] }
    }).collect()
}

/// Runs a pass of `width` tokens and then, for every count of them accepted, the fold alone and a pass
/// of `next` tokens. Returns what differs from chained one-token launches, naming the kernel and the
/// row or the count. The first pass's log is checked by folding it, the second's against a launch with
/// nothing to apply.
pub fn differences(g: &Generated, e: &Engine, d: &GdnPlan, width: u32, next: u32, o: &Operands) -> Result<Vec<String>> {
    let (sh, s) = (shape(d), e.stream());
    let (rows, vd) = (sh.in_rows(), sh.vd());
    let load = |n: &str| kernel(g, e, n).with_context(|| format!("{n} is not a generated, loaded kernel"));
    let names = [width, next].map(|m| format!("gdn_recurrence_m{m}"));
    let ((k1, f1), (kf, ff), first, second) = (load("gdn_recurrence")?, load("gdn_state_fold")?, load(&names[0])?, load(&names[1])?);
    let (al, dt, nw) = (s.memcpy_stod(&o.params.a_log)?, s.memcpy_stod(&o.params.dt_bias)?, s.memcpy_stod(&o.params.norm)?);
    let xs = [s.memcpy_stod(&o.tokens[0])?, s.memcpy_stod(&o.tokens[1])?];
    // `n` one-token launches from `h` on pass `p`'s tokens: each output, and the state after each.
    let chain = |h: &[f32], p: usize, n: usize| -> Result<(Vec<Vec<u16>>, Vec<Vec<f32>>)> {
        let st = s.memcpy_stod(h)?;
        let ptr = st.device_ptr(s).0;
        let (mut ys, mut hs) = (vec![], vec![h.to_vec()]);
        for t in 0..n {
            let mut y = s.memcpy_stod(&vec![0xffffu16; vd])?;
            unsafe { s.launch_builder(f1).arg(&xs[p].slice(t * rows..(t + 1) * rows)).arg(&al).arg(&dt).arg(&nw).arg(&ptr).arg(&ptr).arg(&mut y).launch(cfg(k1.grid, k1.block, k1.dyn_smem))? };
            ys.push(s.memcpy_dtov(&y)?);
            hs.push(s.memcpy_dtov(&st)?);
        }
        Ok((ys, hs))
    };
    // One width launch in place: its output rows, over a sentinel.
    let pass = |(k, f): (&crate::codegen::KernelEntry, &cudarc::driver::CudaFunction), p: usize, st: &CudaSlice<f32>, log: &CudaSlice<f32>, accepted: usize| -> Result<Vec<u16>> {
        let (n, mut y) = (s.memcpy_stod(&[accepted as i32])?, s.memcpy_stod(&vec![0xffffu16; LOG * vd])?);
        unsafe { s.launch_builder(f).arg(&xs[p]).arg(&al).arg(&dt).arg(&nw).arg(st).arg(log).arg(&n).arg(&mut y).launch(cfg(k.grid, k.block, k.dyn_smem))? };
        Ok(s.memcpy_dtov(&y)?)
    };
    let off = |ys: &[u16], want: &[Vec<u16>]| -> Vec<usize> { (0..want.len()).filter(|&t| ys[t * vd..(t + 1) * vd] != want[t][..]).collect() };
    let mut bad = vec![];
    let (ys, hs) = chain(&o.state, 0, width as usize)?;
    let log_len = LOG * sh.value_heads * (1 + sh.key_head_dim + sh.value_head_dim);
    let (st, log) = (s.memcpy_stod(&o.state)?, s.memcpy_stod(&vec![f32::from_bits(SENTINEL); log_len])?);
    let y = pass(first, 0, &st, &log, 0)?;
    let r = off(&y, &ys);
    if !r.is_empty() { bad.push(format!("{}: ROWS {r:?} DIFFER FROM CHAINED LAUNCHES ({})", names[0], o.name)); }
    if y[width as usize * vd..].iter().any(|&v| v != 0xffff) { bad.push(format!("{}: WROTE PAST ITS {width} ROWS ({})", names[0], o.name)); }
    if !same_bits(&s.memcpy_dtov(&st)?, &o.state) { bad.push(format!("{}: CHANGED THE STATE WITH NOTHING ACCEPTED ({})", names[0], o.name)); }
    let logged = s.memcpy_dtov(&log)?;
    for (j, want) in hs.iter().enumerate() {
        let (st, l2) = (s.memcpy_stod(&o.state)?, s.memcpy_stod(&logged)?);
        let n = s.memcpy_stod(&[j as i32])?;
        unsafe { s.launch_builder(ff).arg(&st).arg(&l2).arg(&n).launch(cfg(kf.grid, kf.block, kf.dyn_smem))? };
        if !same_bits(&s.memcpy_dtov(&st)?, want) { bad.push(format!("gdn_state_fold: STATE WRONG AT ACCEPTED COUNT {j} OF WIDTH {width} ({})", o.name)); }
        if !same_bits(&s.memcpy_dtov(&l2)?, &logged) { bad.push(format!("gdn_state_fold: CHANGED THE LOG ({})", o.name)); }
        let st = s.memcpy_stod(&o.state)?;
        let y = pass(second, 1, &st, &l2, j)?;
        if !same_bits(&s.memcpy_dtov(&st)?, want) { bad.push(format!("{}: STATE WRONG AT ACCEPTED COUNT {j} OF WIDTH {width} ({})", names[1], o.name)); }
        let r = off(&y, &chain(want, 1, next as usize)?.0);
        if !r.is_empty() { bad.push(format!("{}: ROWS {r:?} WRONG AFTER ACCEPTED COUNT {j} OF WIDTH {width} ({})", names[1], o.name)); }
        // The log it leaves: a launch of the same tokens from that state with nothing to apply writes the same entries.
        let (st, fresh) = (s.memcpy_stod(want)?, s.memcpy_stod(&logged)?);
        pass(second, 1, &st, &fresh, 0)?;
        if !same_bits(&s.memcpy_dtov(&l2)?, &s.memcpy_dtov(&fresh)?) { bad.push(format!("{}: LOG WRONG AFTER ACCEPTED COUNT {j} OF WIDTH {width} ({})", names[1], o.name)); }
    }
    Ok(bad)
}

impl Ctx<'_> {
    /// Each `gdn_recurrence_m<M>`: a pass on random tokens and on every crafted token, followed by one of
    /// its own width after every accepted count, and after a pass of the plan's largest width. With
    /// `--bench`, a pass with every token accepted, timed over rotated states and logs.
    pub(super) fn gdn_widths(&mut self) -> Result<()> {
        let Some(d) = self.p.gdn.clone() else { return Ok(()) };
        let Some(largest) = self.p.gdn_widths.iter().map(|w| w.rows).max() else { return Ok(()) };
        let sh = shape(&d);
        // Its own stream: the checks after this one keep the inputs they get from a plan without widths.
        let (rnd, edges) = (random(&sh, &mut Rng((self.o.seed ^ 0x6a09_e667_f3bc_c908) | 1)), edges(&sh));
        for w in self.p.gdn_widths.clone() {
            let entry = format!("gdn_recurrence_m{}", w.rows);
            let mut bad = differences(self.g, self.e, &d, w.rows, w.rows, &rnd)?;
            if largest != w.rows { bad.extend(differences(self.g, self.e, &d, largest, w.rows, &rnd)?); }
            for o in &edges { bad.extend(differences(self.g, self.e, &d, w.rows, w.rows, o)?); }
            let (fold, bad): (Vec<String>, Vec<String>) = bad.into_iter().partition(|b| b.starts_with("gdn_state_fold"));
            let from = format!("after a width-{} pass, for each accepted count from 0 to {}", w.rows, w.rows);
            let on = format!("on random tokens and {} crafted ones", edges.len());
            let (head, err) = (format!("M {}, {} value heads, {} B of log a token: ", w.rows, d.value_heads, w.log_token_bytes), |b: &[String]| if b.is_empty() { 0.0 } else { f64::INFINITY });
            let mut case = head.clone() + &if bad.is_empty() {
                format!("every row, and the state the next pass stores {from} (and after a width-{largest} pass), has the bits of chained launches {on}; the log that pass leaves is right too")
            } else { bad.join("; ") };
            let folded = if fold.is_empty() { format!("the state {from} has the bits of chained launches {on}, and the log is unchanged") } else { fold.join("; ") };
            self.push("gdn_state_fold", head + &folded, err(&fold), None, 0.0);
            let bytes = 2.0 * (d.state_bytes + u64::from(w.rows) * w.log_token_bytes) as f64;
            let us = if self.o.bench { Some(self.gdn_width_us(&entry, &d, &w, &rnd)?) } else { None };
            if let (Some(t), Some(one)) = (us, self.rows.us("gdn_recurrence")) {
                case += &format!(", {t:.1} us against {} x gdn_recurrence's {one:.1} us in this run ({:.2}x)", w.rows, f64::from(w.rows) * one / t);
            }
            self.push(&entry, case, err(&bad), us, bytes);
        }
        Ok(())
    }

    fn gdn_width_us(&mut self, entry: &str, d: &GdnPlan, w: &GdnWidth, o: &Operands) -> Result<f64> {
        let (k, f) = kernel(self.g, self.e, entry).with_context(|| format!("{entry} is not loaded"))?;
        let s = self.e.stream().clone();
        let copies = crate::mx8::bench_copies(d.state_bytes as usize, self.p.target.l2_bytes as usize);
        let (states, logs) = (s.alloc_zeros::<u8>(copies * d.state_bytes as usize)?, s.alloc_zeros::<u8>(copies * w.log_bytes as usize)?);
        let (ps, pl) = (states.device_ptr(&s).0, logs.device_ptr(&s).0);
        let (x, al, dt, nw) = (s.memcpy_stod(&o.tokens[0])?, s.memcpy_stod(&o.params.a_log)?, s.memcpy_stod(&o.params.dt_bias)?, s.memcpy_stod(&o.params.norm)?);
        let (n, mut y) = (s.memcpy_stod(&[w.rows as i32])?, s.alloc_zeros::<u16>(w.rows as usize * shape(d).vd())?);
        time_us_rotated(&s, self.ev()?, 30.max(copies as u32), |i| {
            let c = u64::from(i) % copies as u64;
            let (st, log) = (ps + c * d.state_bytes, pl + c * w.log_bytes);
            unsafe { s.launch_builder(f).arg(&x).arg(&al).arg(&dt).arg(&nw).arg(&st).arg(&log).arg(&n).arg(&mut y).launch(cfg(k.grid, k.block, k.dyn_smem))? };
            Ok(())
        })
    }
}

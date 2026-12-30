//! The speculative round's accept kernels (OpenSpec change `add-mtp-speculative-decoding`, task
//! 3.4; design D4) against a host model of the round's end. `accept_greedy` must match it exactly
//! over every accepted count 0..k, a tie resolved by `argmax_rows`, a stop token and the budget
//! inside a round, and a round after the sequence finished, with the whole device state (header,
//! history, result ring, counters) compared after each case. `accept_sampled` must match an exact
//! host replay of its Philox draws for a few rounds, and over 10^6 rounds (10^6 RNG offsets) the
//! sequences it emits must follow the target distribution (a chi-squared test at the 0.001 level).
//! A second fixture (the spec's: eight non-negligible tokens a row, draft 1 at probability 0.05 at
//! row 0) runs 10^6 rounds more, with separate chi-squared tests of the first emitted token, the
//! accepted count and the token emitted when row 0 rejects; and one round at T = 1e-307 must keep
//! every draft of logit 20 against logit 0, and one at T = 3 x 2^-70 every draft of logit 3.
use super::{bf2f, cfg, f2bf, kernel, philox_words, temperature_reference_excluding, time_us, Ctx, WARMUPS};
use crate::codegen::{ROW_PARTIAL_BYTES, STOP_TOKEN_SLOTS};
use anyhow::{ensure, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, PushKernelArg};
use std::collections::HashMap;
use std::sync::Arc;

const STOPS: usize = STOP_TOKEN_SLOTS as usize;
/// Rounds of the sampled chi-squared test.
const ROUNDS: usize = 1_000_000;
/// Rounds replayed exactly on the host before it.
const REPLAYED: usize = 24;
/// Rounds timed with `--bench`, each on a fresh state sized for them and the warm-up rounds.
const BENCH_ROUNDS: u32 = 200;

/// The round's device state, as the host model keeps it.
#[derive(Clone, Debug, PartialEq)]
struct State {
    token: i32,
    pos: i32,
    remaining: i32,
    finished: i32,
    accepted: i32,
    ring_slot: i32,
    history: Vec<i32>,
    ring: Vec<i32>,
    counters: Vec<u64>,
    rounds: u64,
    /// The next round's catch-up tokens: every token the round produced, whatever the budget, then
    /// the last of them again in every remaining slot, so each row the catch-up embeds is a token.
    next: Vec<i32>,
}

impl State {
    fn new(k: usize, history: usize, slots: usize) -> Self {
        State { token: 11, pos: 40, remaining: 1000, finished: 0, accepted: -1, ring_slot: 0, history: vec![-7; history],
            ring: vec![-7; slots * (k + 2)], counters: vec![0; k], rounds: 0, next: vec![-7; k + 1] }
    }

    /// `accept_ns::finish`: emit e's tokens up to the budget and the first stop token (inclusive);
    /// of n emitted, keep verify row n - 1's state and count the n - 1 drafts before the pending
    /// token as accepted.
    fn finish(&mut self, e: &[i32], stops: &[i32]) {
        let k = self.counters.len();
        for (i, slot) in self.next.iter_mut().enumerate() {
            *slot = e[i.min(e.len() - 1)];
        }
        let (p, budget) = (self.pos as usize, self.remaining);
        let (mut n, mut stop) = (0usize, false);
        for &t in e {
            if n as i32 >= budget || stop {
                break;
            }
            stop |= stops.contains(&t);
            self.history[p + 1 + n] = t;
            self.ring[self.ring_slot as usize * (k + 2) + 1 + n] = t;
            n += 1;
        }
        self.ring[self.ring_slot as usize * (k + 2)] = n as i32;
        self.ring_slot += 1;
        if n > 0 {
            self.pos = (p + n) as i32;
            self.token = e[n - 1];
        }
        self.remaining = budget - n as i32;
        self.finished = i32::from(stop || budget - n as i32 <= 0);
        self.accepted = n as i32 - 1;
        self.counters[..n.saturating_sub(1)].iter_mut().for_each(|c| *c += 1);
        self.rounds += 1;
    }
}

/// A greedy case: name, drafts, argmax, stop tokens, budget, finished before the round, and
/// whether the argmax comes from `argmax_rows`.
type GreedyCase = (String, Vec<i32>, Vec<i32>, Vec<i32>, i32, i32, bool);

/// The state's device copies, in the accept kernels' argument order.
struct Dev {
    token: CudaSlice<i32>,
    pos: CudaSlice<i32>,
    remaining: CudaSlice<i32>,
    finished: CudaSlice<i32>,
    history: CudaSlice<i32>,
    accepted: CudaSlice<i32>,
    ring_slot: CudaSlice<i32>,
    ring: CudaSlice<i32>,
    counters: CudaSlice<u64>,
    rounds: CudaSlice<u64>,
    next: CudaSlice<i32>,
}

impl Dev {
    fn upload(s: &Arc<CudaStream>, st: &State) -> Result<Self> {
        Ok(Dev {
            token: s.memcpy_stod(&[st.token])?,
            pos: s.memcpy_stod(&[st.pos])?,
            remaining: s.memcpy_stod(&[st.remaining])?,
            finished: s.memcpy_stod(&[st.finished])?,
            history: s.memcpy_stod(&st.history)?,
            accepted: s.memcpy_stod(&[st.accepted])?,
            ring_slot: s.memcpy_stod(&[st.ring_slot])?,
            ring: s.memcpy_stod(&st.ring)?,
            counters: s.memcpy_stod(&st.counters)?,
            rounds: s.memcpy_stod(&[st.rounds])?,
            next: s.memcpy_stod(&st.next)?,
        })
    }

    fn download(&self, s: &Arc<CudaStream>) -> Result<State> {
        let one = |x: &CudaSlice<i32>| -> Result<i32> { Ok(s.memcpy_dtov(x)?[0]) };
        Ok(State {
            token: one(&self.token)?,
            pos: one(&self.pos)?,
            remaining: one(&self.remaining)?,
            finished: one(&self.finished)?,
            accepted: one(&self.accepted)?,
            ring_slot: one(&self.ring_slot)?,
            history: s.memcpy_dtov(&self.history)?,
            ring: s.memcpy_dtov(&self.ring)?,
            counters: s.memcpy_dtov(&self.counters)?,
            rounds: s.memcpy_dtov(&self.rounds)?[0],
            next: s.memcpy_dtov(&self.next)?,
        })
    }
}

/// A verify row's target distribution at temperature `temp`, as design D4 defines it: softmax of
/// z/T over the finite logits, or uniform over the +inf logits when there are any.
fn row_probs(row: &[u16], temp: f64) -> Vec<(usize, f64)> {
    let z: Vec<(usize, f64)> = row.iter().enumerate().map(|(i, &x)| (i, f64::from(bf2f(x)))).filter(|(_, x)| !x.is_nan()).collect();
    let inf = z.iter().filter(|(_, x)| *x == f64::INFINITY).count();
    if inf > 0 {
        return z.iter().filter(|(_, x)| *x == f64::INFINITY).map(|&(i, _)| (i, 1.0 / inf as f64)).collect();
    }
    let finite: Vec<(usize, f64)> = z.into_iter().filter(|(_, x)| x.is_finite()).map(|(i, x)| (i, x / temp)).collect();
    let m = finite.iter().map(|&(_, x)| x).fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = finite.iter().map(|&(_, x)| (x - m).exp()).sum();
    finite.into_iter().map(|(i, x)| (i, (x - m).exp() / total)).filter(|&(_, p)| p > 0.0).collect()
}

fn prob(p: &[(usize, f64)], t: usize) -> f64 {
    p.iter().find(|&&(i, _)| i == t).map_or(0.0, |&(_, q)| q)
}

/// A chi-squared goodness-of-fit test of `observed` counts against probabilities `expected` (the
/// same bins, summing to 1) over `n` draws: bins expected below 5 are pooled into one, and a count
/// in a bin of probability 0 fails outright. The statistic, the bins used, and the p-value.
fn chi2_test(observed: &[u64], expected: &[f64], n: f64) -> (f64, usize, f64) {
    let (mut stat, mut bins, mut rest_o, mut rest_e) = (0.0, 0usize, 0u64, 0.0);
    for (&o, &p) in observed.iter().zip(expected) {
        if p == 0.0 {
            if o > 0 {
                return (f64::INFINITY, 1, 0.0);
            }
        } else if n * p >= 5.0 {
            stat += (o as f64 - n * p).powi(2) / (n * p);
            bins += 1;
        } else {
            rest_o += o;
            rest_e += n * p;
        }
    }
    if rest_e > 0.0 {
        stat += (rest_o as f64 - rest_e).powi(2) / rest_e;
        bins += 1;
    }
    (stat, bins, if bins < 2 { 1.0 } else { chi2_p_value(stat, bins - 1) })
}

/// ln Gamma(x) for x > 0 (Lanczos, g = 7, nine terms; relative error near 1e-15).
fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8, 771.323_428_777_653_1,
        -176.615_029_162_140_6, 12.507_343_278_686_905, -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let t = x + 7.5;
    let a = C[1..].iter().enumerate().fold(C[0], |a, (i, &c)| a + c / (x + 1.0 + i as f64));
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// P(X >= stat) for X chi-squared with `df` degrees of freedom: the regularized upper incomplete
/// gamma Q(df/2, stat/2), by its series below a + 1 and its continued fraction above.
fn chi2_p_value(stat: f64, df: usize) -> f64 {
    let (a, x) = (df as f64 / 2.0, stat / 2.0);
    if x <= 0.0 {
        return 1.0;
    }
    if !x.is_finite() {
        return 0.0;
    }
    let lead = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        let (mut term, mut sum, mut n) = (1.0 / a, 1.0 / a, a);
        while term.abs() > sum.abs() * 1e-16 {
            n += 1.0;
            term *= x / n;
            sum += term;
        }
        return 1.0 - lead * sum;
    }
    // Modified Lentz.
    let tiny = 1e-300;
    let (mut b, mut c, mut d) = (x + 1.0 - a, 1.0 / tiny, 1.0 / (x + 1.0 - a));
    let mut h = d;
    for i in 1..10_000 {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        d = if d.abs() < tiny { tiny } else { d };
        c = b + an / c;
        c = if c.abs() < tiny { tiny } else { c };
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    lead * h
}

impl Ctx<'_> {
    pub(super) fn accept(&mut self) -> Result<()> {
        self.accept_greedy()?;
        self.accept_sampled()
    }

    fn accept_greedy(&mut self) -> Result<()> {
        let Some((kg, fg)) = kernel(self.g, self.e, "accept_greedy") else { return Ok(()) };
        let s = self.e.stream().clone();
        let k = self.p.mtp.as_ref().map_or(0, |m| m.drafts as usize);
        ensure!(k > 0, "accept_greedy without an MTP plan");
        let vocab = self.p.model.vocab as usize;
        let launch = |dev: &mut Dev, drafts: &CudaSlice<i32>, argmax: &CudaSlice<i32>, stops: &CudaSlice<i32>| -> Result<()> {
            unsafe {
                s.launch_builder(fg).arg(drafts).arg(argmax).arg(stops).arg(&mut dev.token).arg(&mut dev.pos).arg(&mut dev.remaining)
                    .arg(&mut dev.finished).arg(&mut dev.history).arg(&mut dev.accepted).arg(&mut dev.ring_slot).arg(&mut dev.ring)
                    .arg(&mut dev.counters).arg(&mut dev.rounds).arg(&mut dev.next).launch(cfg(kg.grid, kg.block, 0))?
            };
            Ok(())
        };
        // Cases: (name, drafts, argmax, stop tokens, budget, finished before the round, the argmax
        // comes from argmax_rows on tied logits).
        let argmax: Vec<i32> = (0..=k as i32).map(|i| 100 + 3 * i).collect();
        let none = vec![-1; STOPS];
        let mut cases: Vec<GreedyCase> = vec![];
        for j in 0..=k {
            let mut d = argmax[..k].to_vec();
            if j < k {
                d[j] += 1;
            }
            cases.push((format!("{j} accepted"), d, argmax.clone(), none.clone(), 1000, 0, false));
        }
        let tie = k.div_ceil(2).min(k - 1);
        let mut tied = vec![0; k];
        tied[tie] = 7;
        cases.push((format!("all-equal logits, draft 7 at row {tie}"), tied, vec![0; k + 1], none.clone(), 1000, 0, true));
        let mut stop_second = none.clone();
        stop_second[3] = argmax[1.min(k)];
        cases.push(("stop token emitted second".into(), argmax[..k].to_vec(), argmax.clone(), stop_second, 1000, 0, false));
        let mut stop_last = none.clone();
        stop_last[0] = argmax[k];
        cases.push(("stop token as the row k token".into(), argmax[..k].to_vec(), argmax.clone(), stop_last, 1000, 0, false));
        cases.push(("budget of 2 inside the round".into(), argmax[..k].to_vec(), argmax.clone(), none.clone(), 2, 0, false));
        let mut two = argmax[..k].to_vec();
        if k > 2 {
            two[2] += 1;
        }
        let exact = (k.min(2) + 1) as i32;
        cases.push((format!("budget of exactly {exact}"), two, argmax.clone(), none.clone(), exact, 0, false));
        cases.push(("after the sequence finished".into(), argmax[..k].to_vec(), argmax.clone(), none.clone(), 1000, 1, false));
        cases.push(("1 accepted after a reset".into(), { let mut d = argmax[..k].to_vec(); d[1.min(k - 1)] += 1; d }, argmax.clone(),
            none.clone(), 1000, 0, false));

        let mut host = State::new(k, 128, cases.len());
        let mut dev = Dev::upload(&s, &host)?;
        let argmax_rows = kernel(self.g, self.e, "argmax_rows");
        let mut failures = vec![];
        let mut ran = 0;
        for (name, drafts, am, stops, budget, finished, from_rows) in &cases {
            host.remaining = *budget;
            host.finished = *finished;
            s.memcpy_htod(&[*budget], &mut dev.remaining)?;
            s.memcpy_htod(&[*finished], &mut dev.finished)?;
            let (dd, ds) = (s.memcpy_stod(drafts)?, s.memcpy_stod(stops)?);
            let mut da = s.memcpy_stod(am)?;
            if *from_rows {
                let Some((ka, fa)) = argmax_rows else { continue };
                ensure!(ka.grid[0] as usize == k + 1, "argmax_rows has {} rows, not k + 1 = {}", ka.grid[0], k + 1);
                let logits = s.memcpy_stod(&vec![f2bf(1.5); (k + 1) * vocab])?;
                unsafe { s.launch_builder(fa).arg(&logits).arg(&mut da).launch(cfg(ka.grid, ka.block, 0))? };
            }
            launch(&mut dev, &dd, &da, &ds)?;
            ran += 1;
            if *finished == 0 {
                let mut j = 0;
                while j < k && drafts[j] == am[j] {
                    j += 1;
                }
                let e: Vec<i32> = drafts[..j].iter().copied().chain([am[j]]).collect();
                host.finish(&e, stops);
            }
            let got = dev.download(&s)?;
            if got != host {
                failures.push(format!("{name}: device {got:?}, host model {host:?}"));
                host = got;
            }
        }
        // Timed: rounds that keep all k drafts (the longest path), on a state with room for them.
        let us = if self.o.bench {
            let n = (WARMUPS + BENCH_ROUNDS) as usize;
            let mut t = State::new(k, 40 + 2 + n * (k + 1), n);
            t.remaining = i32::MAX;
            let mut tdev = Dev::upload(&s, &t)?;
            let (dd, da, ds) = (s.memcpy_stod(&argmax[..k])?, s.memcpy_stod(&argmax)?, s.memcpy_stod(&none)?);
            Some(time_us(&s, BENCH_ROUNDS, |_| launch(&mut tdev, &dd, &da, &ds))?)
        } else { None };
        self.push("accept_greedy", format!("k {k}, {ran} rounds: 0..{k} accepted, a tie, stop tokens, budgets, finished; {}{}",
            if failures.is_empty() { "state matches the host model".to_string() } else { failures.join("; ") },
            if us.is_some() { "; timed keeping all drafts" } else { "" }),
            if failures.is_empty() { 0.0 } else { f64::INFINITY }, us, 0.0);
        Ok(())
    }

    fn accept_sampled(&mut self) -> Result<()> {
        let (Some((kp, fp)), Some((ks, fs))) = (kernel(self.g, self.e, "sample_rows_partials"), kernel(self.g, self.e, "accept_sampled"))
        else { return Ok(()) };
        let s = self.e.stream().clone();
        let k = self.p.mtp.as_ref().map_or(0, |m| m.drafts as usize);
        let (blocks, rows) = (kp.grid[0] as usize, kp.grid[1] as usize);
        ensure!(k > 0 && rows == k + 1 && ks.block as usize == 32 * rows, "accept_sampled: k {k}, {rows} rows, block {}", ks.block);
        let vocab = self.p.model.vocab as usize;
        let temp = 0.7;
        let seed = self.o.seed ^ 0x5851_f42d_4c95_7f2d;
        // Rows of a few tokens each (every other logit -inf): row r's drafted token, then its
        // alternatives, as target probabilities before BF16 rounding. Row 1 holds two +inf logits
        // (its draft keeps probability 1/2), row 2 drafts its second most likely token, and the
        // row k candidate follows a round whose drafts were all kept.
        let ids = |r: usize| [(1 + 977 * r) % vocab, (7919 * (r + 3)) % vocab, vocab - 1 - r, 50 + r];
        let shape: [[f64; 4]; 4] = [[0.6, 0.25, 0.1, 0.05], [0.0, 0.0, 0.0, 0.0], [0.25, 0.6, 0.1, 0.05], [0.7, 0.2, 0.07, 0.03]];
        let mut logits = vec![0xff80u16; rows * vocab];
        for r in 0..rows {
            let row = &mut logits[r * vocab..(r + 1) * vocab];
            if r == 1 && r < k {
                row[ids(r)[0]] = 0x7f80;
                row[ids(r)[1]] = 0x7f80;
                row[ids(r)[2]] = f2bf(3.0);
            } else {
                for (t, &p) in ids(r).iter().zip(&shape[if r < k { r.min(3) } else { 3 }]) {
                    row[*t] = f2bf((temp * p.ln()) as f32);
                }
            }
        }
        let drafts: Vec<i32> = (0..rows).map(|r| if r < k { ids(r)[0] as i32 } else { -1 }).collect();
        let probs: Vec<Vec<(usize, f64)>> = (0..rows).map(|r| row_probs(&logits[r * vocab..(r + 1) * vocab], temp)).collect();

        let offset0 = u64::from(u32::MAX) - 7;
        let (dl, dd, dt, dseed) = (s.memcpy_stod(&logits)?, s.memcpy_stod(&drafts)?, s.memcpy_stod(&[temp])?, s.memcpy_stod(&[seed])?);
        let mut doff = s.memcpy_stod(&[offset0])?;
        let ds = s.memcpy_stod(&vec![-1i32; STOPS])?;
        let mut dp = s.alloc_zeros::<u8>(rows * blocks * ROW_PARTIAL_BYTES)?;
        let total = REPLAYED + ROUNDS;
        let mut host = State::new(k, 40 + 2 + total * (k + 1), total);
        host.remaining = i32::MAX;
        let mut dev = Dev::upload(&s, &host)?;
        let round = |dev: &mut Dev, doff: &mut CudaSlice<u64>, dp: &mut CudaSlice<u8>, fp: &CudaFunction, fs: &CudaFunction| -> Result<()> {
            unsafe {
                s.launch_builder(fp).arg(&dl).arg(&dt).arg(&dseed).arg(&*doff).arg(&dd).arg(&mut *dp).launch(cfg(kp.grid, kp.block, 0))?;
                s.launch_builder(fs).arg(&dd).arg(&*dp).arg(&dt).arg(&dseed).arg(&mut *doff).arg(&ds).arg(&mut dev.token).arg(&mut dev.pos)
                    .arg(&mut dev.remaining).arg(&mut dev.finished).arg(&mut dev.history).arg(&mut dev.accepted).arg(&mut dev.ring_slot)
                    .arg(&mut dev.ring).arg(&mut dev.counters).arg(&mut dev.rounds).arg(&mut dev.next).launch(cfg(ks.grid, ks.block, 0))?;
            }
            Ok(())
        };

        // The exact replay: each draft kept when its 53-bit Philox uniform is below its probability,
        // the first rejected row's candidate without its draft, else row k's candidate.
        let group = vocab.div_ceil(4) as u32;
        let mut failures = vec![];
        for i in 0..REPLAYED {
            let step = offset0 + (i * rows) as u64;
            round(&mut dev, &mut doff, &mut dp, fp, fs)?;
            let mut e = vec![];
            let mut j = 0;
            while j < k {
                let w = philox_words(group, step + j as u64, seed);
                let u = (((u64::from(w[0]) << 21) ^ u64::from(w[1] >> 11)) as f64 + 0.5) * 2f64.powi(-53);
                if u >= prob(&probs[j], drafts[j] as usize) {
                    break;
                }
                e.push(drafts[j]);
                j += 1;
            }
            let row = &logits[j * vocab..(j + 1) * vocab];
            let exclude = (j < k).then_some(drafts[j] as usize);
            e.push(temperature_reference_excluding(row, temp, seed, step + j as u64, exclude) as i32);
            host.finish(&e, &[]);
        }
        let got = dev.download(&s)?;
        if got != host {
            failures.push(format!("replay of {REPLAYED} rounds: ring {:?}, host model {:?}",
                &got.ring[..REPLAYED * (k + 2)], &host.ring[..REPLAYED * (k + 2)]));
        }

        // The chi-squared test over the emitted sequences.
        for _ in 0..ROUNDS {
            round(&mut dev, &mut doff, &mut dp, fp, fs)?;
        }
        let got = dev.download(&s)?;
        let offset = s.memcpy_dtov(&doff)?[0];
        let mut observed: HashMap<Vec<i32>, u64> = HashMap::new();
        let mut accepted = vec![0u64; k];
        let mut emitted = vec![];
        for slot in REPLAYED..total {
            let r = &got.ring[slot * (k + 2)..(slot + 1) * (k + 2)];
            let n = r[0].clamp(0, k as i32 + 1) as usize;
            *observed.entry(r[1..1 + n].to_vec()).or_default() += 1;
            accepted.iter_mut().take(n.saturating_sub(1)).for_each(|c| *c += 1);
            emitted.extend_from_slice(&r[1..1 + n]);
        }
        let start = host.pos as usize + 1;
        if got.history[start..start + emitted.len()] != emitted[..] || got.pos as usize != host.pos as usize + emitted.len() {
            failures.push("the history is not the ring's tokens in order".into());
        }
        let want_counters: Vec<u64> = host.counters.iter().zip(&accepted).map(|(a, b)| a + b).collect();
        if got.counters != want_counters || got.rounds != total as u64 || got.ring_slot != total as i32 || got.finished != 0 {
            failures.push(format!("counters {:?} (want {want_counters:?}), rounds {}, ring slot {}", got.counters, got.rounds, got.ring_slot));
        }
        if offset != offset0 + (total * rows) as u64 {
            failures.push(format!("RNG offset {offset} after {total} rounds (want {})", offset0 + (total * rows) as u64));
        }
        // Every sequence the round can emit, with its probability: j kept drafts, then a token of
        // row j's distribution (not its draft when j < k).
        let mut expected: Vec<(Vec<i32>, f64)> = vec![];
        let mut kept = 1.0;
        for j in 0..=k {
            for &(t, p) in &probs[j] {
                if j < k && t == drafts[j] as usize {
                    continue;
                }
                expected.push((drafts[..j].iter().copied().chain([t as i32]).collect(), kept * p));
            }
            if j < k {
                kept *= prob(&probs[j], drafts[j] as usize);
            }
        }
        let n = ROUNDS as f64;
        let (mut stat, mut bins, mut rest_e, mut seen) = (0.0, 0usize, 0.0, 0u64);
        for (seq, p) in &expected {
            let o = observed.get(seq).copied().unwrap_or(0);
            seen += o;
            if n * p >= 5.0 {
                stat += (o as f64 - n * p).powi(2) / (n * p);
                bins += 1;
            } else {
                rest_e += n * p;
            }
        }
        let rest_o = ROUNDS as u64 - seen
            + expected.iter().filter(|(_, p)| n * p < 5.0).map(|(seq, _)| observed.get(seq).copied().unwrap_or(0)).sum::<u64>();
        if rest_e > 0.0 {
            stat += (rest_o as f64 - rest_e).powi(2) / rest_e;
            bins += 1;
        } else if rest_o > 0 {
            stat = f64::INFINITY;
        }
        let p_value = chi2_p_value(stat, bins - 1);
        if stat.is_nan() || p_value < 0.001 {
            failures.push(format!("chi-squared p-value {p_value:.2e} below 0.001"));
        }
        let accept_rate: Vec<String> = accepted.iter().map(|&a| format!("{:.3}", a as f64 / n)).collect();

        // The spec's fixture (gpu-verification): eight non-negligible tokens in every row, draft 1 at
        // target probability 0.05 at row 0 (before BF16 rounding; the expected distributions use the
        // rounded logits). Separate tests of the first emitted token against p_0, the accepted count
        // against its exact distribution, and the token emitted when row 0 rejects against p_0
        // without draft 1.
        let ids8 = |r: usize| -> [usize; 8] { std::array::from_fn(|i| (13 + 101 * i + 1009 * r) % vocab) };
        let shape8 = |r: usize| -> [f64; 8] {
            if r == 0 { [0.05, 0.3, 0.2, 0.15, 0.12, 0.1, 0.05, 0.03] }
            else if r < k { [0.5, 0.15, 0.1, 0.08, 0.07, 0.05, 0.03, 0.02] }
            else { [0.3, 0.2, 0.15, 0.1, 0.1, 0.08, 0.04, 0.03] }
        };
        let mut logits8 = vec![0xff80u16; rows * vocab];
        for r in 0..rows {
            for (t, p) in ids8(r).iter().zip(shape8(r)) {
                logits8[r * vocab + t] = f2bf((temp * p.ln()) as f32);
            }
        }
        let drafts8: Vec<i32> = (0..rows).map(|r| if r < k { ids8(r)[0] as i32 } else { -1 }).collect();
        let probs8: Vec<Vec<(usize, f64)>> = (0..rows).map(|r| row_probs(&logits8[r * vocab..(r + 1) * vocab], temp)).collect();
        let (dl8, dd8) = (s.memcpy_stod(&logits8)?, s.memcpy_stod(&drafts8)?);
        let mut doff8 = s.memcpy_stod(&[offset0 / 2])?;
        let mut st8 = State::new(k, 40 + 2 + ROUNDS * (k + 1), ROUNDS);
        st8.remaining = i32::MAX;
        let mut dev8 = Dev::upload(&s, &st8)?;
        for _ in 0..ROUNDS {
            unsafe {
                s.launch_builder(fp).arg(&dl8).arg(&dt).arg(&dseed).arg(&doff8).arg(&dd8).arg(&mut dp).launch(cfg(kp.grid, kp.block, 0))?;
                s.launch_builder(fs).arg(&dd8).arg(&dp).arg(&dt).arg(&dseed).arg(&mut doff8).arg(&ds).arg(&mut dev8.token).arg(&mut dev8.pos)
                    .arg(&mut dev8.remaining).arg(&mut dev8.finished).arg(&mut dev8.history).arg(&mut dev8.accepted).arg(&mut dev8.ring_slot)
                    .arg(&mut dev8.ring).arg(&mut dev8.counters).arg(&mut dev8.rounds).arg(&mut dev8.next).launch(cfg(ks.grid, ks.block, 0))?;
            }
        }
        let got8 = dev8.download(&s)?;
        let row0 = ids8(0);
        let (mut first, mut count, mut rejected) = (vec![0u64; 9], vec![0u64; k + 1], vec![0u64; 9]);
        let bin = |t: i32| row0.iter().position(|&x| x as i32 == t).unwrap_or(8);
        for slot in 0..ROUNDS {
            let r = &got8.ring[slot * (k + 2)..(slot + 1) * (k + 2)];
            let emitted = r[0].clamp(1, k as i32 + 1) as usize;
            first[bin(r[1])] += 1;
            count[emitted - 1] += 1;
            if emitted == 1 {
                rejected[bin(r[1])] += 1;
            }
        }
        let p_first: Vec<f64> = row0.iter().map(|&t| prob(&probs8[0], t)).chain([0.0]).collect();
        let mut p_count = vec![0.0; k + 1];
        let mut kept8 = 1.0;
        for (j, p) in p_count.iter_mut().enumerate() {
            let pj = if j < k { prob(&probs8[j], drafts8[j] as usize) } else { 1.0 };
            *p = kept8 * (1.0 - if j < k { pj } else { 0.0 });
            kept8 *= pj;
        }
        let p_draft = p_first[0];
        let p_rejected: Vec<f64> = p_first.iter().enumerate().map(|(i, &p)| if i == 0 { 0.0 } else { p / (1.0 - p_draft) }).collect();
        let n_rejected = count[0] as f64;
        let tests = [
            ("first token", chi2_test(&first, &p_first, n)),
            ("accepted count", chi2_test(&count, &p_count, n)),
            ("token on rejection at row 0", chi2_test(&rejected, &p_rejected, n_rejected)),
        ];
        for (what, (stat, _, p)) in &tests {
            if stat.is_nan() || *p < 0.001 {
                failures.push(format!("eight-token fixture, {what}: chi-squared p-value {p:.2e} below 0.001"));
            }
        }
        let draft1_rate = (n - n_rejected) / n;
        let eight = format!("eight-token fixture, draft 1 at p {p_draft:.4} after rounding kept in {draft1_rate:.4} of {ROUNDS} rounds; {}",
            tests.iter().map(|(what, (stat, bins, p))| format!("{what} chi-squared {stat:.1} over {bins} bins (p {p:.3})")).collect::<Vec<_>>().join(", "));

        // Two near-certain drafts, each against one alternative of logit 0, which every row must keep:
        // at T = 1e-307, far below f32's least positive T (the kernels use that), a logit of 20; and
        // at T = 3 x 2^-70, a logit of 3, where 1/T rounds so that z x (1/T) - max computed as one
        // multiply-add is -65536, not 0 (codex-review fp:644acf121a2a): both kernels round z/T alone.
        for (t_tiny, z_tiny, what) in [(1e-307f64, 20.0f32, "T 1e-307, logit 20"), (3.0 * 2f64.powi(-70), 3.0, "T 3 x 2^-70, logit 3")] {
            let mut tiny_logits = vec![0xff80u16; rows * vocab];
            for r in 0..rows {
                tiny_logits[r * vocab + ids(r)[0]] = f2bf(z_tiny);
                tiny_logits[r * vocab + ids(r)[1]] = f2bf(0.0);
            }
            let (dtl, dtt) = (s.memcpy_stod(&tiny_logits)?, s.memcpy_stod(&[t_tiny])?);
            let mut dtoff = s.memcpy_stod(&[offset0])?;
            let mut tst = State::new(k, 64, 1);
            let mut tdev = Dev::upload(&s, &tst)?;
            let mut tp = s.alloc_zeros::<u8>(rows * blocks * ROW_PARTIAL_BYTES)?;
            unsafe {
                s.launch_builder(fp).arg(&dtl).arg(&dtt).arg(&dseed).arg(&dtoff).arg(&dd).arg(&mut tp).launch(cfg(kp.grid, kp.block, 0))?;
                s.launch_builder(fs).arg(&dd).arg(&tp).arg(&dtt).arg(&dseed).arg(&mut dtoff).arg(&ds).arg(&mut tdev.token).arg(&mut tdev.pos)
                    .arg(&mut tdev.remaining).arg(&mut tdev.finished).arg(&mut tdev.history).arg(&mut tdev.accepted).arg(&mut tdev.ring_slot)
                    .arg(&mut tdev.ring).arg(&mut tdev.counters).arg(&mut tdev.rounds).arg(&mut tdev.next).launch(cfg(ks.grid, ks.block, 0))?;
            }
            let tiny_e: Vec<i32> = (0..rows).map(|r| ids(r)[0] as i32).collect();
            tst.finish(&tiny_e, &[]);
            let tiny_got = tdev.download(&s)?;
            if tiny_got != tst {
                failures.push(format!("{what}: emitted {:?}, want {tiny_e:?}", &tiny_got.ring[1..2 + k]));
            }
        }
        // Timed: `accept_sampled` alone (`sample_rows_partials` has its own row) over the last
        // round's partials, on a state with room for the rounds.
        let us = if self.o.bench {
            let n = (WARMUPS + BENCH_ROUNDS) as usize;
            let mut t = State::new(k, 40 + 2 + n * (k + 1), n);
            t.remaining = i32::MAX;
            let mut tdev = Dev::upload(&s, &t)?;
            let mut toff = s.memcpy_stod(&[offset0])?;
            Some(time_us(&s, BENCH_ROUNDS, |_| {
                unsafe {
                    s.launch_builder(fs).arg(&dd).arg(&dp).arg(&dt).arg(&dseed).arg(&mut toff).arg(&ds).arg(&mut tdev.token).arg(&mut tdev.pos)
                        .arg(&mut tdev.remaining).arg(&mut tdev.finished).arg(&mut tdev.history).arg(&mut tdev.accepted).arg(&mut tdev.ring_slot)
                        .arg(&mut tdev.ring).arg(&mut tdev.counters).arg(&mut tdev.rounds).arg(&mut tdev.next).launch(cfg(ks.grid, ks.block, 0))?;
                }
                Ok(())
            })?)
        } else { None };
        self.push("accept_sampled", format!("k {k}, T {temp}: {REPLAYED} rounds replayed exactly; {ROUNDS} rounds from offset {offset0}, \
            chi-squared {stat:.1} over {bins} bins (p {p_value:.3}, pass at 0.001 or above), drafts kept by position {}; {eight}; \
            T 1e-307 (logit 20) and T 3 x 2^-70 (logit 3) keep every draft; {}",
            accept_rate.join("/"), if failures.is_empty() { "ok".to_string() } else { failures.join("; ") }),
            if failures.is_empty() { 0.0 } else { f64::INFINITY }, us, 0.0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chi_squared_test_pools_small_bins_and_fails_impossible_counts() {
        // A fair four-sided die, exactly as expected: statistic 0.
        let (stat, bins, p) = chi2_test(&[250, 250, 250, 250], &[0.25; 4], 1000.0);
        assert_eq!((stat, bins, p), (0.0, 4, 1.0));
        // Two bins expected below 5 are pooled into one.
        assert_eq!(chi2_test(&[497, 497, 3, 3], &[0.497, 0.497, 0.003, 0.003], 1000.0).1, 3);
        // A count where the probability is 0 fails, and a lopsided count fails at 0.001.
        assert_eq!(chi2_test(&[500, 499, 1], &[0.5, 0.5, 0.0], 1000.0).2, 0.0);
        assert!(chi2_test(&[600, 400], &[0.5, 0.5], 1000.0).2 < 0.001);
    }

    #[test]
    fn chi_squared_p_values_match_tables() {
        // 0.999 quantiles from standard tables give p = 0.001; 0.5 quantiles give 0.5.
        for (stat, df, want) in [(29.588, 10, 1e-3), (37.697, 15, 1e-3), (59.703, 30, 1e-3), (149.449, 100, 1e-3), (9.342, 10, 0.5),
            (14.339, 15, 0.5), (2.0, 2, (-1f64).exp())] {
            let got = chi2_p_value(stat, df);
            assert!((got - want).abs() / want < 2e-3, "df {df}, statistic {stat}: {got} against {want}");
        }
        assert_eq!((chi2_p_value(0.0, 5), chi2_p_value(f64::INFINITY, 5)), (1.0, 0.0));
        assert!((ln_gamma(5.0) - 24f64.ln()).abs() < 1e-12 && (ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
    }

    #[test]
    fn the_host_round_end_truncates_at_the_budget_and_the_first_stop() {
        let mut st = State::new(4, 64, 4);
        st.remaining = 2;
        // Two drafts kept and a row 2 token, cut by a budget of 2: row 1's state is kept (the
        // pending token 6 is draft 2), and only draft 1 counts as accepted.
        st.finish(&[5, 6, 7], &[]);
        assert_eq!((st.pos, st.token, st.remaining, st.finished, st.accepted), (42, 6, 0, 1, 1));
        assert_eq!(&st.ring[..6], &[2, 5, 6, -7, -7, -7]);
        assert_eq!((&st.history[41..44], st.counters.as_slice(), st.rounds), (&[5, 6, -7][..], &[1, 0, 0, 0][..], 1));
        // The next round's catch-up tokens are every token the round produced, past the budget too,
        // and no slot keeps the buffer's -7: the rest repeat the last token.
        assert_eq!(st.next, [5, 6, 7, 7, 7]);
        st.remaining = 10;
        st.finished = 0;
        // Cut by the stop token 9 (draft 2): row 1's state again.
        st.finish(&[8, 9, 10], &[-1, 9]);
        assert_eq!((st.pos, st.token, st.remaining, st.finished, st.ring_slot, st.accepted), (44, 9, 8, 1, 2, 1));
        assert_eq!(&st.ring[6..9], &[2, 8, 9]);
        assert_eq!(st.counters, [2, 0, 0, 0]);
        assert_eq!(st.next, [8, 9, 10, 10, 10]);
        // A whole round keeps row j: four drafts and the row 4 token.
        st.remaining = 10;
        st.finished = 0;
        st.finish(&[1, 2, 3, 4, 5], &[]);
        assert_eq!((st.accepted, st.pos, st.token), (4, 49, 5));
        assert_eq!(st.counters, [3, 1, 1, 1]);
    }

    #[test]
    fn row_probabilities_follow_temperature_and_infinities() {
        let mut row = vec![0xff80u16; 8];
        row[2] = f2bf(0.0);
        row[5] = f2bf(-0.7);
        let p = row_probs(&row, 0.7);
        let want = 1.0 / (1.0 + (-1f64).exp());
        assert!((prob(&p, 2) - want).abs() < 1e-3 && (prob(&p, 5) - (1.0 - want)).abs() < 1e-3);
        row[6] = 0x7f80;
        row[7] = 0x7f80;
        row[0] = 0x7fc0;
        assert_eq!(row_probs(&row, 0.7), vec![(6, 0.5), (7, 0.5)]);
    }
}

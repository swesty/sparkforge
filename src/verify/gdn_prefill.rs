//! `gdn_prefill`, a Gated DeltaNet layer over a prompt chunk (OpenSpec change `add-gdn-prefill`,
//! gpu-verification): against f64, against decode's kernels token by token, split against whole, and on
//! crafted tokens. An error is taken over the head's largest value, because the blocked form's
//! errors follow the head's largest state and not each element.
use super::moe_prefill::par_map;
use super::mx8_rows::{exact, Mx8Rows};
use super::{cfg, kernel, state_drift, time_us_cold, to_f32, Ctx};
use crate::codegen::GDN_PREFILL_MX8_KERNEL;
use crate::fp4::Rng;
use crate::gdn::{same_bits, Chunk, Params, Shape};
use crate::gdn_prefill::{GdnChunk, GdnPrefill, GdnWeights};
use crate::hc::f2bf;
use crate::input_prefill::{Rows, Span};
use crate::moe_prefill::MEASURED_DRAM_GBS;
use anyhow::{Context, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr, PushKernelArg};
use std::cell::Cell;
use std::f64::consts::TAU;
use std::sync::Arc;

const ROW: &str = "gdn_prefill";
/// Prompt lengths around the convolution's reach and a block, on every head.
const LENGTHS: [usize; 7] = [1, 2, 3, 15, 16, 17, 100];
/// The longest chunk compared with f64 on every head.
const SHORT: usize = 100;
/// Heads compared with f64 at a longer planned length.
const LONG_HEADS: usize = 8;
/// Limits on the root mean square error of a head's outputs and state over the plan's tokens, from this many
/// tokens on. The largest error allows for one rare output and cannot tell the kernel's TF32 operands
/// from BF16 ones; the mean can. On spark-5 the kernel gives at most 2.0e-3 (mostly the BF16 output's own
/// rounding) and 2.9e-4, and rounding any one of D, (I + L)^-1, M or the unrounded o wrongly passes a limit.
const RMS_TOKENS: usize = 1024;
const OUT_RMS: f64 = 2.2e-3;
const STATE_RMS: f64 = 4.5e-4;
/// What the output and the new convolution state hold before a call: a BF16 NaN that no arithmetic
/// produces.
const POISON: u16 = 0xffff;

fn span<T: DeviceRepr>(s: &CudaStream, b: &CudaSlice<T>) -> Span {
    Span { ptr: b.device_ptr(s).0, bytes: (b.len() * size_of::<T>()) as u64 }
}

fn unif(rng: &mut Rng, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * (rng.next() >> 11) as f64 / (1u64 << 53) as f64
}

/// The two distributions of the raw projections and gates.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// Decode's operands: positive, so strongly correlated keys, and decays from 0.1 to 0.998.
    Uniform,
    /// Normal projections, so nearly independent keys, and decays near 0.17.
    Normal,
}

fn chunk(sh: &Shape, kind: Kind, tokens: usize, seed: u64) -> Chunk {
    let rng = &mut Rng(seed | 1);
    let mut params = Params::random(sh, rng);
    if kind == Kind::Normal {
        params.a_log.fill_with(|| f2bf(unif(rng, 1.2, 1.5).ln()));
        params.dt_bias.fill(f2bf(1.0));
    }
    let raw = move |rng: &mut Rng| match kind {
        Kind::Uniform => f2bf(unif(rng, -0.28, 2.0)),
        Kind::Normal => f2bf((-2.0 * unif(rng, 1e-12, 1.0).ln()).sqrt() * (TAU * unif(rng, 0.0, 1.0)).cos()),
    };
    // Mostly the newest tap, so the convolution keeps the distribution.
    let filter = (0..4 * sh.qkv()).map(|i| f2bf(if i % 4 == 3 { unif(rng, 0.75, 1.0) } else { unif(rng, -0.25, 0.25) })).collect();
    let conv = (0..3 * sh.qkv()).map(|_| raw(rng)).collect();
    let state = (0..sh.state_len()).map(|_| unif(rng, -0.1, 0.1) as f32).collect();
    let base = rng.next();
    let rows = par_map(tokens, |t| {
        let mut rng = Rng(base.wrapping_add((t as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1);
        (0..8).for_each(|_| { rng.next(); });
        let mut row: Vec<u16> = (0..sh.qkv()).map(|_| raw(&mut rng)).collect();
        row.extend((0..sh.vd()).map(|_| f2bf(unif(&mut rng, -4.0, 4.0))));
        row.extend((0..2 * sh.value_heads).map(|_| f2bf(unif(&mut rng, -1.0, 1.0))));
        row
    }).concat();
    let mut c = Chunk { shape: *sh, params, filter, conv, state, rows };
    c.avoid_ties();
    c
}

/// What a chunk leaves behind. `clean` is false if a call wrote past its last row.
struct Out {
    y: Vec<u16>,
    conv: Vec<u16>,
    state: Vec<f32>,
    clean: bool,
}

/// Both forms of the kernel, and what the MXFP8 one's runs showed: every chunk goes through both.
struct Forms<'a> {
    run: GdnPrefill<'a>,
    chunks: Cell<usize>,
    /// Bytes of the MXFP8 form's output that differ from the host quantizer of the BF16 form's.
    bytes: Cell<usize>,
    /// Chunks whose states differ between the forms after any of their parts.
    states: Cell<usize>,
}

/// One chunk's operands on the device; `y` has one row more than the chunk.
struct Device {
    weights: [CudaSlice<u16>; 4],
    rows: CudaSlice<u16>,
    conv: CudaSlice<u16>,
    tail: CudaSlice<u16>,
    state: CudaSlice<f32>,
    y: CudaSlice<u16>,
}

impl Device {
    fn new(s: &Arc<CudaStream>, c: &Chunk) -> Result<Self> {
        Ok(Self {
            weights: [s.memcpy_stod(&c.filter)?, s.memcpy_stod(&c.params.a_log)?, s.memcpy_stod(&c.params.dt_bias)?, s.memcpy_stod(&c.params.norm)?],
            rows: s.memcpy_stod(&c.rows)?, conv: s.memcpy_stod(&c.conv)?, tail: s.memcpy_stod(&vec![POISON; c.conv.len()])?,
            state: s.memcpy_stod(&c.state)?, y: s.memcpy_stod(&vec![POISON; (c.tokens() + 1) * c.shape.vd()])?,
        })
    }

    /// The operands of the part that starts at token `at`.
    fn part(&self, s: &CudaStream, sh: &Shape, at: usize) -> (GdnWeights, GdnChunk) {
        let from = |b: &CudaSlice<u16>, width: usize| {
            let (x, skip) = (span(s, b), (at * width * 2) as u64);
            Span { ptr: x.ptr + skip, bytes: x.bytes - skip }
        };
        let [conv, a_log, dt_bias, norm] = [0, 1, 2, 3].map(|i| span(s, &self.weights[i]));
        (GdnWeights { conv, a_log, dt_bias, norm },
            GdnChunk { projection: from(&self.rows, sh.in_rows()), conv_state: span(s, &self.conv), conv_tail: span(s, &self.tail), state: span(s, &self.state), y: Rows::Bf16(from(&self.y, sh.vd())) })
    }
}

/// Runs `c` in the parts that end at `ends`, through both forms of the kernel, and returns the BF16 one's outputs.
fn launch(forms: &Forms, s: &Arc<CudaStream>, c: &Chunk, ends: &[usize]) -> Result<Out> {
    let run = &forms.run;
    let mut d = Device::new(s, c)?;
    // The convolution state and the state that each part leaves for the next one.
    let states = |d: &Device| anyhow::Ok((s.memcpy_dtov(&d.conv)?, s.memcpy_dtov(&d.state)?));
    let (mut at, mut clean, mut after) = (0, true, vec![]);
    for &end in ends {
        s.memcpy_htod(&vec![POISON; c.conv.len()], &mut d.tail)?;
        let (w, x) = d.part(s, &c.shape, at);
        // SAFETY: the ranges are `d`'s live allocations, read back below before they are freed.
        unsafe { run.run(&w, &x, (end - at) as u32)? };
        // Now, because the next part writes these rows.
        clean &= s.memcpy_dtov(&d.y.slice(end * c.shape.vd()..))?.iter().all(|&v| v == POISON);
        after.push(states(&d)?);
        at = end;
    }
    let mut y = s.memcpy_dtov(&d.y)?;
    y.truncate(c.tokens() * c.shape.vd());
    let out = Out { y, conv: s.memcpy_dtov(&d.conv)?, state: s.memcpy_dtov(&d.state)?, clean };

    let (mut q, vd) = (Device::new(s, c)?, c.shape.vd());
    let rows = Mx8Rows::new(s, c.tokens() + 1, vd)?;
    let (mut at, mut differ, mut same) = (0, 0, true);
    for (&end, (conv, state)) in ends.iter().zip(&after) {
        s.memcpy_htod(&vec![POISON; c.conv.len()], &mut q.tail)?;
        let (w, x) = q.part(s, &c.shape, at);
        // SAFETY: as above.
        unsafe { run.run(&w, &GdnChunk { y: rows.from(s, at), ..x }, (end - at) as u32)? };
        // Every row so far, because a part must also leave the ones before it alone.
        differ += rows.differ(s, &out.y[..end * vd])?;
        // After every part, because a later one overwrites the convolution state.
        let got = states(&q)?;
        same &= got.0 == *conv && same_bits(&got.1, state);
        at = end;
    }
    forms.chunks.set(forms.chunks.get() + 1);
    forms.bytes.set(forms.bytes.get() + differ);
    forms.states.set(forms.states.get() + usize::from(!same));
    Ok(out)
}

/// Errors of a chunk, the worst over its heads.
#[derive(Clone, Copy, Default)]
struct Errs {
    /// An output's, over the head's largest output at that token.
    out: f64,
    /// A state value's, over the head's largest.
    state: f64,
    /// The root mean square over a head's outputs and over its state, relative to that of the values.
    out_rms: f64,
    state_rms: f64,
}

impl Errs {
    const WRONG: Errs = Errs { out: f64::INFINITY, state: f64::INFINITY, out_rms: f64::INFINITY, state_rms: f64::INFINITY };
    fn max(self, e: Errs) -> Errs {
        Errs { out: self.out.max(e.out), state: self.state.max(e.state), out_rms: self.out_rms.max(e.out_rms), state_rms: self.state_rms.max(e.state_rms) }
    }
    fn worst(self) -> f64 {
        self.out.max(self.state)
    }
}

/// `|got - want| / |want|` in the 2-norm.
fn rms<'a>(pairs: impl Iterator<Item = (f32, &'a f64)>) -> f64 {
    let (e, w) = pairs.fold((0.0, 0.0), |(e, w), (g, v)| (e + (f64::from(g) - v).powi(2), w + v * v));
    if w > 0.0 { (e / w).sqrt() } else { 0.0 }
}

/// Head `hv` of `got` against its outputs and state.
fn head_err(sh: &Shape, got: &Out, hv: usize, y: &[f64], state: &[f64]) -> Errs {
    let (dv, n) = (sh.value_head_dim, sh.value_head_dim * sh.key_head_dim);
    let row = |t: usize| to_f32(&got.y[t * sh.vd() + hv * dv..][..dv]);
    let gpu = &got.state[hv * n..][..n];
    Errs {
        out: y.chunks_exact(dv).enumerate().map(|(t, want)| state_drift(&row(t), want)).fold(0.0, f64::max), state: state_drift(gpu, state),
        out_rms: rms(y.chunks_exact(dv).enumerate().flat_map(|(t, want)| row(t).into_iter().zip(want))), state_rms: rms(gpu.iter().copied().zip(state)),
    }
}

/// [`head_err`] over `heads` against f64, infinite if the call wrote past the chunk, left a value
/// unwritten or non-finite on any head, or got the convolution state wrong.
fn against_f64(c: &Chunk, got: &Out, heads: &[usize], eps: f64) -> Result<Errs> {
    if !got.clean || got.conv != c.conv_after() || to_f32(&got.y).iter().chain(&got.state).any(|v| !v.is_finite()) {
        return Ok(Errs::WRONG);
    }
    let errs = par_map(heads.len(), |i| c.head(heads[i], eps).map(|(y, state)| head_err(&c.shape, got, heads[i], &y, &state)));
    errs.into_iter().try_fold(Errs::default(), |a, e| e.map(|e| a.max(e)))
}

/// The errors of one device run against another, as [`head_err`]; infinite if the convolution states differ.
fn against_device(sh: &Shape, got: &Out, want: &Out) -> Errs {
    if !got.clean || !want.clean || got.conv != want.conv || got.y.len() != want.y.len() {
        return Errs::WRONG;
    }
    let (y, n) = (to_f32(&want.y), sh.value_head_dim * sh.key_head_dim);
    par_map(sh.value_heads, |hv| {
        let head: Vec<f64> = y.chunks_exact(sh.vd()).flat_map(|r| &r[hv * sh.value_head_dim..][..sh.value_head_dim]).map(|&v| f64::from(v)).collect();
        let state: Vec<f64> = want.state[hv * n..][..n].iter().map(|&v| f64::from(v)).collect();
        head_err(sh, got, hv, &head, &state)
    }).into_iter().fold(Errs::default(), Errs::max)
}

/// A crafted token: values of every key head's q and k before the SiLU (which keeps large ones), v,
/// a and b of every value head, and the state each row starts from. `a` holds for every token.
struct Edge {
    name: &'static str,
    state: &'static [(usize, f32)],
    /// Row `r`'s state starts `r` columns on. Equal rows give equal outputs, which all cancel at
    /// a token whose q is nearly orthogonal to the state. A 2^80 state drowns v, so such a token has
    /// no output to take an error over.
    diagonal: bool,
    q: &'static [(usize, f64)],
    k: &'static [(usize, f64)],
    v: f64,
    a: f64,
    b: f64,
    a_log: f64,
    dt: f64,
}

/// `silu(ONE) = 1`.
const ONE: f64 = 1.2784645;
const E64: f64 = 18_446_744_073_709_551_616.0;
const PLAIN: Edge = Edge { name: "", state: &[(0, 1.0)], diagonal: false, q: &[(0, ONE)], k: &[], v: 0.0, a: 0.0, b: 0.0, a_log: 0.0, dt: 0.0 };

/// Decode's crafted steps that the blocked form covers (`Ctx::gdn_recurrence` says what each is for).
fn edges() -> [Edge; 7] {
    let e127 = 2f64.powi(127);
    [
        Edge { name: "2^80 state", state: &[(0, 1.208_925_8e24)], diagonal: true, ..PLAIN },
        Edge { name: "2^64 q", q: &[(0, E64)], ..PLAIN },
        Edge { name: "2^64 k", k: &[(0, E64)], v: ONE, b: 64.0, ..PLAIN },
        Edge { name: "huge gate", a: -128.0, a_log: 128.0, ..PLAIN },
        Edge { name: "huge gate input", a: e127, dt: e127, a_log: -89.0, ..PLAIN },
        Edge { name: "cancelled gate", a: -(2f64.powi(100)), dt: -1.0, a_log: 2f64.powi(100), ..PLAIN },
        Edge { name: "-inf gate input", k: &[(0, ONE)], a: f64::NEG_INFINITY, a_log: 128.0, ..PLAIN },
    ]
}

/// `e` as token `at` of `tokens`, the others being ordinary tokens under `e`'s gate.
fn craft(sh: &Shape, e: &Edge, at: usize, tokens: usize, seed: u64) -> Chunk {
    let mut c = chunk(sh, Kind::Uniform, tokens, seed);
    let (dk, vh, rows) = (sh.key_head_dim, sh.value_heads, sh.in_rows());
    c.params = Params { a_log: vec![f2bf(e.a_log); vh], dt_bias: vec![f2bf(e.dt); vh], norm: vec![f2bf(1.0); sh.value_head_dim] };
    c.filter = (0..4 * sh.qkv()).map(|i| f2bf(if i % 4 == 3 { 1.0 } else { 0.0 })).collect();
    let row = |i: usize| if e.diagonal { i / dk % sh.value_head_dim } else { 0 };
    c.state = (0..sh.state_len()).map(|i| e.state.iter().find(|s| (s.0 + row(i)) % dk == i % dk).map_or(0.0, |s| s.1)).collect();
    c.avoid_ties();
    for t in 0..tokens {
        c.rows[t * rows + sh.qkv() + sh.vd()..][..vh].fill(f2bf(e.a));
    }
    let x = &mut c.rows[at * rows..(at + 1) * rows];
    x[..sh.qkv() + sh.vd()].fill(0);
    for h in 0..sh.key_heads {
        e.q.iter().for_each(|&(j, v)| x[h * dk + j] = f2bf(v));
        e.k.iter().for_each(|&(j, v)| x[sh.qk() + h * dk + j] = f2bf(v));
    }
    x[2 * sh.qk()..sh.qkv()].fill(f2bf(e.v));
    x[sh.qkv() + sh.vd() + vh..].fill(f2bf(e.b));
    c
}

/// One token whose q is nearly orthogonal to every state row: 3 x_c - 3 x_c for 64 pairs of columns, except a
/// remainder of 3 (cos of about 5e-5), every state value times 257/256. The BF16 q must reach the tensor core as it is:
/// normalized and rounded to TF32, its terms no longer cancel. So must the state, whose 9 and 10 significant bits fit
/// TF32's 11 but not BF16's 8.
fn orthogonal(sh: &Shape, seed: u64) -> Chunk {
    let mut c = craft(sh, &Edge { a: -64.0, state: &[], q: &[], ..PLAIN }, 0, 1, seed);
    let (dk, half, rng) = (sh.key_head_dim, sh.key_head_dim / 2, &mut Rng(seed | 1));
    for (i, v) in c.state.iter_mut().enumerate() {
        *v = [1.0, -2.0, 4.0, 0.5][i / dk % 4] * (257.0 / 256.0) * if i % dk < half { 3.0 } else { -1.0 };
    }
    for h in 0..sh.key_heads {
        for j in 0..half {
            // Both are BF16 values, and large enough that the SiLU leaves them.
            let x = 2.0 * (32 + (rng.next() >> 59)) as f64;
            c.rows[h * dk + j] = f2bf(if j == 0 { x + 1.0 } else { x });
            c.rows[h * dk + half + j] = f2bf(3.0 * x);
        }
    }
    c
}

impl Ctx<'_> {
    pub(super) fn gdn_prefill(&mut self) -> Result<()> {
        let (p, g, e) = (self.p, self.g, self.e);
        let (Some(plan), Some(d)) = (p.gdn_prefill.as_ref(), p.gdn.as_ref()) else { return Ok(()) };
        let run = Forms { run: GdnPrefill::new(p, g, e).context("the plan has a Gated DeltaNet prefill, but its kernels cannot run")?,
            chunks: Cell::new(0), bytes: Cell::new(0), states: Cell::new(0) };
        let s = e.stream().clone();
        let eps = p.model.rms_eps;
        let sh = Shape { key_heads: d.key_heads as usize, value_heads: d.value_heads as usize, key_head_dim: d.key_head_dim as usize, value_head_dim: d.value_head_dim as usize };
        let longest = plan.tokens as usize;
        let all: Vec<usize> = (0..sh.value_heads).collect();
        // From the first head to the last.
        let some: Vec<usize> = (0..LONG_HEADS.min(sh.value_heads)).map(|i| i * (sh.value_heads - 1) / (LONG_HEADS.min(sh.value_heads) - 1).max(1)).collect();
        let (mut worst, mut long) = (0f64, Errs::default());
        let lengths: Vec<usize> = LENGTHS.into_iter().filter(|&t| t < longest).chain([longest]).collect();
        let sampled = longest > SHORT;
        let ran = format!("{:?} tok on {} heads{}", &lengths[..lengths.len() - usize::from(sampled)], all.len(),
            if sampled { format!(" and {longest} on {}, split on all", some.len()) } else { String::new() });

        for kind in [Kind::Uniform, Kind::Normal] {
            let (mut out, mut state) = ((0f64, 0), (0f64, 0));
            for &tokens in &lengths {
                let c = chunk(&sh, kind, tokens, self.rng.next_u64());
                let got = launch(&run, &s, &c, &[tokens])?;
                let mut e = against_f64(&c, &got, if tokens <= SHORT { &all } else { &some }, eps)?;
                if tokens > SHORT {
                    // Every head, which f64 is too slow for. The state is updated in place, so a value the kernel leaves
                    // alone still looks like one. A second call for the last tokens starts from the first one's state and
                    // gives the whole chunk's bits only if both wrote all of it.
                    let split = launch(&run, &s, &c, &[(tokens - 1) / 16 * 16, tokens])?;
                    if !(split.clean && split.y == got.y && split.conv == got.conv && same_bits(&split.state, &got.state)) {
                        e = Errs::WRONG;
                    }
                }
                if e.out > out.0 { out = (e.out, tokens); }
                if e.state > state.0 { state = (e.state, tokens); }
                if tokens == longest { long = long.max(e); }
            }
            let err = out.0.max(state.0);
            self.push(ROW, format!("{kind:?} operands, {ran}: output {:.2e} at {} tok, state {:.1e} at {}; conv state {}",
                out.0, out.1, state.0, state.1, if err.is_finite() { "bitwise" } else { "or a write WRONG" }), err, None, 0.0);
            worst = worst.max(err);
        }
        if longest >= RMS_TOKENS {
            // As a share of the limits, on `verify`'s scale.
            let err = (long.out_rms / OUT_RMS).max(long.state_rms / STATE_RMS) * super::TOL;
            self.push(ROW, format!("{longest} tok, root mean square over a head: output {:.2e} (limit {OUT_RMS:.2e}), state {:.2e} (limit {STATE_RMS:.2e}), the larger share of its limit reported",
                long.out_rms, long.state_rms), err, None, 0.0);
            worst = worst.max(err);
        }
        worst = worst.max(self.gdn_split(&run, &sh)?).max(self.gdn_crafted(&run, &sh, eps)?);
        if longest >= 100 {
            worst = worst.max(self.gdn_against_decode(&run, &sh)?);
        }
        let (bytes, states) = (run.bytes.get(), run.states.get());
        let folded = exact(bytes + states);
        self.push(GDN_PREFILL_MX8_KERNEL, format!("each of the {} chunks above: {bytes} bytes differ from the host quantizer of {ROW}'s output, {states} chunks' states from its states, after every part", run.chunks.get()), folded, None, 0.0);
        if self.o.bench {
            let c = chunk(&sh, Kind::Uniform, longest, self.rng.next_u64());
            let dev = Device::new(&s, &c)?;
            let (w, x) = dev.part(&s, &sh, 0);
            // SAFETY: the ranges are `dev`'s live allocations.
            let t = time_us_cold(&s, self.ev()?, || unsafe { run.run.run(&w, &x, plan.tokens) })?;
            let rows = Mx8Rows::new(&s, longest, sh.vd())?;
            let q = GdnChunk { y: rows.from(&s, 0), ..x };
            // SAFETY: as above.
            let tq = time_us_cold(&s, self.ev()?, || unsafe { run.run.run(&w, &q, plan.tokens) })?;
            let bytes = (longest * (sh.in_rows() + sh.vd()) * 2) as f64 + 2.0 * plan.state_bytes as f64;
            let layers = p.model.hybrid.as_ref().map_or(0, |h| h.count(crate::config::LayerKind::LinearAttention));
            let (ms, floor) = (t.median / 1e3, bytes / MEASURED_DRAM_GBS / 1e6);
            self.push(ROW, format!("{longest} tok: bench, {ms:.2} ms a layer, {:.0} ms for {layers} layers; {:.0}% of the {floor:.2} ms floor at {MEASURED_DRAM_GBS} GB/s; {t}", ms * f64::from(layers),
                100.0 * floor / ms), worst, Some(t.median), bytes);
            let written = crate::mx8::rows_bytes(longest as u64, sh.vd() as u64) as f64;
            self.push(GDN_PREFILL_MX8_KERNEL, format!("{longest} tok: bench, {:.2} ms a layer, {:.0} ms for {layers} layers; {tq}", tq.median / 1e3, tq.median / 1e3 * f64::from(layers)),
                worst.max(folded), Some(tq.median), bytes - (longest * sh.vd() * 2) as f64 + written);
        }
        Ok(())
    }

    /// 100 tokens (or the plan's) split at a block's end, which gives the whole chunk's bits, and inside
    /// a block, which moves every later block and may differ by both runs' rounding (1/64 each).
    fn gdn_split(&mut self, run: &Forms, sh: &Shape) -> Result<f64> {
        let s = self.e.stream().clone();
        let tokens = 100.min(run.run.plan.tokens as usize);
        let c = chunk(sh, Kind::Normal, tokens, self.rng.next_u64());
        let whole = launch(run, &s, &c, &[tokens])?;
        let mut worst = 0f64;
        if tokens > 48 {
            let got = launch(run, &s, &c, &[48, tokens])?;
            let same = got.y == whole.y && got.conv == whole.conv && same_bits(&got.state, &whole.state) && got.clean && whole.clean;
            worst = if same { 0.0 } else { f64::INFINITY };
            self.push(ROW, format!("{tokens} tok split at 48: {}", if same { "bitwise" } else { "DIFFERS" }), worst, None, 0.0);
        }
        if tokens > 40 {
            // A filter that takes only the newest token: a wrong convolution state after the first part changes no output and
            // is gone after the second, so only the comparison of the forms' states after every part sees it.
            let mut c = chunk(sh, Kind::Normal, 40, self.rng.next_u64());
            c.filter = (0..4 * sh.qkv()).map(|i| f2bf(if i % 4 == 3 { 1.0 } else { 0.0 })).collect();
            launch(run, &s, &c, &[19, 40])?;
        }
        if tokens > 37 {
            let e = against_device(sh, &launch(run, &s, &c, &[37, tokens])?, &whole);
            self.push(ROW, format!("{tokens} tok split at 37: output {:.1e}, state {:.1e} (limit 1/32, half of it reported)", e.out, e.state), e.worst() / 2.0, None, 0.0);
            worst = worst.max(e.worst() / 2.0);
        }
        Ok(worst)
    }

    /// Decode's kernels run 100 tokens one by one: `gemv_gdn_in_proj` projects random tokens and
    /// convolves them, then `gdn_recurrence`. The chunk gets the same raw projections, which the
    /// decode kernel leaves in the newest column of its convolution state and in its z, a and b rows.
    fn gdn_against_decode(&mut self, run: &Forms, sh: &Shape) -> Result<f64> {
        const TOKENS: usize = 100;
        let s = self.e.stream().clone();
        let gp = self.p.gemv.iter().find(|t| t.linear == "gdn_in_proj" && t.mxfp8).context("the Gated DeltaNet prefill plan needs an MXFP8 gdn_in_proj")?;
        let (project, recur) = (kernel(self.g, self.e, "gemv_gdn_in_proj").context("gemv_gdn_in_proj is not loaded")?, kernel(self.g, self.e, "gdn_recurrence").context("gdn_recurrence is not loaded")?);
        let mut c = chunk(sh, Kind::Normal, 0, self.rng.next_u64());
        let (n, k, qkv, vd) = (sh.in_rows(), gp.k as usize, sh.qkv(), sh.vd());
        let mut ops = crate::mx8::Operands::random(n, k, &mut Rng(self.rng.next_u64() | 1))?;
        // Its two edge scales would make two channels 0 or huge.
        let last = ops.s.len() - 1;
        (ops.s[0], ops.s[last]) = (127, 127);
        let x: Vec<f64> = (0..k).map(|_| f64::from(self.rng.unif())).collect();
        let rms = (ops.reference(&x)?.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        let (dw, ds) = (s.memcpy_stod(&ops.w)?, s.memcpy_stod(&ops.s)?);
        let dev = Device::new(&s, &c)?;
        let [filter, a_log, dt_bias, norm] = [0, 1, 2, 3].map(|i| span(&s, &dev.weights[i]).ptr);
        let (conv, state) = (span(&s, &dev.conv).ptr, span(&s, &dev.state).ptr);
        let (mut fused, mut y) = (s.alloc_zeros::<u16>(n)?, s.alloc_zeros::<u16>(vd)?);
        let mut out = vec![];
        for _ in 0..TOKENS {
            let dx = s.memcpy_stod(&self.rng.bf16_scaled(k, (1.0 / rms) as f32))?;
            // SAFETY: one token's launches over live allocations of the decode kernels' sizes, in place.
            unsafe {
                s.launch_builder(project.1).arg(&dw).arg(&ds).arg(&dx).arg(&mut fused).arg(&filter).arg(&conv).arg(&conv).launch(cfg(project.0.grid, project.0.block, project.0.dyn_smem))?;
                s.launch_builder(recur.1).arg(&fused).arg(&a_log).arg(&dt_bias).arg(&norm).arg(&state).arg(&state).arg(&mut y).launch(cfg(recur.0.grid, recur.0.block, recur.0.dyn_smem))?;
            }
            c.rows.extend(s.memcpy_dtov(&dev.conv)?.chunks_exact(3).map(|v| v[2]));
            c.rows.extend_from_slice(&s.memcpy_dtov(&fused)?[qkv..]);
            out.extend(s.memcpy_dtov(&y)?);
        }
        let decode = Out { y: out, conv: s.memcpy_dtov(&dev.conv)?, state: s.memcpy_dtov(&dev.state)?, clean: true };
        let e = against_device(sh, &launch(run, &s, &c, &[TOKENS])?, &decode);
        let err = e.worst() / 2.0;
        self.push_covering(ROW, &[ROW], format!("{TOKENS} tok against decode token by token: output {:.1e}, state {:.1e} (limit 1/32, half of it reported), conv state {}", e.out, e.state,
            if err.is_finite() { "bitwise" } else { "WRONG" }), err, None, 0.0);
        Ok(err)
    }

    /// Decode's crafted steps, each as a chunk of its own and as token 5 of a block; a decay to 0
    /// at token 3 with ordinary tokens after it; and the update that cancels a state's largest value,
    /// whose state may be off by 1/64 of the value before the update.
    fn gdn_crafted(&mut self, run: &Forms, sh: &Shape, eps: f64) -> Result<f64> {
        let s = self.e.stream().clone();
        let all: Vec<usize> = (0..sh.value_heads).collect();
        let longest = run.run.plan.tokens as usize;
        let mut errs: Vec<(String, Errs)> = vec![];
        for e in edges() {
            for (at, tokens) in [(0, 1), (5, 16)] {
                if tokens <= longest {
                    let c = craft(sh, &e, at, tokens, self.rng.next_u64());
                    errs.push((format!("{} at {at} of {tokens}", e.name), against_f64(&c, &launch(run, &s, &c, &[tokens])?, &all, eps)?));
                }
            }
        }
        if longest >= 20 {
            // u = 128 - 128 = 0 leaves e^-1 a token; a = 0 at token 3 gives g = -e^127.6.
            let mut c = craft(sh, &Edge { a: -128.0, a_log: 128.0, ..PLAIN }, 0, 20, self.rng.next_u64());
            c.rows[3 * sh.in_rows() + sh.qkv() + sh.vd()..][..sh.value_heads].fill(0);
            errs.push(("full decay at 3 of 20".into(), against_f64(&c, &launch(run, &s, &c, &[20])?, &all, eps)?));
        }
        let c = orthogonal(sh, self.rng.next_u64());
        errs.push(("orthogonal q".into(), against_f64(&c, &launch(run, &s, &c, &[1])?, &all, eps)?));
        let mut worst = errs.iter().fold(0f64, |a, e| a.max(e.1.worst()));
        self.push(ROW, format!("crafted tokens on {} heads: {}", all.len(), errs.iter().map(|(n, e)| format!("{n}: output {:.1e}, state {:.1e}", e.out, e.state)).collect::<Vec<_>>().join("; ")), worst, None, 0.0);

        const LARGE: f32 = 16_777_216.0;
        let cancel = Edge { state: &[(0, LARGE), (4, 0.0625)], q: &[(0, 1024.0), (4, 1024.0)], k: &[(0, 1024.0)], a: -64.0, b: 64.0, ..PLAIN };
        let (mut text, mut worst_cancel) = (vec![], 0f64);
        for (at, tokens) in [(0, 1), (5, 16)].into_iter().filter(|c| c.1 <= longest) {
            let c = craft(sh, &cancel, at, tokens, self.rng.next_u64());
            let got = launch(run, &s, &c, &[tokens])?;
            let n = sh.value_head_dim * sh.key_head_dim;
            let off = par_map(all.len(), |hv| {
                c.head(hv, eps).map(|(_, want)| got.state[hv * n..][..n].iter().zip(&want).map(|(&a, b)| if a.is_finite() { (f64::from(a) - b).abs() } else { f64::INFINITY }).fold(0.0, f64::max))
            }).into_iter().try_fold(0f64, |a, e| e.map(|e| a.max(e)))?;
            let finite = got.clean && to_f32(&got.y).iter().all(|v| v.is_finite());
            let err = if finite { off / f64::from(LARGE) } else { f64::INFINITY };
            text.push(format!("at {at} of {tokens} state off by {err:.1e} of it"));
            worst_cancel = worst_cancel.max(err);
        }
        self.push(ROW, format!("an update that cancels a 2^24 state: {}", text.join(", ")), worst_cancel, None, 0.0);
        worst = worst.max(worst_cancel);
        Ok(worst)
    }
}

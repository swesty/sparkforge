//! The HyperConnection mixers over a prompt chunk (OpenSpec change `add-hc-prefill`,
//! gpu-verification): every kernel against f64, each from the device's output of the kernel before
//! it; a split chunk against a whole one; both against the one-token decode kernels; and, bit for bit,
//! streams in tiles against the same streams in rows, and two mixers that store their streams once against
//! two that store them twice.
use super::moe_prefill::par_map;
use super::mx8_rows::{exact, Mx8Rows};
use super::{cfg, gemm_row, kernel, max_err_scaled, time_us_cold, to_f32, Ctx};
use crate::bf12::{self, Layout};
use crate::codegen::{hc_prefill_entries, HC_PREFILL_ONE_PASS_KERNEL, HC_PREFILL_REPACK_KERNEL, HC_PREFILL_SKIP_KERNEL, HC_PREFILL_TWO_KERNEL, HC_PREFILL_UNPACK_KERNEL, HC_PREFILL_UP_MX8_KERNEL};
use crate::hc::{bf16_round, bf2f, f2bf};
use crate::hc_prefill::{DownWeights, HcPrefill, MixerChunk, MixerWeights, PackedRows, Pending};
use crate::input_prefill::{Rows, Span};
use crate::plan::HcPrefillPlan;
use anyhow::{ensure, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr, PushKernelArg};
use std::ops::Range;
use std::sync::Arc;

/// Prompt lengths around the kernels' 128-token tile; the plan's own length is checked too.
const LENGTHS: [usize; 5] = [1, 100, 127, 128, 129];
/// Both halves of every output word before a call: a NaN, so a value the call skips fails its check.
const POISON: u16 = 0xffff;
/// Largest error of a norm factor, relative to its token's largest. Summing 2,560 squares in f32 errs by about 1e-7.
const FACTOR_TOLERANCE: f64 = 1e-5;
const ROW: &str = "hc prefill mixer";
/// Tokens the decode kernels run one by one.
const DECODED: usize = 100;

fn span<T: DeviceRepr>(s: &CudaStream, b: &CudaSlice<T>) -> Span {
    Span { ptr: b.device_ptr(s).0, bytes: (b.len() * size_of::<T>()) as u64 }
}

/// `x` from byte `skip` on.
fn from(x: Span, skip: usize) -> Span {
    Span { ptr: x.ptr + skip as u64, bytes: x.bytes - skip as u64 }
}

/// Which of the model's mixers a chunk goes through.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// No pending block output.
    First,
    Combining,
    /// No injection matrix.
    Final,
}

#[derive(Clone, Copy)]
struct Shape {
    h: usize,
    s: usize,
    l: usize,
    /// Elements of a row of partial sums.
    np: usize,
}

impl Shape {
    fn wide(&self) -> usize {
        self.h * self.s
    }

    /// `rows`, whole tokens' streams, in tiles of `tile` tokens and `k` columns ([`MixerChunk::state`]) in a buffer of `len`
    /// values whose other values are [`POISON`].
    fn tiled(&self, rows: &[u16], (tile, k): (usize, usize), len: usize) -> Vec<u16> {
        let mut out = vec![POISON; len];
        for (t, row) in rows.chunks_exact(self.wide()).enumerate() {
            for (c, piece) in row.chunks_exact(k).enumerate() {
                let (s, step) = (c * k / self.h, c * k % self.h / k);
                out[t / tile * tile * self.wide() + (s * self.h + step * k) * tile + t % tile * k..][..k].copy_from_slice(piece);
            }
        }
        out
    }

    /// What the kernel before the mixer leaves in a buffer of `len` values: the down rows, then the injection rows if there are any,
    /// or with `steps` of k columns those rows' pieces in the one pass's order. Everything else is [`POISON`].
    fn weights(&self, down: &[u16], inject: Option<&[u16]>, steps: Option<usize>, len: usize) -> Vec<u16> {
        let (mut out, wide) = (vec![POISON; len], self.wide());
        for (r, row) in down.chunks_exact(wide).chain(inject.into_iter().flat_map(|i| i.chunks_exact(wide))).enumerate() {
            match steps {
                None => out[r * wide..][..wide].copy_from_slice(row),
                Some(k) => for (i, piece) in row.chunks_exact(k).enumerate() {
                    out[(i * (self.l + self.s) + r) * k..][..k].copy_from_slice(piece);
                },
            }
        }
        out
    }
}

/// Random operands for the longest chunk, on the host.
struct Host {
    state: Vec<u16>,
    block: Vec<u16>,
    injection: Vec<u16>,
    norm: Vec<f32>,
    w_down: Vec<u16>,
    w_inject: Vec<u16>,
    w_up: Vec<u16>,
}

/// A matrix in 12 bits on the device.
struct Packed {
    rows: CudaSlice<u8>,
    table: CudaSlice<u32>,
    escapes: CudaSlice<u32>,
}

impl Packed {
    fn new(s: &Arc<CudaStream>, w: &[u16], n: usize) -> Result<Self> {
        let p = bf12::pack_in(Layout::ByThread, "mixer prefill weights", w, n, w.len() / n)?;
        Ok(Self { rows: s.memcpy_stod(&p.rows)?, table: s.memcpy_stod(&p.table)?, escapes: s.memcpy_stod(&p.escapes)? })
    }

    fn rows(&self, s: &CudaStream) -> PackedRows {
        PackedRows { rows: span(s, &self.rows), table: span(s, &self.table), escapes: span(s, &self.escapes) }
    }
}

/// The operands on the device, and the outputs. Those of the length checks are a whole token tile longer than
/// the longest chunk's: a tile that starts at the chunk's last token still ends one row short of the buffer.
struct Device {
    state: CudaSlice<u16>,
    block: CudaSlice<u16>,
    injection: CudaSlice<u16>,
    norm: CudaSlice<f32>,
    w_down: CudaSlice<u16>,
    w_inject: CudaSlice<u16>,
    w_up: CudaSlice<u16>,
    /// The down and injection matrices in 12 bits.
    packed: Option<[Packed; 2]>,
    /// The same rebuilt, or reordered for the one pass.
    weights: CudaSlice<u16>,
    state_out: CudaSlice<u16>,
    factors: CudaSlice<f32>,
    partials: CudaSlice<f32>,
    activated: CudaSlice<u16>,
    injection_out: CudaSlice<u16>,
    out: CudaSlice<u16>,
    /// The output of the kernel that writes MXFP8, if the plan has it.
    out_mx8: Option<Mx8Rows>,
}

/// Fills a buffer with [`POISON`].
fn poison<T>(s: &Arc<CudaStream>, b: &mut CudaSlice<T>) -> Result<()> {
    let bytes = b.len() * size_of::<T>();
    // SAFETY: fills exactly the allocation's bytes, on the stream that owns it.
    unsafe { cudarc::driver::result::memset_d8_async(b.device_ptr(s).0, 0xff, bytes, s.cu_stream())? };
    Ok(())
}

/// What a call left in the outputs.
struct Outputs {
    state: Vec<u16>,
    factors: Vec<f32>,
    partials: Vec<f32>,
    activated: Vec<u16>,
    injection: Vec<u16>,
    out: Vec<u16>,
}

impl Device {
    /// Outputs of `rows` tokens, and partial sums for a call of `call` tokens plus `spare` elements.
    fn new(s: &Arc<CudaStream>, x: &Host, shape: &Shape, plan: &HcPrefillPlan, rows: usize, call: u32, spare: usize) -> Result<Self> {
        let packed = if plan.unpack {
            Some([Packed::new(s, &x.w_down, shape.l)?, Packed::new(s, &x.w_inject, shape.s)?])
        } else {
            None
        };
        Ok(Self {
            state: s.memcpy_stod(&x.state)?, block: s.memcpy_stod(&x.block)?, injection: s.memcpy_stod(&x.injection)?, norm: s.memcpy_stod(&x.norm)?,
            w_down: s.memcpy_stod(&x.w_down)?, w_inject: s.memcpy_stod(&x.w_inject)?, w_up: s.memcpy_stod(&x.w_up)?, packed,
            weights: s.alloc_zeros((shape.l + shape.s + 1) * shape.wide())?,
            state_out: s.alloc_zeros(rows * shape.wide())?, factors: s.alloc_zeros(rows * shape.s)?,
            partials: s.alloc_zeros(plan.partial_bytes(call) as usize / 4 + spare)?,
            activated: s.alloc_zeros(rows * shape.l)?, injection_out: s.alloc_zeros(rows * shape.s)?, out: s.alloc_zeros(rows * shape.h)?,
            out_mx8: plan.quantize.then(|| Mx8Rows::new(s, rows, shape.h)).transpose()?,
        })
    }

    fn weights(&self, s: &CudaStream, kind: Kind) -> MixerWeights {
        let inject = kind != Kind::Final;
        let down = match &self.packed {
            Some([down, i]) => DownWeights::Packed { down: down.rows(s), inject: inject.then(|| i.rows(s)), weights: span(s, &self.weights) },
            None => DownWeights::Bf16 { down: span(s, &self.w_down), inject: inject.then(|| span(s, &self.w_inject)), weights: Some(span(s, &self.weights)) },
        };
        MixerWeights { norm: span(s, &self.norm), down, up: span(s, &self.w_up) }
    }

    /// The buffers of the part of a chunk that starts at its token `at`.
    fn chunk(&self, s: &CudaStream, shape: &Shape, at: usize, kind: Kind) -> MixerChunk {
        let row = |b: &CudaSlice<u16>, width: usize| from(span(s, b), at * width * 2);
        MixerChunk {
            state: row(&self.state, shape.wide()), state_tiled: false, out_tiled: false,
            pending: (kind != Kind::First).then(|| Pending { block: row(&self.block, shape.h), injection: row(&self.injection, shape.s) }),
            held: None, state_out: Some(row(&self.state_out, shape.wide())), factors: from(span(s, &self.factors), at * shape.s * 4), partials: span(s, &self.partials),
            activated: row(&self.activated, shape.l), injection_out: (kind != Kind::Final).then(|| row(&self.injection_out, shape.s)), out: Rows::Bf16(row(&self.out, shape.h)),
        }
    }

    fn reset(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        for b in [&mut self.state_out, &mut self.activated, &mut self.injection_out, &mut self.out] {
            poison(s, b)?;
        }
        poison(s, &mut self.factors)?;
        poison(s, &mut self.partials)?;
        self.out_mx8.as_mut().map_or(Ok(()), |b| b.reset(s))?;
        poison(s, &mut self.weights)
    }

    /// The outputs in full, and for the combine, down and up kernels whether everything outside
    /// what calls over the tokens `..end`, the last of them of `call` tokens, may write still holds the poison.
    fn read(&self, s: &Arc<CudaStream>, plan: &crate::plan::HcPrefillPlan, shape: &Shape, end: usize, call: usize, kind: Kind) -> Result<(Outputs, [bool; 3])> {
        let o = Outputs { state: s.memcpy_dtov(&self.state_out)?, factors: s.memcpy_dtov(&self.factors)?, partials: s.memcpy_dtov(&self.partials)?,
            activated: s.memcpy_dtov(&self.activated)?, injection: s.memcpy_dtov(&self.injection_out)?, out: s.memcpy_dtov(&self.out)? };
        let clean = |v: &[u16], from: usize| v[from..].iter().all(|&x| x == POISON);
        let clean32 = |v: &[f32], from: usize| v[from..].iter().all(|x| x.to_bits() == u32::MAX);
        let sums = plan.partial_bytes(call as u32) as usize / 4;
        let guards = [
            clean(&o.state, end * shape.wide()) && clean32(&o.factors, end * shape.s),
            clean(&o.activated, end * shape.l) && clean(&o.injection, if kind == Kind::Final { 0 } else { end * shape.s }) && clean32(&o.partials, sums),
            clean(&o.out, end * shape.h),
        ];
        Ok((o, guards))
    }
}

/// The kernel that puts the down weights where the mixer's own kernels read them, if any does.
fn prepares(run: &HcPrefill) -> Option<&'static str> {
    if run.plan.unpack { Some(HC_PREFILL_UNPACK_KERNEL) } else { run.one_pass.then_some(HC_PREFILL_REPACK_KERNEL) }
}

/// Infinite if a guard failed.
fn past(err: f64, clean: bool) -> f64 {
    if clean { err } else { f64::INFINITY }
}

fn worst(errs: Vec<f64>) -> f64 {
    errs.into_iter().fold(0f64, f64::max)
}

fn f64s(v: &[u16]) -> Vec<f64> {
    v.iter().map(|&v| bf2f(v)).collect()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl Ctx<'_> {
    pub(super) fn hc_prefill(&mut self) -> Result<()> {
        let (p, g, e) = (self.p, self.g, self.e);
        let Some(plan) = p.hc_prefill.as_ref() else { return Ok(()) };
        // A kernel missing from the manifest or the module gets no row, which `verify` fails.
        if hc_prefill_entries(plan).iter().any(|k| kernel(g, e, &k.entry).is_none()) {
            return Ok(());
        }
        let run = HcPrefill::new(p, g, e)?;
        let s = e.stream().clone();
        let shape = Shape { h: plan.hidden as usize, s: plan.streams as usize, l: plan.lowrank as usize, np: plan.partial_width() as usize };
        let (longest, wide) = (plan.tokens as usize, shape.wide());
        if plan.unpack {
            self.hc_unpack(&run, &shape)?;
        }
        // Magnitudes like `hc::Operands::random`'s, so every stage's output stays near 1.
        let rng = &mut self.rng;
        let mut host = Host {
            state: rng.bf16_scaled(longest * wide, 1.0), block: rng.bf16_scaled(longest * shape.h, 1.0), injection: rng.bf16_scaled(longest * shape.s, 2.0),
            norm: (0..wide).map(|_| rng.unif() * 0.2).collect(),
            w_down: rng.bf16_scaled(shape.l * wide, 0.02), w_inject: rng.bf16_scaled(shape.s * wide, 0.02), w_up: rng.bf16_scaled(wide * shape.l, 0.06),
        };
        // A state that passes through keeps its zeros' signs.
        (host.state[0], host.state[1]) = (0x8000, 0x0000);
        let rows = longest + plan.down.tokens.max(plan.up.tokens) as usize;
        let mut dev = Device::new(&s, &host, &shape, plan, rows, plan.tokens, shape.np)?;

        // The target's mixer, and the exact one if only the MTP layer's blocks run it.
        self.hc_mixer(&run, &host, &mut dev, &shape)?;
        if plan.exact_too {
            let exact = HcPrefill::exact(p, g, e)?;
            if plan.unpack {
                self.hc_unpack(&exact, &shape)?;
            }
            self.hc_mixer(&exact, &host, &mut dev, &shape)?;
        }
        Ok(())
    }

    /// Every check of one of the plan's mixers.
    fn hc_mixer(&mut self, run: &HcPrefill, host: &Host, dev: &mut Device, shape: &Shape) -> Result<()> {
        let (plan, longest) = (run.plan, run.plan.tokens as usize);
        let mut all = 0f64;
        let (combine, down) = if run.one_pass { (HC_PREFILL_ONE_PASS_KERNEL, HC_PREFILL_ONE_PASS_KERNEL) } else { ("hc_prefill_combine", "hc_prefill_down") };
        for tokens in LENGTHS.into_iter().filter(|&t| t < longest).chain([longest]) {
            let (mut errs, mut differ) = ([0f64; 5], 0);
            for kind in [Kind::First, Kind::Combining, Kind::Final] {
                let (e, wrong) = self.mixer_against_f64(run, host, dev, shape, tokens, kind)?;
                for (a, b) in errs.iter_mut().zip(e) {
                    *a = a.max(b);
                }
                differ += wrong;
            }
            let case = |what: &str| format!("{tokens} tok, first, combining and final mixer: {what}");
            if let Some(first) = prepares(run) {
                self.push(first, case("every weight bitwise"), errs[0], None, 0.0);
            }
            self.push(combine, case("every value and factor"), errs[1], None, 0.0);
            self.push(down, case("sampled rows and columns"), errs[2], None, 0.0);
            self.push("hc_prefill_up", case("sampled rows and columns"), errs[3], None, 0.0);
            if plan.quantize {
                self.push(HC_PREFILL_UP_MX8_KERNEL, case(&format!("{differ} bytes differ from the host quantizer of hc_prefill_up's output")), errs[4], None, 0.0);
            }
            all = errs.iter().fold(all, |a, &b| a.max(b));
        }
        all = all.max(self.mixer_exact_buffers(run, host, shape)?);
        all = all.max(self.mixer_split(run, host, dev, shape)?);
        if run.one_pass {
            all = all.max(self.mixer_tiled(run, host, dev, shape)?);
            all = all.max(self.mixer_pair(run, host, dev, shape)?);
        }
        if self.o.bench {
            self.mixer_bench(run, host, dev, shape, all)?;
        }
        Ok(())
    }

    /// The unpack kernel on matrices planted with escapes at every stream's first and last column and
    /// a row at the escape limit: bitwise the originals, with and without an injection matrix.
    fn hc_unpack(&mut self, run: &HcPrefill, shape: &Shape) -> Result<()> {
        let s = self.e.stream().clone();
        let wide = shape.wide();
        let mut planted = |n: usize| {
            let mut w = self.rng.bf16_scaled(n * wide, 0.02);
            bf12::plant_stream_escapes(&mut w, n, wide, shape.s);
            w
        };
        let (down, inject) = (planted(shape.l), planted(shape.s));
        let (pd, pi) = (Packed::new(&s, &down, shape.l)?, Packed::new(&s, &inject, shape.s)?);
        let mut weights = s.alloc_zeros::<u16>((shape.l + shape.s + 1) * wide)?;
        let none = Span { ptr: 0, bytes: 0 };
        let mut wrong = 0;
        for with in [true, false] {
            poison(&s, &mut weights)?;
            let w = MixerWeights { norm: none, up: none, down: DownWeights::Packed { down: pd.rows(&s), inject: with.then(|| pi.rows(&s)), weights: span(&s, &weights) } };
            // SAFETY: the ranges are the live allocations above, sized for this plan's matrices.
            unsafe { run.prepare(&w)? };
            let got = s.memcpy_dtov(&weights)?;
            let want = shape.weights(&down, with.then_some(&inject), run.one_pass.then_some(run.plan.down.k as usize), got.len());
            wrong += got.iter().zip(&want).filter(|(a, b)| a != b).count();
        }
        let case = format!("{} and {} rows of {wide} with planted escapes, and without the injection rows, {}: {}", shape.l, shape.s, if run.one_pass { "in step order" } else { "as rows" },
            if wrong == 0 { "bitwise".into() } else { format!("{wrong} weights DIFFER") });
        self.push(HC_PREFILL_UNPACK_KERNEL, case, if wrong == 0 { 0.0 } else { f64::INFINITY }, None, 0.0);
        Ok(())
    }

    /// The errors of the unpack or repack, combine, down and up kernels, and of the up that writes MXFP8, over one
    /// chunk, and that last one's wrong bytes. A value written outside the chunk's rows makes its kernel's error infinite.
    fn mixer_against_f64(&mut self, run: &HcPrefill, x: &Host, dev: &mut Device, shape: &Shape, tokens: usize, kind: Kind) -> Result<([f64; 5], usize)> {
        let s = self.e.stream().clone();
        let (h, sn, l, wide, eps) = (shape.h, shape.s, shape.l, shape.wide(), self.p.model.rms_eps);
        dev.reset(&s)?;
        // SAFETY: the ranges are `dev`'s live allocations.
        unsafe { run.mixer(&dev.weights(&s, kind), &dev.chunk(&s, shape, 0, kind), tokens as u32)? };
        let (o, clean) = dev.read(&s, run.plan, shape, tokens, tokens, kind)?;
        let row = |v: &[u16], t: usize, width: usize| v[t * width..][..width].to_vec();
        let mx8 = match &dev.out_mx8 {
            Some(rows) => {
                // SAFETY: as above; the call left every input of the up kernel.
                unsafe { run.up(&dev.weights(&s, kind), &MixerChunk { out: rows.from(&s, 0), ..dev.chunk(&s, shape, 0, kind) }, tokens as u32)? };
                rows.differ(&s, &o.out[..tokens * h])?
            }
            None => 0,
        };

        let unpack = {
            let got = s.memcpy_dtov(&dev.weights)?;
            let want = match prepares(run) {
                Some(_) => shape.weights(&x.w_down, (kind != Kind::Final).then_some(&x.w_inject), run.one_pass.then_some(run.plan.down.k as usize), got.len()),
                None => vec![POISON; got.len()],
            };
            if got == want { 0.0 } else { f64::INFINITY }
        };

        let combine = worst(par_map(tokens, |t| {
            let got = &o.state[t * wide..][..wide];
            let state = &x.state[t * wide..][..wide];
            let state_err = if kind == Kind::First {
                if got == state { 0.0 } else { f64::INFINITY }
            } else {
                let want: Vec<f64> = (0..wide).map(|i| {
                    let g = 2.0 * sigmoid(bf2f(x.injection[t * sn + i / h]) / sn as f64);
                    bf16_round(bf2f(state[i]) + g * bf2f(x.block[t * h + i % h]))
                }).collect();
                max_err_scaled(&to_f32(got), &want)
            };
            let factors: Vec<f64> = got.chunks_exact(h).map(|c| 1.0 / (c.iter().map(|&v| bf2f(v).powi(2)).sum::<f64>() / h as f64 + eps).sqrt()).collect();
            // The factors are f32 arithmetic on the rounded state, so the tolerance for BF16 outputs would hide a wrong sum.
            let factor_err = max_err_scaled(&o.factors[t * sn..][..sn], &factors);
            if factor_err > FACTOR_TOLERANCE { f64::INFINITY } else { state_err.max(factor_err) }
        }));

        // Token t's normalized streams, from the device's combined state and factors.
        let normalized = |t: usize| -> Vec<u16> {
            (0..wide).map(|i| {
                let u = bf2f(o.state[t * wide + i]) * f64::from(o.factors[t * sn + i / h]);
                f2bf(u + u * f64::from(x.norm[i]))
            }).collect()
        };
        // Token t's products with rows of `w`. The one pass rounds bf16(c + c norm) and applies each stream's factor to its
        // sum; otherwise the factor is inside the rounding, as in decode.
        let one_pass = run.one_pass;
        let products = |t: usize, w: &[u16], rows: &[usize]| -> Vec<f64> {
            let (n, f): (Vec<f64>, Vec<f64>) = if one_pass {
                ((0..wide).map(|i| { let c = bf2f(o.state[t * wide + i]); bf16_round(c + c * f64::from(x.norm[i])) }).collect(), (0..sn).map(|q| f64::from(o.factors[t * sn + q])).collect())
            } else {
                (f64s(&normalized(t)), vec![1.0; sn])
            };
            rows.iter().map(|&r| (0..sn).map(|q| f[q] * n[q * h..][..h].iter().zip(&w[r * wide + q * h..][..h]).map(|(a, &b)| a * bf2f(b)).sum::<f64>()).sum()).collect()
        };
        let activate = |y: f64| { let v = bf16_round(y) / sn as f64; v * sigmoid(v) };
        let mut rows = vec![0, 1, 127, 128, tokens / 2, tokens.saturating_sub(2), tokens - 1];
        rows.retain(|&r| r < tokens);
        rows.sort();
        rows.dedup();
        let mut down = 0f64;
        let mut up = 0f64;
        for &t in &rows {
            let n = normalized(t);
            let want: Vec<f64> = products(t, &x.w_down, &(0..l).collect::<Vec<_>>()).into_iter().map(activate).collect();
            down = down.max(max_err_scaled(&to_f32(&row(&o.activated, t, l)), &want));
            if kind != Kind::Final {
                down = down.max(max_err_scaled(&to_f32(&row(&o.injection, t, sn)), &products(t, &x.w_inject, &(0..sn).collect::<Vec<_>>())));
            }
            let logits = gemm_row(&row(&o.activated, t, l), &x.w_up, wide);
            let want: Vec<f64> = (0..h).map(|c| (0..sn).map(|q| sigmoid(bf16_round(logits[q * h + c])) * bf2f(n[q * h + c])).sum::<f64>() / sn as f64).collect();
            up = up.max(max_err_scaled(&to_f32(&row(&o.out, t, h)), &want));
        }
        // Sixteen columns of each output for every token, the first and the last among them.
        let columns = |n: usize| (0..16).map(move |i| i * (n - 1) / 15);
        let dot = |a: &[u16], b: &[u16]| a.iter().zip(b).map(|(&a, &b)| bf2f(a) * bf2f(b)).sum::<f64>();
        let every = par_map(tokens, |t| {
            let (act, inj) = (&o.activated[t * l..][..l], &o.injection[t * sn..][..sn]);
            let got: Vec<u16> = columns(l).map(|c| act[c]).collect();
            let want: Vec<f64> = products(t, &x.w_down, &columns(l).collect::<Vec<_>>()).into_iter().map(activate).collect();
            let err = max_err_scaled(&to_f32(&got), &want);
            if kind == Kind::Final {
                return err;
            }
            let want = products(t, &x.w_inject, &(0..sn).collect::<Vec<_>>());
            err.max(max_err_scaled(&to_f32(inj), &want))
        });
        down = down.max(worst(every));
        let every = par_map(tokens, |t| {
            let (n, act) = (normalized(t), &o.activated[t * l..][..l]);
            let got: Vec<u16> = columns(h).map(|c| o.out[t * h + c]).collect();
            let want: Vec<f64> = columns(h).map(|c| (0..sn).map(|q| {
                let r = q * h + c;
                sigmoid(bf16_round(dot(act, &x.w_up[r * l..][..l]))) * bf2f(n[r])
            }).sum::<f64>() / sn as f64).collect();
            max_err_scaled(&to_f32(&got), &want)
        });
        up = up.max(worst(every));
        Ok(([unpack, past(combine, clean[0]), past(down, clean[1]), past(up, clean[2]), exact(mx8)], mx8))
    }

    /// One token and two token tiles, the second of one row, in buffers of exactly those rows, on states
    /// whose small squares are lost if a kernel adds them one by one to a large sum: in every stream 16
    /// at elements 0, 8, 16 and 24, and 1/256 elsewhere.
    fn mixer_exact_buffers(&mut self, run: &HcPrefill, x: &Host, shape: &Shape) -> Result<f64> {
        let s = self.e.stream().clone();
        let covers: Vec<_> = run.names().into_iter().chain(run.plan.quantize.then_some(HC_PREFILL_UP_MX8_KERNEL)).collect();
        let mut all = 0f64;
        for tokens in [1, run.plan.down.tokens as usize + 1].into_iter().filter(|&t| t <= run.plan.tokens as usize) {
            let host = Host {
                state: (0..tokens * shape.wide()).map(|i| f2bf(if i % shape.h < 32 && i % 8 == 0 { 16.0 } else { 1.0 / 256.0 })).collect(),
                block: x.block[..tokens * shape.h].to_vec(), injection: x.injection[..tokens * shape.s].to_vec(), norm: x.norm.clone(),
                w_down: x.w_down.clone(), w_inject: x.w_inject.clone(), w_up: x.w_up.clone(),
            };
            let mut dev = Device::new(&s, &host, shape, run.plan, tokens, tokens as u32, 0)?;
            let (mut err, mut differ) = (0f64, 0);
            for kind in [Kind::First, Kind::Combining, Kind::Final] {
                let (e, wrong) = self.mixer_against_f64(run, &host, &mut dev, shape, tokens, kind)?;
                (err, differ) = (worst(e.to_vec()).max(err), differ + wrong);
            }
            self.push_covering(ROW, &covers, format!("{tokens} tok in buffers of exactly that size, large and tiny squares: every stage, {differ} MXFP8 bytes wrong"), err, None, 0.0);
            all = all.max(err);
        }
        Ok(all)
    }

    /// A chunk in two parts, and a second whole run, give the first whole run's outputs bitwise, at 100
    /// tokens and at the plan's; and at 100 tokens, or the plan's if fewer, the chunk agrees with the
    /// decode kernels run token by token.
    fn mixer_split(&mut self, run: &HcPrefill, x: &Host, dev: &mut Device, shape: &Shape) -> Result<f64> {
        let s = self.e.stream().clone();
        let (covers, folded) = (run.names(), run.plan.quantize.then_some(HC_PREFILL_UP_MX8_KERNEL));
        let longest = run.plan.tokens as usize;
        let short = longest.min(DECODED);
        let mut lengths = vec![(short, vec![1, 37, 99])];
        if longest > short {
            lengths.push((longest, vec![longest / 2 + 1]));
        }
        let mut all = 0f64;
        for (tokens, mut cuts) in lengths {
            cuts.retain(|&c| c < tokens); // both parts hold a token
            // The outputs of the parts, or None if one wrote outside its rows.
            let mut call = |parts: &[Range<usize>]| -> Result<Option<Outputs>> {
                dev.reset(&s)?;
                let mut last = None;
                for part in parts {
                    // Every part starts its partial sums at the front, so each is held to its own length.
                    poison(&s, &mut dev.partials)?;
                    // SAFETY: the ranges are `dev`'s live allocations.
                    unsafe { run.mixer(&dev.weights(&s, Kind::Combining), &dev.chunk(&s, shape, part.start, Kind::Combining), part.len() as u32)? };
                    let (o, clean) = dev.read(&s, run.plan, shape, part.end, part.len(), Kind::Combining)?;
                    if clean.contains(&false) {
                        return Ok(None);
                    }
                    if let Some(rows) = &dev.out_mx8 {
                        // SAFETY: as above; the call left every input of the up kernel.
                        unsafe { run.up(&dev.weights(&s, Kind::Combining), &MixerChunk { out: rows.from(&s, part.start), ..dev.chunk(&s, shape, part.start, Kind::Combining) }, part.len() as u32)? };
                        // Every row so far: a part must also leave the ones before it alone.
                        if rows.differ(&s, &o.out[..part.end * shape.h])? > 0 {
                            return Ok(None);
                        }
                    }
                    last = Some(o);
                }
                Ok(last)
            };
            // The factors too, as bits: a part that writes before its own rows changes one the part before it has used.
            let bits = |o: &Outputs| o.factors.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            let same = |a: &Outputs, b: &Outputs| a.state == b.state && bits(a) == bits(b) && a.activated == b.activated && a.injection == b.injection && a.out == b.out;
            let whole = call(&[0..tokens])?;
            let mut differ = vec![];
            for (name, parts) in [("a second run".to_string(), vec![0..tokens])].into_iter().chain(cuts.iter().map(|&c| (format!("the split at {c}"), vec![0..c, c..tokens]))) {
                let again = call(&parts)?;
                if !matches!((&whole, &again), (Some(a), Some(b)) if same(a, b)) {
                    differ.push(name);
                }
            }
            let err = if differ.is_empty() { 0.0 } else { f64::INFINITY };
            let both: Vec<_> = covers.iter().copied().chain(folded).collect();
            self.push_covering(ROW, &both, format!("{tokens} tok run twice and split at {cuts:?}: {}",
                if differ.is_empty() { "every output bitwise".into() } else { format!("{} DIFFERS or writes past its rows", differ.join(", ")) }), err, None, 0.0);
            all = all.max(err);
            let (true, Some(whole)) = (tokens == short, whole) else { continue };
            let [Some(down), Some(up)] = ["gemv_hc_down_inject", "gemv_hc_up"].map(|k| kernel(self.g, self.e, k)) else { continue };
            dev.reset(&s)?;
            let mut y = s.alloc_zeros::<u16>(tokens * (shape.l + shape.s).next_multiple_of(8))?;
            let normed = s.alloc_zeros::<u16>(shape.wide())?;
            let stride = y.len() / tokens;
            poison(&s, &mut y)?;
            for t in 0..tokens {
                let c = dev.chunk(&s, shape, t, Kind::Combining);
                let w = dev.weights(&s, Kind::Combining);
                let pending = c.pending.expect("a combining mixer");
                let (row, normed, out) = (from(span(&s, &y), t * stride * 2), span(&s, &normed), from(span(&s, &dev.out), t * shape.h * 2));
                let down_weights: Vec<u64> = match &w.down {
                    DownWeights::Bf16 { down, inject, .. } => vec![down.ptr, inject.expect("not the final mixer").ptr],
                    DownWeights::Packed { down, inject, .. } => [*down, inject.expect("not the final mixer")].iter().flat_map(|p| [p.rows.ptr, p.table.ptr, p.escapes.ptr]).collect(),
                };
                // SAFETY: one token's launches over live allocations.
                unsafe {
                    let mut b = s.launch_builder(down.1);
                    for p in &down_weights {
                        b.arg(p);
                    }
                    b.arg(&c.state.ptr).arg(&pending.block.ptr).arg(&pending.injection.ptr).arg(&w.norm.ptr).arg(&c.state_out.expect("stored").ptr).arg(&normed.ptr).arg(&row.ptr)
                        .launch(cfg(down.0.grid, down.0.block, down.0.dyn_smem))?;
                    s.launch_builder(up.1).arg(&w.up.ptr).arg(&row.ptr).arg(&normed.ptr).arg(&out.ptr).launch(cfg(up.0.grid, up.0.block, up.0.dyn_smem))?;
                }
                s.synchronize()?;
            }
            let (state, out, y) = (s.memcpy_dtov(&dev.state_out)?, s.memcpy_dtov(&dev.out)?, s.memcpy_dtov(&y)?);
            let injection: Vec<u16> = (0..tokens).flat_map(|t| y[t * stride + shape.l..][..shape.s].to_vec()).collect();
            let compare = |a: &[u16], b: &[u16], width: usize| {
                let n = tokens * width;
                (max_err_scaled(&to_f32(&a[..n]), &f64s(&b[..n])), a[..n].iter().zip(&b[..n]).filter(|(a, b)| a != b).count())
            };
            let (es, ds) = compare(&whole.state, &state, shape.wide());
            let (ei, di) = compare(&whole.injection, &injection, shape.s);
            let (eo, dout) = compare(&whole.out, &out, shape.h);
            let err = es.max(ei).max(eo);
            self.push_covering(ROW, &covers, format!("{tokens} tok against decode token by token: state {es:.1e} ({ds} values differ), injection {ei:.1e} ({di}), output {eo:.1e} ({dout})"), err, None, 0.0);
            all = all.max(err);
        }
        ensure!(x.state.len() == longest * shape.wide(), "the operands are for the plan's tokens");
        Ok(all)
    }

    /// The one pass's mixer with its streams in tiles on either side or both gives what it gives with rows, which the f64 checks cover:
    /// every output bitwise, the places of tokens past the chunk still poisoned.
    fn mixer_tiled(&mut self, run: &HcPrefill, x: &Host, dev: &mut Device, shape: &Shape) -> Result<f64> {
        let s = self.e.stream().clone();
        let (longest, tile) = (run.plan.tokens as usize, (run.plan.down.tokens as usize, run.plan.down.k as usize));
        let covers: Vec<_> = run.names().into_iter().chain(run.plan.quantize.then_some(HC_PREFILL_UP_MX8_KERNEL)).collect();
        let state = s.memcpy_stod(&shape.tiled(&x.state, tile, longest.next_multiple_of(tile.0) * shape.wide()))?;
        let mut all = 0f64;
        for tokens in LENGTHS.into_iter().filter(|&t| t < longest).chain([longest]) {
            let (mut differ, mut mx8, mut clean) = (0, 0, true);
            for kind in [Kind::First, Kind::Combining, Kind::Final] {
                let mut rows: Option<Outputs> = None;
                for (state_tiled, out_tiled) in [(false, false), (true, true), (true, false), (false, true)] {
                    dev.reset(&s)?;
                    let c = dev.chunk(&s, shape, 0, kind);
                    let c = MixerChunk { state: if state_tiled { span(&s, &state) } else { c.state }, state_tiled, out_tiled, ..c };
                    // SAFETY: the ranges are live allocations.
                    unsafe { run.mixer(&dev.weights(&s, kind), &c, tokens as u32)? };
                    let (mut o, [state_clean, down_clean, up_clean]) = dev.read(&s, run.plan, shape, tokens, tokens, kind)?;
                    // Tiles pad the state's rows, so the comparison below guards those. Nothing else compares the partial sums.
                    clean &= down_clean && up_clean && (out_tiled || state_clean);
                    if let Some(out) = &dev.out_mx8 {
                        // SAFETY: as above; the call left every input of the up kernel.
                        unsafe { run.up(&dev.weights(&s, kind), &MixerChunk { out: out.from(&s, 0), ..c }, tokens as u32)? };
                        mx8 += out.differ(&s, &o.out[..tokens * shape.h])?;
                    }
                    let Some(rows) = &rows else { rows = Some(o); continue };
                    let want = if out_tiled { shape.tiled(&rows.state[..tokens * shape.wide()], tile, rows.state.len()) } else { std::mem::take(&mut o.state) };
                    let (state, want) = if out_tiled { (&o.state, &want) } else { (&want, &rows.state) };
                    let wrong = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(a, b)| a != b).count();
                    differ += wrong(state, want) + wrong(&o.activated, &rows.activated) + wrong(&o.injection, &rows.injection) + wrong(&o.out, &rows.out)
                        + o.factors.iter().zip(&rows.factors).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                }
            }
            let err = past(exact(differ + mx8), clean);
            self.push_covering(ROW, &covers, format!("{tokens} tok, first, combining and final mixer, streams in tiles in, out and both, against rows: {differ} values and {mx8} MXFP8 bytes differ{}",
                if clean { "" } else { ", WRITES PAST ITS BUFFERS" }), err, None, 0.0);
            all = all.max(err);
        }
        Ok(all)
    }

    /// Two mixers in a row of which only the second stores the streams give what two that both store them give: every output of both,
    /// bitwise. The first has no pending block output or one; the second adds the first's output. The layouts are those a chunk has:
    /// tiles, but rows where the first reads what the embedding, PLE or a drafter's tap left, and where the second writes for the final mixer.
    /// The short lengths have buffers of their own, as filling and reading back the whole chunk's for each would take minutes.
    fn mixer_pair(&mut self, run: &HcPrefill, x: &Host, dev: &mut Device, shape: &Shape) -> Result<f64> {
        let longest = run.plan.tokens as usize;
        let short: Vec<_> = LENGTHS.into_iter().filter(|&t| t < longest).collect();
        let mut all = self.mixer_pair_at(run, x, dev, shape, longest)?;
        if let Some(&most) = short.iter().max() {
            let head = Host { state: x.state[..most * shape.wide()].to_vec(), block: x.block[..most * shape.h].to_vec(), injection: x.injection[..most * shape.s].to_vec(),
                norm: x.norm.clone(), w_down: x.w_down.clone(), w_inject: x.w_inject.clone(), w_up: x.w_up.clone() };
            let rows = most + run.plan.down.tokens.max(run.plan.up.tokens) as usize;
            let mut dev = Device::new(&self.e.stream().clone(), &head, shape, run.plan, rows, most as u32, shape.np)?;
            for tokens in short {
                all = all.max(self.mixer_pair_at(run, &head, &mut dev, shape, tokens)?);
            }
        }
        Ok(all)
    }

    /// [`Ctx::mixer_pair`] of `tokens` tokens, with the operands `x` that `dev` holds.
    fn mixer_pair_at(&mut self, run: &HcPrefill, x: &Host, dev: &mut Device, shape: &Shape, tokens: usize) -> Result<f64> {
        let s = self.e.stream().clone();
        let tile = (run.plan.down.tokens as usize, run.plan.down.k as usize);
        let covers: Vec<_> = run.names().into_iter().chain(run.plan.quantize.then_some(HC_PREFILL_UP_MX8_KERNEL)).chain([HC_PREFILL_SKIP_KERNEL, HC_PREFILL_TWO_KERNEL]).collect();
        let whole = (x.state.len() / shape.wide()).next_multiple_of(tile.0) * shape.wide();
        let state = s.memcpy_stod(&shape.tiled(&x.state, tile, whole))?;
        // Between the two mixers: the streams if the first stores them, its output and its injections.
        let between = s.alloc_zeros::<u16>(whole)?;
        let (mut block, mut injection) = (s.alloc_zeros::<u16>(dev.out.len())?, s.alloc_zeros::<u16>(dev.injection_out.len())?);
        // Of each kernel that only such a pair runs: values that differ, and whether it kept to its buffers.
        let mut forms = [(HC_PREFILL_SKIP_KERNEL, 0, true), (HC_PREFILL_TWO_KERNEL, 0, true)];
        let (mut differ, mut mx8, mut clean) = (0, 0, true);
        for (kind, state_tiled, out_tiled) in [(Kind::First, false, true), (Kind::Combining, false, true), (Kind::Combining, true, true), (Kind::Combining, true, false)] {
            let mut stored: Vec<Outputs> = vec![];
            for store in [true, false] {
                let first = dev.chunk(&s, shape, 0, kind);
                let first = MixerChunk { state: if state_tiled { span(&s, &state) } else { first.state }, state_tiled,
                    state_out: store.then(|| span(&s, &between)), out_tiled: true, ..first };
                let second = dev.chunk(&s, shape, 0, Kind::Combining);
                let second = MixerChunk { state: if store { span(&s, &between) } else { first.state }, state_tiled: store || state_tiled,
                    pending: Some(Pending { block: span(&s, &block), injection: span(&s, &injection) }),
                    held: if store { None } else { first.pending }, out_tiled, ..second };
                for (at, (c, kind)) in [(&first, kind), (&second, Kind::Combining)].into_iter().enumerate() {
                    dev.reset(&s)?;
                    let w = dev.weights(&s, kind);
                    // SAFETY: the ranges are live allocations.
                    unsafe { run.mixer(&w, c, tokens as u32)? };
                    let (mut o, [state_clean, down_clean, up_clean]) = dev.read(&s, run.plan, shape, tokens, tokens, kind)?;
                    // The first has no business in `state_out`; tiles pad the second's rows, which the comparison below guards.
                    let kept = down_clean && if at == 1 { out_tiled || state_clean } else { o.state.iter().all(|&v| v == POISON) };
                    clean &= kept && up_clean;
                    if let Some(out) = &dev.out_mx8 {
                        // SAFETY: as above; the call left every input of the up kernel.
                        unsafe { run.up(&w, &MixerChunk { out: out.from(&s, 0), ..*c }, tokens as u32)? };
                        mx8 += out.differ(&s, &o.out[..tokens * shape.h])?;
                    }
                    if at == 0 {
                        s.memcpy_dtod(&dev.out, &mut block)?;
                        s.memcpy_dtod(&dev.injection_out, &mut injection)?;
                        o.state = vec![];
                    }
                    if store {
                        stored.push(o);
                        continue;
                    }
                    let (a, b) = (o, &stored[at]);
                    let wrong = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(a, b)| a != b).count();
                    let down = wrong(&a.state, &b.state) + wrong(&a.activated, &b.activated) + wrong(&a.injection, &b.injection)
                        + a.factors.iter().zip(&b.factors).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    differ += down + wrong(&a.out, &b.out);
                    // Behind a first mixer without a pending output, the second has nothing held and runs the plain form.
                    if at == 0 || second.held.is_some() {
                        forms[at].1 += down;
                        forms[at].2 &= kept;
                    }
                }
            }
        }
        for (kernel, differ, clean) in forms {
            self.push(kernel, format!("{tokens} tok, in two mixers that store their streams once, against twice: {differ} values differ{}", if clean { "" } else { ", WRITES PAST ITS BUFFERS" }),
                past(exact(differ), clean), None, 0.0);
        }
        let err = past(exact(differ + mx8), clean);
        self.push_covering(ROW, &covers, format!("{tokens} tok, two mixers that store their streams once against twice: {differ} values and {mx8} MXFP8 bytes differ{}",
            if clean { "" } else { ", WRITES PAST ITS BUFFERS" }), err, None, 0.0);
        Ok(err)
    }

    /// Cold-L2 medians of each kernel and of the whole combining mixer at the plan's tokens, every row
    /// with the checks' error. The one pass runs on streams in tiles, as most of a chunk's mixers do, and then the mixer on rows.
    fn mixer_bench(&mut self, run: &HcPrefill, host: &Host, dev: &Device, shape: &Shape, err: f64) -> Result<()> {
        let s = self.e.stream().clone();
        let tokens = run.plan.tokens;
        let (t, h, wide) = (tokens as usize, shape.h, shape.wide());
        let (w, rows) = (dev.weights(&s, Kind::Combining), dev.chunk(&s, shape, 0, Kind::Combining));
        let tile = (run.plan.down.tokens as usize, run.plan.down.k as usize);
        let state = if run.one_pass { Some(s.memcpy_stod(&shape.tiled(&host.state, tile, t.next_multiple_of(tile.0) * wide))?) } else { None };
        let c = state.as_ref().map_or(rows, |state| MixerChunk { state: span(&s, state), state_tiled: true, out_tiled: true, ..rows });
        for c in [&rows, &c] {
            crate::hc_prefill::check_mixer(run.plan, run.one_pass, &w, c, tokens)?;
        }
        let ev = self.ev()?;
        let tflops = |n: usize, k: usize, us: f64| 2.0 * (t * n * k) as f64 / us / 1e6;
        // SAFETY: the ranges are `dev`'s live allocations, checked above.
        let mixer = time_us_cold(&s, ev, || unsafe { run.mixer(&w, &c, tokens) })?;
        let up = time_us_cold(&s, ev, || unsafe { run.up(&w, &c, tokens) })?;
        let (n, matrix) = (shape.l + shape.s, |rows: usize| rows * wide * 2);
        let mut bytes = 0;
        if let Some(first) = prepares(run) {
            let unpack = time_us_cold(&s, ev, || unsafe { run.prepare(&w) })?;
            let read = if dev.packed.is_some() { (bf12::rows_bytes(shape.l, wide) + bf12::rows_bytes(shape.s, wide)) as usize } else { matrix(n) };
            self.push(first, format!("one mixer's {n} rows: bench, {unpack}"), err, Some(unpack.median), (read + matrix(n)) as f64);
            bytes += read;
        }
        // DRAM traffic: the streams, the block output and the weights. The low-rank rows and the factors
        // are under 11 MB, and the partial sums are read back from L2.
        let (combined, up_bytes) = (matrix(t) * 2 + t * h * 2, matrix(t) + matrix(shape.l) + t * h * 2);
        if run.one_pass {
            let both = time_us_cold(&s, ev, || unsafe { run.combine_down(&w, &c, tokens) })?;
            let read = combined + matrix(n);
            self.push(HC_PREFILL_ONE_PASS_KERNEL, format!("{t} tok: bench, {:.1} TFLOP/s, {both}", tflops(n, wide, both.median)), err, Some(both.median), read as f64);
            bytes += read;
        } else {
            let combine = time_us_cold(&s, ev, || unsafe { run.combine(&c, tokens) })?;
            let down = time_us_cold(&s, ev, || unsafe { run.down(&w, &c, tokens) })?;
            let read = matrix(t) + matrix(n);
            self.push("hc_prefill_combine", format!("{t} tok: bench, {combine}"), err, Some(combine.median), combined as f64);
            self.push("hc_prefill_down", format!("{t} tok: bench, {:.1} TFLOP/s, {down}", tflops(n, wide, down.median)), err, Some(down.median), read as f64);
            bytes += combined + read;
        }
        self.push("hc_prefill_up", format!("{t} tok: bench, {:.1} TFLOP/s, {up}", tflops(shape.l, wide, up.median)), err, Some(up.median), up_bytes as f64);
        if let Some(rows) = &dev.out_mx8 {
            let q = MixerChunk { out: rows.from(&s, 0), ..c };
            crate::hc_prefill::check_mixer(run.plan, run.one_pass, &w, &q, tokens)?;
            // SAFETY: the ranges are `dev`'s live allocations, checked above.
            let up = time_us_cold(&s, ev, || unsafe { run.up(&w, &q, tokens) })?;
            let written = crate::mx8::rows_bytes(t as u64, h as u64) as usize;
            self.push(HC_PREFILL_UP_MX8_KERNEL, format!("{t} tok: bench, {:.1} TFLOP/s, {up}", tflops(shape.l, wide, up.median)), err, Some(up.median), (up_bytes - t * h * 2 + written) as f64);
        }
        bytes += up_bytes;
        let mixers = self.p.model.hybrid.as_ref().expect("a mixer prefill plan has a hybrid model").hc_mixers() - 1;
        let covers = run.names();
        self.push_covering(ROW, &covers, format!("{t} tok: bench{}, one mixer {:.2} ms, {mixers} mixers {:.3} s, {mixer}", if run.one_pass { ", streams in tiles" } else { "" },
            mixer.median / 1e3, mixer.median * f64::from(mixers) / 1e6), err, Some(mixer.median), bytes as f64);
        if run.one_pass {
            // SAFETY: the ranges are `dev`'s live allocations, checked above.
            let mixer = time_us_cold(&s, ev, || unsafe { run.mixer(&w, &rows, tokens) })?;
            self.push_covering(ROW, &covers, format!("{t} tok: bench, streams in rows, one mixer {:.2} ms, {mixer}", mixer.median / 1e3), err, Some(mixer.median), bytes as f64);
            // A layer's two mixers, the first with the MXFP8 output that a chunk's has, and a block output of its own for the second.
            let between = s.alloc_zeros::<u16>(t.next_multiple_of(tile.0) * wide)?;
            let block = s.memcpy_stod(&host.block)?;
            let pending = Pending { block: span(&s, &block), injection: span(&s, &dev.injection) };
            let out = dev.out_mx8.as_ref().map_or(c.out, |rows| rows.from(&s, 0));
            let twice = [MixerChunk { state_out: Some(span(&s, &between)), out, ..c }, MixerChunk { state: span(&s, &between), pending: Some(pending), ..c }];
            let once = [MixerChunk { state_out: None, out, ..c }, MixerChunk { pending: Some(pending), held: c.pending, ..c }];
            for (kernel, c, read) in [(HC_PREFILL_SKIP_KERNEL, &once[0], matrix(t) + t * h * 2 + matrix(n)), (HC_PREFILL_TWO_KERNEL, &once[1], combined + t * h * 2 + matrix(n))] {
                crate::hc_prefill::check_mixer(run.plan, run.one_pass, &w, c, tokens)?;
                // SAFETY: the ranges are live allocations, checked above.
                let down = time_us_cold(&s, ev, || unsafe { run.combine_down(&w, c, tokens) })?;
                self.push(kernel, format!("{t} tok: bench, {:.1} TFLOP/s, {down}", tflops(n, wide, down.median)), err, Some(down.median), read as f64);
            }
            for (pair, what, moved) in [(once, "once, as a layer does", 2 * bytes + 2 * t * h * 2 - matrix(t)), (twice, "twice", 2 * bytes)] {
                for c in &pair {
                    crate::hc_prefill::check_mixer(run.plan, run.one_pass, &w, c, tokens)?;
                }
                // SAFETY: the ranges are live allocations, checked above.
                let time = time_us_cold(&s, ev, || pair.iter().try_for_each(|c| unsafe { run.mixer(&w, c, tokens) }))?;
                self.push_covering(ROW, &covers, format!("{t} tok: bench, two mixers that store their streams {what} {:.2} ms, {time}", time.median / 1e3), err, Some(time.median), moved as f64);
            }
        }
        Ok(())
    }
}

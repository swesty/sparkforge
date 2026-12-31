//! QSA over a prompt chunk (OpenSpec change `add-prefill-attention`, gpu-verification): every kernel
//! against f64, each from the device's output of the kernel before it; the selection on exact ties; a
//! split chunk against a whole one; and both against the one-token decode kernels.
use super::moe_prefill::par_map;
use super::mx8_rows::{exact, Mx8Rows};
use super::{cfg, kernel, max_err_scaled, time_us_cold, to_f32, Ctx};
use crate::codegen::{QSA_PREFILL_ATTENTION_MX8_KERNEL, QSA_PREFILL_KERNELS};
use crate::fp4::{e4m3, e4m3_encode};
use crate::input_prefill::{Rows, Span};
use crate::plan::{QsaPrefillPlan, QSA_PREFILL_TOKENS};
use crate::qsa;
use crate::qsa_prefill::{check_list, check_qsa, QsaCaches, QsaChunk, QsaPrefill, QsaWeights};
use crate::reference::{bf2f, f2bf, Rng};
use anyhow::{ensure, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr, PushKernelArg};
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

/// Prompt lengths around the four tokens of a block; the plan's own length is checked too.
const LENGTHS: [usize; 5] = [1, 3, 4, 5, 100];
/// A start inside a group, with more groups before it than a token selects; [`later`] moves it for long chunks.
const LATER: usize = 5002;
const ROW: &str = "qsa prefill stage";
/// Tokens the decode kernels run one by one.
const DECODED: usize = 100;

/// The later start for a chunk of `tokens`: [`LATER`], or as late as the model's positions allow.
fn later(run: &QsaPrefill, tokens: usize) -> usize {
    LATER.min(run.plan.positions() as usize - tokens)
}

fn span<T: DeviceRepr>(s: &CudaStream, b: &CudaSlice<T>) -> Span {
    Span { ptr: b.device_ptr(s).0, bytes: (b.len() * size_of::<T>()) as u64 }
}

/// `x` from byte `skip` on.
fn from(x: Span, skip: usize) -> Span {
    Span { ptr: x.ptr + skip as u64, bytes: x.bytes - skip as u64 }
}

/// Fills a buffer with 0xff bytes: a NaN in BF16, FP8 and F32, so a value a kernel skips or reads
/// without permission shows.
fn poison<T>(s: &Arc<CudaStream>, b: &mut CudaSlice<T>) -> Result<()> {
    let bytes = b.len() * size_of::<T>();
    // SAFETY: fills exactly the allocation's bytes, on the stream that owns it.
    unsafe { cudarc::driver::result::memset_d8_async(b.device_ptr(s).0, 0xff, bytes, s.cu_stream())? };
    Ok(())
}

fn f64s(v: &[u16]) -> Vec<f64> {
    v.iter().map(|&v| f64::from(bf2f(v))).collect()
}

fn worst(errs: Vec<f64>) -> f64 {
    errs.into_iter().fold(0f64, f64::max)
}

/// Infinite if a guard failed.
fn past(err: f64, clean: bool) -> f64 {
    if clean { err } else { f64::INFINITY }
}

/// Sizes in elements.
#[derive(Clone, Copy)]
struct Shape {
    q: usize,
    kv: usize,
    d: usize,
    ih: usize,
    id: usize,
    r: usize,
    /// Slots of the raw key ring, decode's (`codegen::qsa_prefill_ring`): R, plus a verify pass's rows.
    ring: usize,
    row: usize,
    /// First element of the K rows and of the index row in a token's projection.
    k_at: usize,
    index_at: usize,
    half_rot: usize,
    width: usize,
    budget: usize,
}

impl Shape {
    fn of(p: &QsaPrefillPlan, ring: u32) -> Self {
        let u = |v: u32| v as usize;
        let (q, kv, d) = (u(p.heads), u(p.kv_heads), u(p.head_dim));
        Self { q, kv, d, ih: u(p.index_heads), id: u(p.index_head_dim), r: u(p.compress_ratio), ring: u(ring), row: u(p.projection_width), k_at: 2 * q * d,
            index_at: 2 * (q + kv) * d, half_rot: u(p.rotary_dim) / 2, width: u(p.list_width()), budget: u(p.group_budget) }
    }
    fn cache_row(&self) -> usize {
        self.kv * self.d
    }
}

/// Random operands for the longest chunk, and what the caches hold before it.
struct Host {
    projection: Vec<u16>,
    norms: [Vec<u16>; 4],
    ring: Vec<u16>,
    compressed: Vec<u16>,
    keys: Vec<u8>,
    values: Vec<u8>,
}

impl Host {
    fn new(rng: &mut Rng, x: &Shape, tokens: usize) -> Self {
        let mut projection = rng.bf16(tokens * x.row);
        // Neighbouring tokens ask the index for much the same, as they do in the model, so that the
        // blocks' unions have a realistic size.
        for t in 1..tokens {
            for c in x.index_at..x.index_at + x.ih * x.id {
                projection[t * x.row + c] = f2bf(0.98 * bf2f(projection[(t - 1) * x.row + c]) + 0.2 * bf2f(projection[t * x.row + c]));
            }
        }
        let mut fp8 = |n: usize| (0..n).map(|_| { let b = rng.next_u64() as u8; if e4m3(b).abs() <= 2.0 { b } else { b & 0xbf } }).collect::<Vec<_>>();
        let (keys, values) = (fp8(LATER * x.cache_row()), fp8(LATER * x.cache_row()));
        Self { projection, keys, values, norms: [x.d, x.d, x.id, x.id].map(|n| rng.bf16_scaled(n, 0.5)), ring: rng.bf16(x.ring * x.id), compressed: rng.bf16(LATER / x.r * x.id) }
    }
}

/// The operands and outputs on the device; every output is a block of tokens longer than the longest
/// chunk's, so a block that a split starts at any token ends inside the buffer.
struct Device {
    projection: CudaSlice<u16>,
    norms: [CudaSlice<u16>; 4],
    ring: CudaSlice<u16>,
    compressed: CudaSlice<u16>,
    keys: CudaSlice<u8>,
    values: CudaSlice<u8>,
    index_queries: CudaSlice<u16>,
    rope: CudaSlice<u32>,
    list: CudaSlice<u32>,
    counts: CudaSlice<u32>,
    out: CudaSlice<u16>,
    /// The output of the attention that writes MXFP8.
    out_mx8: Mx8Rows,
}

/// What a call left behind.
#[derive(PartialEq)]
struct Outputs {
    ring: Vec<u16>,
    compressed: Vec<u16>,
    keys: Vec<u8>,
    values: Vec<u8>,
    out: Vec<u16>,
}

impl Device {
    fn new(s: &Arc<CudaStream>, x: &Host, shape: &Shape, tokens: usize) -> Result<Self> {
        let (rows, blocks) = (tokens + QSA_PREFILL_TOKENS as usize, tokens.div_ceil(QSA_PREFILL_TOKENS as usize) + 1);
        let positions = LATER + tokens + shape.r;
        let norm = |i: usize| s.memcpy_stod(&x.norms[i]);
        Ok(Self {
            projection: s.memcpy_stod(&x.projection)?, norms: [norm(0)?, norm(1)?, norm(2)?, norm(3)?], ring: s.alloc_zeros((shape.ring + 1) * shape.id)?,
            compressed: s.alloc_zeros(positions / shape.r * shape.id)?, keys: s.alloc_zeros(positions * shape.cache_row())?, values: s.alloc_zeros(positions * shape.cache_row())?,
            index_queries: s.alloc_zeros(rows * shape.ih * shape.id)?, rope: s.alloc_zeros(rows * shape.half_rot)?, list: s.alloc_zeros(blocks * shape.width)?,
            counts: s.alloc_zeros(blocks)?, out: s.alloc_zeros(rows * shape.q * shape.d)?, out_mx8: Mx8Rows::new(s, rows, shape.q * shape.d)?,
        })
    }

    /// The caches as they are before position `start`, and poison everywhere else.
    fn reset(&mut self, s: &Arc<CudaStream>, x: &Host, shape: &Shape, start: usize) -> Result<()> {
        for b in [&mut self.compressed, &mut self.index_queries, &mut self.out, &mut self.ring] {
            poison(s, b)?;
        }
        for b in [&mut self.keys, &mut self.values] {
            poison(s, b)?;
        }
        for b in [&mut self.rope, &mut self.list, &mut self.counts] {
            poison(s, b)?;
        }
        self.out_mx8.reset(s)?;
        if start > 0 {
            let (groups, rows) = (start / shape.r * shape.id, start * shape.cache_row());
            s.memcpy_htod(&x.compressed[..groups], &mut self.compressed.slice_mut(..groups))?;
            s.memcpy_htod(&x.keys[..rows], &mut self.keys.slice_mut(..rows))?;
            s.memcpy_htod(&x.values[..rows], &mut self.values.slice_mut(..rows))?;
            let ring = start.min(shape.ring) * shape.id;
            s.memcpy_htod(&x.ring[..ring], &mut self.ring.slice_mut(..ring))?;
        }
        Ok(())
    }

    fn weights(&self, s: &CudaStream) -> QsaWeights {
        let [q_norm, k_norm, index_q_norm, index_k_norm] = [0, 1, 2, 3].map(|i| span(s, &self.norms[i]));
        QsaWeights { q_norm, k_norm, index_q_norm, index_k_norm }
    }

    fn caches(&self, s: &CudaStream) -> QsaCaches {
        QsaCaches { raw_ring: span(s, &self.ring), compressed: span(s, &self.compressed), keys: span(s, &self.keys), values: span(s, &self.values) }
    }

    /// The buffers of the part of a chunk that starts at its token `at`.
    fn chunk(&self, s: &CudaStream, shape: &Shape, at: usize) -> QsaChunk {
        QsaChunk {
            projection: from(span(s, &self.projection), at * shape.row * 2), index_queries: span(s, &self.index_queries), rope: span(s, &self.rope),
            list: span(s, &self.list), counts: span(s, &self.counts), out: Rows::Bf16(from(span(s, &self.out), at * shape.q * shape.d * 2)),
        }
    }

    /// [`Device::chunk`] with the MXFP8 output.
    fn chunk_mx8(&self, s: &CudaStream, shape: &Shape, at: usize) -> QsaChunk {
        QsaChunk { out: self.out_mx8.from(s, at), ..self.chunk(s, shape, at) }
    }

    fn read(&self, s: &Arc<CudaStream>) -> Result<Outputs> {
        Ok(Outputs { ring: s.memcpy_dtov(&self.ring)?, compressed: s.memcpy_dtov(&self.compressed)?, keys: s.memcpy_dtov(&self.keys)?, values: s.memcpy_dtov(&self.values)?,
            out: s.memcpy_dtov(&self.out)? })
    }
}

/// The groups that token `t` of a chunk selected, from its block's list; None if the list is malformed.
fn selected(list: &[u32], counts: &[u32], width: usize, t: usize) -> Option<BTreeSet<usize>> {
    let block = t / QSA_PREFILL_TOKENS as usize;
    let entries = list[block * width..][..width].get(..counts[block] as usize)?;
    let mut groups = BTreeSet::new();
    entries.iter().filter(|&&e| e >> (t % QSA_PREFILL_TOKENS as usize) & 1 == 1).all(|&e| groups.insert((e >> 16) as usize)).then_some(groups)
}

/// Blocks of a chunk of `tokens` whose list is malformed: too long, or refused by [`check_list`].
fn malformed(list: &[u32], counts: &[u32], width: usize, tokens: usize) -> usize {
    let per = QSA_PREFILL_TOKENS as usize;
    (0..tokens.div_ceil(per)).filter(|&b| {
        let entries = list[b * width..][..width].get(..counts[b] as usize);
        !entries.is_some_and(|e| check_list(e, (tokens - b * per).min(per) as u32).is_ok())
    }).count()
}

/// About `n` of `0..len`, with whole blocks at both ends.
fn sample(len: usize, n: usize) -> Vec<usize> {
    let step = len.div_ceil(n).max(1) | 1; // odd, so every place in a block is sampled
    (0..len).filter(|&i| i < 8 || i + 8 >= len || i % step == 0).collect()
}

impl Ctx<'_> {
    pub(super) fn qsa_prefill(&mut self) -> Result<()> {
        let (p, g, e) = (self.p, self.g, self.e);
        let Some(plan) = p.qsa_prefill.as_ref() else { return Ok(()) };
        // A kernel missing from the manifest or the module gets no row, which `verify` fails.
        if QSA_PREFILL_KERNELS.iter().chain([&QSA_PREFILL_ATTENTION_MX8_KERNEL]).any(|k| kernel(g, e, k).is_none()) {
            return Ok(());
        }
        let run = QsaPrefill::new(p, g, e)?;
        let s = e.stream().clone();
        let (shape, longest) = (Shape::of(plan, run.ring), plan.tokens as usize);
        ensure!(longest <= plan.positions() as usize, "{longest} tokens pass the model's {} positions", plan.positions());
        let host = Host::new(&mut self.rng, &shape, longest);
        let mut dev = Device::new(&s, &host, &shape, longest)?;
        let mut all = 0f64;
        for tokens in LENGTHS.into_iter().filter(|&t| t < longest).chain([longest]) {
            let mut errs = [0f64; 4];
            let mut what = [String::new(), String::new(), String::new(), String::new()];
            for start in BTreeSet::from([0, later(&run, tokens)]) {
                let (e, w) = self.qsa_against_f64(&run, &host, &mut dev, &shape, start, tokens)?;
                for i in 0..4 {
                    errs[i] = errs[i].max(e[i]);
                    what[i] += &format!("; from {start}: {}", w[i]);
                }
            }
            for (i, name) in QSA_PREFILL_KERNELS.into_iter().chain([QSA_PREFILL_ATTENTION_MX8_KERNEL]).enumerate() {
                self.push(name, format!("{tokens} tok{}", what[i]), errs[i], None, 0.0);
            }
            all = errs.iter().fold(all, |a, &b| a.max(b));
        }
        all = all.max(self.qsa_exact_selection(&run, &dev, &shape)?);
        all = all.max(self.qsa_nan_values(&run, &host, &mut dev, &shape)?);
        all = all.max(self.qsa_equal_scores(&run, &mut dev, &shape)?);
        all = all.max(self.qsa_split(&run, &host, &mut dev, &shape)?);
        if self.o.bench {
            self.qsa_bench(&run, &host, &mut dev, &shape, all)?;
        }
        Ok(())
    }

    /// The errors of the three kernels and of the attention that writes MXFP8 over one chunk, and what each row reports. A value written
    /// outside the chunk's own makes its kernel's error infinite.
    fn qsa_against_f64(&mut self, run: &QsaPrefill, x: &Host, dev: &mut Device, z: &Shape, start: usize, tokens: usize) -> Result<([f64; 4], [String; 4])> {
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let inv = qsa::inv_freq(m.rope_theta, 2 * z.half_rot as u32);
        dev.reset(&s, x, z, start)?;
        // SAFETY: the ranges are `dev`'s live allocations.
        unsafe { run.attention(&dev.weights(&s), &dev.caches(&s), &dev.chunk(&s, z, 0), start as u32, tokens as u32)? };
        let o = dev.read(&s)?;
        let (index_queries, rope) = (s.memcpy_dtov(&dev.index_queries)?, s.memcpy_dtov(&dev.rope)?);
        let (list, counts) = (s.memcpy_dtov(&dev.list)?, s.memcpy_dtov(&dev.counts)?);
        let (end, cr) = (start + tokens, z.cache_row());
        let row = |t: usize| &x.projection[t * z.row..][..z.row];
        let raw = |pos: usize| if pos < start { &x.ring[pos % z.ring * z.id..][..z.id] } else { &row(pos - start)[z.index_at + z.ih * z.id..] };

        // Prep: every token. A key code may be one off, where the f32 norm falls the other side of a rounding, or
        // further if a norm, sine or cosine next to a BF16 tie gives exactly that code.
        let per_token = par_map(tokens, |t| {
            let (pos, p) = (start + t, row(t));
            let want = qsa::prepare_query(&p[z.index_at..][..z.ih * z.id], z.id, &x.norms[2], m.rms_eps, pos, &inv);
            let mut err = max_err_scaled(&to_f32(&index_queries[t * z.ih * z.id..][..z.ih * z.id]), &f64s(&want));
            for (i, &w) in rope[t * z.half_rot..][..z.half_rot].iter().enumerate() {
                let (sn, cs) = f64::from(pos as f32 * inv[i]).sin_cos();
                if w != u32::from(f2bf(cs as f32)) | u32::from(f2bf(sn as f32)) << 16 {
                    err = f64::INFINITY;
                }
            }
            let (mut near, mut ties) = (0usize, 0usize);
            for kv in 0..z.kv {
                let key = &p[z.k_at + kv * z.d..][..z.d];
                let want = qsa::qk_norm_rope(key, &x.norms[1], m.rms_eps, pos, &inv);
                for c in 0..z.d {
                    let i = (pos * z.kv + kv) * z.d + c;
                    let (got, want) = (o.keys[i], e4m3_encode(bf2f(want[c])));
                    if got != want {
                        if (got ^ want) & 0x80 == 0 && got.abs_diff(want) == 1 || e4m3(got) == 0.0 && e4m3(want) == 0.0 {
                            near += 1;
                        } else if qsa::key_codes(key, &x.norms[1], m.rms_eps, pos, &inv, c).contains(&got) {
                            ties += 1;
                        } else {
                            err = f64::INFINITY;
                        }
                    }
                    if o.values[i] != e4m3_encode(bf2f(p[z.k_at + (z.kv + kv) * z.d + c])) {
                        err = f64::INFINITY;
                    }
                }
            }
            if (pos + 1).is_multiple_of(z.r) {
                let first = pos + 1 - z.r;
                let keys: Vec<&[u16]> = (first..=pos).map(raw).collect();
                let want = qsa::compress(&keys, &x.norms[3], m.rms_eps, first, &inv);
                err = err.max(max_err_scaled(&to_f32(&o.compressed[pos / z.r * z.id..][..z.id]), &f64s(&want)));
            }
            (err, near, ties)
        });
        let (near, ties) = per_token.iter().fold((0, 0), |n, t| (n.0 + t.1, n.1 + t.2));
        let poisoned = |v: &[u16]| v.iter().all(|&v| v == 0xffff);
        let blank = |v: &[u8]| v.iter().all(|&v| v == 0xff);
        // A slot of the last RING positions holds its raw key, as decode leaves it; a slot no position reached keeps
        // what the reset put there.
        let ring_ok = (0..z.ring).all(|slot| {
            let last = (0..end).rev().take(z.ring).find(|p| p % z.ring == slot);
            let got = &o.ring[slot * z.id..][..z.id];
            last.map_or_else(|| if slot < start.min(z.ring) { got == &x.ring[slot * z.id..][..z.id] } else { poisoned(got) }, |p| got == raw(p))
        });
        let (g0, g1) = (start / z.r * z.id, end / z.r * z.id);
        let clean = ring_ok && poisoned(&o.ring[z.ring * z.id..]) && poisoned(&index_queries[tokens * z.ih * z.id..]) && rope[tokens * z.half_rot..].iter().all(|&v| v == u32::MAX)
            && o.compressed[..g0] == x.compressed[..g0] && poisoned(&o.compressed[g1..])
            && o.keys[..start * cr] == x.keys[..start * cr] && o.values[..start * cr] == x.values[..start * cr] && blank(&o.keys[end * cr..]) && blank(&o.values[end * cr..]);
        let prep = past(worst(per_token.into_iter().map(|t| t.0).collect()), clean);

        // Selection: sampled tokens against the f64 scores of the device's queries and keys. A group
        // may be swapped only for one whose score is within f32 rounding of the last kept score. Every block's
        // list is well formed.
        let blocks = tokens.div_ceil(QSA_PREFILL_TOKENS as usize);
        let rows = sample(tokens, 300);
        let scored = rows.len();
        let picks = par_map(rows.len(), |i| {
            let (t, pos) = (rows[i], start + rows[i]);
            let Some(mut got) = selected(&list, &counts, z.width, t) else { return (f64::INFINITY, 0) };
            let e = qsa::eligible(pos, z.r, usize::MAX);
            if got.remove(&e) == (pos + 1).is_multiple_of(z.r) || got.len() != e.min(z.budget) || got.last().is_some_and(|&g| g > e) {
                return (f64::INFINITY, 0);
            }
            if e <= z.budget {
                return (0.0, 0);
            }
            let scores = qsa::scores(&index_queries[t * z.ih * z.id..][..z.ih * z.id], &o.compressed[..e * z.id], z.id);
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            let edge = scores[order[z.budget - 1]];
            let want: BTreeSet<usize> = order[..z.budget].iter().copied().collect();
            let swapped: Vec<usize> = got.symmetric_difference(&want).copied().collect();
            let off = swapped.iter().map(|&g| (scores[g] - edge).abs() / edge.abs().max(1e-30)).fold(0f64, f64::max);
            (if off <= 3e-6 { off } else { f64::INFINITY }, usize::from(!swapped.is_empty()))
        });
        let swapped: usize = picks.iter().map(|p| p.1).sum();
        let clean = malformed(&list, &counts, z.width, tokens) == 0 && list[blocks * z.width..].iter().chain(&counts[blocks..]).all(|&v| v == u32::MAX);
        let select = past(worst(picks.into_iter().map(|p| p.0).collect()), clean);

        // Attention: sampled tokens over the groups the device selected, from the device's K and V.
        let rows = sample(tokens, 40);
        let attention = if select.is_finite() {
            worst(par_map(rows.len(), |i| {
                let (t, pos, p) = (rows[i], start + rows[i], row(rows[i]));
                let q: Vec<u16> = (0..z.q).flat_map(|h| qsa::qk_norm_rope(&p[2 * h * z.d..][..z.d], &x.norms[0], m.rms_eps, pos, &inv)).collect();
                let Some(groups) = selected(&list, &counts, z.width, t) else { return f64::INFINITY };
                let positions: Vec<i32> = groups.iter().flat_map(|g| (0..z.r).map(move |j| (g * z.r + j) as i32)).collect();
                let want = qsa::sparse_attention(&q, p, &positions, pos, &o.keys, &o.values, z.q, z.kv, z.d);
                max_err_scaled(&to_f32(&o.out[t * z.q * z.d..][..z.q * z.d]), &want)
            }))
        } else {
            f64::INFINITY
        };
        let finite = par_map(tokens, |t| o.out[t * z.q * z.d..][..z.q * z.d].iter().all(|&v| bf2f(v).is_finite())).into_iter().all(|f| f);
        let union: u64 = counts[..blocks].iter().map(|&c| u64::from(c)).sum();
        // SAFETY: as above; the first call left the attention's inputs.
        unsafe { run.attend(&dev.weights(&s), &dev.caches(&s), &dev.chunk_mx8(&s, z, 0), start as u32, tokens as u32)? };
        let differ = dev.out_mx8.differ(&s, &o.out[..tokens * z.q * z.d])?;
        Ok(([prep, select, past(attention, finite && poisoned(&o.out[tokens * z.q * z.d..])), exact(differ)], [
            format!("every value, {near} key codes one off, {ties} further at a rounding tie"),
            format!("{scored} tokens, {swapped} with a near tie, {:.0} groups read per token", union as f64 / tokens as f64),
            format!("{} tokens", rows.len()),
            format!("{differ} bytes differ from the host quantizer of {}'s output", QSA_PREFILL_KERNELS[2]),
        ]))
    }

    /// The selection on small integers, whose scores are exact and collide: it must be the reference's,
    /// with a NaN key first and every tie to the lower id. From position 0, and at the last positions the
    /// caches hold.
    fn qsa_exact_selection(&mut self, run: &QsaPrefill, dev: &Device, z: &Shape) -> Result<f64> {
        let s = self.e.stream().clone();
        let (longest, positions) = (run.plan.tokens as usize, run.plan.positions() as usize);
        let mut all = 0f64;
        for (start, tokens) in [(0, longest), (positions - longest.min(99), longest.min(99))] {
            let end = start + tokens;
            let mut digits = |n: usize| (0..n).map(|_| f2bf((self.rng.next_u64() % 3) as f32 - 1.0)).collect::<Vec<u16>>();
            let (queries, mut keys) = (digits(tokens * z.ih * z.id), digits((end / z.r).max(2) * z.id));
            keys[z.id..][..z.id].fill(0x7fc0);
            let (dq, dk) = (s.memcpy_stod(&queries)?, s.memcpy_stod(&keys)?);
            let caches = QsaCaches { compressed: span(&s, &dk), ..dev.caches(&s) };
            let chunk = QsaChunk { index_queries: span(&s, &dq), ..dev.chunk(&s, z, 0) };
            // SAFETY: the ranges are live allocations that hold `tokens` tokens and every group before `end`.
            unsafe { run.select(&caches, &chunk, start as u32, tokens as u32)? };
            let (list, counts) = (s.memcpy_dtov(&dev.list)?, s.memcpy_dtov(&dev.counts)?);
            let rows = sample(tokens, 200);
            let wrong = par_map(rows.len(), |i| {
                let (t, pos) = (rows[i], start + rows[i]);
                let e = qsa::eligible(pos, z.r, usize::MAX);
                let scores: Vec<f32> = qsa::scores(&queries[t * z.ih * z.id..][..z.ih * z.id], &keys[..e * z.id], z.id).into_iter().map(|v| v as f32).collect();
                let want: BTreeSet<usize> = qsa::select(&scores, pos, z.r, z.budget, (z.budget + 1) * z.r).into_iter().filter(|&p| p >= 0).map(|p| p as usize / z.r).collect();
                selected(&list, &counts, z.width, t) != Some(want)
            }).into_iter().filter(|&w| w).count() + malformed(&list, &counts, z.width, tokens);
            let err = if wrong == 0 { 0.0 } else { f64::INFINITY };
            self.push(QSA_PREFILL_KERNELS[1], format!("{tokens} tok from {start}, exact ties and a NaN key: {} tokens, {wrong} wrong", rows.len()), err, None, 0.0);
            all = all.max(err);
        }
        Ok(all)
    }

    /// NaN bytes in V: a token's output is NaN exactly in the dimensions where a position it selected holds
    /// one, and every other output has the bits it has without them. The positions are the last token's own,
    /// which the tokens before it may not see, and some that only part of a block selected.
    fn qsa_nan_values(&mut self, run: &QsaPrefill, x: &Host, dev: &mut Device, z: &Shape) -> Result<f64> {
        const NAN: u8 = 0x7f;
        let s = self.e.stream().clone();
        let longest = run.plan.tokens as usize;
        let mut all = 0f64;
        for (tokens, from_zero) in [(longest.min(2), true), (longest.min(8), false)] {
            let start = if from_zero { 0 } else { later(run, tokens) };
            dev.reset(&s, x, z, start)?;
            // SAFETY: the ranges are `dev`'s live allocations.
            unsafe { run.attention(&dev.weights(&s), &dev.caches(&s), &dev.chunk(&s, z, 0), start as u32, tokens as u32)? };
            let clean = dev.read(&s)?;
            let (list, counts) = (s.memcpy_dtov(&dev.list)?, s.memcpy_dtov(&dev.counts)?);
            let groups: Vec<BTreeSet<usize>> = (0..tokens).map(|t| selected(&list, &counts, z.width, t).unwrap_or_default()).collect();
            let block = &groups[..tokens.min(QSA_PREFILL_TOKENS as usize)];
            let some: BTreeSet<usize> = block.iter().flatten().copied().filter(|g| !block.iter().all(|b| b.contains(g)) && (g + 1) * z.r <= start).collect();
            // (position, K/V head, dimension), of either sign.
            let bad: Vec<(usize, usize, usize)> = [(start + tokens - 1, 0, 3)].into_iter()
                .chain(some.iter().step_by((some.len() / 6).max(1)).enumerate().map(|(i, g)| (g * z.r + i % z.r, (i + 1) % z.kv, (37 * i + 21) % z.d))).collect();
            let mut values = clean.values.clone();
            for (i, &(pos, kv, c)) in bad.iter().enumerate() {
                values[(pos * z.kv + kv) * z.d + c] = NAN | ((i as u8 & 1) << 7);
            }
            s.memcpy_htod(&values, &mut dev.values)?;
            // Without the first run's outputs, one that the second run skips shows.
            poison(&s, &mut dev.out)?;
            // SAFETY: as above; the buffers were checked by the call above.
            unsafe { run.attend(&dev.weights(&s), &dev.caches(&s), &dev.chunk(&s, z, 0), start as u32, tokens as u32)? };
            let out = s.memcpy_dtov(&dev.out)?;
            let (mut nans, mut wrong) = (0usize, 0usize);
            for t in 0..tokens {
                for h in 0..z.q {
                    for c in 0..z.d {
                        let i = (t * z.q + h) * z.d + c;
                        let hit = bad.iter().any(|&(pos, kv, d)| d == c && kv == h / (z.q / z.kv) && pos <= start + t && groups[t].contains(&(pos / z.r)));
                        nans += usize::from(hit);
                        wrong += usize::from(if hit { !bf2f(out[i]).is_nan() || out[i] == 0xffff } else { out[i] != clean.out[i] });
                    }
                }
            }
            let err = if wrong == 0 && nans > 0 { 0.0 } else { f64::INFINITY };
            self.push(QSA_PREFILL_KERNELS[2], format!("{tokens} tok from {start}, {} NaN bytes in V: {nans} outputs are NaN, {wrong} wrong", bad.len()), err, None, 0.0);
            // A NaN in V also sends its block down the kernel's slow path, so this checks that path's store.
            // SAFETY: as above.
            unsafe { run.attend(&dev.weights(&s), &dev.caches(&s), &dev.chunk_mx8(&s, z, 0), start as u32, tokens as u32)? };
            let differ = dev.out_mx8.differ(&s, &out[..tokens * z.q * z.d])?;
            let from_kernel = dev.out_mx8.differ_from_kernel(self.e, &dev.out, tokens)?;
            self.push(QSA_PREFILL_ATTENTION_MX8_KERNEL, format!("{tokens} tok from {start}, {} NaN bytes in V: of {}'s output, {differ} bytes differ from the host quantizer and {from_kernel} from quant_mx8_rows", bad.len(), QSA_PREFILL_KERNELS[2]),
                exact(differ + from_kernel), None, 0.0);
            all = all.max(err).max(exact(differ + from_kernel));
        }
        Ok(all)
    }

    /// Two positions whose scores are exactly equal, because every product cancels against its neighbour's: the
    /// output is the mean of their values. The queries' components, 4 and 6, are not multiples of a power of two
    /// apart, so a query rounded after scaling no longer cancels.
    fn qsa_equal_scores(&mut self, run: &QsaPrefill, dev: &mut Device, z: &Shape) -> Result<f64> {
        const TOKENS: usize = 2;
        if (run.plan.tokens as usize) < TOKENS {
            return Ok(0.0);
        }
        let s = self.e.stream().clone();
        let eps = self.p.model.rms_eps;
        let rot = 2 * z.half_rot;
        // The rotated dimensions are zero, so the rotary table does not matter.
        let pattern = |a: f32, b: f32| (0..z.d).map(|c| if c < rot { 0.0 } else if c % 2 == 0 { a } else { b }).collect::<Vec<f32>>();
        let query: Vec<u16> = pattern(4.0, 6.0).into_iter().map(f2bf).collect();
        // The weight that undoes the norm.
        let rms = (query.iter().map(|&v| f64::from(bf2f(v)).powi(2)).sum::<f64>() / z.d as f64 + eps).sqrt();
        let norm = vec![f2bf((rms - 1.0) as f32); z.d];
        let inv = qsa::inv_freq(self.p.model.rope_theta, rot as u32);
        ensure!(qsa::qk_norm_rope(&query, &norm, eps, 1, &inv) == query, "the crafted query does not survive its norm");
        // Gates of zero; one value dimension differs in sign between the positions, the others are 1.
        let mut projection = vec![0u16; TOKENS * z.row];
        for t in 0..TOKENS {
            for h in 0..z.q {
                projection[t * z.row + 2 * h * z.d..][..z.d].copy_from_slice(&query);
            }
        }
        let (mut keys, mut values) = (vec![], vec![]);
        for sign in [1.0, -1.0] {
            for _ in 0..z.kv {
                keys.extend(pattern(6.0 * sign, -4.0 * sign).into_iter().map(e4m3_encode));
                values.extend((0..z.d).map(|c| e4m3_encode(if c == 5 { 32.0 * sign } else { 1.0 })));
            }
        }
        poison(&s, &mut dev.out)?;
        let rows = z.half_rot * TOKENS;
        s.memcpy_htod(&vec![u32::from(f2bf(1.0)); rows], &mut dev.rope.slice_mut(..rows))?;
        // Group 0 for both tokens; each sees the positions up to its own.
        s.memcpy_htod(&[3u32], &mut dev.list.slice_mut(..1))?;
        s.memcpy_htod(&[1u32], &mut dev.counts.slice_mut(..1))?;
        let (dp, dn, dk, dv) = (s.memcpy_stod(&projection)?, s.memcpy_stod(&norm)?, s.memcpy_stod(&keys)?, s.memcpy_stod(&values)?);
        let w = QsaWeights { q_norm: span(&s, &dn), ..dev.weights(&s) };
        let caches = QsaCaches { keys: span(&s, &dk), values: span(&s, &dv), ..dev.caches(&s) };
        let chunk = QsaChunk { projection: span(&s, &dp), ..dev.chunk(&s, z, 0) };
        // SAFETY: the ranges are live allocations that hold two tokens, their list, and the K/V of positions 0 and 1,
        // past which the kernel reads nothing.
        unsafe { run.attend(&w, &caches, &chunk, 0, TOKENS as u32)? };
        let out = s.memcpy_dtov(&dev.out)?;
        let n = z.q * z.d;
        let err = worst((0..TOKENS).map(|t| {
            let q: Vec<u16> = query.repeat(z.q);
            let want = qsa::sparse_attention(&q, &projection[t * z.row..], &[0, 1], t, &keys, &values, z.q, z.kv, z.d);
            max_err_scaled(&to_f32(&out[t * n..][..n]), &want)
        }).collect());
        self.push(QSA_PREFILL_KERNELS[2], "2 tok, exactly equal scores of opposite values".into(), err, None, 0.0);
        Ok(err)
    }

    /// A second whole run, and a chunk in two parts, give the first run's caches bitwise. The output is
    /// bitwise too when the cut keeps the blocks' four tokens together; any other cut sums a token's
    /// positions in another order, so its output is compared with a tolerance. At 100 tokens, or the
    /// plan's if fewer, the chunk is also compared with the decode kernels run token by token.
    fn qsa_split(&mut self, run: &QsaPrefill, x: &Host, dev: &mut Device, z: &Shape) -> Result<f64> {
        let s = self.e.stream().clone();
        let longest = run.plan.tokens as usize;
        let short = longest.min(DECODED);
        let mut lengths = vec![(short, vec![1, 6, 40, 99])];
        if longest > short {
            lengths.push((longest, vec![longest / 2, longest / 2 + 1]));
        }
        let mut all = 0f64;
        let wide = z.q * z.d;
        for (tokens, mut cuts) in lengths {
            cuts.retain(|&c| c < tokens);
            let first = later(run, tokens);
            // The outputs of the parts, and the bytes that the attention writing MXFP8 has wrong after any of them.
            let mut call = |parts: &[Range<usize>]| -> Result<(Outputs, usize)> {
                dev.reset(&s, x, z, first)?;
                let mut wrong = 0;
                for part in parts {
                    let (w, c, start, n) = (dev.weights(&s), dev.caches(&s), (first + part.start) as u32, part.len() as u32);
                    // SAFETY: the ranges are `dev`'s live allocations; the first call leaves the second one's inputs.
                    unsafe {
                        run.attention(&w, &c, &dev.chunk(&s, z, part.start), start, n)?;
                        run.attend(&w, &c, &dev.chunk_mx8(&s, z, part.start), start, n)?;
                    }
                    // Every row so far: a part must also leave the ones before it alone, and those after it unwritten.
                    wrong += dev.out_mx8.differ(&s, &s.memcpy_dtov(&dev.out.slice(..part.end * wide))?)?;
                }
                Ok((dev.read(&s)?, wrong))
            };
            let (whole, mut mx8_wrong) = call(&[0..tokens])?;
            let mut err = 0f64;
            let mut differ = vec![];
            for (name, cut) in [("a second run".to_string(), 0)].into_iter().chain(cuts.iter().map(|&c| (format!("the split at {c}"), c))) {
                let (again, wrong) = if cut == 0 { call(&[0..tokens])? } else { call(&[0..cut, cut..tokens])? };
                mx8_wrong += wrong;
                if cut % QSA_PREFILL_TOKENS as usize == 0 {
                    if again != whole {
                        differ.push(name);
                    }
                } else {
                    if (&again.ring, &again.compressed, &again.keys, &again.values) != (&whole.ring, &whole.compressed, &whole.keys, &whole.values) {
                        differ.push(name);
                    }
                    err = err.max(worst(par_map(tokens, |t| max_err_scaled(&to_f32(&again.out[t * wide..][..wide]), &f64s(&whole.out[t * wide..][..wide])))));
                }
            }
            if !differ.is_empty() {
                err = f64::INFINITY;
            }
            self.push_covering(ROW, &QSA_PREFILL_KERNELS, format!("{tokens} tok run twice and split at {cuts:?}: {}",
                if differ.is_empty() { "caches bitwise, output bitwise or, at a cut inside a block, in tolerance".into() } else { format!("{} DIFFERS", differ.join(", ")) }), err, None, 0.0);
            self.push(QSA_PREFILL_ATTENTION_MX8_KERNEL, format!("{tokens} tok run twice and split at {cuts:?}: {mx8_wrong} bytes differ from the host quantizer of {}'s output, after every part", QSA_PREFILL_KERNELS[2]),
                exact(mx8_wrong), None, 0.0);
            all = all.max(err).max(exact(mx8_wrong));
            if tokens == short {
                all = all.max(self.qsa_against_decode(run, x, dev, z, &whole, tokens)?);
            }
        }
        Ok(all)
    }

    fn qsa_against_decode(&mut self, run: &QsaPrefill, x: &Host, dev: &mut Device, z: &Shape, whole: &Outputs, tokens: usize) -> Result<f64> {
        let names = ["qsa_index_prep", "qsa_index_select", "qsa_qk_norm_rope_kv_append", "qsa_sparse_attention"];
        let [Some(prep), Some(select), Some(append), Some(attend)] = names.map(|k| kernel(self.g, self.e, k)) else { return Ok(0.0) };
        let s = self.e.stream().clone();
        let positions = self.p.qsa_indexer.as_ref().map_or(0, |q| q.width as usize);
        let first = later(run, tokens);
        dev.reset(&s, x, z, first)?;
        let mut pos = s.alloc_zeros::<i32>(1)?;
        let (index_q, q) = (s.alloc_zeros::<u16>(z.ih * z.id)?, s.alloc_zeros::<u16>(z.q * z.d)?);
        let (scores, counter, chosen) = (s.alloc_zeros::<f32>(((first + tokens) / z.r).max(1))?, s.alloc_zeros::<u32>(1)?, s.alloc_zeros::<i32>(positions)?);
        // The tensor-core attention's split partials and counters (SHA-1315).
        let tc = attend.0.args == crate::codegen::QSA_TC_ARGS;
        let m = &self.p.model;
        let part_bytes = crate::codegen::qsa_tc_partial_bytes(1, m.kv_heads, m.heads, m.head_dim, positions as u32) as usize;
        let (parts, attn_counter) = (s.alloc_zeros::<u8>(part_bytes.max(1))?, s.alloc_zeros::<u32>(m.kv_heads as usize)?);
        for t in 0..tokens {
            s.memcpy_htod(&[(first + t) as i32], &mut pos)?;
            let (w, k, c) = (dev.weights(&s), dev.caches(&s), dev.chunk(&s, z, t));
            let index = from(c.projection, z.index_at * 2);
            let launch = |(k, f): (&crate::codegen::KernelEntry, &cudarc::driver::CudaFunction), args: &[u64]| -> Result<()> {
                let mut b = s.launch_builder(f);
                for a in args {
                    b.arg(a);
                }
                // SAFETY: one token's launch over live allocations.
                unsafe { b.launch(cfg(k.grid, k.block, k.dyn_smem))? };
                Ok(())
            };
            let at = |b: Span| b.ptr;
            let (pos, index_q, q, chosen) = (span(&s, &pos).ptr, span(&s, &index_q).ptr, span(&s, &q).ptr, span(&s, &chosen).ptr);
            launch(prep, &[at(index), at(w.index_q_norm), at(w.index_k_norm), at(k.raw_ring), at(k.compressed), pos, index_q])?;
            launch(select, &[index_q, at(k.compressed), pos, span(&s, &scores).ptr, span(&s, &counter).ptr, chosen])?;
            launch(append, &[at(c.projection), at(w.q_norm), at(w.k_norm), pos, q, at(k.keys), at(k.values)])?;
            let mut args = vec![q, at(c.projection), chosen, pos, at(k.keys), at(k.values), span(&s, &dev.out).ptr + (t * z.q * z.d * 2) as u64];
            if tc {
                args.extend([span(&s, &parts).ptr, span(&s, &attn_counter).ptr]);
            }
            launch(attend, &args)?;
            s.synchronize()?;
        }
        let one = dev.read(&s)?;
        // Which cache differs, how many elements and the first one's row (ring slot, group or position), so a
        // failure says where to look.
        fn diff<T: PartialEq>(name: &str, a: &[T], b: &[T], row: usize) -> Option<String> {
            let at: Vec<usize> = a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect();
            at.first().map(|&i| format!("{name} {} from row {}", at.len(), i / row))
        }
        let caches = [diff("ring", &one.ring, &whole.ring, z.id), diff("compressed", &one.compressed, &whole.compressed, z.id),
            diff("keys", &one.keys, &whole.keys, z.kv * z.d), diff("values", &one.values, &whole.values, z.kv * z.d)];
        let caches: Vec<String> = caches.into_iter().flatten().collect();
        let same = caches.is_empty();
        let n = tokens * z.q * z.d;
        let output = max_err_scaled(&to_f32(&whole.out[..n]), &f64s(&one.out[..n]));
        let differ = whole.out[..n].iter().zip(&one.out[..n]).filter(|(a, b)| a != b).count();
        let err = past(output, same);
        self.push_covering(ROW, &QSA_PREFILL_KERNELS, format!("{tokens} tok from {first} against decode token by token: caches {}, output {output:.1e} ({differ} of {n} values differ)",
            if same { "bitwise".into() } else { format!("DIFFER ({})", caches.join(", ")) }), err, None, 0.0);
        Ok(err)
    }

    /// Cold-L2 medians of each kernel and of the stage at the plan's tokens from position 0, every row
    /// with the checks' error.
    fn qsa_bench(&mut self, run: &QsaPrefill, x: &Host, dev: &mut Device, z: &Shape, err: f64) -> Result<()> {
        let s = self.e.stream().clone();
        let tokens = run.plan.tokens;
        dev.reset(&s, x, z, 0)?;
        let (w, k, c) = (dev.weights(&s), dev.caches(&s), dev.chunk(&s, z, 0));
        check_qsa(run.plan, run.ring, &w, &k, &c, 0, tokens)?;
        let ev = self.ev()?;
        // SAFETY: the ranges are `dev`'s live allocations, checked above.
        let stage = time_us_cold(&s, ev, || unsafe { run.attention(&w, &k, &c, 0, tokens) })?;
        let prep = time_us_cold(&s, ev, || unsafe { run.prep(&w, &k, &c.appended(), 0, tokens) })?;
        let select = time_us_cold(&s, ev, || unsafe { run.select(&k, &c, 0, tokens) })?;
        let attend = time_us_cold(&s, ev, || unsafe { run.attend(&w, &k, &c, 0, tokens) })?;
        let q = dev.chunk_mx8(&s, z, 0);
        check_qsa(run.plan, run.ring, &w, &k, &q, 0, tokens)?;
        // SAFETY: as above.
        let attend_mx8 = time_us_cold(&s, ev, || unsafe { run.attend(&w, &k, &q, 0, tokens) })?;
        let t = tokens as usize;
        let union: u64 = s.memcpy_dtov(&dev.counts.slice(..run.plan.blocks(tokens) as usize))?.iter().map(|&c| u64::from(c)).sum();
        // DRAM traffic: the projection's rows, the caches and the output. A block's K/V reads mostly hit
        // L2, which holds all of a 16K chunk's K/V, so the attention counts them once.
        let cache = 2 * t * z.cache_row();
        let bytes = [
            t * ((z.row - z.k_at) * 2 + z.ih * z.id * 2 + z.half_rot * 4 + z.id * 2 / z.r) + cache,
            t * (z.ih * z.id * 2 + z.id * 2 / z.r) + union as usize * 4,
            t * z.q * z.d * 2 * 3 + cache,
        ];
        let layers = self.p.model.hybrid.as_ref().expect("a QSA prefill plan has a hybrid model").count(crate::config::LayerKind::FullAttention);
        for ((name, spread), bytes) in QSA_PREFILL_KERNELS.into_iter().zip([&prep, &select, &attend]).zip(bytes) {
            self.push(name, format!("{t} tok: bench, {spread}"), err, Some(spread.median), bytes as f64);
        }
        let wide = z.q * z.d;
        self.push(QSA_PREFILL_ATTENTION_MX8_KERNEL, format!("{t} tok: bench, {attend_mx8}"), err, Some(attend_mx8.median),
            (bytes[2] - t * wide * 2) as f64 + crate::mx8::rows_bytes(t as u64, wide as u64) as f64);
        self.push_covering(ROW, &QSA_PREFILL_KERNELS, format!("{t} tok: bench, {:.0} groups read per token, one layer {:.2} ms, {layers} layers {:.3} s, {stage}",
            union as f64 / t as f64, stage.median / 1e3, stage.median * f64::from(layers) / 1e6), err, Some(stage.median), bytes.iter().sum::<usize>() as f64);
        Ok(())
    }
}

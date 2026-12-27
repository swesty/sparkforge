//! The input stages over a prompt chunk (OpenSpec change `add-input-prefill`, gpu-verification): the
//! embedding and every PLE kernel against f64, each from the device's output of the kernel before
//! it; a split chunk against a whole one; and both against the one-token decode kernels.
use super::moe_prefill::par_map;
use super::{cfg, kernel, max_err_scaled, time_us_cold, to_f32, Ctx};
use crate::codegen::INPUT_PREFILL_KERNELS;
use crate::input_prefill::{EmbedChunk, InputPrefill, Pending, PleChunk, PleWeights, Span};
use crate::plan::{GemmTile, InputPrefillPlan};
use crate::ple::{conv_norm_apply, ngram_gather, ConvInputs};
use crate::reference::bf2f;
use anyhow::{ensure, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr, PushKernelArg};
use std::sync::Arc;

/// Prompt lengths around the convolution's reach (9 tokens on Flash Next) and a short one; the plan's
/// own length is checked too.
const LENGTHS: [usize; 5] = [1, 8, 9, 10, 100];
/// What every output holds before a call, a BF16 NaN: a value the call skips fails its check.
const POISON: u16 = 0xffff;
/// What the row after the ring holds: not [`POISON`], or a commit that also copies the new rows' guard row
/// into it would leave it unchanged.
const RING_GUARD: u16 = 0xfefe;
const ROW: &str = "ple prefill stage";

fn span<T: DeviceRepr>(s: &CudaStream, b: &CudaSlice<T>) -> Span {
    Span { ptr: b.device_ptr(s).0, bytes: (b.len() * std::mem::size_of::<T>()) as u64 }
}

/// Random operands for the longest chunk, on the host.
struct Host {
    values: Vec<u8>,
    scales: Vec<u8>,
    global: f32,
    state: Vec<u16>,
    block: Vec<u16>,
    down: Vec<u16>,
    ring: Vec<u16>,
    key_w: Vec<u16>,
    value_w: Vec<u16>,
    norms: [Vec<f32>; 3],
    filter: Vec<u16>,
}

/// The same operands on the device. Every output has at least one guard row past what a call may write:
/// a GEMM's to the end of its last tile, the ring's and its new rows' after their fixed length.
struct Device {
    rows: CudaSlice<u8>,
    state: CudaSlice<u16>,
    block: CudaSlice<u16>,
    down: CudaSlice<u16>,
    embedding: CudaSlice<u16>,
    key: CudaSlice<u16>,
    value: CudaSlice<u16>,
    ring: CudaSlice<u16>,
    tail: CudaSlice<u16>,
    out: CudaSlice<u16>,
    global: CudaSlice<f32>,
    key_w: CudaSlice<u16>,
    value_w: CudaSlice<u16>,
    norms: [CudaSlice<f32>; 3],
    filter: CudaSlice<u16>,
}

/// Row widths in elements, and the convolution's shape.
#[derive(Clone, Copy)]
struct Shape {
    h: usize,
    s: usize,
    emb: usize,
    taps: usize,
    dil: usize,
    /// Values of the mixer's low-rank row before its injections, and of the whole row.
    lowrank: usize,
    stride: usize,
}

impl Shape {
    fn wide(&self) -> usize {
        self.h * self.s
    }
    fn history(&self) -> usize {
        (self.taps - 1) * self.dil
    }
}

/// Fills a buffer with [`POISON`] (-1 in an `i32`).
fn poison<T>(s: &Arc<CudaStream>, b: &mut CudaSlice<T>) -> Result<()> {
    fill(s, b, POISON)
}

/// Fills a buffer with `value`, whose two bytes are the same.
fn fill<T>(s: &Arc<CudaStream>, b: &mut CudaSlice<T>, value: u16) -> Result<()> {
    let [byte, high] = value.to_le_bytes();
    ensure!(byte == high, "{value:#x} is not one byte twice");
    let bytes = b.len() * size_of::<T>();
    // SAFETY: fills exactly the allocation's bytes, on the stream that owns it.
    unsafe { cudarc::driver::result::memset_d8_async(b.device_ptr(s).0, byte, bytes, s.cu_stream())? };
    Ok(())
}

impl Device {
    fn new(s: &Arc<CudaStream>, x: &Host, shape: &Shape, plan: &InputPrefillPlan) -> Result<Self> {
        let tokens = plan.tokens as usize;
        // Every part of a chunk writes these from their first row, so a tile's padded rows end at a multiple of BM.
        let gemm = |t: &GemmTile, width: usize| s.alloc_zeros::<u16>((tokens + 1).next_multiple_of(t.bm as usize) * width);
        let ring = || s.alloc_zeros::<u16>((shape.history() + 1) * shape.wide());
        Ok(Self {
            rows: s.alloc_zeros(tokens * (shape.emb / 2 + shape.emb / 16))?,
            state: s.memcpy_stod(&x.state)?, block: s.memcpy_stod(&x.block)?, down: s.memcpy_stod(&x.down)?,
            embedding: s.alloc_zeros((tokens + 1) * shape.emb)?, key: gemm(&plan.key, shape.wide())?, value: gemm(&plan.value, shape.h)?,
            ring: ring()?, tail: ring()?, out: s.alloc_zeros((tokens + 1) * shape.wide())?,
            global: s.memcpy_stod(&[x.global])?, key_w: s.memcpy_stod(&x.key_w)?, value_w: s.memcpy_stod(&x.value_w)?,
            norms: [s.memcpy_stod(&x.norms[0])?, s.memcpy_stod(&x.norms[1])?, s.memcpy_stod(&x.norms[2])?], filter: s.memcpy_stod(&x.filter)?,
        })
    }

    fn weights(&self, s: &CudaStream) -> PleWeights {
        let [query_norm, key_norm, conv_norm] = [0, 1, 2].map(|i| span(s, &self.norms[i]));
        PleWeights { global_scale: span(s, &self.global), key: span(s, &self.key_w), value: span(s, &self.value_w), query_norm, key_norm, conv_norm,
            filter: span(s, &self.filter) }
    }

    /// The buffers of the part of a chunk that starts at its token `at`.
    fn chunk(&self, s: &CudaStream, shape: &Shape, at: usize, pending: bool) -> PleChunk {
        let from = |b: &CudaSlice<u16>, row: usize| {
            let (x, skip) = (span(s, b), (row * 2) as u64);
            Span { ptr: x.ptr + skip, bytes: x.bytes - skip }
        };
        PleChunk {
            rows: span(s, &self.rows), state: from(&self.state, at * shape.wide()),
            pending: pending.then(|| Pending { block: from(&self.block, at * shape.h), injection: from(&self.down, at * shape.stride + shape.lowrank), stride: shape.stride as u32 }),
            embedding: span(s, &self.embedding), key: span(s, &self.key), value: span(s, &self.value),
            history: span(s, &self.ring), tail: span(s, &self.tail), out: from(&self.out, at * shape.wide()),
        }
    }

    /// Uploads the packed rows of the tokens `at..at + n`, in the reader's order for a gather of `n`.
    fn upload_rows(&mut self, s: &Arc<CudaStream>, x: &Host, shape: &Shape, at: usize, n: usize) -> Result<()> {
        let (v, c) = (shape.emb / 2, shape.emb / 16);
        let rows = [&x.values[at * v..(at + n) * v], &x.scales[at * c..(at + n) * c]].concat();
        Ok(s.memcpy_htod(&rows, &mut self.rows.slice_mut(0..rows.len()))?)
    }

    /// The ring as it was, its guard row, and poison in every other output.
    fn reset(&mut self, s: &Arc<CudaStream>, x: &Host) -> Result<()> {
        self.reset_scratch(s)?;
        poison(s, &mut self.out)?;
        fill(s, &mut self.ring, RING_GUARD)?;
        Ok(s.memcpy_htod(&x.ring, &mut self.ring.slice_mut(0..x.ring.len()))?)
    }

    /// Poison in what each part of a chunk writes from the first row again.
    fn reset_scratch(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        for b in [&mut self.embedding, &mut self.key, &mut self.value, &mut self.tail] {
            poison(s, b)?;
        }
        Ok(())
    }

    /// Whether the gather, the two GEMMs, the apply and the commit, in that order, wrote past what the
    /// part just run may write: the `n` tokens from the chunk's token `at`, the first at `position`.
    fn strays(&self, s: &Arc<CudaStream>, shape: &Shape, at: usize, position: usize, n: usize) -> Result<[bool; 5]> {
        let changed = |b: &CudaSlice<u16>, from: usize, held: u16| -> Result<bool> { Ok(s.memcpy_dtov(&b.slice(from..))?.iter().any(|&v| v != held)) };
        let wrote = |b, from| changed(b, from, POISON);
        let (wide, ring) = (shape.wide(), shape.history());
        // The apply may write the new rows' slots of the part's last tokens only.
        let filled = |slot: usize| (n.saturating_sub(ring)..n).any(|t| (position + t) % ring == slot);
        let tail = s.memcpy_dtov(&self.tail)?.chunks_exact(wide).enumerate().any(|(slot, row)| !filled(slot) && row.iter().any(|&v| v != POISON));
        Ok([wrote(&self.embedding, n * shape.emb)?, wrote(&self.key, n * wide)?, wrote(&self.value, n * shape.h)?,
            tail || wrote(&self.out, (at + n) * wide)?, changed(&self.ring, ring * wide, RING_GUARD)?])
    }
}

impl Ctx<'_> {
    pub(super) fn input_prefill(&mut self) -> Result<()> {
        let (p, g, e) = (self.p, self.g, self.e);
        let Some(plan) = p.input_prefill.as_ref() else { return Ok(()) };
        // A kernel missing from the manifest or the module gets no row, which `verify` fails.
        if INPUT_PREFILL_KERNELS.iter().any(|k| kernel(g, e, k).is_none()) {
            return Ok(());
        }
        let run = InputPrefill::new(p, g, e)?;
        self.embed_prefill(&run)?;

        let s = e.stream().clone();
        let hybrid = p.model.hybrid.as_ref().expect("an input prefill plan has a hybrid model");
        let lowrank = hybrid.hc.lowrank as usize;
        let shape = Shape { h: plan.hidden as usize, s: plan.streams as usize, emb: plan.embed as usize, taps: plan.taps as usize, dil: plan.dilation as usize,
            lowrank, stride: lowrank + plan.streams as usize };
        let longest = plan.tokens as usize;
        let (h, wide, emb, ring) = (shape.h, shape.wide(), shape.emb, shape.history());
        let rng = &mut self.rng;
        let bytes = |rng: &mut crate::reference::Rng, n: usize| (0..n.div_ceil(8)).flat_map(|_| rng.next_u64().to_le_bytes()).take(n).collect::<Vec<u8>>();
        let norm = |rng: &mut crate::reference::Rng| (0..wide).map(|_| rng.unif() * 0.5).collect::<Vec<f32>>();
        let host = Host {
            values: bytes(rng, longest * emb / 2),
            // Finite E4M3 scales of magnitude at most 4.
            scales: bytes(rng, longest * emb / 16).into_iter().map(|b| if crate::fp4::e4m3(b).abs() <= 4.0 { b } else { b & 0x3f }).collect(),
            global: 0.5 + rng.unif().abs(),
            state: rng.bf16(longest * wide), block: rng.bf16(longest * h), down: rng.bf16(longest * shape.stride), ring: rng.bf16(ring * wide),
            key_w: rng.bf16_scaled(wide * emb, 0.05), value_w: rng.bf16_scaled(h * emb, 0.05),
            norms: [norm(rng), norm(rng), norm(rng)], filter: rng.bf16_scaled(wide * shape.taps, 0.5),
        };
        let mut dev = Device::new(&s, &host, &shape, plan)?;

        // Position 0 (no earlier tap) and one past a full ring; with and without a pending block.
        let later = ring + 5;
        let mut worst = 0f64;
        let starts = [(0, false), (0, true), (later, false), (later, true)];
        for tokens in LENGTHS.into_iter().filter(|&t| t < longest).chain([longest]) {
            let mut errs = [0f64; 5];
            for &(start, pending) in &starts {
                let e = self.ple_against_f64(&run, &host, &mut dev, &shape, start, tokens, pending)?;
                for (a, b) in errs.iter_mut().zip(e) {
                    *a = a.max(b);
                }
            }
            let case = |what: &str| format!("{tokens} tok, {} starts: {what}", starts.len());
            self.push("ple_prefill_gather", case("every value"), errs[0], None, 0.0);
            self.push("gemm_ple_key_proj", case("sampled rows and columns"), errs[1], None, 0.0);
            self.push("gemm_ple_value_proj", case("sampled rows and columns"), errs[2], None, 0.0);
            self.push("ple_prefill_apply", case("every output"), errs[3], None, 0.0);
            self.push("ple_prefill_commit", case("every ring value"), errs[4], None, 0.0);
            worst = errs.iter().fold(worst, |a, &b| a.max(b));
        }
        worst = worst.max(self.ple_split(&run, &host, &mut dev, &shape, later)?);
        if self.o.bench {
            self.ple_bench(&run, &host, &mut dev, &shape, worst)?;
        }
        Ok(())
    }

    /// The embedding at each length, from position 0 and a later one: bitwise the table's rows in every
    /// stream and the ids in the history, with nothing written past them; and the same after each part of
    /// a split chunk.
    fn embed_prefill(&mut self, run: &InputPrefill) -> Result<()> {
        let s = self.e.stream().clone();
        let plan = run.plan;
        let (h, streams, longest) = (plan.hidden as usize, plan.streams as usize, plan.tokens as usize);
        let vocab = 4 * longest;
        let table = self.rng.bf16(vocab * h);
        // One id more than the longest chunk, so that a kernel that takes it writes a row past the chunk.
        let ids: Vec<i32> = (0..=longest).map(|_| (self.rng.next_u64() % vocab as u64) as i32).collect();
        let (dt, di) = (s.memcpy_stod(&table)?, s.memcpy_stod(&ids)?);
        let later = 14usize;
        let mut wide = s.alloc_zeros::<u16>((longest + 1) * streams * h)?;
        let mut history = s.alloc_zeros::<i32>(later + longest + 1)?;
        let (mut bad, mut checked) = (vec![], vec![]);
        for tokens in LENGTHS.into_iter().filter(|&t| t < longest).chain([longest]) {
            let split = (tokens > 1).then(|| vec![(tokens / 3).max(1), tokens]); // both parts hold a token
            for (start, cuts) in [0, later].into_iter().flat_map(|p| [Some(vec![tokens]), split.clone()].into_iter().flatten().map(move |c| (p, c))) {
                poison(&s, &mut wide)?;
                poison(&s, &mut history)?;
                let (mut at, mut good) = (0, true);
                for &end in &cuts {
                    let part = |x: Span, skip: usize| Span { ptr: x.ptr + skip as u64, bytes: x.bytes - skip as u64 };
                    let x = EmbedChunk { table: span(&s, &dt), token_ids: part(span(&s, &di), at * 4), history: span(&s, &history), wide: part(span(&s, &wide), at * streams * h * 2) };
                    // SAFETY: the ranges are the live allocations above, and the ids are below `vocab`.
                    unsafe { run.embed(&x, (start + at) as u32, (end - at) as u32)? };
                    at = end;
                    let (got, hist) = (s.memcpy_dtov(&wide)?, s.memcpy_dtov(&history)?);
                    good &= got.chunks_exact(h).enumerate().all(|(i, row)| match i / streams {
                        t if t < end => row == &table[ids[t] as usize * h..][..h],
                        _ => row.iter().all(|&v| v == POISON),
                    });
                    good &= hist.iter().enumerate().all(|(i, &v)| v == if (start..start + end).contains(&i) { ids[i - start] } else { -1 });
                }
                if !good {
                    bad.push(format!("{tokens} tok from {start} in {} parts", cuts.len()));
                }
            }
            checked.push(tokens);
        }
        let err = if bad.is_empty() { 0.0 } else { f64::INFINITY };
        self.push("embed_prefill", format!("{checked:?} tok, 2 starts, whole, and split if over 1 tok: {}", if bad.is_empty() { "bitwise".into() } else { format!("WRONG at {}", bad.join(", ")) }), err, None, 0.0);
        if self.o.bench {
            let x = EmbedChunk { table: span(&s, &dt), token_ids: span(&s, &di), history: span(&s, &history), wide: span(&s, &wide) };
            // SAFETY: as above.
            let t = time_us_cold(&s, self.ev()?, || unsafe { run.embed(&x, 0, plan.tokens) })?;
            self.push("embed_prefill", format!("{longest} tok: bench, {t}"), err, Some(t.median), (longest * h * 2 * (1 + streams)) as f64);
        }
        Ok(())
    }

    /// The errors of the five kernels over one chunk: decoded rows, keys, values, output and ring.
    /// A value written past the chunk makes its kernel's error infinite.
    #[allow(clippy::too_many_arguments)]
    fn ple_against_f64(&mut self, run: &InputPrefill, x: &Host, dev: &mut Device, shape: &Shape, start: usize, tokens: usize, pending: bool) -> Result<[f64; 5]> {
        let s = self.e.stream().clone();
        let (h, streams, wide, emb, ring) = (shape.h, shape.s, shape.wide(), shape.emb, shape.history());
        dev.reset(&s, x)?;
        dev.upload_rows(&s, x, shape, 0, tokens)?;
        // SAFETY: the ranges are `dev`'s live allocations.
        unsafe { run.ple(&dev.weights(&s), &dev.chunk(&s, shape, 0, pending), start as u32, tokens as u32)? };
        let strays = dev.strays(&s, shape, 0, start, tokens)?;
        let read = |b: &CudaSlice<u16>, width: usize| s.memcpy_dtov(&b.slice(0..tokens * width));
        let (e, k, v, o) = (read(&dev.embedding, emb)?, read(&dev.key, wide)?, read(&dev.value, h)?, read(&dev.out, wide)?);
        let max = |errs: Vec<f64>| errs.into_iter().fold(0f64, f64::max);

        let gather = max(par_map(tokens, |t| {
            let row = [&x.values[t * emb / 2..][..emb / 2], &x.scales[t * emb / 16..][..emb / 16]].concat();
            max_err_scaled(&to_f32(&e[t * emb..][..emb]), &ngram_gather(&row, x.global, emb))
        }));
        let mut rows = vec![0, 1, 127, 128, tokens / 2, tokens.saturating_sub(2), tokens - 1];
        rows.retain(|&r| r < tokens);
        rows.sort();
        rows.dedup();
        let gemm = |c: &[u16], w: &[u16], n: usize| {
            let by_row = par_map(rows.len(), |i| max_err_scaled(&to_f32(&c[rows[i] * n..][..n]), &super::gemm_row(&e[rows[i] * emb..][..emb], w, n)));
            let by_col = par_map(16, |i| {
                let j = i * (n - 1) / 15;
                let got: Vec<f32> = (0..tokens).map(|t| bf2f(c[t * n + j])).collect();
                let want: Vec<f64> = (0..tokens).map(|t| e[t * emb..][..emb].iter().zip(&w[j * emb..][..emb]).map(|(&a, &b)| f64::from(bf2f(a)) * f64::from(bf2f(b))).sum()).collect();
                max_err_scaled(&got, &want)
            });
            max(by_row).max(max(by_col))
        };
        let (key, value) = (gemm(&k, &x.key_w, wide), gemm(&v, &x.value_w, h));

        // The f64 stage from the device's keys and values. A token's normalized row does not depend on
        // the ring, so all of them come first and each token's convolution then reads the right ones.
        let zeros = vec![0u16; ring * wide];
        let token = |t: usize, history: &[u16]| {
            let inputs = ConvInputs { state: &x.state[t * wide..][..wide], block: pending.then(|| &x.block[t * h..][..h]),
                injection: &x.down[t * shape.stride + shape.lowrank..][..streams], key: &k[t * wide..][..wide], value: &v[t * h..][..h],
                query_norm: &x.norms[0], key_norm: &x.norms[1], conv_norm: &x.norms[2], filter: &x.filter, history };
            conv_norm_apply(&inputs, streams, h, shape.taps, shape.dil, self.p.model.rms_eps, start + t)
        };
        let normed: Vec<Vec<u16>> = par_map(tokens, |t| token(t, &zeros).1);
        // The ring after the chunk's first `t` tokens.
        let ring_at = |t: usize| {
            let mut r = x.ring.clone();
            for u in t.saturating_sub(ring)..t {
                r[(start + u) % ring * wide..][..wide].copy_from_slice(&normed[u]);
            }
            r
        };
        let apply = max(par_map(tokens, |t| max_err_scaled(&to_f32(&o[t * wide..][..wide]), &token(t, &ring_at(t)).0)));
        let (got, want) = (s.memcpy_dtov(&dev.ring.slice(0..ring * wide))?, ring_at(tokens));
        let kept: f64 = if (0..ring).filter(|r| !(tokens.saturating_sub(ring)..tokens).any(|u| (start + u) % ring == *r))
            .all(|r| got[r * wide..][..wide] == x.ring[r * wide..][..wide]) { 0.0 } else { f64::INFINITY };
        let commit = max_err_scaled(&to_f32(&got), &want.iter().map(|&v| f64::from(bf2f(v))).collect::<Vec<_>>()).max(kept);
        let mut errs = [gather, key, value, apply, commit];
        for (err, stray) in errs.iter_mut().zip(strays) {
            if stray {
                *err = f64::INFINITY;
            }
        }
        Ok(errs)
    }

    /// A chunk in two parts gives the whole chunk's output and ring bitwise, at 100 tokens and at the
    /// plan's, with nothing written past a part before the next one runs; and at 100 tokens, or the
    /// plan's if fewer, the whole chunk agrees with the decode kernels run token by token.
    fn ple_split(&mut self, run: &InputPrefill, x: &Host, dev: &mut Device, shape: &Shape, start: usize) -> Result<f64> {
        let s = self.e.stream().clone();
        let wide = shape.wide();
        let covers = &INPUT_PREFILL_KERNELS[1..];
        let longest = run.plan.tokens as usize;
        let mut worst = 0f64;
        let short = longest.min(100);
        let mut lengths = vec![(short, vec![1, 5, 37, 95])];
        if longest > short {
            lengths.push((longest, vec![longest / 2 + 1]));
        }
        for (tokens, mut cuts) in lengths {
            cuts.retain(|&c| c < tokens); // both parts hold a token
            // The output, the ring, and whether a part wrote past its own rows.
            let mut call = |parts: &[usize]| -> Result<(Vec<u16>, Vec<u16>, bool)> {
                dev.reset(&s, x)?;
                let (mut at, mut stray) = (0, false);
                for &end in parts {
                    dev.reset_scratch(&s)?;
                    dev.upload_rows(&s, x, shape, at, end - at)?;
                    // SAFETY: the ranges are `dev`'s live allocations.
                    unsafe { run.ple(&dev.weights(&s), &dev.chunk(&s, shape, at, true), (start + at) as u32, (end - at) as u32)? };
                    stray |= dev.strays(&s, shape, at, start + at, end - at)?.contains(&true);
                    at = end;
                }
                Ok((s.memcpy_dtov(&dev.out.slice(0..tokens * wide))?, s.memcpy_dtov(&dev.ring.slice(0..x.ring.len()))?, stray))
            };
            let whole = call(&[tokens])?;
            let mut bad = vec![];
            if whole.2 {
                bad.push("the whole chunk writes past its rows".to_string());
            }
            for &cut in &cuts {
                let (out, ring, stray) = call(&[cut, tokens])?;
                if stray || (&out, &ring) != (&whole.0, &whole.1) {
                    bad.push(format!("the split at {cut} DIFFERS or writes past a part"));
                }
            }
            let err = if bad.is_empty() { 0.0 } else { f64::INFINITY };
            if !cuts.is_empty() || !bad.is_empty() {
                self.push_covering(ROW, covers, format!("{tokens} tok split at {cuts:?}: {}", if bad.is_empty() { "output and ring bitwise".into() } else { bad.join(", ") }), err, None, 0.0);
            }
            worst = worst.max(err);
            if tokens != short {
                continue;
            }
            let decode = ["ple_ngram_gather", "gemv_ple_key_proj", "gemv_ple_value_proj", "ple_conv_norm_apply"].map(|k| kernel(self.g, self.e, k));
            let [Some(gather), Some(key), Some(value), Some(apply)] = decode else { continue };
            dev.reset(&s, x)?;
            let w = dev.weights(&s);
            for t in 0..tokens {
                dev.upload_rows(&s, x, shape, t, 1)?;
                let position = s.memcpy_stod(&[(start + t) as i32])?;
                let c = dev.chunk(&s, shape, t, true);
                let pending = c.pending.expect("asked for");
                // SAFETY: one token's launches over `dev`'s live allocations.
                unsafe {
                    s.launch_builder(gather.1).arg(&c.rows.ptr).arg(&w.global_scale.ptr).arg(&c.embedding.ptr).launch(cfg(gather.0.grid, gather.0.block, gather.0.dyn_smem))?;
                    for ((k, f), weight, y) in [(key, w.key, c.key), (value, w.value, c.value)] {
                        s.launch_builder(f).arg(&weight.ptr).arg(&c.embedding.ptr).arg(&y.ptr).launch(cfg(k.grid, k.block, k.dyn_smem))?;
                    }
                    s.launch_builder(apply.1).arg(&c.state.ptr).arg(&pending.block.ptr).arg(&pending.injection.ptr).arg(&c.key.ptr).arg(&c.value.ptr)
                        .arg(&w.query_norm.ptr).arg(&w.key_norm.ptr).arg(&w.conv_norm.ptr).arg(&w.filter.ptr).arg(&position).arg(&c.history.ptr).arg(&c.out.ptr)
                        .launch(cfg(apply.0.grid, apply.0.block, apply.0.dyn_smem))?;
                }
                s.synchronize()?;
            }
            let f64s = |v: &[u16]| v.iter().map(|&v| f64::from(bf2f(v))).collect::<Vec<_>>();
            let (out, ring) = (s.memcpy_dtov(&dev.out.slice(0..tokens * wide))?, s.memcpy_dtov(&dev.ring.slice(0..x.ring.len()))?);
            let (eo, er) = (max_err_scaled(&to_f32(&whole.0), &f64s(&out)), max_err_scaled(&to_f32(&whole.1), &f64s(&ring)));
            self.push_covering(ROW, covers, format!("{tokens} tok against decode token by token: output {eo:.1e}, ring {er:.1e}"), eo.max(er), None, 0.0);
            worst = worst.max(eo).max(er);
        }
        Ok(worst)
    }

    /// Cold-L2 medians of each kernel and of the whole stage at the plan's tokens, every row with the
    /// checks' error.
    fn ple_bench(&mut self, run: &InputPrefill, x: &Host, dev: &mut Device, shape: &Shape, err: f64) -> Result<()> {
        let s = self.e.stream().clone();
        let tokens = run.plan.tokens;
        let (t, h, wide, emb) = (tokens as usize, shape.h, shape.wide(), shape.emb);
        ensure!(x.values.len() == t * emb / 2, "the operands are for the plan's tokens");
        dev.reset(&s, x)?;
        dev.upload_rows(&s, x, shape, 0, t)?;
        let (w, c) = (dev.weights(&s), dev.chunk(&s, shape, 0, true));
        let ev = self.ev()?;
        let tflops = |n: usize, us: f64| 2.0 * (t * n * emb) as f64 / us / 1e6;
        // SAFETY: the ranges are `dev`'s live allocations, checked by the whole stage's first call.
        let stage = time_us_cold(&s, ev, || unsafe { run.ple(&w, &c, 0, tokens) })?;
        let gather = time_us_cold(&s, ev, || unsafe { run.gather(&w, &c, tokens) })?;
        let key = time_us_cold(&s, ev, || unsafe { run.project(false, &w, &c, tokens) })?;
        let value = time_us_cold(&s, ev, || unsafe { run.project(true, &w, &c, tokens) })?;
        let apply = time_us_cold(&s, ev, || unsafe { run.apply(&w, &c, 0, tokens) })?;
        let commit = time_us_cold(&s, ev, || unsafe { run.commit(&c, 0, tokens) })?;
        let gather_bytes = t * (emb / 2 + emb / 16 + emb * 2);
        let gemm_bytes = |n: usize| (t * emb + n * emb + t * n) * 2;
        let apply_bytes = (3 * t * wide + 2 * t * h) * 2;
        let commit_bytes = run.plan.commit_bytes(tokens) as usize;
        self.push("ple_prefill_gather", format!("{t} tok: bench, {gather}"), err, Some(gather.median), gather_bytes as f64);
        self.push("gemm_ple_key_proj", format!("{t} tok: bench, {:.1} TFLOP/s, {key}", tflops(wide, key.median)), err, Some(key.median), gemm_bytes(wide) as f64);
        self.push("gemm_ple_value_proj", format!("{t} tok: bench, {:.1} TFLOP/s, {value}", tflops(h, value.median)), err, Some(value.median), gemm_bytes(h) as f64);
        self.push("ple_prefill_apply", format!("{t} tok: bench, {apply}"), err, Some(apply.median), apply_bytes as f64);
        self.push("ple_prefill_commit", format!("{t} tok: bench, {commit}"), err, Some(commit.median), commit_bytes as f64);
        let bytes = gather_bytes + gemm_bytes(wide) + gemm_bytes(h) + apply_bytes + commit_bytes;
        self.push_covering(ROW, &INPUT_PREFILL_KERNELS[1..], format!("{t} tok: bench, all five launches {:.2} ms, {stage}", stage.median / 1e3), err, Some(stage.median), bytes as f64);
        Ok(())
    }
}

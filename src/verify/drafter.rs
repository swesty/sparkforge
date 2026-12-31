//! The DFlash2 drafter (OpenSpec change `add-dflash2-drafter`, gpu-verification): every kernel at every
//! block size against f64. The checks walk the launch lists a pass is made of (`drafter::pass`), read each
//! kernel's inputs from the device, and compare its output with the reference computed from them. What a
//! launch leaves outside the rows asked for must not change.
use super::{time_us_pdl_reset, time_us_rotated, Evictor, Opts};
use crate::codegen::Generated;
use crate::drafter::pass::{arm, launch, Arg, Half, Launch, Memory, Pass, Step};
use crate::drafter::plan::DrafterPlan;
use crate::drafter::recorded::{compare, logit_error, swapped, Compared, Recording, Run};
use crate::drafter::reference::{self as dref, Weights};
use crate::drafter::weights::{layout, DrafterCheckpoint};
use crate::fp4::{quantize_weight_rows, weight_global_scale, Operands};
use crate::drafter::{codegen as dgen, BlockShape, DrafterSpec, MAX_BLOCK_ROWS, MAX_DRAFTS};
use crate::estimate::{max_err, max_err_scaled, Row, Rows};
use crate::input_prefill::Span;
use crate::plan::{Fp4Gemv, Plan, Staging, DRAFT_HEAD};
use crate::reference::{bf2f, f2bf, silu_mul, Rng};
use crate::runtime::Engine;
use crate::weights::{self, Checkpoint};
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DevicePtr};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

/// BF16 NaN: what the cache holds where no row may read.
const NAN: u16 = 0x7fc0;
/// Selector scores this close may rank either way in the kernel's f32.
pub(super) const SCORE_ROUNDING: f64 = 1e-4;
/// Rows before and after the token tables that no kernel may read.
const GUARD: usize = 1;
/// Overlapped passes compared at each block size: a kernel that reads too early does so only on some runs.
const OVERLAPPED_RUNS: u32 = 3;

/// What a launch must leave in a range of a buffer.
enum Want {
    /// These bytes.
    Bits(Vec<u8>),
    /// BF16 within tolerance, each value against itself, per row of this width.
    Near(Vec<f64>, usize),
    /// BF16 within tolerance of the row's largest value: a kernel that rounds in between.
    Scaled(Vec<f64>, usize),
    /// Written, and compared elsewhere.
    Unchecked,
}

struct Out {
    buffer: &'static str,
    /// First byte, and how many.
    at: usize,
    len: usize,
    want: Want,
}

impl Out {
    fn bits(buffer: &'static str, at: usize, v: &[u16]) -> Self { Self { buffer, at: 2 * at, len: 2 * v.len(), want: Want::Bits(bytes(v)) } }
    fn words(buffer: &'static str, v: &[u32]) -> Self { Self { buffer, at: 0, len: 4 * v.len(), want: Want::Bits(v.iter().flat_map(|x| x.to_le_bytes()).collect()) } }
    fn near(buffer: &'static str, at: usize, v: Vec<f64>, width: usize) -> Self { Self { buffer, at: 2 * at, len: 2 * v.len(), want: Want::Near(v, width) } }
    fn scaled(buffer: &'static str, at: usize, v: Vec<f64>, width: usize) -> Self { Self { buffer, at: 2 * at, len: 2 * v.len(), want: Want::Scaled(v, width) } }
    fn unchecked(buffer: &'static str, at: usize, len: usize) -> Self { Self { buffer, at: 2 * at, len: 2 * len, want: Want::Unchecked } }

    fn err(&self, got: &[u8]) -> f64 {
        let rows = |v: &[f64], width: usize, f: fn(&[f32], &[f64]) -> f64| {
            let got: Vec<f32> = halves(got).iter().map(|&h| bf2f(h)).collect();
            got.chunks(width).zip(v.chunks(width)).map(|(g, w)| f(g, w)).fold(0.0, f64::max)
        };
        match &self.want {
            Want::Bits(b) => if got == b { 0.0 } else { f64::INFINITY },
            Want::Near(v, w) => rows(v, *w, max_err),
            Want::Scaled(v, w) => rows(v, *w, max_err_scaled),
            Want::Unchecked => 0.0,
        }
    }
}

fn bytes(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

fn halves(b: &[u8]) -> Vec<u16> { b.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect() }

/// The buffers a step updates in place, so they are not poisoned before it.
fn in_place(step: Step, buffer: &str) -> bool {
    matches!((step, buffer), (Step::Tap, "taps") | (_, "k_cache" | "v_cache") | (Step::BlockAppend(_), "qkv") | (Step::ConvOut(..), "residual"))
}

/// A drafter with random weights on the device, its host copy, and the target's `lm_head` and embedding.
struct Bench<'a> {
    plan: &'a DrafterPlan,
    s: Arc<CudaStream>,
    engine: &'a Engine,
    target: &'a Engine,
    pass: Pass<'a>,
    weights: Weights,
    head: Head,
    /// As the device holds it, so it may be no token.
    anchor: u32,
    /// Embeddings of the anchor and mask tokens.
    embedded: [Vec<u16>; 2],
    /// The two tables the anchor indexes, embeddings and predecessors, between their guard rows.
    tables: [CudaSlice<u8>; 2],
    /// Where a block starts unless the case says otherwise.
    position: u32,
    buffers: BTreeMap<&'static str, CudaSlice<u8>>,
    /// The device weights, kept allocated.
    _held: Vec<CudaSlice<u8>>,
    /// The worst error of each kernel in each case, in the order they first ran.
    worst: Vec<(String, String, Vec<String>, f64)>,
}

/// The host's copy of the head the drafts are scored with.
enum Head {
    Bf16(Vec<u16>),
    /// The 4-bit copy a loader would make of the BF16 head, and its plan.
    Nvfp4(Operands, Fp4Gemv),
}

impl Head {
    /// `head` in the form `plan` reads.
    fn new(plan: &DrafterPlan, p: &Plan, head: Vec<u16>) -> Result<Self> {
        if plan.head != DRAFT_HEAD { return Ok(Head::Bf16(head)); }
        let (n, k) = (plan.spec.vocab as usize, plan.spec.hidden as usize);
        let f = p.draft_head().and_then(|g| g.fp4.clone()).context("the target has no 4-bit draft head")?;
        let g = weight_global_scale(head.iter().fold(0f32, |m, &v| m.max(bf2f(v).abs())));
        let (mut codes, mut scales) = (vec![0u8; n * k / 2], vec![0u8; n * k / 16]);
        let per = n.div_ceil(16);
        std::thread::scope(|sc| {
            for ((w, c), s) in head.chunks(per * k).zip(codes.chunks_mut(per * k / 2)).zip(scales.chunks_mut(per * k / 16)) {
                sc.spawn(move || quantize_weight_rows(w, k, g, c, s));
            }
        });
        Ok(Head::Nvfp4(Operands { n, k, experts: 1, codes, scales, gscale: vec![1.0 / g] }, f))
    }

    /// The f64 scores of the rows of `x`.
    fn project(&self, vocab: usize, h: usize, x: &[u16]) -> Result<Vec<f64>> {
        match self {
            Head::Bf16(w) => Ok(dref::project(w, vocab, x)),
            Head::Nvfp4(o, f) => Ok(x.chunks(h).map(|r| o.reference(f, &[], &r.iter().map(|&v| f64::from(bf2f(v))).collect::<Vec<_>>())).collect::<Result<Vec<_>>>()?.concat()),
        }
    }
}

fn span(s: &CudaStream, b: &CudaSlice<u8>) -> Span { Span { ptr: b.device_ptr(s).0, bytes: b.len() as u64 } }

/// `b` without `guard` bytes at each end.
fn inside(s: &CudaStream, b: &CudaSlice<u8>, guard: usize) -> Span { Span { ptr: span(s, b).ptr + guard as u64, bytes: (b.len() - 2 * guard) as u64 } }

/// Random weights of the sizes a checkpoint has: matrices keep their output near 1, the attention's norms
/// spread its scores over several units, and the selector's codebooks move its choice.
fn random_weights(s: &DrafterSpec, rng: &mut Rng) -> Weights {
    Weights(layout(s).iter().map(|p| {
        let shape = &p.parts[0].1;
        let scale = match p.name.as_str() {
            n if n.ends_with("q_norm") || n == "k_norms" => 3.0,
            "predecessors" | "successors" => 0.5,
            n if n.ends_with("conv_deltas") => 0.3 * (3.0 / shape[1] as f32).sqrt(),
            _ if shape.len() == 2 => (3.0 / shape[1] as f32).sqrt(),
            _ => 1.0,
        };
        (p.name.clone(), rng.bf16_scaled(p.bytes() as usize / 2, scale))
    }).collect())
}

/// Whether `p` stores `lm_head` in 12-bit rows.
fn packed_head(p: &Plan) -> bool { p.gemv.iter().any(|g| g.linear == "lm_head" && g.bf12) }

impl<'a> Bench<'a> {
    /// Random weights, and an embedding table of which only the rows a block reads are set. The anchor is the last
    /// token that is not the mask.
    fn random(plan: &'a DrafterPlan, g: &'a Generated, engine: &'a Engine, p: &Plan, tg: &'a Generated, target: &'a Engine, rng: &mut Rng) -> Result<Self> {
        let s = engine.stream();
        let spec = &plan.spec;
        let (h, vocab) = (spec.hidden as usize, spec.vocab as usize);
        let weights = random_weights(spec, rng);
        let mut head = rng.bf16_scaled(vocab * h, (3.0 / h as f32).sqrt());
        if packed_head(p) { crate::bf12::plant_escapes(&mut head, vocab, h); }
        let mut table = s.alloc_zeros::<u8>((vocab + 2 * GUARD) * h * 2)?;
        let anchor = spec.vocab - if spec.mask_token == spec.vocab - 1 { 2 } else { 1 };
        let embedded = [rng.bf16(h), rng.bf16(h)];
        for (token, row) in [anchor, spec.mask_token].into_iter().zip(&embedded) {
            let at = (GUARD + token as usize) * h * 2;
            s.memcpy_htod(&bytes(row), &mut table.slice_mut(at..at + h * 2))?;
        }
        let mut b = Self::new(plan, g, engine, p, tg, target, weights, head, table, GUARD)?;
        b.embedded = embedded;
        b.set_anchor(anchor)?;
        Ok(b)
    }

    /// `table` holds the embedding between `guard` rows on each side.
    #[allow(clippy::too_many_arguments)]
    fn new(plan: &'a DrafterPlan, g: &'a Generated, engine: &'a Engine, p: &Plan, tg: &'a Generated, target: &'a Engine,
           weights: Weights, head: Vec<u16>, table: CudaSlice<u8>, guard: usize) -> Result<Self> {
        let s = engine.stream().clone();
        let (h, vocab) = (plan.spec.hidden as usize, plan.spec.vocab as usize);
        let mut held = vec![];
        let mut keep = |b: CudaSlice<u8>| { let at = span(&s, &b); held.push(b); at };
        let mut spans = BTreeMap::new();
        let rank = plan.spec.selector_rank as usize;
        let before = vec![0; guard * rank];
        let predecessors = s.memcpy_stod(&bytes(&[&before, weights.get("predecessors")?, &before].concat()))?;
        spans.insert("predecessors".to_string(), inside(&s, &predecessors, guard * rank * 2));
        for (name, v) in weights.0.iter().filter(|(n, _)| *n != "predecessors") {
            spans.insert(name.clone(), keep(s.memcpy_stod(&bytes(v))?));
        }
        let head = Head::new(plan, p, head)?;
        let mut head_scratch = vec![];
        let head_spans = match &head {
            Head::Nvfp4(o, _) => {
                let (w, sf) = o.packed()?;
                // One split and one matrix: the kernel reads none of the ids, the split sums and the counter.
                for _ in 0..2 { head_scratch.push(keep(s.alloc_zeros::<u8>(16)?)); }
                vec![keep(s.memcpy_stod(&w)?), keep(s.memcpy_stod(&sf)?), keep(s.memcpy_stod(&o.gscale[0].to_le_bytes())?), keep(s.alloc_zeros::<u8>(16)?)]
            }
            Head::Bf16(head) if packed_head(p) => {
                let b = crate::bf12::pack("lm_head", head, vocab, h)?;
                let words = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
                vec![keep(s.memcpy_stod(&b.rows)?), keep(s.memcpy_stod(&words(&b.table))?), keep(s.memcpy_stod(&words(&b.escapes))?)]
            }
            Head::Bf16(head) => vec![keep(s.memcpy_stod(&bytes(head))?)],
        };
        let mut buffers = BTreeMap::new();
        for b in &plan.buffers {
            buffers.insert(b.name, s.alloc_zeros::<u8>(b.bytes as usize)?);
        }
        let memory = Memory { weights: spans, buffers: buffers.iter().map(|(n, b)| (*n, span(&s, b))).collect(), embedding: inside(&s, &table, guard * h * 2), head: head_spans, head_scratch };
        let pass = Pass::new(plan, g, tg, memory)?;
        Ok(Self { plan, s, engine, target, pass, weights, head, anchor: 0, embedded: [vec![], vec![]], tables: [table, predecessors], position: plan.check_start(plan.longest_context()), buffers, _held: held, worst: vec![] })
    }

    fn set_anchor(&mut self, anchor: u32) -> Result<()> {
        self.anchor = anchor;
        self.write("anchor", 0, &anchor.to_le_bytes())
    }

    fn spec(&self) -> &'a DrafterSpec { &self.plan.spec }

    fn func(&self, l: &Launch) -> Result<&'a CudaFunction> {
        let e = if l.step == Step::Head { self.target } else { self.engine };
        e.func(&l.entry).with_context(|| format!("{} is not loaded", l.entry))
    }

    fn write(&mut self, name: &str, at: usize, v: &[u8]) -> Result<()> {
        let b = self.buffers.get_mut(name).with_context(|| format!("no buffer {name}"))?;
        Ok(self.s.memcpy_htod(v, &mut b.slice_mut(at..at + v.len()))?)
    }

    fn set(&mut self, name: &str, v: &[u16]) -> Result<()> { self.write(name, 0, &bytes(v)) }

    fn poison(&mut self, name: &str) -> Result<()> {
        let n = self.buffers[name].len();
        self.write(name, 0, &vec![0xff; n])
    }

    fn read(&self, name: &str) -> Result<Vec<u8>> { Ok(self.s.memcpy_dtov(&self.buffers[name])?) }

    /// The first `n` BF16 values of a buffer.
    fn bf16(&self, name: &str, n: usize) -> Result<Vec<u16>> { Ok(halves(&self.s.memcpy_dtov(&self.buffers[name].slice(0..2 * n))?)) }

    fn words(&self, name: &str, n: usize) -> Result<Vec<u32>> {
        Ok(self.s.memcpy_dtov(&self.buffers[name].slice(0..4 * n))?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    /// One layer's cache.
    fn cache(&self, name: &str, l: u32) -> Result<Vec<u16>> {
        let n = (self.plan.ring * self.spec().kv_dim()) as usize * 2;
        Ok(halves(&self.s.memcpy_dtov(&self.buffers[name].slice(l as usize * n..(l as usize + 1) * n))?))
    }

    fn note(&mut self, kernel: &str, case: &str, covers: &[String], err: f64) {
        match self.worst.iter_mut().find(|(k, c, ..)| k == kernel && c == case) {
            Some(w) => w.3 = w.3.max(err),
            None => self.worst.push((kernel.into(), case.into(), covers.to_vec(), err)),
        }
    }

    /// What `l` must write, computed from what the device holds before it. `shape.rows` rows start at
    /// position `start`; `from` is the first row of an attention output to compare.
    fn expect(&self, l: &Launch, shape: BlockShape, start: u32, from: usize) -> Result<Vec<Out>> {
        let s = self.spec();
        let u = |v: u32| v as usize;
        let (rows, d) = (u(shape.rows), u(shape.drafts));
        let (h, qd, kv, hd, ring) = (u(s.hidden), u(s.q_dim()), u(s.kv_dim()), u(s.head_dim), u(self.plan.ring));
        let w = |name: &str| self.weights.get(name);
        let lw = |layer: u32, name: &str| self.weights.layer(layer, name);
        let half = |half: Half| if half == Half::Attention { "attention" } else { "mlp" };
        let gemv = |weight: &[u16], n: usize, x: &[u16], out: &'static str| vec![Out::near(out, 0, dref::project(weight, n, x), n)];
        // A key head as stored: normalized, rounded, rotated.
        let stored = |heads: &[u16], norm: &[u16], pos: u32| dref::rotate(s, &dref::round(&dref::rmsnorm(heads, norm, s.rms_eps)), pos);
        let normed = |x: &[u16], norm: &[u16]| Out::near("normed", 0, dref::rmsnorm(x, norm, s.rms_eps), h);
        // For a long context, only the first and last rows are recomputed.
        let sample: Vec<usize> = (0..rows).filter(|r| rows <= 64 || *r < 16 || *r + 16 >= rows).collect();
        let sampled = |weight: &[u16], n: usize, x: &[u16], out: &'static str| {
            let k = x.len() / rows;
            let mut v: Vec<Out> = sample.iter().map(|&r| Out::near(out, r * n, dref::project(weight, n, &x[r * k..][..k]), n)).collect();
            v.push(Out::unchecked(out, 0, rows * n));
            v
        };
        Ok(match l.step {
            Step::Tap => unreachable!("taps are checked on their own"),
            Step::Fc => sampled(w("fc")?, h, &self.bf16("taps", rows * u(s.tap_width()))?, "context"),
            Step::ContextNorm => vec![Out::near("context_normed", 0, dref::rmsnorm(&self.bf16("context", rows * h)?, w("hidden_norm")?, s.rms_eps), h)],
            Step::ContextKv => sampled(w("ctx_kv")?, 2 * kv * u(s.layers), &self.bf16("context_normed", rows * h)?, "context_kv"),
            Step::ContextRotary | Step::BlockRotary => {
                let table: Vec<u16> = (0..rows as u32).flat_map(|r| {
                    let cs = dref::cos_sin(s, start + r);
                    cs.iter().map(|c| f2bf(c.0)).chain(cs.iter().map(|c| f2bf(c.1))).collect::<Vec<_>>()
                }).collect();
                vec![Out::bits("rotary", 0, &table)]
            }
            Step::ContextAppend => {
                let x = self.bf16("context_kv", rows * 2 * kv * u(s.layers))?;
                let mut out = vec![];
                for (r, row) in x.chunks(2 * kv * u(s.layers)).enumerate() {
                    for (layer, one) in row.chunks(2 * kv).enumerate() {
                        let at = (layer * ring + (u(start) + r) % ring) * kv;
                        out.push(Out::scaled("k_cache", at, stored(&one[..kv], self.weights.k_norm(s, layer as u32)?, start + r as u32), hd));
                        out.push(Out::bits("v_cache", at, &one[kv..]));
                    }
                }
                out
            }
            Step::Embed => {
                let anchor = if self.anchor < s.vocab { self.embedded[0].clone() } else { vec![0; h] };
                let x: Vec<u16> = [anchor, self.embedded[1].repeat(rows - 1)].concat();
                vec![normed(&x, lw(0, "input_norm")?), Out::bits("residual", 0, &x)]
            }
            Step::Deltas(layer, part) => gemv(lw(layer, &format!("{}_conv_deltas", half(part)))?, u(s.conv_deltas()), &self.bf16("normed", rows * h)?, "deltas"),
            Step::ConvIn(layer, part) => {
                let (x, deltas) = (self.bf16("normed", rows * h)?, self.bf16("deltas", rows * u(s.conv_deltas()))?);
                vec![Out::bits("conv", 0, &dref::convolve(s, 0, &x, &deltas, lw(layer, &format!("{}_conv_base", half(part)))?))]
            }
            Step::Qkv(layer) => gemv(lw(layer, "qkv")?, qd + 2 * kv, &self.bf16("conv", rows * h)?, "qkv"),
            Step::BlockAppend(layer) => {
                let x = self.bf16("qkv", rows * (qd + 2 * kv))?;
                let mut out = vec![];
                for (r, row) in x.chunks(qd + 2 * kv).enumerate() {
                    let pos = start + r as u32;
                    let at = (u(layer) * ring + u(pos) % ring) * kv;
                    out.push(Out::scaled("qkv", r * (qd + 2 * kv), stored(&row[..qd], lw(layer, "q_norm")?, pos), hd));
                    out.push(Out::scaled("k_cache", at, stored(&row[qd..qd + kv], self.weights.k_norm(s, layer)?, pos), hd));
                    out.push(Out::bits("v_cache", at, &row[qd + kv..]));
                }
                out
            }
            // The values are checked through the merge that follows, and here that each split writes only its query rows.
            Step::AttnSplits(_) => (0..u(self.plan.attn.kv_heads * self.plan.attn.splits)).flat_map(|split| {
                let (at, q) = (split * u(s.group() * MAX_BLOCK_ROWS), u(s.group()) * rows);
                [("attn_stats", 8), ("attn_parts", 4 * hd)].map(|(buffer, each)| Out { buffer, at: at * each, len: q * each, want: Want::Unchecked })
            }).collect(),
            Step::AttnMerge(layer) => {
                let q: Vec<u16> = self.bf16("qkv", rows * (qd + 2 * kv))?.chunks(qd + 2 * kv).flat_map(|r| r[..qd].to_vec()).collect();
                let want = dref::attention(s, &q, &self.cache("k_cache", layer)?, &self.cache("v_cache", layer)?, self.plan.ring, start);
                vec![Out::scaled("attn", from * qd, want[from * qd..].to_vec(), hd), Out::unchecked("attn", 0, rows * qd)]
            }
            Step::Output(layer) => gemv(lw(layer, "o_proj")?, h, &self.bf16("attn", rows * qd)?, "block_out"),
            Step::GateUp(layer) => gemv(lw(layer, "gate_up")?, 2 * u(s.intermediate), &self.bf16("conv", rows * h)?, "gate_up"),
            Step::Silu(_) => {
                let x = self.bf16("gate_up", rows * 2 * u(s.intermediate))?;
                vec![Out::near("mlp", 0, x.chunks(2 * u(s.intermediate)).flat_map(silu_mul).map(|v| bf2f(v) as f64).collect(), u(s.intermediate))]
            }
            Step::Down(layer) => gemv(lw(layer, "down")?, h, &self.bf16("mlp", rows * u(s.intermediate))?, "block_out"),
            Step::ConvOut(layer, part) => {
                let (x, deltas) = (self.bf16("block_out", rows * h)?, self.bf16("deltas", rows * u(s.conv_deltas()))?);
                let y = dref::convolve(s, 1, &x, &deltas, lw(layer, &format!("{}_conv_base", half(part)))?);
                let residual = crate::reference::add(&y, &self.bf16("residual", rows * h)?);
                let norm = match part {
                    Half::Attention => lw(layer, "mlp_norm")?,
                    Half::Mlp if layer + 1 < s.layers => lw(layer + 1, "input_norm")?,
                    Half::Mlp => w("norm")?,
                };
                vec![normed(&residual, norm), Out::bits("residual", 0, &residual)]
            }
            Step::Head => vec![Out::near("logits", 0, self.head.project(u(s.vocab), h, &self.bf16("normed", (1 + d) * h)?[h..])?, u(s.vocab))],
            Step::TopK => vec![Out { buffer: "topk_parts", at: 0, len: 8 * d * u(self.plan.topk_slices() * s.top_k), want: Want::Unchecked }],
            Step::TopKMerge => {
                let logits = self.bf16("logits", d * u(s.vocab))?;
                let best: Vec<(u32, f32)> = logits.chunks(u(s.vocab)).flat_map(|r| dref::top_k(r, u(s.top_k))).collect();
                // The kernel returns NaN as one value, and -0 as 0.
                let bits = |v: f32| if v.is_nan() { 0x7fc0_0000 } else if v == 0.0 { 0 } else { v.to_bits() };
                vec![Out::words("candidate_ids", &best.iter().map(|b| b.0).collect::<Vec<_>>()),
                    Out::words("candidate_logits", &best.iter().map(|b| bits(b.1)).collect::<Vec<_>>())]
            }
            Step::SelectorHidden => gemv(w("selector_hidden")?, u(s.selector_rank), &self.bf16("normed", (1 + d) * h)?[h..], "selector_hidden"),
            Step::Select => ["drafts", "confidence"].map(|buffer| Out { buffer, at: 0, len: 4 * d, want: Want::Unchecked }).into(),
        })
    }

    /// Runs `l` and returns its worst error: infinite if it wrote anything but its rows.
    fn step(&mut self, l: &Launch, shape: BlockShape, start: u32, from: usize) -> Result<f64> {
        let want = self.expect(l, shape, start, from)?;
        let mut names: Vec<&'static str> = want.iter().map(|o| o.buffer).collect();
        names.sort();
        names.dedup();
        for &n in names.iter().filter(|n| !in_place(l.step, n)) { self.poison(n)?; }
        let before = names.iter().map(|&n| Ok((n, self.read(n)?))).collect::<Result<BTreeMap<_, _>>>()?;
        self.run(l)?;
        let mut worst = 0f64;
        for (n, before) in before {
            let after = self.read(n)?;
            let mut written = vec![false; after.len()];
            for o in want.iter().filter(|o| o.buffer == n) {
                let at = o.at..o.at + o.len;
                worst = worst.max(o.err(&after[at.clone()]));
                written[at].fill(true);
            }
            if before.iter().zip(&after).zip(&written).any(|((b, a), w)| !w && a != b) {
                worst = f64::INFINITY;
            }
        }
        if l.step == Step::Select { worst = worst.max(self.selected(shape.drafts)?); }
        Ok(worst)
    }

    fn run(&self, l: &Launch) -> Result<()> {
        // SAFETY: the pass was built on this bench's buffers and weights, which it keeps allocated, and
        // every launch is on the one stream.
        unsafe { launch(&self.s, self.func(l)?, l) }?;
        Ok(self.s.synchronize()?)
    }

    /// The largest error of the drafts' confidences, or infinite unless each draft is the best of its candidates on the device
    /// after the draft before it, or within f32 rounding of the best.
    fn selected(&self, drafts: u32) -> Result<f64> {
        let s = self.spec();
        let (d, k) = (drafts as usize, s.top_k as usize);
        let (ids, logits, got) = (self.words("candidate_ids", d * k)?, self.words("candidate_logits", d * k)?, self.words("drafts", d)?);
        let candidates: Vec<Vec<(u32, f32)>> = ids.chunks(k).zip(logits.chunks(k)).map(|(i, l)| i.iter().zip(l).map(|(&i, &l)| (i, f32::from_bits(l))).collect()).collect();
        let hidden = self.bf16("selector_hidden", d * s.selector_rank as usize)?;
        let (before, after) = (self.weights.get("predecessors")?, self.weights.get("successors")?);
        if dref::misselected(s, &candidates, &hidden, before, after, self.anchor, &got, SCORE_ROUNDING).is_some() {
            return Ok(f64::INFINITY);
        }
        let want = dref::confidences(s, &candidates, &hidden, before, after, self.anchor, &got);
        let confidence = self.words("confidence", d)?;
        Ok(confidence.iter().zip(&want).map(|(&c, w)| (f64::from(f32::from_bits(c)) - w).abs()).fold(0.0, |a, e| if e.is_nan() { f64::INFINITY } else { a.max(e) }))
    }

    /// Runs `launches` one by one and notes each kernel's worst error under `case`.
    fn walk(&mut self, launches: &[Launch], shape: BlockShape, start: u32, from: usize, case: &str) -> Result<()> {
        let mut unseen: Option<(String, f64)> = None;
        for l in launches {
            let err = self.step(l, shape, start, from).with_context(|| format!("checking {} ({case})", l.entry))?;
            match l.step {
                Step::Head => ensure!(err < super::TOL, "the target's {} is off by {err:.2e} on the drafter's rows", l.entry),
                // A kernel whose output only the next one can be checked by.
                Step::AttnSplits(_) | Step::TopK => unseen = Some((l.entry.clone(), err)),
                _ => {
                    let (before, stray) = unseen.take().unzip();
                    let covers: Vec<String> = before.into_iter().chain([l.entry.clone()]).collect();
                    self.note(&covers[0].clone(), case, &covers, stray.unwrap_or(0.0).max(err));
                }
            }
        }
        Ok(())
    }

    /// Fills layer caches `layers` as a block at `start` finds them: random keys and values at the
    /// positions `keys`, and NaN everywhere else.
    fn fill_cache(&mut self, rng: &mut Rng, layers: Range<u32>, keys: Range<u32>, start: u32) -> Result<()> {
        let s = self.spec();
        let (kv, ring) = (s.kv_dim() as usize, self.plan.ring);
        let first = (start + 1).saturating_sub(s.window);
        for l in layers {
            let (mut k, mut v) = (vec![NAN; ring as usize * kv], vec![NAN; ring as usize * kv]);
            for pos in first..start {
                if !keys.contains(&pos) { continue; }
                let at = (pos % ring) as usize * kv;
                k[at..at + kv].copy_from_slice(&rng.bf16_scaled(kv, 3.0));
                v[at..at + kv].copy_from_slice(&rng.bf16(kv));
            }
            let bytes_each = ring as usize * kv * 2;
            self.write("k_cache", l as usize * bytes_each, &bytes(&k))?;
            self.write("v_cache", l as usize * bytes_each, &bytes(&v))?;
        }
        Ok(())
    }

    fn at(&mut self, name: &str, position: u32) -> Result<()> { self.write(name, 0, &position.to_le_bytes()) }

    /// A block of `shape` at `start`, every step.
    fn block(&mut self, rng: &mut Rng, shape: BlockShape, start: u32) -> Result<()> {
        let s = self.spec();
        self.fill_cache(rng, 0..s.layers, 0..start, start)?;
        self.at("position", start)?;
        let launches = self.pass.draft(shape, start)?;
        self.walk(&launches, shape, start, 0, &format!("{} rows, {} drafts", shape.rows, shape.drafts))
    }

    /// The attention of one layer at `start`, where the keys and values below row `from`'s window are NaN; rows
    /// before `from` may read them and are not compared.
    fn attention_edge(&mut self, rng: &mut Rng, rows: u32, start: u32, from: u32) -> Result<()> {
        let s = self.spec();
        let shape = BlockShape::new(rows - 1, None)?;
        self.fill_cache(rng, 0..1, (start + from + 1).saturating_sub(s.window)..start, start)?;
        self.at("position", start)?;
        let qkv = rng.bf16_scaled(rows as usize * (s.q_dim() + 2 * s.kv_dim()) as usize, 1.0);
        self.set("qkv", &qkv)?;
        let launches: Vec<Launch> = self.pass.draft(shape, start)?.into_iter()
            .filter(|l| matches!(l.step, Step::BlockRotary | Step::BlockAppend(0) | Step::AttnSplits(0) | Step::AttnMerge(0))).collect();
        let case = if from == 0 { format!("{start} positions before") } else { "NaN below each row's window".into() };
        self.walk(&launches, shape, start, from as usize, &case)
    }

    /// The taps of `rows` rows of a state, one by one into the same buffer.
    fn taps(&mut self, rng: &mut Rng, rows: u32) -> Result<()> {
        let s = self.spec();
        let (h, streams, n, taps) = (s.hidden as usize, self.plan.streams as usize, rows as usize, s.taps.len());
        self.poison("taps")?;
        let mut worst = 0f64;
        for tap in 0..taps {
            let state = rng.bf16(n * streams * h);
            let held = self.s.memcpy_stod(&bytes(&state))?;
            let before = self.read("taps")?;
            self.run(&self.pass.tap(span(&self.s, &held), tap as u32, rows)?)?;
            let after = self.read("taps")?;
            let mut want = before;
            for r in 0..n {
                let at = (r * taps + tap) * h * 2;
                let mean: Vec<f64> = (0..h).map(|c| (0..streams).map(|k| bf2f(state[(r * streams + k) * h + c]) as f64).sum::<f64>() / streams as f64).collect();
                worst = worst.max(max_err_scaled(&halves(&after[at..at + h * 2]).iter().map(|&v| bf2f(v)).collect::<Vec<_>>(), &mean));
                want[at..at + h * 2].copy_from_slice(&after[at..at + h * 2]);
            }
            if want != after { worst = f64::INFINITY; }
        }
        self.note("dflash_tap", &format!("{rows} rows, {taps} taps"), &["dflash_tap".into()], worst);
        Ok(())
    }

    /// The context of `rows` positions from `start`, every step, into a cache of NaN.
    fn context(&mut self, rng: &mut Rng, rows: u32, start: u32) -> Result<Vec<u16>> {
        let taps = rng.bf16((rows * self.spec().tap_width()) as usize);
        self.set("taps", &taps)?;
        for c in ["k_cache", "v_cache"] { self.poison(c)?; }
        self.at("context_position", start)?;
        let launches = self.pass.context(rows, start)?;
        self.walk(&launches, BlockShape { rows, drafts: 0 }, start, 0, &format!("{rows} positions"))?;
        Ok(taps)
    }

    /// A whole prompt window through the GEMMs, against the same positions appended 8 at a time. A window of 8 has
    /// no such prompt: its GEMMs only run a context of one position.
    fn prompt(&mut self, rng: &mut Rng) -> Result<()> {
        let s = self.spec();
        let (start, step, len) = (self.position, MAX_BLOCK_ROWS, self.plan.longest_context());
        if len <= step { return Ok(()); }
        let taps = self.context(rng, len, start)?;
        let whole = [self.read("k_cache")?, self.read("v_cache")?];
        for c in ["k_cache", "v_cache"] { self.poison(c)?; }
        for (i, chunk) in taps.chunks((step * s.tap_width()) as usize).enumerate() {
            let at = start + i as u32 * step;
            self.set("taps", chunk)?;
            self.at("context_position", at)?;
            for l in self.pass.context(chunk.len() as u32 / s.tap_width(), at)? { self.run(&l)?; }
        }
        let kv = s.kv_dim() as usize;
        let mut worst = 0f64;
        for (name, whole) in ["k_cache", "v_cache"].into_iter().zip(&whole) {
            for (a, b) in self.read(name)?.chunks(2 * kv).zip(whole.chunks(2 * kv)) {
                // Positions never written hold NaN on both sides.
                if a != b {
                    let f = |v: &[u8]| halves(v).iter().map(|&v| bf2f(v)).collect::<Vec<f32>>();
                    worst = worst.max(max_err_scaled(&f(a), &f(b).iter().map(|&v| v as f64).collect::<Vec<_>>()));
                }
            }
        }
        let covers = ["fc", "ctx_kv"].map(dgen::gemm_entry);
        self.note(&covers[1], "the cache against 8-row appends", &covers, worst);
        Ok(())
    }

    /// The candidates and the path on logits with every kind of tie.
    fn ties(&mut self, rng: &mut Rng) -> Result<()> {
        let s = self.spec();
        let (vocab, k, d) = (s.vocab as usize, s.top_k as usize, MAX_DRAFTS as usize);
        let shape = BlockShape::new(MAX_DRAFTS, None)?;
        let low = |rng: &mut Rng| rng.bf16(vocab);
        let mut rows = vec![vec![f2bf(1.0); vocab], vec![f2bf(-0.0); vocab]];
        // More tokens tied at the cutoff than fit, in the first and last slices; the best at either end.
        let mut cutoff = low(rng);
        for t in 0..k - 1 { cutoff[t * 7919 + 3] = f2bf(4.0 + t as f32); }
        for t in [vocab - 1, vocab - 2, 4095, 4096, 70_000 % vocab] { cutoff[t] = f2bf(3.0); }
        let mut ends = low(rng);
        (ends[0], ends[vocab - 1]) = (f2bf(9.0), f2bf(9.0));
        // Signed zeros are equal, and NaN is below -inf.
        let mut zeros = vec![f2bf(f32::NEG_INFINITY); vocab];
        for t in 0..2 * k { zeros[t * 11 + 5] = if t % 2 == 0 { 0x8000 } else { 0 }; }
        let mut nan = vec![NAN; vocab];
        for t in 0..k / 2 { nan[vocab - 1 - t] = f2bf(f32::NEG_INFINITY); }
        rows.extend([cutoff, ends, zeros, nan]);
        while rows.len() < d { rows.push(low(rng)); }
        self.set("logits", &rows.concat())?;
        let launches: Vec<Launch> = self.pass.draft(shape, 0)?.into_iter().filter(|l| matches!(l.step, Step::TopK | Step::TopKMerge | Step::Select)).collect();
        self.walk(&launches[..2], shape, 0, 0, "ties, ends, zeros, NaN")?;
        // Equal scores in an order that is not by token: a hidden state of 0 leaves the logits alone.
        let ids: Vec<u32> = (0..d * k).map(|i| ((i * 7919 + 13) % vocab) as u32).collect();
        let logits: Vec<u32> = (0..d * k).map(|i| if i % k < 9 { 2f32.to_bits() } else { 1f32.to_bits() }).collect();
        let le = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.write("candidate_ids", 0, &le(&ids))?;
        self.write("candidate_logits", 0, &le(&logits))?;
        self.set("selector_hidden", &vec![0; d * s.selector_rank as usize])?;
        self.walk(&launches[2..], shape, 0, 0, "tied scores")?;
        // A best score 5 or 120 above the next, and that one far above the rest.
        let logits: Vec<u32> = (0..d * k).map(|i| match i % k { 3 => if (i / k).is_multiple_of(2) { 5f32 } else { 120.0 }, 8 => 0.0, _ => -100.0 }.to_bits()).collect();
        self.write("candidate_logits", 0, &le(&logits))?;
        self.walk(&launches[2..], shape, 0, 0, "a clear best score")?;
        // The check itself: right drafts and one more than were asked for must fail.
        let four = BlockShape::new(4, None)?;
        let mut over = self.pass.draft(four, 0)?.into_iter().find(|l| l.step == Step::Select).context("no selector launch")?;
        *over.args.last_mut().context("the selector takes no count")? = Arg::Int(5);
        let err = self.step(&over, four, 0, 0)?;
        ensure!(self.selected(4)? < super::TOL && err.is_infinite(), "a selector that wrote a fifth draft of four passed");
        // And confidences whose sum counts the draft itself.
        let share = |c: u32| -> u32 { let c = f64::from(f32::from_bits(c)); ((c - c.exp().ln_1p()) as f32).to_bits() };
        let counted: Vec<u32> = self.words("confidence", 4)?.into_iter().map(share).collect();
        self.write("confidence", 0, &le(&counted))?;
        ensure!(self.selected(4)? > super::TOL, "confidences that count the draft among the others passed");
        Ok(())
    }

    /// The state a round starts from: these caches, and NaN in every buffer the pass writes, so that a kernel
    /// that reads its input before the one ahead has written it cannot find the right values there.
    fn round_state(&mut self, caches: &[Vec<u8>; 2]) -> Result<()> {
        let written: Vec<&str> = self.buffers.keys().copied().filter(|n| !matches!(*n, "taps" | "anchor" | "position" | "context_position" | "k_cache" | "v_cache")).collect();
        for n in written { self.poison(n)?; }
        for (n, c) in ["k_cache", "v_cache"].into_iter().zip(caches) { self.write(n, 0, c)?; }
        Ok(self.s.synchronize()?)
    }

    /// A round's context and block launched overlapped, as one graph, must leave in every buffer the bits the
    /// same launches leave one at a time.
    fn overlapped(&mut self, rng: &mut Rng, g: &Generated, tg: &Generated, rows: u32) -> Result<()> {
        let s = self.spec();
        let taps = rng.bf16((rows * s.tap_width()) as usize);
        self.set("taps", &taps)?;
        let start = self.plan.check_start(rows);
        self.fill_cache(rng, 0..s.layers, 0..start, start)?;
        self.at("context_position", start - rows)?;
        self.at("position", start)?;
        let caches = [self.read("k_cache")?, self.read("v_cache")?];
        let pass: Vec<Launch> = self.pass.context(rows, start - rows)?.into_iter().chain(self.pass.draft(BlockShape::new(rows - 1, None)?, start)?).collect();
        self.round_state(&caches)?;
        for l in &pass { self.run(l)?; }
        let names: Vec<&'static str> = self.buffers.keys().copied().collect();
        let want = names.iter().map(|n| self.read(n)).collect::<Result<Vec<_>>>()?;
        let mut differ = vec![];
        for _ in 0..OVERLAPPED_RUNS {
            self.round_state(&caches)?;
            self.chain(&pass, g, tg, 1, Some(&caches))?;
            for (n, w) in names.iter().zip(&want) {
                if self.read(n)? != *w && !differ.contains(n) { differ.push(n); }
            }
        }
        let case = if differ.is_empty() { format!("{rows} rows, overlapped against one by one") } else { format!("{rows} rows, overlapped: {} differ", differ.join(", ")) };
        self.note("draft pass", &case, &[], if differ.is_empty() { 0.0 } else { f64::INFINITY });
        Ok(())
    }

    /// Runs `pass` as one graph of `iters` overlapped copies, twice, and returns the second run's time a copy
    /// in us. With `caches` the second run starts from [`Self::round_state`].
    fn chain(&mut self, pass: &[Launch], g: &Generated, tg: &Generated, iters: u32, caches: Option<&[Vec<u8>; 2]>) -> Result<f64> {
        ensure!(pass.iter().all(|l| g.pdl.contains(&l.entry) || tg.pdl.contains(&l.entry)), "a kernel of the draft pass does not wait for the one before it");
        let functions = pass.iter().map(|l| self.func(l)).collect::<Result<Vec<_>>>()?;
        time_us_pdl_reset(self.engine, iters, |_, chain| {
            for (l, f) in pass.iter().zip(&functions) {
                // SAFETY: as `run`; the caller drained the stream, and the graph's launches are in order.
                unsafe { arm(&mut chain.launch(f)?, l)? };
            }
            Ok(())
        }, || caches.map_or(Ok(()), |c| self.round_state(c)))
    }

    /// A call past the last position is refused with the cache and the drafts as they were. One the host let
    /// through must not write the cache either when the position on the device is outside the model's.
    fn refusal(&mut self, rng: &mut Rng) -> Result<()> {
        let before = [self.read("k_cache")?, self.read("drafts")?];
        let shape = BlockShape::new(4, None)?;
        let refused = self.pass.draft(shape, self.plan.max_pos - 2).is_err() && self.pass.context(5, self.plan.max_pos - 2).is_err();
        ensure!(refused && before == [self.read("k_cache")?, self.read("drafts")?], "a drafter call past the last position ran");

        let s = self.spec();
        let rows = shape.rows;
        let (kv, qkv) = (rng.bf16((rows * 2 * s.kv_dim() * s.layers) as usize), rng.bf16((rows * (s.q_dim() + 2 * s.kv_dim())) as usize));
        let appends: Vec<Launch> = self.pass.context(rows, self.position)?.into_iter().chain(self.pass.draft(shape, self.position)?)
            .filter(|l| matches!(l.step, Step::ContextAppend | Step::BlockAppend(0))).collect();
        ensure!(appends.len() == 2, "a round has two kinds of append");
        let last = (self.plan.max_pos - rows) as i32;
        for (at, writes) in [(last, true), (last + 1, false), (i32::MAX, false), (-1, false), (i32::MIN, false)] {
            for l in &appends {
                self.set("context_kv", &kv)?;
                self.set("qkv", &qkv)?;
                self.set("rotary", &vec![f2bf(1.0); (rows * s.head_dim) as usize])?;
                for c in ["k_cache", "v_cache"] { self.poison(c)?; }
                for p in ["position", "context_position"] { self.write(p, 0, &at.to_le_bytes())?; }
                self.run(l)?;
                let wrote = ["k_cache", "v_cache"].into_iter().map(|c| Ok(self.read(c)?.iter().any(|&b| b != 0xff))).collect::<Result<Vec<_>>>()?;
                ensure!(wrote == [writes; 2], "{} at device position {at} wrote (keys, values): {wrote:?}", l.entry);
            }
        }
        Ok(())
    }

    /// Fills the guard rows of both token tables with `rows` times `sign`.
    fn guard(&mut self, rows: &[Vec<u16>; 2], sign: f32) -> Result<()> {
        for (table, row) in self.tables.iter_mut().zip(rows) {
            let row = bytes(&row.iter().map(|&v| f2bf(sign * bf2f(v))).collect::<Vec<_>>());
            let end = table.len() - row.len();
            self.s.memcpy_htod(&row, &mut table.slice_mut(..row.len()))?;
            self.s.memcpy_htod(&row, &mut table.slice_mut(end..))?;
        }
        Ok(())
    }

    /// Whole passes whose anchor on the device is no token: every kernel against the reference, which gives such an
    /// anchor a row of zeros. The rows beside both tables, where these anchors point, are then negated, and a
    /// second pass must leave the same bits everywhere.
    fn stray_anchor(&mut self, rng: &mut Rng) -> Result<()> {
        let s = self.spec();
        let (shape, start, token) = (BlockShape::new(4, None)?, self.position, self.anchor);
        let beside = [s.hidden, s.selector_rank].map(|n| rng.bf16_scaled(n as usize, 100.0));
        for anchor in [u32::MAX, s.vocab] {
            self.guard(&beside, 1.0)?;
            self.set_anchor(anchor)?;
            self.fill_cache(rng, 0..s.layers, 0..start, start)?;
            self.at("position", start)?;
            let launches = self.pass.draft(shape, start)?;
            let case = format!("anchor {} on the device", anchor as i32);
            self.walk(&launches, shape, start, 0, &case)?;
            let names: Vec<&'static str> = self.buffers.keys().copied().collect();
            let want = names.iter().map(|n| self.read(n)).collect::<Result<Vec<_>>>()?;
            self.guard(&beside, -1.0)?;
            for l in &launches { self.run(l)?; }
            let mut same = true;
            for (n, w) in names.iter().zip(&want) { same &= self.read(n)? == *w; }
            self.note("draft pass", &format!("{case}, other rows beside the tables"), &[], if same { 0.0 } else { f64::INFINITY });
        }
        self.set_anchor(token)
    }

    /// Whole passes whose position on the device is not one of the model's must leave the cache as it was, and
    /// attention's split outputs too: its kernels write those last, so they returned before reading the cache. The
    /// drafts must still be tokens, since the engine looks up their embeddings.
    fn stray_position(&mut self, rng: &mut Rng) -> Result<()> {
        let s = self.spec();
        let start = self.position;
        self.fill_cache(rng, 0..s.layers, 0..start, start)?;
        let caches = [self.read("k_cache")?, self.read("v_cache")?];
        // The attention of 5 rows runs on the CUDA cores and that of 8 on the tensor cores.
        for rows in [5, MAX_BLOCK_ROWS] {
            let shape = BlockShape::new(rows - 1, None)?;
            let launches = self.pass.draft(shape, start)?;
            for at in [i32::MAX - 5, i32::MIN + 5, (self.plan.max_pos - rows) as i32 + 1] {
                self.round_state(&caches)?;
                self.write("position", 0, &at.to_le_bytes())?;
                for l in &launches { self.run(l)?; }
                let kept = [self.read("k_cache")?, self.read("v_cache")?] == caches;
                let returned = ["attn_stats", "attn_parts"].into_iter().map(|n| Ok(self.read(n)?.iter().all(|&b| b == 0xff))).collect::<Result<Vec<_>>>()? == [true; 2];
                let tokens = self.words("drafts", shape.drafts as usize)?.iter().all(|&t| t < s.vocab);
                self.note("draft pass", &format!("{rows} rows, position {at} on the device"), &[], if kept && returned && tokens { 0.0 } else { f64::INFINITY });
            }
        }
        Ok(())
    }
}

/// Every check, then with `--bench` the times. `target` and `tg` are the target model's module, for its `lm_head`.
pub fn run(plan: &DrafterPlan, g: &Generated, engine: &Engine, p: &Plan, tg: &Generated, target: &Engine, o: &Opts) -> Result<Vec<Row>> {
    ensure!(plan.max_pos >= 2 * MAX_BLOCK_ROWS, "the drafter's checks need {} positions, a context and a block of {MAX_BLOCK_ROWS} rows; the models have {}", 2 * MAX_BLOCK_ROWS, plan.max_pos);
    // One stream, no cross-stream hazards.
    unsafe { engine.ctx().disable_event_tracking() };
    let mut rng = Rng(o.seed | 1);
    let mut b = Bench::random(plan, g, engine, p, tg, target, &mut rng)?;
    let rng = &mut rng;
    let (longest, start) = (plan.longest_context(), b.position);
    for rows in [1, MAX_BLOCK_ROWS, longest] { b.taps(rng, rows)?; }
    // From just before the ring wraps, if the model has positions there.
    let some = longest.min(100);
    let wrap = (2 * plan.ring - 3).min(plan.max_pos - some.max(MAX_BLOCK_ROWS));
    for rows in 2..=MAX_BLOCK_ROWS { b.context(rng, rows, wrap)?; }
    for rows in [1, some] { b.context(rng, rows, wrap)?; }
    b.prompt(rng)?;
    for rows in 2..=MAX_BLOCK_ROWS { b.block(rng, BlockShape::new(rows - 1, None)?, start)?; }
    b.block(rng, BlockShape::new(4, Some(MAX_BLOCK_ROWS))?, start)?;
    b.block(rng, BlockShape::new(1, Some(MAX_BLOCK_ROWS))?, start)?;
    for rows in 2..=MAX_BLOCK_ROWS {
        for at in [0, 1, 100, plan.spec.window - 1, plan.spec.window, wrap] {
            if at <= plan.max_pos - rows { b.attention_edge(rng, rows, at, 0)?; }
        }
        // Not from `start`, which leaves room for a context: every row's window may reach position 0 there.
        for from in 1..rows { b.attention_edge(rng, rows, plan.check_start(rows), from)?; }
    }
    for rows in 2..=MAX_BLOCK_ROWS { b.overlapped(rng, g, tg, rows)?; }
    b.ties(rng)?;
    b.refusal(rng)?;
    b.stray_anchor(rng)?;
    b.stray_position(rng)?;
    let rows = Rows::default();
    for (kernel, case, covers, err) in std::mem::take(&mut b.worst) {
        rows.push(Row { kernel: kernel.clone(), case: case.clone(), err, us: None, gbs: None, covers: covers.clone(), skipped: false });
        // A kernel seen only through the next one: a row of its own for the coverage check.
        for k in covers.into_iter().filter(|k| *k != kernel) {
            rows.push(Row { kernel: k.clone(), case: case.clone(), err, us: None, gbs: None, covers: vec![k], skipped: false });
        }
    }
    if o.bench {
        let ev = Evictor::new(engine, &o.cuda_include, p.target.l2_bytes)?;
        for r in b.times(rng, &ev, g, tg, &o.cuda_include)? { rows.push(r); }
    }
    Ok(rows.finish(g, |name| engine.func(name).is_some()))
}

/// One recorded block, drafted on the device and compared with what the reference computed.
pub struct Recorded {
    pub run: Run,
    pub result: Compared,
}

/// Drafts every block of `rec` with the checkpoint `ck` and the embedding and `lm_head` of `big`, the
/// target `p` was planned from. The memory is admitted before anything is copied.
#[allow(clippy::too_many_arguments)]
pub fn recorded(plan: &DrafterPlan, g: &Generated, p: &Plan, tg: &Generated, ck: &DrafterCheckpoint, big: &Checkpoint, rec: &Recording, cuda_include: &str) -> Result<Vec<Recorded>> {
    let s = &plan.spec;
    let (h, vocab) = (s.hidden as usize, s.vocab as usize);
    let find = |suffix: &str| -> Result<_> {
        let mut named = big.tensors.iter().filter(|(n, _)| *n == suffix || n.ends_with(&format!(".{suffix}")));
        let (name, t) = named.next().with_context(|| format!("the target has no {suffix}"))?;
        ensure!(named.next().is_none(), "the target has more than one {suffix}");
        ensure!(t.dtype == "BF16" && t.shape == [vocab, h], "the target's {name} is {} {:?}, not BF16 [{vocab}, {h}]", t.dtype, t.shape);
        Ok(t)
    };
    let (table, head) = (find("embed_tokens.weight")?, find("lm_head.weight")?);
    // The host holds a second copy of all three while the blocks run.
    let copied = ck.copy_bytes() + table.len() + head.len();
    let _admission = weights::admit(&weights::admission_lock()?, copied, copied + ck.overhead_bytes(plan), weights::mem_available, weights::ADMISSION_WAIT)
        .context("admitting the drafter, the embedding and lm_head")?;
    let engine = Engine::load(g, cuda_include).context("compiling the drafter's kernels")?;
    let target = Engine::load(tg, cuda_include).context("compiling the model's kernels")?;
    unsafe { engine.ctx().disable_event_tracking() };
    let read = |t| -> Result<Vec<u8>> { let mut v = vec![]; big.read_into(t, &mut v)?; Ok(v) };
    let table = engine.stream().memcpy_stod(&read(table)?)?;
    let mut b = Bench::new(plan, g, &engine, p, tg, &target, Weights::read(ck)?, halves(&read(head)?), table, 0)?;
    rec.runs.iter().enumerate().map(|(i, &run)| {
        for c in ["k_cache", "v_cache"] { b.poison(c)?; }
        b.set("taps", &rec.taps(s, i)?)?;
        b.at("context_position", run.start - run.context)?;
        for l in b.pass.context(run.context, run.start - run.context)? { b.run(&l)?; }
        b.set_anchor(run.anchor)?;
        b.at("position", run.start)?;
        let (rows, shape) = (run.rows as usize, BlockShape::new(run.rows - 1, None)?);
        let mut layers = vec![];
        let launches = b.pass.draft(shape, run.start)?;
        for l in &launches {
            b.run(l)?;
            if matches!(l.step, Step::ConvOut(_, Half::Mlp)) { layers.push(b.bf16("residual", rows * h)?); }
        }
        let want = rec.expected(s, i)?;
        let through = compare(s, &want, &layers, &b.bf16("normed", rows * h)?, &b.words("drafts", rows - 1)?);
        // The first layer already started from the reference's input, the embeddings.
        for l in 1..s.layers {
            let input = &want.layers[l as usize - 1];
            b.set("residual", input)?;
            b.set("normed", &dref::round(&dref::rmsnorm(input, b.weights.layer(l, "input_norm")?, s.rms_eps)))?;
            for x in launches.iter().filter(|x| x.step.layer() == Some(l)) { b.run(x)?; }
            layers[l as usize] = b.bf16("residual", rows * h)?;
        }
        let hidden = b.bf16("normed", rows * h)?;
        b.set("normed", &want.hidden)?;
        let (choose, before): (Vec<_>, Vec<_>) = launches.iter().skip_while(|x| x.step != Step::Head).partition(|x| x.step == Step::Select);
        for x in before { b.run(x)?; }
        let k = s.top_k as usize;
        let kept = b.words("candidate_ids", (rows - 1) * k)?.into_iter().zip(b.words("candidate_logits", (rows - 1) * k)?.into_iter().map(f32::from_bits)).collect::<Vec<_>>();
        let swapped = want.candidates.iter().zip(kept.chunks(k)).map(|(w, g)| swapped(w, g)).sum();
        let logits = want.candidates.iter().zip(kept.chunks(k)).map(|(w, g)| logit_error(w, g)).fold(0.0, f64::max);
        let words = |f: fn(&(u32, f32)) -> u32| want.candidates.iter().flatten().flat_map(|c| f(c).to_le_bytes()).collect::<Vec<u8>>();
        b.write("candidate_ids", 0, &words(|c| c.0))?;
        b.write("candidate_logits", 0, &words(|c| c.1.to_bits()))?;
        for x in choose { b.run(x)?; }
        let alone = compare(s, &want, &layers, &hidden, &b.words("drafts", rows - 1)?);
        Ok(Recorded { run, result: Compared { alone, swapped, logits, through } })
    }).collect()
}

impl Bench<'_> {
    /// Bytes `l` reads: its weights, or the K/V window, or its input rows.
    fn bytes_read(&self, l: &Launch, shape: BlockShape) -> f64 {
        let s = self.spec();
        let (h, r) = (s.hidden as f64 * 2.0, shape.rows as f64);
        let matrix = |n: u32, k: u32| n as f64 * k as f64 * 2.0;
        match l.step {
            Step::Tap => r * self.plan.streams as f64 * h,
            Step::Fc => matrix(s.hidden, s.tap_width()),
            Step::ContextNorm => (r + 1.0) * h,
            Step::ContextKv => matrix(2 * s.kv_dim() * s.layers, s.hidden),
            Step::ContextRotary | Step::BlockRotary => 4.0,
            Step::ContextAppend => r * matrix(2 * s.kv_dim(), s.layers),
            Step::Embed => (r + 1.0) * h,
            Step::Deltas(..) => matrix(s.conv_deltas(), s.hidden),
            Step::ConvIn(..) => (r + 2.0) * h + r * matrix(s.conv_deltas(), 1) / 2.0,
            Step::ConvOut(..) => (2.0 * r + 3.0) * h + r * matrix(s.conv_deltas(), 1) / 2.0,
            Step::Qkv(_) => matrix(s.q_dim() + 2 * s.kv_dim(), s.hidden),
            Step::BlockAppend(_) => r * matrix(s.q_dim() + 2 * s.kv_dim(), 1),
            Step::AttnSplits(_) => self.plan.window_bytes(shape) / s.layers as f64,
            Step::AttnMerge(_) => (self.plan.attn.splits * s.q_dim()) as f64 * 4.0 * r,
            Step::Output(_) => matrix(s.hidden, s.q_dim()),
            Step::GateUp(_) => matrix(2 * s.intermediate, s.hidden),
            Step::Silu(_) => r * matrix(2 * s.intermediate, 1),
            Step::Down(_) => matrix(s.hidden, s.intermediate),
            Step::Head => self.plan.head_bytes,
            Step::TopK => shape.drafts as f64 * matrix(s.vocab, 1),
            Step::TopKMerge => (shape.drafts * self.plan.topk_slices() * s.top_k) as f64 * 8.0,
            Step::SelectorHidden => matrix(s.selector_rank, s.hidden),
            Step::Select => shape.drafts as f64 * matrix(s.top_k + 1, s.selector_rank),
        }
    }

    /// Each kernel alone at every block size, over all the launches a pass makes of it so that its weights
    /// come from DRAM, then whole passes as one graph.
    fn times(&mut self, rng: &mut Rng, ev: &Evictor, g: &Generated, tg: &Generated, cuda_include: &str) -> Result<Vec<Row>> {
        let mut out = vec![];
        let s = self.spec();
        let (start, len) = (self.position, self.plan.longest_context());
        self.fill_cache(rng, 0..s.layers, 0..start, start)?;
        self.at("position", start)?;
        self.at("context_position", start)?;
        let taps = rng.bf16((len * s.tap_width()) as usize);
        self.set("taps", &taps)?;
        let row = |kernel: String, case: String, us: f64, bytes: f64| Row { covers: vec![kernel.clone()], kernel, case: format!("{case}, {:.2} MB", bytes / 1e6), err: 0.0, us: Some(us), gbs: Some(bytes / us / 1e3), skipped: false };
        let state = self.s.memcpy_stod(&bytes(&rng.bf16((len * self.plan.streams * s.hidden) as usize)))?;
        let tap = |b: &Self, rows: u32| -> Result<Row> {
            let taps = (0..s.taps.len() as u32).map(|t| b.pass.tap(span(&b.s, &state), t, rows)).collect::<Result<Vec<_>>>()?;
            let f = b.func(&taps[0])?;
            // SAFETY: as `run`; `state` outlives the launches, which the timing waits for.
            let us = time_us_rotated(&b.s, ev, 30, |i| unsafe { launch(&b.s, f, &taps[i as usize % taps.len()]) })?;
            Ok(row("dflash_tap".into(), format!("{rows} positions, time of 1 of {}", taps.len()), us, b.bytes_read(&taps[0], BlockShape { rows, drafts: 0 })))
        };
        let other = other_staging(self.plan);
        let staged = Engine::load(&other, cuda_include).context("compiling the drafter's GEMVs with the other staging")?;
        for rows in 2..=MAX_BLOCK_ROWS {
            let shape = BlockShape::new(rows - 1, None)?;
            let pass: Vec<Launch> = self.pass.context(rows, self.position)?.into_iter().chain(self.pass.draft(shape, self.position)?).collect();
            // Leaves every buffer as a pass does.
            for l in &pass { self.run(l)?; }
            out.push(tap(self, rows)?);
            let mut entries: Vec<&str> = vec![];
            for l in &pass { if !entries.contains(&l.entry.as_str()) { entries.push(&l.entry); } }
            for entry in entries {
                let of: Vec<&Launch> = pass.iter().filter(|l| l.entry == entry).collect();
                let bytes = of.iter().map(|l| self.bytes_read(l, shape)).sum::<f64>() / of.len() as f64;
                let iters = (30usize.div_ceil(of.len()) * of.len()) as u32;
                let time = |f: &CudaFunction| time_us_rotated(&self.s, ev, iters, |i| {
                    // SAFETY: as `run`.
                    unsafe { launch(&self.s, f, of[i as usize % of.len()]) }
                });
                let us = time(self.func(of[0])?)?;
                out.push(row(entry.into(), format!("{rows} rows, time of 1 of {}", of.len()), us, bytes));
                if let (Some(f), Some(k)) = (staged.func(entry), other.kernels.iter().find(|k| k.entry == entry)) {
                    let mut alone: Vec<Launch> = of.iter().map(|&l| l.clone()).collect();
                    for l in &mut alone { l.smem = k.dyn_smem; }
                    // SAFETY: as `run`; the other module's kernel takes the same arguments.
                    let us = time_us_rotated(&self.s, ev, iters, |i| unsafe { launch(&self.s, f, &alone[i as usize % alone.len()]) })?;
                    let whole = self.plan.gemvs.iter().any(|g| dgen::gemv_entry(&g.linear, g.rows) == entry && Staging::Whole.smem_bytes(g) == k.dyn_smem);
                    out.push(row(entry.into(), format!("{rows} rows, staged {}", if whole { "whole" } else { "in tiles" }), us, bytes));
                }
            }
            let us = self.chain(&pass, g, tg, 10, None)?;
            let bytes = self.plan.weight_bytes() + self.plan.window_bytes(shape);
            let label = format!("{rows} rows, {} launches, {:.0} MB, {:.1} ms at 262.6 GB/s", pass.len(), bytes / 1e6, bytes / 262.6e6);
            out.push(Row { kernel: "draft pass".into(), case: label, err: 0.0, us: Some(us), gbs: Some(bytes / us / 1e3), covers: vec![], skipped: false });
        }
        out.push(tap(self, len)?);
        let prompt = self.pass.context(len, start)?;
        for l in &prompt {
            let us = time_us_rotated(&self.s, ev, 5, |_| unsafe { launch(&self.s, self.func(l)?, l) })?;
            out.push(row(l.entry.clone(), format!("{len} positions"), us, self.bytes_read(l, BlockShape { rows: len, drafts: 0 })));
        }
        Ok(out)
    }
}

/// The multi-row GEMVs with their activations staged the way the plan did not choose, where that fits: in tiles where the
/// plan stages whole rows, and otherwise whole rows, or tiles where whole rows pass the limit.
fn other_staging(plan: &DrafterPlan) -> Generated {
    let mut p = plan.clone();
    for g in &mut p.gemvs {
        let whole_fits = Staging::Whole.smem_bytes(g) <= crate::target::GB10.smem_per_block_optin;
        g.staging = if g.staging != Staging::Whole && whole_fits { Staging::Whole } else { Staging::Chunked };
        g.smem_bytes = g.staging.smem_bytes(g);
    }
    p.gemvs.retain(|g| g.rows > 1 && g.smem_bytes <= crate::target::GB10.smem_per_block_optin
        && plan.gemv(&g.linear, g.rows).is_some_and(|o| o.smem_bytes != g.smem_bytes));
    let mut out = dgen::generate(&p, &crate::target::GB10);
    out.kernels.retain(|k| k.entry.starts_with("dflash_gemv_"));
    out
}

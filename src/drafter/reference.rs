//! The drafter computed on the host in f64, rounding to BF16 where the served implementation (vLLM's
//! `qwen3_dflash2.py` and the kernels it calls, commit `ab86b7073`) stores a BF16 value. `verify`
//! checks each kernel against these functions, fed the device output of the kernel before it.
//!
//! Matrices are row-major with one row per output, activations `[rows][width]`. The K/V cache of a
//! layer is `[ring][KV heads][head_dim]`, position t in slot t mod ring.
use super::weights::DrafterCheckpoint;
use super::DrafterSpec;
use crate::reference::{bf2f, f2bf, f64_to_bf16, gemv, silu_mul};
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;

/// Values rounded to BF16.
pub fn round(v: &[f64]) -> Vec<u16> { v.iter().map(|&x| f64_to_bf16(x)).collect() }

/// `W x` for each row of `x`, unrounded.
pub fn project(w: &[u16], n: usize, x: &[u16]) -> Vec<f64> {
    x.chunks(w.len() / n).flat_map(|row| gemv(w, n, row)).collect()
}

/// `x w / sqrt(mean(x^2) + eps)` over each `w.len()` values of `x`, unrounded. The served kernel
/// rounds only the result.
pub fn rmsnorm(x: &[u16], w: &[u16], eps: f64) -> Vec<f64> {
    x.chunks(w.len()).flat_map(|row| {
        let mean = row.iter().map(|&v| (bf2f(v) as f64).powi(2)).sum::<f64>() / w.len() as f64;
        let inv = 1.0 / (mean + eps).sqrt();
        row.iter().zip(w).map(move |(&v, &wv)| bf2f(v) as f64 * inv * bf2f(wv) as f64).collect::<Vec<_>>()
    }).collect()
}

/// The cosines and sines of position `pos`, one per pair of a head: the angle formed in f32, each
/// value rounded to f32 and then to BF16, as the served rotary table is made. Rounding once from f64
/// differs where the f32 value is halfway between two BF16 ones (position 5774, pair 50).
pub fn cos_sin(s: &DrafterSpec, pos: u32) -> Vec<(f32, f32)> {
    crate::qsa::inv_freq(s.rope_theta, s.head_dim).iter().map(|f| {
        let angle = (pos as f32 * f) as f64;
        (bf2f(f2bf(angle.cos() as f32)), bf2f(f2bf(angle.sin() as f32)))
    }).collect()
}

/// `heads` (whole heads of one position) rotated to `pos`: element i pairs with i + head_dim / 2.
pub fn rotate(s: &DrafterSpec, heads: &[u16], pos: u32) -> Vec<f64> {
    let (hd, cs) = (s.head_dim as usize, cos_sin(s, pos));
    let mut out = vec![0.0; heads.len()];
    for (h, o) in heads.chunks(hd).zip(out.chunks_mut(hd)) {
        for (i, &(c, sn)) in cs.iter().enumerate() {
            let (x, y, c, sn) = (bf2f(h[i]) as f64, bf2f(h[i + hd / 2]) as f64, c as f64, sn as f64);
            o[i] = x * c - y * sn;
            o[i + hd / 2] = y * c + x * sn;
        }
    }
    out
}

/// One side of a grouped two-tap convolution over the rows of a block: `x` is `[rows][H]`, `deltas`
/// the whole kernel projection `[rows][2 sides][2 taps][groups]`, `base` `[2 sides][2 taps][H]`.
/// Every coefficient, product and sum is rounded, so a kernel must match this bit for bit. Row 0 has
/// no row before it.
pub fn convolve(s: &DrafterSpec, side: usize, x: &[u16], deltas: &[u16], base: &[u16]) -> Vec<u16> {
    let (h, g, group) = (s.hidden as usize, s.conv_groups() as usize, s.conv_group as usize);
    let mut out = Vec::with_capacity(x.len());
    for row in 0..x.len() / h {
        for c in 0..h {
            let tap = |t: usize| {
                let delta = deltas[row * 4 * g + (2 * side + t) * g + c / group];
                let coef = f2bf(bf2f(base[(2 * side + t) * h + c]) + bf2f(delta));
                if t > row { 0 } else { f2bf(bf2f(coef) * bf2f(x[(row - t) * h + c])) }
            };
            out.push(f2bf(bf2f(tap(0)) + bf2f(tap(1))));
        }
    }
    out
}

/// The positions row `row` of a block at `start` attends to: its window, and every row of the block.
pub fn visible(s: &DrafterSpec, start: u32, rows: u32, row: u32) -> std::ops::Range<u32> {
    (start + row + 1).saturating_sub(s.window)..start + rows
}

/// Attention of a block's query rows `q` (`[rows][heads][head_dim]`, the anchor at `start`) over one
/// layer's cache, unrounded.
pub fn attention(s: &DrafterSpec, q: &[u16], k: &[u16], v: &[u16], ring: u32, start: u32) -> Vec<f64> {
    let (hd, kvh, group, qd) = (s.head_dim as usize, s.kv_heads as usize, s.group() as usize, s.q_dim() as usize);
    let rows = q.len() / qd;
    let scale = 1.0 / (hd as f64).sqrt();
    let mut out = vec![0.0; q.len()];
    std::thread::scope(|sc| for (i, o) in out.chunks_mut(hd).enumerate() {
        sc.spawn(move || {
            let (row, h) = (i / s.heads as usize, i % s.heads as usize);
            let qh: Vec<f64> = q[i * hd..][..hd].iter().map(|&x| bf2f(x) as f64).collect();
            let at = |t: u32| ((t % ring) as usize * kvh + h / group) * hd;
            let keys = visible(s, start, rows as u32, row as u32);
            let scores: Vec<f64> = keys.clone().map(|t| k[at(t)..][..hd].iter().zip(&qh).map(|(&a, b)| bf2f(a) as f64 * b).sum::<f64>() * scale).collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = scores.iter().map(|x| (x - top).exp()).sum();
            for (t, x) in keys.zip(&scores) {
                let p = (x - top).exp() / sum;
                for (o, &value) in o.iter_mut().zip(&v[at(t)..][..hd]) {
                    *o += p * bf2f(value) as f64;
                }
            }
        });
    });
    out
}

/// The `k` highest logits of a row with their token ids, highest first, equal logits by lowest id.
pub fn top_k(logits: &[u16], k: usize) -> Vec<(u32, f32)> {
    let mut all: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, bf2f(v))).collect();
    all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or_else(|| a.1.is_nan().cmp(&b.1.is_nan())).then(a.0.cmp(&b.0)));
    all.truncate(k);
    all
}

/// One position's selection: the token chosen, and by how much its score beat the next one's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub token: u32,
    pub margin: f64,
}

/// The selector's greedy path from `anchor`. Position i scores each candidate b as its logit plus
/// the sum over the rank of `predecessors[a] hidden[i] successors[b]`, where a is the token chosen
/// before it; equal scores go to the lowest id.
/// An anchor outside the vocabulary has a row of zeros, as in the kernel.
pub fn select(s: &DrafterSpec, candidates: &[Vec<(u32, f32)>], hidden: &[u16], predecessors: &[u16], successors: &[u16], anchor: u32) -> Vec<Choice> {
    let mut before = anchor;
    candidates.iter().zip(hidden.chunks(s.selector_rank as usize)).map(|(row, h)| {
        let scored = ranked(s, row, h, predecessors, successors, before);
        before = scored[0].0;
        Choice { token: before, margin: scored.get(1).map_or(f64::INFINITY, |n| scored[0].1 - n.1) }
    }).collect()
}

/// One position's candidates with their scores after the token `before`, best first.
fn ranked(s: &DrafterSpec, row: &[(u32, f32)], hidden: &[u16], predecessors: &[u16], successors: &[u16], before: u32) -> Vec<(u32, f64)> {
    let rank = s.selector_rank as usize;
    let a = if before < s.vocab { &predecessors[before as usize * rank..][..rank] } else { &vec![0; rank] };
    let mut scored: Vec<(u32, f64)> = row.iter().map(|&(id, logit)| {
        let b = &successors[id as usize * rank..][..rank];
        let sum: f64 = (0..rank).map(|r| bf2f(a[r]) as f64 * bf2f(hidden[r]) as f64 * bf2f(b[r]) as f64).sum();
        // Adding 0 turns -0 into 0, which `total_cmp` would rank above it.
        (id, logit as f64 + sum + 0.0)
    }).collect();
    scored.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
    scored
}

/// A draft position's scores, best first, and which of them is the draft's (`None` for a draft that is no candidate). A draft
/// within rounding of the best need not come first.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranked {
    pub scores: Vec<f64>,
    pub draft: Option<usize>,
}

/// Every candidate's score at each position of the drafts `got`, each after the draft that `got` holds before it.
pub fn scores(s: &DrafterSpec, candidates: &[Vec<(u32, f32)>], hidden: &[u16], predecessors: &[u16], successors: &[u16], anchor: u32, got: &[u32]) -> Vec<Ranked> {
    assert!(got.len() == candidates.len() && hidden.len() == got.len() * s.selector_rank as usize, "not one draft and one hidden row per candidate row");
    std::iter::once(&anchor).chain(got).zip(got).zip(candidates.iter().zip(hidden.chunks(s.selector_rank as usize))).map(|((&before, draft), (row, h))| {
        let all = ranked(s, row, h, predecessors, successors, before);
        Ranked { draft: all.iter().position(|c| c.0 == *draft), scores: all.iter().map(|c| c.1).collect() }
    }).collect()
}

/// How sure the selector is of each draft in `got`: the draft's score less the log of the summed exponentials of its row's other
/// candidates' scores, which is the logit of its softmax share. NaN for a draft that is no candidate.
pub fn confidences(s: &DrafterSpec, candidates: &[Vec<(u32, f32)>], hidden: &[u16], predecessors: &[u16], successors: &[u16], anchor: u32, got: &[u32]) -> Vec<f64> {
    scores(s, candidates, hidden, predecessors, successors, anchor, got).iter().map(|r| {
        let Some(own) = r.draft else { return f64::NAN };
        let others = || r.scores.iter().enumerate().filter(|&(i, _)| i != own).map(|(_, v)| *v);
        let next = others().fold(f64::NEG_INFINITY, f64::max);
        r.scores[own] - next - others().map(|v| (v - next).exp()).sum::<f64>().ln()
    }).collect()
}

/// The first of the drafts `got` that no selector whose scores are within `tol` of these could have chosen, each
/// scored after the draft that `got` holds before it. A candidate never beats a lower id with exactly its score. A missing
/// or extra draft is one too. `hidden` must hold a row for each candidate row.
#[allow(clippy::too_many_arguments)]
pub fn misselected(s: &DrafterSpec, candidates: &[Vec<(u32, f32)>], hidden: &[u16], predecessors: &[u16], successors: &[u16], anchor: u32, got: &[u32], tol: f64) -> Option<usize> {
    assert_eq!(hidden.len(), candidates.len() * s.selector_rank as usize, "the selector's hidden states are not one row per candidate row");
    let mut before = anchor;
    candidates.iter().zip(hidden.chunks(s.selector_rank as usize)).enumerate().find_map(|(d, (row, h))| {
        let scored = ranked(s, row, h, predecessors, successors, before);
        let (best, top) = scored[0];
        let fits = got.get(d).and_then(|g| scored.iter().find(|c| c.0 == *g))
            .is_some_and(|&(id, v)| id == best || (top - v <= tol && scored.iter().all(|c| c.1 != v || c.0 >= id)));
        before = *got.get(d)?;
        (!fits).then_some(d)
    }).or_else(|| (got.len() != candidates.len()).then_some(got.len().min(candidates.len())))
}

/// The first row of the selector's `hidden` that is not `projection` times the same row of `rows`, the block's normed rows behind the
/// drafts, within `tol` of the row's largest value. [`misselected`] cannot see a row of another position that leaves the choice as it was.
pub fn misprojected(s: &DrafterSpec, projection: &[u16], rows: &[u16], hidden: &[u16], tol: f64) -> Option<usize> {
    let rank = s.selector_rank as usize;
    assert!(rows.len() / s.hidden as usize * rank == hidden.len(), "not one hidden row per normed row");
    rows.chunks(s.hidden as usize).zip(hidden.chunks(rank)).position(|(x, got)| {
        let got: Vec<f32> = got.iter().map(|&v| bf2f(v)).collect();
        crate::estimate::max_err_scaled(&got, &project(projection, rank, x)) > tol
    })
}

/// The drafter's packed weights as BF16 bits, by the names of `weights::layout`.
pub struct Weights(pub HashMap<String, Vec<u16>>);

impl Weights {
    pub fn read(ck: &DrafterCheckpoint) -> Result<Self> { Self::read_only(ck, |_| true) }

    /// The weights that `wanted` names.
    pub fn read_only(ck: &DrafterCheckpoint, wanted: impl Fn(&str) -> bool) -> Result<Self> {
        ck.layout.iter().filter(|p| wanted(&p.name)).map(|p| {
            let bytes = ck.read(p)?;
            Ok((p.name.clone(), bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()))
        }).collect::<Result<_>>().map(Weights)
    }

    pub fn get(&self, name: &str) -> Result<&[u16]> { self.0.get(name).map(Vec::as_slice).with_context(|| format!("the drafter's weights have no {name}")) }

    /// Layer `l`'s row of the packed key norms.
    pub fn k_norm(&self, s: &DrafterSpec, l: u32) -> Result<&[u16]> { Ok(&self.get("k_norms")?[(l * s.head_dim) as usize..][..s.head_dim as usize]) }

    pub fn layer(&self, l: u32, name: &str) -> Result<&[u16]> { self.get(&format!("layers.{l}.{name}")) }
}

/// Every layer's K/V cache.
pub struct Cache {
    pub ring: u32,
    pub k: Vec<Vec<u16>>,
    pub v: Vec<Vec<u16>>,
}

impl Cache {
    /// An empty cache. Its values are NaN, so a read of a position never written shows.
    pub fn new(s: &DrafterSpec, ring: u32) -> Self {
        let empty = vec![vec![0x7fc0u16; (ring * s.kv_dim()) as usize]; s.layers as usize];
        Cache { ring, k: empty.clone(), v: empty }
    }

    /// Stores one position's `kv` (K then V heads as projected) in layer `l`: K normalized and
    /// rotated to `pos`, V as it is.
    fn append(&mut self, s: &DrafterSpec, l: u32, k_norm: &[u16], kv: &[u16], pos: u32) {
        let n = s.kv_dim() as usize;
        let at = (pos % self.ring) as usize * n;
        self.k[l as usize][at..][..n].copy_from_slice(&round(&rotate(s, &round(&rmsnorm(&kv[..n], k_norm, s.rms_eps)), pos)));
        self.v[l as usize][at..][..n].copy_from_slice(&kv[n..]);
    }
}

/// What a block pass computed.
pub struct Block {
    /// The residual after each layer, `[rows][H]`.
    pub layers: Vec<Vec<u16>>,
    /// The normalized output `lm_head` and the selector read, `[rows][H]`.
    pub hidden: Vec<u16>,
}

/// Appends the context of the positions from `start` on, whose concatenated taps are the rows of
/// `taps`.
pub fn context(s: &DrafterSpec, w: &Weights, taps: &[u16], start: u32, cache: &mut Cache) -> Result<()> {
    ensure!(taps.len().is_multiple_of(s.tap_width() as usize), "{} tap values are not whole positions", taps.len());
    let fc = round(&project(w.get("fc")?, s.hidden as usize, taps));
    let normed = round(&rmsnorm(&fc, w.get("hidden_norm")?, s.rms_eps));
    let per_layer = 2 * s.kv_dim() as usize;
    let kv = round(&project(w.get("ctx_kv")?, per_layer * s.layers as usize, &normed));
    for (p, row) in kv.chunks(per_layer * s.layers as usize).enumerate() {
        for (l, one) in (0..s.layers).zip(row.chunks(per_layer)) {
            cache.append(s, l, w.k_norm(s, l)?, one, start + p as u32);
        }
    }
    Ok(())
}

/// Runs layer `l` over a block whose anchor is at `start` and returns the residual after it. The block's
/// own keys and values are appended to the layer's cache.
pub fn layer(s: &DrafterSpec, w: &Weights, l: u32, residual: &[u16], start: u32, cache: &mut Cache) -> Result<Vec<u16>> {
    let (h, qd) = (s.hidden as usize, s.q_dim() as usize);
    let normed = round(&rmsnorm(residual, w.layer(l, "input_norm")?, s.rms_eps));
    let deltas = round(&project(w.layer(l, "attention_conv_deltas")?, s.conv_deltas() as usize, &normed));
    let base = w.layer(l, "attention_conv_base")?;
    let qkv = round(&project(w.layer(l, "qkv")?, qd + 2 * s.kv_dim() as usize, &convolve(s, 0, &normed, &deltas, base)));
    let mut q = vec![];
    for (row, one) in qkv.chunks(qd + 2 * s.kv_dim() as usize).enumerate() {
        let pos = start + row as u32;
        q.extend(round(&rotate(s, &round(&rmsnorm(&one[..qd], w.layer(l, "q_norm")?, s.rms_eps)), pos)));
        cache.append(s, l, w.k_norm(s, l)?, &one[qd..], pos);
    }
    let attn = round(&attention(s, &q, &cache.k[l as usize], &cache.v[l as usize], cache.ring, start));
    let out = round(&project(w.layer(l, "o_proj")?, h, &attn));
    let residual = crate::reference::add(&convolve(s, 1, &out, &deltas, base), residual);

    let normed = round(&rmsnorm(&residual, w.layer(l, "mlp_norm")?, s.rms_eps));
    let deltas = round(&project(w.layer(l, "mlp_conv_deltas")?, s.conv_deltas() as usize, &normed));
    let base = w.layer(l, "mlp_conv_base")?;
    let gate_up = round(&project(w.layer(l, "gate_up")?, 2 * s.intermediate as usize, &convolve(s, 0, &normed, &deltas, base)));
    let mlp: Vec<u16> = gate_up.chunks(2 * s.intermediate as usize).flat_map(silu_mul).collect();
    let out = round(&project(w.layer(l, "down")?, h, &mlp));
    Ok(crate::reference::add(&convolve(s, 1, &out, &deltas, base), &residual))
}

/// Runs a block whose rows' embeddings are `x` with its anchor at `start`, appending its own keys and
/// values.
pub fn block(s: &DrafterSpec, w: &Weights, x: &[u16], start: u32, cache: &mut Cache) -> Result<Block> {
    let mut layers: Vec<Vec<u16>> = vec![];
    for l in 0..s.layers {
        layers.push(layer(s, w, l, layers.last().map_or(x, Vec::as_slice), start, cache)?);
    }
    let hidden = round(&rmsnorm(layers.last().map_or(x, Vec::as_slice), w.get("norm")?, s.rms_eps));
    Ok(Block { layers, hidden })
}

/// The drafts of a block that ran from `anchor`: `drafts` mask rows of `block.hidden` through the
/// target's `lm_head` (`[vocab][H]`), the candidates and the selector.
pub fn drafts(s: &DrafterSpec, w: &Weights, block: &Block, lm_head: &[u16], anchor: u32, drafts: u32) -> Result<Vec<Choice>> {
    let rows = &block.hidden[s.hidden as usize..][..(drafts * s.hidden) as usize];
    choose(s, w, &candidates(s, rows, lm_head), rows, anchor)
}

/// The candidates of each row of `hidden`.
pub fn candidates(s: &DrafterSpec, hidden: &[u16], lm_head: &[u16]) -> Vec<Vec<(u32, f32)>> {
    round(&project(lm_head, s.vocab as usize, hidden)).chunks(s.vocab as usize).map(|r| top_k(r, s.top_k as usize)).collect()
}

/// The selector's path from `anchor` through the candidates of `rows`, the hidden states they came from.
pub fn choose(s: &DrafterSpec, w: &Weights, candidates: &[Vec<(u32, f32)>], rows: &[u16], anchor: u32) -> Result<Vec<Choice>> {
    let hidden = round(&project(w.get("selector_hidden")?, s.selector_rank as usize, rows));
    Ok(select(s, candidates, &hidden, w.get("predecessors")?, w.get("successors")?, anchor))
}

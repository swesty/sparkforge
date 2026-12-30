//! Host side of the Gated DeltaNet decode checks (no CUDA): random operands and an f64 reference
//! of the fork's decode path (vLLM `qwen_gdn_linear_attn.py` with `causal_conv1d_update`,
//! `fused_recurrent_gated_delta_rule_packed_decode` and the gated `layer_norm_fwd`), rounding to
//! BF16 where the fork materializes a BF16 tensor:
//! - conv1d (kernel 4, per channel): `out = bf16(silu(c0 w0 + c1 w1 + c2 w2 + p w3))` over the
//!   three previous BF16 projections `c` (oldest first) and this step's BF16 projection `p`; the
//!   state becomes `[c1, c2, p]`;
//! - recurrence (per value head, key head `hv / (HV / HK)`): `q /= sqrt(|q|^2 + 1e-6)`, likewise
//!   `k`, `q *= DK^-1/2`, `g = -exp(A_log) softplus(a + dt_bias)` (softplus linear above 20),
//!   `beta = sigmoid(b)`, `h = exp(g) h`, `d = beta (v - h k)`, `h += d k^T`, `o = bf16(h q)`;
//! - gated RMSNorm over each head's DV outputs: `y = bf16(o rstd w sigmoid(z))`, `rstd =
//!   1 / sqrt(mean(o^2) + eps)` (Flash Next's `output_gate_type` is `sigmoid`).
use crate::fp4::Rng;
use crate::hc::{bf16_round, bf2f, f2bf};
use anyhow::{ensure, Result};

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// One conv channel step: the SiLU output (unrounded) and the new state, from the three previous
/// projections `c` (oldest first), the weights `w` and this step's projection `p`, all BF16 bits.
pub fn conv_step(c: [u16; 3], w: [u16; 4], p: u16) -> (f64, [u16; 3]) {
    let a = bf2f(c[0]) * bf2f(w[0]) + bf2f(c[1]) * bf2f(w[1]) + bf2f(c[2]) * bf2f(w[2]) + bf2f(p) * bf2f(w[3]);
    (a * sigmoid(a), [c[1], c[2], p])
}

/// The shape of one Gated DeltaNet layer.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
}

impl Shape {
    pub fn qk(&self) -> usize { self.key_heads * self.key_head_dim }
    pub fn vd(&self) -> usize { self.value_heads * self.value_head_dim }
    pub fn qkv(&self) -> usize { 2 * self.qk() + self.vd() }
    /// Rows of the fused input projection: q, k, v, z, a, b.
    pub fn in_rows(&self) -> usize { self.qkv() + self.vd() + 2 * self.value_heads }
    /// Elements between input rows packed back to back: `in_rows` rounded up to 8 BF16 values, so
    /// every row starts 16-byte aligned as `gdn_recurrence` requires (`in_rows` is odd-times-2 for
    /// an odd number of value heads, e.g. 1,030 for one key head and three value heads of 128).
    pub fn in_stride(&self) -> usize { self.in_rows().next_multiple_of(8) }
    /// FP32 state elements: `[HV][DV][DK]`.
    pub fn state_len(&self) -> usize { self.value_heads * self.value_head_dim * self.key_head_dim }
}

/// One layer's per-head parameters (BF16 bits, as the checkpoint stores them).
#[derive(Clone)]
pub struct Params {
    pub a_log: Vec<u16>,
    pub dt_bias: Vec<u16>,
    /// `[DV]` gated-norm weight.
    pub norm: Vec<u16>,
}

fn uniform(rng: &mut Rng, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * (rng.next() >> 11) as f64 / (1u64 << 53) as f64
}

impl Params {
    /// Decays spread from fast to slow: `A = exp(A_log)` in 1..16 and `dt_bias` in -6..-2 give
    /// `exp(g)` from about 0.1 to 0.998 (with `a` in -1..1).
    pub fn random(s: &Shape, rng: &mut Rng) -> Params {
        let a_log = (0..s.value_heads).map(|_| f2bf(uniform(rng, 1.0, 16.0).ln())).collect();
        let dt_bias = (0..s.value_heads).map(|_| f2bf(uniform(rng, -6.0, -2.0))).collect();
        let norm = (0..s.value_head_dim).map(|_| f2bf(uniform(rng, 0.5, 1.5))).collect();
        Params { a_log, dt_bias, norm }
    }
}

/// A random input row of the recurrence (the fused projection's output after the conv): q, k
/// and v in the SiLU range (-0.28..2), z, a and b in -1..1 (z in -4..4).
pub fn random_input(s: &Shape, rng: &mut Rng) -> Vec<u16> {
    let mut v = Vec::with_capacity(s.in_rows());
    v.extend((0..s.qkv()).map(|_| f2bf(uniform(rng, -0.28, 2.0))));
    v.extend((0..s.vd()).map(|_| f2bf(uniform(rng, -4.0, 4.0))));
    v.extend((0..2 * s.value_heads).map(|_| f2bf(uniform(rng, -1.0, 1.0))));
    v
}

/// One step's outputs: the BF16-rounded core output `o` and the gated-norm output `y` (unrounded;
/// the kernel rounds it once).
pub struct Step {
    pub o: Vec<f64>,
    pub y: Vec<f64>,
}

/// The error `verify` reports for `gdn_recurrence`: the largest of every output error (the long
/// run's and each crafted step's, passed separately so none is folded through `f64::max`, which
/// drops a NaN) and every sampled state drift (a bad early sample fails the check even if later
/// steps decay it away). Any NaN, no outputs or no samples, or a step that wrote a second slot and
/// changed its source, gives infinity.
pub fn recurrence_err(outputs: &[f64], drift: &[f64], source_untouched: bool) -> f64 {
    if !source_untouched || outputs.is_empty() || drift.is_empty() {
        return f64::INFINITY;
    }
    outputs.iter().chain(drift).fold(0.0, |a: f64, &e| if e.is_nan() { f64::INFINITY } else { a.max(e) })
}

/// The bits a separate destination state starts as in `verify`: a quiet NaN whose payload no
/// arithmetic produces (CUDA's canonical NaN is 0x7fffffff), so an element the kernel does not store
/// is counted rather than mistaken for a stored 0.
pub const SENTINEL: u32 = 0x7fc0_dead;

/// Whether two states hold the same bits element for element. `verify` checks a second slot's
/// source with this rather than `==`, under which +0.0 equals -0.0 (and a NaN equals nothing).
pub fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// How many elements of a destination state still hold `SENTINEL`, that is, were not stored.
pub fn unwritten(state: &[f32]) -> usize {
    state.iter().filter(|x| x.to_bits() == SENTINEL).count()
}

/// exp(g) for g = -exp(A_log) softplus(a + dt_bias) (softplus linear above 20), in f64 without
/// overflow or cancellation, as the kernel computes it: exp(-exp(u)), u = A_log + log softplus(x),
/// with x = a + dt_bias held exactly as k (s + t) by a two-sum, which keeps what the rounded sum drops
/// (f64 cannot hold, say, -2^100 - 1, and losing the -1 changes u when A_log = 2^100). k = 1 (the
/// inputs themselves) while a + dt_bias and the two-sum's low part are finite, so a subnormal
/// dt_bias is not halved to zero; k = 2 (their halves, which cannot overflow) where two finite
/// inputs' sum, or a step of its two-sum (s - a, near the top of the range), overflows. log
/// softplus(x) is log x = log s + ln k above 20 and x - e^x / 2 below -20 (error below e^2x), the side
/// decided from the exact x: s = 20 / k with t > 0 is above 20, s = -20 / k with t < 0 below -20. An
/// infinite x has no low part: a = -inf gives 1 and a = +inf gives 0.
pub fn decay(a_log: f64, a: f64, dt_bias: f64) -> f64 {
    let two_sum = |p: f64, q: f64| {
        let s = p + q;
        let b = s - p;
        (s, if s.is_finite() { (p - (s - b)) + (q - b) } else { 0.0 })
    };
    let (s, t) = two_sum(a, dt_bias);
    let (s, t, k) = if (s.is_finite() && t.is_finite()) || !(a.is_finite() && dt_bias.is_finite()) {
        (s, t, 1.0)
    } else {
        let (s, t) = two_sum(a / 2.0, dt_bias / 2.0);
        (s, t, 2.0)
    };
    let edge = 20.0 / k;
    let u = if s > edge || (s == edge && t > 0.0) {
        a_log + (s.ln() + if k == 2.0 { std::f64::consts::LN_2 } else { 0.0 })
    } else if s < -edge || (s == -edge && t < 0.0) {
        k.mul_add(s, a_log) + (k * t - (k * s).exp() / 2.0)
    } else {
        a_log + (k * (s + t)).exp().ln_1p().ln()
    };
    (-u.exp()).exp()
}

/// One recurrence step in f64 on `state` (`[HV][DV][DK]`, updated in place) for the input row
/// `input` (`Shape::in_rows` BF16 values), with the gated norm's `eps`.
pub fn step(s: &Shape, p: &Params, state: &mut [f64], input: &[u16], eps: f64) -> Result<Step> {
    ensure!(input.len() == s.in_rows() && state.len() == s.state_len(), "Gated DeltaNet operands do not match the shape");
    ensure!(s.key_heads > 0 && s.value_heads.is_multiple_of(s.key_heads), "value heads must be a multiple of key heads");
    let (dk, dv, qk, vd, qkv) = (s.key_head_dim, s.value_head_dim, s.qk(), s.vd(), s.qkv());
    let group = s.value_heads / s.key_heads;
    let x = |i: usize| bf2f(input[i]);
    let (mut o, mut y) = (vec![0.0; vd], vec![0.0; vd]);
    for hv in 0..s.value_heads {
        let h = hv / group;
        let mut q: Vec<f64> = (0..dk).map(|j| x(h * dk + j)).collect();
        let mut k: Vec<f64> = (0..dk).map(|j| x(qk + h * dk + j)).collect();
        let (nq, nk) = ((q.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt(), (k.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt());
        q.iter_mut().for_each(|v| *v /= nq * (dk as f64).sqrt());
        k.iter_mut().for_each(|v| *v /= nk);
        let e = decay(bf2f(p.a_log[hv]), x(qkv + vd + hv), bf2f(p.dt_bias[hv]));
        let beta = sigmoid(x(qkv + vd + s.value_heads + hv));
        for r in 0..dv {
            let row = &mut state[(hv * dv + r) * dk..(hv * dv + r + 1) * dk];
            row.iter_mut().for_each(|v| *v *= e);
            let hk: f64 = row.iter().zip(&k).map(|(a, b)| a * b).sum();
            let d = beta * (x(2 * qk + hv * dv + r) - hk);
            row.iter_mut().zip(&k).for_each(|(a, b)| *a += d * b);
            o[hv * dv + r] = bf16_round(row.iter().zip(&q).map(|(a, b)| a * b).sum());
        }
        let head = &o[hv * dv..(hv + 1) * dv];
        let rstd = 1.0 / (head.iter().map(|v| v * v).sum::<f64>() / dv as f64 + eps).sqrt();
        for r in 0..dv {
            y[hv * dv + r] = head[r] * rstd * bf2f(p.norm[r]) * sigmoid(x(qkv + hv * dv + r));
        }
    }
    Ok(Step { o, y })
}

/// Whether FP32 rounding could move `conv_step`'s output across a BF16 tie: it lies within 2e-6 (17
/// FP32 half steps) of the sum of its terms' magnitudes from one.
fn near_tie(c: [u16; 3], w: [u16; 4], p: u16) -> bool {
    let terms = [bf2f(c[0]) * bf2f(w[0]), bf2f(c[1]) * bf2f(w[1]), bf2f(c[2]) * bf2f(w[2]), bf2f(p) * bf2f(w[3])];
    let out = conv_step(c, w, p).0.abs();
    let below = f2bf(out) - u16::from(bf16_round(out) > out);
    let tie = (bf2f(below) + bf2f(below + 1)) / 2.0;
    (out - tie).abs() < 2e-6 * terms.iter().map(|t| t.abs()).sum::<f64>()
}

/// A prompt chunk's operands as `gdn_prefill` takes them: the raw projections before the convolution
/// and both decode states.
#[derive(Clone)]
pub struct Chunk {
    pub shape: Shape,
    pub params: Params,
    /// BF16 `[qkv][4]`, oldest tap first.
    pub filter: Vec<u16>,
    /// BF16 `[qkv][3]`, oldest first.
    pub conv: Vec<u16>,
    pub state: Vec<f32>,
    /// BF16 `[tokens][in_rows]`.
    pub rows: Vec<u16>,
}

impl Chunk {
    pub fn tokens(&self) -> usize { self.rows.len() / self.shape.in_rows() }

    /// Moves each projection whose convolved value lies too near a BF16 tie for FP32 to decide by one
    /// BF16 step at a time until it does not. There an FP32 kernel and the f64 reference may round q, k or v
    /// differently, both correctly, and one such step in one element of k has moved a nearly cancelled
    /// output by 9% (SHA-778 at 16,384 tokens).
    pub fn avoid_ties(&mut self) {
        let (qkv, width) = (self.shape.qkv(), self.shape.in_rows());
        let part = qkv.div_ceil(std::thread::available_parallelism().map_or(4, |t| t.get())).max(1);
        let (filter, conv, rows) = (&self.filter, &self.conv, &self.rows);
        let moved: Vec<(usize, u16)> = std::thread::scope(|sc| {
            let parts: Vec<_> = (0..qkv).step_by(part).map(|first| sc.spawn(move || {
                let last = (first + part).min(qkv);
                let mut history: Vec<[u16; 3]> = (first..last).map(|c| [conv[3 * c], conv[3 * c + 1], conv[3 * c + 2]]).collect();
                let mut moved = vec![];
                for (t, row) in rows.chunks_exact(width).enumerate() {
                    for (c, h) in (first..last).zip(&mut history) {
                        let w = [0, 1, 2, 3].map(|d| filter[4 * c + d]);
                        let mut p = row[c];
                        while near_tie(*h, w, p) { p += 1; }
                        if p != row[c] { moved.push((t * width + c, p)); }
                        *h = [h[1], h[2], p];
                    }
                }
                moved
            })).collect();
            parts.into_iter().flat_map(|h| h.join().expect("a tie search panicked")).collect()
        });
        moved.into_iter().for_each(|(i, p)| self.rows[i] = p);
    }

    /// The convolution state after the chunk: each channel's last three projections.
    pub fn conv_after(&self) -> Vec<u16> {
        let (rows, n) = (self.shape.in_rows(), self.tokens());
        let at = |ch: usize, i: usize| if i < 3 { self.conv[3 * ch + i] } else { self.rows[(i - 3) * rows + ch] };
        (0..self.shape.qkv()).flat_map(|ch| (n..n + 3).map(move |i| at(ch, i))).collect()
    }

    /// Value head `hv` token by token in f64, as decode runs it ([`conv_step`], [`step`]): its
    /// unrounded outputs `[tokens][DV]` and its state `[DV][DK]` after the chunk.
    pub fn head(&self, hv: usize, eps: f64) -> Result<(Vec<f64>, Vec<f64>)> {
        let s = &self.shape;
        ensure!(hv < s.value_heads && self.state.len() == s.state_len() && self.filter.len() == 4 * s.qkv() && self.conv.len() == 3 * s.qkv(),
            "Gated DeltaNet chunk operands do not match the shape");
        let (dk, dv, h) = (s.key_head_dim, s.value_head_dim, hv / (s.value_heads / s.key_heads));
        let one = Shape { key_heads: 1, value_heads: 1, ..*s };
        let params = Params { a_log: vec![self.params.a_log[hv]], dt_bias: vec![self.params.dt_bias[hv]], norm: self.params.norm.clone() };
        let channels: Vec<usize> = (h * dk..(h + 1) * dk).chain(s.qk() + h * dk..s.qk() + (h + 1) * dk).chain(2 * s.qk() + hv * dv..2 * s.qk() + (hv + 1) * dv).collect();
        let mut conv: Vec<[u16; 3]> = channels.iter().map(|&c| [self.conv[3 * c], self.conv[3 * c + 1], self.conv[3 * c + 2]]).collect();
        let mut state: Vec<f64> = self.state[hv * dv * dk..(hv + 1) * dv * dk].iter().map(|&v| f64::from(v)).collect();
        let mut y = Vec::with_capacity(self.tokens() * dv);
        for row in self.rows.chunks_exact(s.in_rows()) {
            let mut input = Vec::with_capacity(one.in_rows());
            for (&c, st) in channels.iter().zip(&mut conv) {
                let w = &self.filter[4 * c..4 * c + 4];
                let (o, next) = conv_step(*st, [w[0], w[1], w[2], w[3]], row[c]);
                *st = next;
                input.push(f2bf(o));
            }
            input.extend_from_slice(&row[s.qkv() + hv * dv..][..dv]);
            input.extend([row[s.qkv() + s.vd() + hv], row[s.qkv() + s.vd() + s.value_heads + hv]]);
            y.extend(step(&one, &params, &mut state, &input, eps)?.y);
        }
        Ok((y, state))
    }
}

/// One crafted step: a state, a token's raw row (`Shape::in_rows` values) and the parameters.
pub struct Crafted {
    pub name: &'static str,
    pub params: Params,
    pub state: Vec<f32>,
    pub input: Vec<u16>,
}

/// The recurrence checks' crafted single steps (every key head gets the same
/// q and k; every row of every value head the same state):
/// - "2^126 state": h = 2^126, q = k = 1, v = b = z = 0, A_log = dt_bias = 0, a = 64. exp(g) =
///   e^-64; the undecayed h k (about 2^129.5) is past FP32, e h k (about 1.5e11) is not.
/// - "cancellation": h[0] = 2^24, h[4] = 2^-4, q[0] = q[4] = k[0] = 2^10, b = 64 (beta = 1), a =
///   -64 (exp(g) = 1). h' keeps h[4] while d k cancels h[0], so o = h'[4] q[4]; summing (e h) q
///   first loses h[4] q[4] next to h[0] q[0]. (k = 2^10 makes the L2 eps negligible in f64.)
/// - "2^80 state": h[0] = 2^80, q[0] = 1, k = v = a = z = A_log = dt_bias = 0. o is about 5e22,
///   whose square is past FP32; y is about 1/2.
/// - "2^64 q": h[0] = 1, q[0] = 2^64, k = v = a = 0. q q = 2^128 is past FP32, so an unscaled
///   norm zeroes q and the output; y is about 1/2.
/// - "2^64 k": h[0] = 1, q[0] = 1, k[0] = 2^64, v = 1, b = 64 (beta = 1), a = 0 (exp(g) = 1/2).
///   The update takes h[0] from 1/2 to 1; an unscaled norm zeroes k and leaves it at 1/2.
/// - "huge gate": h[0] = 1, q[0] = 1, A_log = 128, a = -128 (dt_bias = 0). exp(A_log) is past
///   FP32 and softplus(a) underflows; the product of the two is inf x 0 = NaN, while the true
///   g = -e^128 e^-128 = -1 (to 1e-56).
/// - "huge gate input": h[0] = 1, q[0] = 1, a = dt_bias = 2^127, A_log = -89. a + dt_bias = 2^128
///   is past FP32; u = -89 + 128 ln 2 = -0.28, so exp(g) = 0.469, not the 0 an infinite x gives.
/// - "cancelled gate": h[0] = 1, q[0] = 1, a = -2^100, dt_bias = -1, A_log = 2^100. The FP32 sum
///   a + dt_bias is -2^100, which A_log cancels to u = 0 (exp(g) = 0.368); with the -1 kept,
///   u = -1 and exp(g) = 0.692.
/// - "-inf gate input": h[0] = 1, q[0] = k[0] = 1, a = -inf: softplus = 0, so exp(g) = 1 (no
///   decay, as in the fork) while the delta update still runs: beta = 1/2 and v = 0 take h[0] to
///   1 - k.k / 2, about 0.5000005. A two-sum without the infinity guard gives NaN.
pub fn crafted(sh: &Shape) -> Vec<Crafted> {
    struct Edge<'a> { state: &'a dyn Fn(usize) -> f32, q: &'a [(usize, f64)], k: &'a [(usize, f64)], v: f64, a: f64, b: f64, a_log: f64, dt: f64 }
    let base = Edge { state: &|_| 0.0, q: &[], k: &[], v: 0.0, a: 0.0, b: 0.0, a_log: 0.0, dt: 0.0 };
    let (dk, vh, vd) = (sh.key_head_dim, sh.value_heads, sh.vd());
    let ones: Vec<(usize, f64)> = (0..dk).map(|j| (j, 1.0)).collect();
    let h1 = |j: usize| if j == 0 { 1f32 } else { 0.0 };
    let edges = [
        ("2^126 state", Edge { state: &|_| 2f32.powi(126), q: &ones, k: &ones, a: 64.0, ..base }),
        ("cancellation", Edge { state: &|j| match j { 0 => 2f32.powi(24), 4 => 2f32.powi(-4), _ => 0.0 }, q: &[(0, 1024.0), (4, 1024.0)], k: &[(0, 1024.0)], a: -64.0, b: 64.0, ..base }),
        ("2^80 state", Edge { state: &|j| if j == 0 { 2f32.powi(80) } else { 0.0 }, q: &[(0, 1.0)], ..base }),
        ("2^64 q", Edge { state: &h1, q: &[(0, 2f64.powi(64))], ..base }),
        ("2^64 k", Edge { state: &h1, q: &[(0, 1.0)], k: &[(0, 2f64.powi(64))], v: 1.0, b: 64.0, ..base }),
        ("huge gate", Edge { state: &h1, q: &[(0, 1.0)], a: -128.0, a_log: 128.0, ..base }),
        ("huge gate input", Edge { state: &h1, q: &[(0, 1.0)], a: 2f64.powi(127), dt: 2f64.powi(127), a_log: -89.0, ..base }),
        ("cancelled gate", Edge { state: &h1, q: &[(0, 1.0)], a: -(2f64.powi(100)), dt: -1.0, a_log: 2f64.powi(100), ..base }),
        ("-inf gate input", Edge { state: &h1, q: &[(0, 1.0)], k: &[(0, 1.0)], a: f64::NEG_INFINITY, a_log: 128.0, ..base }),
    ];
    edges.into_iter().map(|(name, c)| {
        let mut x = vec![0u16; sh.in_rows()];
        for kh in 0..sh.key_heads {
            c.q.iter().for_each(|&(j, v)| x[kh * dk + j] = f2bf(v));
            c.k.iter().for_each(|&(j, v)| x[sh.qk() + kh * dk + j] = f2bf(v));
        }
        x[2 * sh.qk()..2 * sh.qk() + vd].fill(f2bf(c.v));
        x[sh.qkv() + vd..sh.qkv() + vd + vh].fill(f2bf(c.a));
        x[sh.qkv() + vd + vh..sh.qkv() + vd + 2 * vh].fill(f2bf(c.b));
        Crafted {
            name,
            params: Params { a_log: vec![f2bf(c.a_log); vh], dt_bias: vec![f2bf(c.dt); vh], norm: vec![f2bf(1.0); sh.value_head_dim] },
            state: (0..sh.state_len()).map(|i| (c.state)(i % dk)).collect(),
            input: x,
        }
    }).collect()
}

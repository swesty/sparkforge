//! Host side of the HyperConnection mixer check (no CUDA): random operands and an f64 reference of
//! the fork's `GatedResidual` (vLLM `qwen4_exp/nvidia/ops/hc.py`), rounding to BF16 where it
//! materializes a BF16 tensor:
//! - combine: `comb[s] = bf16(state[s] + 2 sigmoid(inj[s] / S) block)` (the state alone without a
//!   pending block output);
//! - grouped Gemma RMSNorm per stream: `bf16(c rrms + c rrms w)`, with an F32 weight per element of
//!   the `S x H` layout;
//! - down: the merged GEMV (L rows of `input_mix_weight_down`, then the injection rows of
//!   `block_inject_weight`), BF16 out;
//! - up: `b = bf16((d/S) sigmoid(d/S))`, `logit = bf16(W_up[s*H + h] . b)`,
//!   `out[h] = bf16(sum_s sigmoid(logit) normalized[s*H + h] / S)`.
use crate::fp4::Rng;
use anyhow::{ensure, Result};

/// f64 rounded to the nearest BF16 (through f32, round to nearest even), as f64.
pub fn bf16_round(x: f64) -> f64 {
    let u = (x as f32).to_bits();
    if (x as f32).is_nan() {
        return f64::NAN;
    }
    let r = u.wrapping_add(0x7fff + ((u >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r) as f64
}

/// BF16 bits to f64.
pub fn bf2f(v: u16) -> f64 {
    f32::from_bits((v as u32) << 16) as f64
}

/// f64 to BF16 bits (round to nearest even).
pub fn f2bf(x: f64) -> u16 {
    (bf16_round(x) as f32).to_bits().wrapping_shr(16) as u16
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// One mixer's operands: `streams` x `hidden` residual, `lowrank` bottleneck, `inject` injection rows
/// (the number of streams, or 0 for the final mixer).
#[derive(Clone)]
pub struct Operands {
    pub streams: usize,
    pub hidden: usize,
    pub lowrank: usize,
    pub inject: usize,
    /// `[lowrank][S*H]` BF16 `input_mix_weight_down`.
    pub w_down: Vec<u16>,
    /// `[inject][S*H]` BF16 `block_inject_weight`.
    pub w_inject: Vec<u16>,
    /// `[S*H][lowrank]` BF16 `input_mix_weight_up`.
    pub w_up: Vec<u16>,
    /// `[S*H]` F32 `hc_norm`.
    pub norm: Vec<f32>,
    /// `[S*H]` BF16 residual state.
    pub state: Vec<u16>,
    /// `[H]` BF16 pending block output (the previous block's output).
    pub block: Vec<u16>,
    /// `[S]` BF16 pending injection logits (the previous mixer's down rows past `lowrank`).
    pub injection: Vec<u16>,
}

/// What the down kernel produces, in f64 (BF16-rounded where the kernel writes BF16).
pub struct Down {
    pub state_out: Vec<f64>,
    pub normalized: Vec<f64>,
    /// `lowrank + inject` down outputs, unrounded (the kernel rounds them once to BF16).
    pub y: Vec<f64>,
}

impl Operands {
    /// Weights uniform in +-0.02 (down, inject) and +-0.06 (up), norm weights in +-0.2, state and
    /// block output in +-1, injection logits in +-2: magnitudes like a trained mixer's, so each
    /// stage's output stays O(1).
    pub fn random(streams: usize, hidden: usize, lowrank: usize, inject: usize, rng: &mut Rng) -> Result<Operands> {
        // Only the up kernel needs lowrank a multiple of 8; down kernels exist at any rank.
        ensure!(streams > 0 && hidden % 8 == 0 && lowrank > 0 && inject <= streams, "HyperConnection shape S {streams} H {hidden} L {lowrank} inject {inject}");
        let r = streams * hidden;
        let mut u = |a: f64| ((rng.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * a;
        let bf = |n: usize, a: f64, u: &mut dyn FnMut(f64) -> f64| (0..n).map(|_| f2bf(u(a))).collect::<Vec<u16>>();
        let w_down = bf(lowrank * r, 0.02, &mut u);
        let w_inject = bf(inject * r, 0.02, &mut u);
        let w_up = bf(r * lowrank, 0.06, &mut u);
        let norm = (0..r).map(|_| u(0.2) as f32).collect();
        let state = bf(r, 1.0, &mut u);
        let block = bf(hidden, 1.0, &mut u);
        let injection = bf(streams, 2.0, &mut u);
        Ok(Operands { streams, hidden, lowrank, inject, w_down, w_inject, w_up, norm, state, block, injection })
    }

    /// The down kernel's outputs; `combine` false is a mixer with no pending block output.
    pub fn down(&self, combine: bool, eps: f64) -> Down {
        let (s_n, h, l) = (self.streams, self.hidden, self.lowrank);
        let r = s_n * h;
        let mut state_out = vec![0f64; r];
        let mut normalized = vec![0f64; r];
        for s in 0..s_n {
            // Without a pending combine the block output is not read at all (the kernel gets a null
            // pointer), so nothing in it, NaN included, can reach the state.
            let g = if combine { 2.0 * sigmoid(bf2f(self.injection[s]) / s_n as f64) } else { 0.0 };
            let mut ss = 0f64;
            for j in 0..h {
                let st = bf2f(self.state[s * h + j]);
                let c = if combine { bf16_round(st + g * bf2f(self.block[j])) } else { st };
                state_out[s * h + j] = c;
                ss += c * c;
            }
            let rr = 1.0 / (ss / h as f64 + eps).sqrt();
            for j in 0..h {
                let t = state_out[s * h + j] * rr;
                normalized[s * h + j] = bf16_round(t + t * self.norm[s * h + j] as f64);
            }
        }
        let row = |w: &[u16], i: usize| -> f64 { (0..r).map(|k| bf2f(w[i * r + k]) * normalized[k]).sum() };
        let y = (0..l).map(|i| row(&self.w_down, i)).chain((0..self.inject).map(|i| row(&self.w_inject, i))).collect();
        Down { state_out, normalized, y }
    }

    /// The up kernel's output from BF16 down outputs `down` (at least `lowrank`) and `normalized`.
    pub fn up(&self, down: &[f64], normalized: &[f64]) -> Vec<f64> {
        let (s_n, h, l) = (self.streams, self.hidden, self.lowrank);
        let b: Vec<f64> = down[..l].iter().map(|&d| {
            let x = d / s_n as f64;
            bf16_round(x * sigmoid(x))
        }).collect();
        (0..h).map(|o| {
            let acc: f64 = (0..s_n).map(|s| {
                let row = s * h + o;
                let logit = bf16_round((0..l).map(|k| bf2f(self.w_up[row * l + k]) * b[k]).sum());
                sigmoid(logit) * normalized[row]
            }).sum();
            acc / s_n as f64
        }).collect()
    }
}

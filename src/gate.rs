//! The correctness gate ("Correctness is gated before speed is claimed", add-inference-engine design
//! decision 10 and task 2.4): an engine's teacher-forced output on a reference set, compared with a
//! reference engine's, passes only if every metric is within a limit taken from the reference's own
//! noise floor. Errors, and disagreement on the top-1 token, may be [`FLOOR_FACTOR`] times the
//! floor's (a top-1 agreement of [`MIN_TOP1`] always passes). The mean log-likelihood may differ by
//! [`LOGLIK_SES`] standard errors of the floor's noise.
//!
//! The reference is the onboarding oracle's bundle (`harness/src/sparkforge_harness/oracle.py`,
//! format [`ORACLE_FORMAT`]): `prompts.json`, one safetensors file per prompt under
//! `reference/<set>/` (`input_ids`, `logits`, and `hidden.<i>`, the residual stream at layer
//! boundary i), a second run of the fixed set under `floor/fixed/` that differs only in kernel
//! rounding, `floor.json`, and a `manifest.json` with the sha256 digest and size of every file. A
//! file is read only after its digest and size match the manifest. Any other source of golden
//! activations (a fleet-stack dump) is used by writing the same format.
//!
//! The metrics are the floor's (`floor.py`, add-inference-engine task 2.3), one implementation of
//! each here:
//! - **per-layer error**: the relative RMS `‖other - ref‖₂ / ‖ref‖₂` over a layer boundary's
//!   positions in every prompt of the set together (squared differences summed over prompts, over
//!   squared reference values summed). The largest element's error, `max|other - ref| / max|ref|`
//!   (worst prompt), is reported beside it for information only: on bf16 activations it moves in
//!   whole steps of the largest element, so one rounding flip can put a correct engine over a limit
//!   that is itself one step. The set is pooled, not its worst prompt taken, because one prompt's
//!   error depends on its content, so a worst-prompt limit is set by the hardest prompt of the
//!   fixed set and a correct engine on other prompts can exceed it;
//! - **top-1 agreement**: the fraction of positions whose greedy token matches the reference's;
//! - **mean and p99 absolute logprob difference** of each next token (row t predicts token t + 1),
//!   the p99 interpolated linearly as numpy's default;
//! - **mean log-likelihood difference**: the absolute difference of the per-prompt mean
//!   log-likelihoods, averaged over prompts. It is a signed average, so rounding noise makes it land
//!   anywhere around zero, near zero by luck too: a multiple of the floor's own value is no measure
//!   of the noise. Its limit is the standard error it would have on the judged set if each position
//!   erred independently by the floor's RMS logprob difference ([`Metrics::loglik_spread`]).
//!
//! An engine is observed over the step pipe (`crate::serve`): a prefill of the first token, then one
//! decode per later token with `activations` on, then one score request. No request names a token
//! before the answer holding that position's top-1: each decode answer carries the logprob of the
//! token it consumed, which is the row before's. The last row has no successor, so the score
//! request names the prompt's first token ([`probe`]): its logprob only shows whether every logit
//! was finite. Every request carries an id, and every answer must echo it. In the stream written
//! here the id is made from the tokens the engine has been sent so far and the request's place
//! ([`request_id`]), so it tells an engine nothing about tokens to come, and a transcript recorded
//! for other prompts is refused instead of judged. No request depends on an answer, so the whole
//! request stream is fixed by the bundle ([`requests`], [`write_requests`]). A transcript shows what
//! an engine answered, not when: an engine that is handed the whole stream at once can read ahead.
//! A judge that does not trust the engine sends each request only after the answer before it, and
//! makes each id unguessable with a random number of its own ([`requests_with`], [`observe_with`]):
//! the id is still a digest over the tokens sent, so answers recorded under those numbers are
//! refused for any other prompt.
//!
//! Copying is not ruled out where it is right: an engine that reports the token it last consumed
//! as its top-1 agrees with the reference wherever the reference's top-1 repeats that token, so the
//! protocol bounds what copying earns to that share, and the top-1 minimum does the rest. The gate judges a
//! recorded transcript of the engine's answers ([`Replay`]) and never runs the engine itself:
//! whoever runs it (a shell pipeline, the onboarding judge's candidate container) owns its
//! lifetime, its deadline and its exit status.
//!
//! [`grade`] is the one path from bundles to a verdict. The gate runs it on the engine's answers;
//! [`write_requests`] first runs it on the reference's own run and requires a PASS, so every bundle
//! check the gate makes has been made before an engine gets a request.
//!
//! Trust: the manifest is the bundle's root of trust. Its digests catch a file changed or replaced
//! after publication, not a bundle written wrong on purpose; every size it declares is believed,
//! so files are read whole up to that size. The pipe returns activations for decode positions only, so the
//! per-layer comparison covers positions 1 to n-1. The limits are therefore taken from a floor
//! computed here over those same positions, from the oracle's two runs, with the same code. That
//! floor computed over every position must reproduce `floor.json`, which checks that these
//! definitions are `floor.py`'s.
use crate::serve::{Session, StepEngine};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};

/// A top-1 agreement that always passes: the lower edge of the fleet engine's 96.5-97.1% band. A
/// model whose two reference runs disagree on more than 1 in 43 positions gets a lower minimum, by
/// [`FLOOR_FACTOR`] on the disagreement ([`min_top1`]).
pub const MIN_TOP1: f64 = 0.965;
/// Every error, and the top-1 disagreement, may be at most this many times its noise floor.
pub const FLOOR_FACTOR: f64 = 1.5;
/// The mean log-likelihood may differ by at most this many standard errors of the floor's noise. A
/// correct engine exceeds 3 on 0.27% of sets if the noise is normal.
pub const LOGLIK_SES: f64 = 3.0;
/// The limit of a metric whose measured floor is zero: the repo's verify tolerance, relative error
/// 1/64 (design decision 10), since 1.5 times zero would fail any rounding at all.
pub const ZERO_FLOOR_LIMIT: f64 = 1.0 / 64.0;
/// The oracle bundle format this reads. Format 2 added `per_layer_rel_rms` to `floor.json`.
pub const ORACLE_FORMAT: &str = "sparkforge-oracle/2";
/// How far `floor.json` and the floor recomputed over every position may differ, relatively: the
/// two sum in different orders, so they agree to rounding, not bit for bit.
pub const FLOOR_MATCH: f64 = 1e-6;
/// The longest answer line read from a step engine. Activations for a large model are a few MB.
pub const ANSWER_LIMIT: u64 = 256 << 20;


/// `floor.json`: the reference's noise floor as the oracle recorded it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Floor {
    /// The largest element's error at each layer boundary, for information only.
    pub per_layer_error: Vec<f64>,
    /// The relative RMS error at each layer boundary: the per-layer metric the gate limits.
    pub per_layer_rel_rms: Vec<f64>,
    pub top1_agreement: f64,
    pub mean_abs_logprob_diff: f64,
    pub p99_abs_logprob_diff: f64,
    pub mean_loglik_diff: f64,
}

/// What one engine produced for one prompt, teacher-forced.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    /// The greedy token at every position (row t predicts token t + 1).
    pub top1: Vec<u32>,
    /// log P(token t + 1) at rows 0 to n-2; `None` where the engine's logits weren't finite.
    pub logprob: Vec<Option<f64>>,
    /// The positions `hidden` covers, ascending.
    pub positions: Vec<usize>,
    /// `hidden[i]` is boundary `hidden.i` at `positions`, row-major `[positions, width]`.
    pub hidden: Vec<Vec<f32>>,
    pub width: usize,
    /// Whether the logits at the last row were finite. No next token is scored there, so this is
    /// the only trace a non-finite logit at that row leaves when the top-1 is still right.
    pub final_logits_finite: bool,
}

/// One oracle file: the prompt and the reference engine's run over every position.
#[derive(Debug, Clone, PartialEq)]
pub struct Dump {
    pub input_ids: Vec<u32>,
    pub run: Run,
    /// The logits' vocabulary: an engine's top-1 token must be below it.
    pub vocab: usize,
    /// Whether every `hidden.<i>` tensor was stored as BF16, the only activation format the step
    /// pipe carries.
    pub hidden_bf16: bool,
}

/// One prompt's comparison, before pooling.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptResult {
    pub per_layer_error: Vec<f64>,
    /// Per layer boundary: (sum of squared differences, sum of squared reference values), which
    /// [`pool`] adds up over prompts into the relative RMS.
    pub per_layer_sums: Vec<(f64, f64)>,
    /// Positions the per-layer comparison covered.
    pub activation_positions: usize,
    pub top1_match: Vec<bool>,
    pub abs_logprob_diff: Vec<f64>,
    pub final_logits_finite: bool,
    pub loglik_ref: f64,
    pub loglik_other: f64,
}

/// The metrics pooled over a set of prompts.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Metrics {
    pub prompts: usize,
    /// Positions whose top-1 was compared.
    pub positions: usize,
    /// Positions whose activations were compared.
    pub activation_positions: usize,
    /// Next-token logprobs compared.
    pub logprob_samples: usize,
    /// Prompts whose last row had a non-finite logit.
    pub nonfinite_final_logits: usize,
    /// For information only; no limit applies.
    pub per_layer_error: Vec<f64>,
    pub per_layer_rel_rms: Vec<f64>,
    pub top1_agreement: f64,
    pub mean_abs_logprob_diff: f64,
    pub p99_abs_logprob_diff: f64,
    /// The root mean square of the logprob differences over every position.
    pub rms_logprob_diff: f64,
    pub mean_loglik_diff: f64,
    /// The standard error of `mean_loglik_diff` per unit of independent noise at each position:
    /// sqrt(sum over prompts of 1 / its logprobs) / prompts.
    pub loglik_spread: f64,
}

/// The gate's limits, from a floor.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Limits {
    pub min_top1: f64,
    pub per_layer_rel_rms: Vec<f64>,
    pub mean_abs_logprob_diff: f64,
    pub p99_abs_logprob_diff: f64,
    /// The floor's RMS logprob difference. The mean log-likelihood's limit follows from it and the
    /// judged set's prompt lengths ([`Limits::mean_loglik_diff`]).
    pub logprob_noise: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Check {
    pub name: String,
    pub value: f64,
    pub limit: f64,
    /// `true`: the value must be at least the limit; `false`: at most.
    pub at_least: bool,
    pub pass: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Verdict {
    pub pass: bool,
    pub checks: Vec<Check>,
}

/// Which checks apply: everything, or the output checks alone (for steps observed without
/// activations, such as the judge's timed steps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    Full,
    OutputOnly,
}

fn limit(floor: f64) -> f64 {
    if floor == 0.0 {
        ZERO_FLOOR_LIMIT
    } else {
        FLOOR_FACTOR * floor
    }
}

/// The lowest passing top-1 agreement for a floor whose two runs agree on this fraction. An agreement of
/// exactly the limit passes, so the limit sits 1e-12 low: more than its rounding error, and far less than
/// one more mismatch (1 / positions).
pub fn min_top1(floor_agreement: f64) -> f64 {
    MIN_TOP1.min(1.0 - FLOOR_FACTOR * (1.0 - floor_agreement) - 1e-12)
}

impl Limits {
    /// The limits a pooled comparison of the reference's two runs gives. Refuses a floor with a
    /// negative or non-finite figure, whose limit would pass or fail everything, and one whose two
    /// runs disagree on so much that an engine with no right token could pass.
    pub fn from_floor(f: &Metrics) -> Result<Self> {
        let named = [("mean_abs_logprob_diff", f.mean_abs_logprob_diff), ("p99_abs_logprob_diff", f.p99_abs_logprob_diff), ("rms_logprob_diff", f.rms_logprob_diff)];
        for (name, v) in named.iter().copied().chain(f.per_layer_rel_rms.iter().map(|&v| ("per_layer_rel_rms", v))) {
            ensure!(v.is_finite() && v >= 0.0, "the noise floor's {name} is {v}, so no limit can be taken from it");
        }
        ensure!((0.0..=1.0).contains(&f.top1_agreement) && min_top1(f.top1_agreement) > 0.0, "the noise floor's top1_agreement is {}, so no limit can be taken from it", f.top1_agreement);
        Ok(Self {
            min_top1: min_top1(f.top1_agreement),
            per_layer_rel_rms: f.per_layer_rel_rms.iter().map(|&v| limit(v)).collect(),
            mean_abs_logprob_diff: limit(f.mean_abs_logprob_diff),
            p99_abs_logprob_diff: limit(f.p99_abs_logprob_diff),
            logprob_noise: f.rms_logprob_diff,
        })
    }

    /// The largest passing mean log-likelihood difference on the set `m` was pooled from.
    pub fn mean_loglik_diff(&self, m: &Metrics) -> f64 {
        if self.logprob_noise == 0.0 {
            ZERO_FLOOR_LIMIT
        } else {
            LOGLIK_SES * self.logprob_noise * m.loglik_spread
        }
    }
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// The q-th percentile (0 to 100) with linear interpolation between closest ranks, numpy's default.
/// NaN sorts last, so a NaN in the top percent makes the result NaN.
pub fn percentile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let rank = q / 100.0 * (v.len() - 1) as f64;
    let (lo, hi) = (rank.floor() as usize, rank.ceil() as usize);
    let (a, b, t) = (v[lo], v[hi], rank - lo as f64);
    // numpy's `_lerp`: from the nearer end, so the result stays inside [a, b].
    if t >= 0.5 {
        b - (b - a) * (1.0 - t)
    } else {
        a + (b - a) * t
    }
}

/// `max` that keeps NaN once seen (`f64::max` returns the other operand).
fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// log softmax of one row of logits, in f64.
fn log_softmax_at(row: &[f64], token: usize) -> Option<f64> {
    if !row.iter().all(|x| x.is_finite()) {
        return None;
    }
    let max = row.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(x));
    let sum: f64 = row.iter().map(|&x| (x - max).exp()).sum();
    let lp = row[token] - max - sum.ln();
    lp.is_finite().then_some(lp)
}

/// The first index of the largest value, numpy's argmax.
fn argmax(row: &[f64]) -> u32 {
    let mut best = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    best as u32
}

/// One prompt: `other` against the reference `dump`. The per-layer metrics cover `other`'s
/// positions; the output metrics cover every row. Errors when the two runs don't describe the same
/// prompt and model shape.
pub fn compare(dump: &Dump, other: &Run) -> Result<PromptResult> {
    let r = &dump.run;
    let n = dump.input_ids.len();
    ensure!(other.top1.len() == n, "the engine gave {} top-1 tokens for a prompt of {n}", other.top1.len());
    ensure!(other.logprob.len() == n.saturating_sub(1), "the engine gave {} logprobs for a prompt of {n}", other.logprob.len());
    // A token outside the vocabulary is no prediction for this model: a protocol error, not a
    // disagreement the top-1 tolerance may absorb.
    if let Some((t, &tok)) = other.top1.iter().enumerate().find(|(_, &tok)| tok as usize >= dump.vocab) {
        bail!("the engine's top-1 token {tok} at position {t} is past the reference vocabulary of {}", dump.vocab);
    }
    let (mut per_layer_error, mut per_layer_sums) = (vec![], vec![]);
    if !other.hidden.is_empty() {
        ensure!(other.hidden.len() == r.hidden.len(), "the engine gave {} layer boundaries, the reference has {}", other.hidden.len(), r.hidden.len());
        ensure!(other.width == r.width, "the engine's activations are {} wide, the reference's {}", other.width, r.width);
        ensure!(other.positions.windows(2).all(|w| w[0] < w[1]) && other.positions.last().is_none_or(|&p| p < n), "activation positions {:?} are not ascending positions of the prompt", other.positions);
        let w = r.width;
        for (i, (o, rf)) in other.hidden.iter().zip(&r.hidden).enumerate() {
            ensure!(o.len() == other.positions.len() * w, "boundary hidden.{i} has {} values for {} positions of {w}", o.len(), other.positions.len());
            let (mut scale, mut diff, mut d2, mut r2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (k, &p) in other.positions.iter().enumerate() {
                for (a, b) in o[k * w..(k + 1) * w].iter().zip(&rf[p * w..(p + 1) * w]) {
                    let (a, b) = (f64::from(*a), f64::from(*b));
                    scale = scale.max(b.abs());
                    // NaN must not vanish into `max`: it makes the layer's error NaN, which fails.
                    diff = nan_max(diff, (a - b).abs());
                    d2 += (a - b) * (a - b);
                    r2 += b * b;
                }
            }
            per_layer_error.push(if scale > 0.0 { diff / scale } else { diff });
            per_layer_sums.push((d2, r2));
        }
    }
    let top1_match = other.top1.iter().zip(&r.top1).map(|(a, b)| a == b).collect();
    let ref_lp: Vec<f64> = r.logprob.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let other_lp: Vec<f64> = other.logprob.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let abs_logprob_diff = other_lp.iter().zip(&ref_lp).map(|(a, b)| (a - b).abs()).collect();
    let activation_positions = if other.hidden.is_empty() { 0 } else { other.positions.len() };
    Ok(PromptResult { per_layer_error, per_layer_sums, activation_positions, top1_match, abs_logprob_diff, final_logits_finite: other.final_logits_finite, loglik_ref: mean(&ref_lp), loglik_other: mean(&other_lp) })
}

/// Pools prompts as `floor.floor` does: each layer's relative RMS over every prompt's positions, the
/// worst prompt's largest-element error (information), top-1 agreement and logprob differences over
/// every position, and the difference of the mean log-likelihoods.
pub fn pool(results: &[PromptResult]) -> Result<Metrics> {
    ensure!(!results.is_empty(), "no prompts to pool");
    let layers = results[0].per_layer_error.len();
    ensure!(results.iter().all(|r| r.per_layer_error.len() == layers && r.per_layer_sums.len() == layers), "prompts were compared over different numbers of layer boundaries");
    // A NaN in one prompt stays NaN, so it can't hide behind another prompt's value.
    let worst = |f: &dyn Fn(&PromptResult) -> f64| results.iter().map(f).fold(0.0f64, nan_max);
    let per_layer_error = (0..layers).map(|i| worst(&|r| r.per_layer_error[i])).collect();
    // Summed in prompt order, as `floor.pooled_rel_rms` does; a NaN in any prompt stays NaN.
    let per_layer_rel_rms = (0..layers)
        .map(|i| {
            let (d2, r2) = results.iter().fold((0.0f64, 0.0f64), |(d, r), p| (d + p.per_layer_sums[i].0, r + p.per_layer_sums[i].1));
            if r2 > 0.0 { (d2 / r2).sqrt() } else { d2.sqrt() }
        })
        .collect();
    let matches: Vec<bool> = results.iter().flat_map(|r| r.top1_match.iter().copied()).collect();
    let diffs: Vec<f64> = results.iter().flat_map(|r| r.abs_logprob_diff.iter().copied()).collect();
    // A one-token prompt has no logprob: it adds nothing to the difference, so nothing to its spread.
    let spread = results.iter().filter(|r| !r.abs_logprob_diff.is_empty()).map(|r| 1.0 / r.abs_logprob_diff.len() as f64).sum::<f64>().sqrt() / results.len() as f64;
    let loglik = (mean(&results.iter().map(|r| r.loglik_other).collect::<Vec<_>>()) - mean(&results.iter().map(|r| r.loglik_ref).collect::<Vec<_>>())).abs();
    Ok(Metrics {
        prompts: results.len(),
        positions: matches.len(),
        activation_positions: results.iter().map(|r| r.activation_positions).sum(),
        logprob_samples: diffs.len(),
        nonfinite_final_logits: results.iter().filter(|r| !r.final_logits_finite).count(),
        per_layer_error,
        per_layer_rel_rms,
        top1_agreement: if matches.is_empty() { 1.0 } else { matches.iter().filter(|&&m| m).count() as f64 / matches.len() as f64 },
        mean_abs_logprob_diff: mean(&diffs),
        p99_abs_logprob_diff: percentile(&diffs, 99.0),
        rms_logprob_diff: mean(&diffs.iter().map(|d| d * d).collect::<Vec<_>>()).sqrt(),
        mean_loglik_diff: loglik,
        loglik_spread: spread,
    })
}

/// The floor these metrics describe, for comparison with `floor.json`.
pub fn as_floor(m: &Metrics) -> Floor {
    Floor {
        per_layer_error: m.per_layer_error.clone(),
        per_layer_rel_rms: m.per_layer_rel_rms.clone(),
        top1_agreement: m.top1_agreement,
        mean_abs_logprob_diff: m.mean_abs_logprob_diff,
        p99_abs_logprob_diff: m.p99_abs_logprob_diff,
        mean_loglik_diff: m.mean_loglik_diff,
    }
}

/// PASS or FAIL for each metric. A NaN value fails every check. A metric with no samples behind it
/// is an error, not a pass: a set of one-token prompts compares no logprobs and no activations.
pub fn judge(m: &Metrics, l: &Limits, scope: Scope) -> Result<Verdict> {
    ensure!(m.logprob_samples > 0, "no next-token logprobs were compared (every prompt is one token long), so the set can't be judged");
    if scope == Scope::Full {
        ensure!(m.activation_positions > 0, "no activations were compared (every prompt is one token long), so the set can't be judged");
    }
    let mut checks = vec![];
    let mut at_most = |name: String, value: f64, limit: f64| checks.push(Check { name, value, limit, at_least: false, pass: value <= limit });
    if scope == Scope::Full {
        ensure!(m.per_layer_rel_rms.len() == l.per_layer_rel_rms.len(), "{} layer boundaries were compared, the floor has {}", m.per_layer_rel_rms.len(), l.per_layer_rel_rms.len());
        ensure!(!m.per_layer_rel_rms.is_empty(), "no layer boundaries were compared");
        for (i, (&v, &lim)) in m.per_layer_rel_rms.iter().zip(&l.per_layer_rel_rms).enumerate() {
            at_most(format!("hidden.{i} relative RMS"), v, lim);
        }
    }
    at_most("mean abs logprob diff".into(), m.mean_abs_logprob_diff, l.mean_abs_logprob_diff);
    at_most("p99 abs logprob diff".into(), m.p99_abs_logprob_diff, l.p99_abs_logprob_diff);
    at_most("mean log-likelihood diff".into(), m.mean_loglik_diff, l.mean_loglik_diff(m));
    // No floor applies: an engine whose logits aren't finite is wrong however close its top-1 is.
    at_most("non-finite final logits".into(), m.nonfinite_final_logits as f64, 0.0);
    checks.insert(0, Check { name: "top-1 agreement".into(), value: m.top1_agreement, limit: l.min_top1, at_least: true, pass: m.top1_agreement >= l.min_top1 });
    Ok(Verdict { pass: checks.iter().all(|c| c.pass), checks })
}

// ---- oracle files ----

fn f32s(t: &crate::weights::TensorInfo, bytes: &[u8], path: &Path) -> Result<Vec<f32>> {
    let b = &bytes[t.start as usize..t.end as usize];
    Ok(match t.dtype.as_str() {
        "BF16" => b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect(),
        "F16" => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        d => bail!("{}: tensor {} is {d}; activations and logits must be BF16, F16 or F32", path.display(), t.name),
    })
}

fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, frac) = (u32::from(h >> 15), u32::from((h >> 10) & 0x1f), u32::from(h & 0x3ff));
    let bits = match (exp, frac) {
        (0, 0) => sign << 31,
        (0, f) => {
            // Subnormal: normalize.
            let shift = f.leading_zeros() - 21;
            (sign << 31) | ((127 - 15 + 1 - shift) << 23) | (((f << shift) & 0x3ff) << 13)
        }
        (0x1f, f) => (sign << 31) | (0xff << 23) | (f << 13),
        (e, f) => (sign << 31) | ((e + 127 - 15) << 23) | (f << 13),
    };
    f32::from_bits(bits)
}

impl Dump {
    /// Reads an oracle safetensors file already in memory.
    pub fn parse(path: &Path, bytes: &[u8]) -> Result<Self> {
        let index = crate::weights::index_bytes(path, bytes)?;
        let by: BTreeMap<&str, &crate::weights::TensorInfo> = index.iter().map(|t| (t.name.as_str(), t)).collect();
        let get = |name: &str| by.get(name).copied().with_context(|| format!("{}: no tensor {name}", path.display()));
        let ids = get("input_ids")?;
        ensure!(ids.shape.len() == 1, "{}: input_ids is {:?}, not one row of token ids", path.display(), ids.shape);
        let raw = &bytes[ids.start as usize..ids.end as usize];
        let input_ids: Vec<u32> = match ids.dtype.as_str() {
            "I64" => raw.chunks_exact(8).map(|c| u32::try_from(i64::from_le_bytes(c.try_into().unwrap())).ok()).collect::<Option<_>>(),
            "I32" => raw.chunks_exact(4).map(|c| u32::try_from(i32::from_le_bytes(c.try_into().unwrap())).ok()).collect::<Option<_>>(),
            d => bail!("{}: input_ids is {d}, not I64 or I32", path.display()),
        }
        .with_context(|| format!("{}: input_ids holds a negative or oversized token id", path.display()))?;
        let n = input_ids.len();
        ensure!(n > 0, "{}: an empty prompt", path.display());
        let lt = get("logits")?;
        ensure!(lt.shape.len() == 2 && lt.shape[0] == n && lt.shape[1] > 0, "{}: logits is {:?}, not [{n}, vocab]", path.display(), lt.shape);
        let vocab = lt.shape[1];
        let logits = f32s(lt, bytes, path)?;
        // Every row's argmax counts toward agreement, the last row's too, so a non-finite logit
        // anywhere leaves the reference undefined rather than a row to skip.
        if let Some(i) = logits.iter().position(|x| !x.is_finite()) {
            bail!("{}: logit {} at position {} is {}, so the reference is unusable", path.display(), i % vocab, i / vocab, logits[i]);
        }
        let (mut top1, mut logprob) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for t in 0..n {
            let row: Vec<f64> = logits[t * vocab..(t + 1) * vocab].iter().map(|&x| f64::from(x)).collect();
            top1.push(argmax(&row));
            if t + 1 < n {
                let next = input_ids[t + 1] as usize;
                ensure!(next < vocab, "{}: token {next} is past the logits' vocabulary of {vocab}", path.display());
                logprob.push(log_softmax_at(&row, next));
            }
        }
        let mut hidden = vec![];
        let mut width = 0;
        let mut hidden_bf16 = true;
        while let Some(t) = by.get(format!("hidden.{}", hidden.len()).as_str()) {
            ensure!(t.shape.len() == 2 && t.shape[0] == n && t.shape[1] > 0, "{}: {} is {:?}, not [{n}, width]", path.display(), t.name, t.shape);
            ensure!(hidden.is_empty() || t.shape[1] == width, "{}: {} is {} wide, hidden.0 {width}", path.display(), t.name, t.shape[1]);
            width = t.shape[1];
            hidden_bf16 &= t.dtype == "BF16";
            hidden.push(f32s(t, bytes, path)?);
        }
        ensure!(!hidden.is_empty(), "{}: no hidden.0", path.display());
        let extra: Vec<&str> = by.keys().filter(|k| k.starts_with("hidden.") && k[7..].parse::<usize>().is_ok_and(|i| i >= hidden.len())).copied().collect();
        ensure!(extra.is_empty(), "{}: layer boundaries {extra:?} follow a missing one", path.display());
        Ok(Self { input_ids, run: Run { top1, logprob, positions: (0..n).collect(), hidden, width, final_logits_finite: true }, vocab, hidden_bf16 })
    }

    /// This run as another engine's, keeping the activations at `positions` only.
    pub fn restricted(&self, positions: &[usize]) -> Run {
        let w = self.run.width;
        let hidden = self.run.hidden.iter().map(|h| positions.iter().flat_map(|&p| h[p * w..(p + 1) * w].iter().copied()).collect()).collect();
        Run { positions: positions.to_vec(), hidden, ..self.run.clone() }
    }
}

/// The positions the step pipe returns activations for: every decode, so 1 to n-1.
pub fn decode_positions(n: usize) -> Vec<usize> {
    (1..n).collect()
}

#[derive(Debug, Deserialize)]
struct FileRec {
    sha256: String,
    bytes: u64,
}

#[derive(Debug, Deserialize)]
struct Manifest {
    format: String,
    set: String,
    run: String,
    files: BTreeMap<String, FileRec>,
}

/// A published oracle bundle: `dir` with a manifest of format [`ORACLE_FORMAT`] for one prompt set.
pub struct Bundle {
    pub dir: PathBuf,
    pub set: String,
    pub run: String,
    files: BTreeMap<String, FileRec>,
}

/// Reads a regular file without following a symlink at its last component and without blocking on
/// a FIFO, at most `cap` bytes.
fn read_regular(path: &Path, cap: u64) -> Result<Vec<u8>> {
    use std::os::unix::fs::OpenOptionsExt;
    let f = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    let meta = f.metadata()?;
    ensure!(meta.is_file(), "{} is not a regular file", path.display());
    ensure!(meta.len() <= cap, "{} is {} bytes, more than the {cap} expected", path.display(), meta.len());
    let mut buf = Vec::with_capacity(meta.len() as usize);
    // `cap` comes from the manifest, so it may be u64::MAX: one more must not overflow.
    f.take(cap.saturating_add(1)).read_to_end(&mut buf)?;
    ensure!(buf.len() as u64 <= cap, "{} grew past {cap} bytes while it was read", path.display());
    Ok(buf)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

impl Bundle {
    /// Opens the bundle at `dir`, which must be a published one of `set` (`fixed` or `held_out`).
    pub fn open(dir: &Path, set: &str) -> Result<Self> {
        let m: Manifest = serde_json::from_slice(&read_regular(&dir.join("manifest.json"), 64 << 20)?)
            .with_context(|| format!("{}: manifest.json is not an oracle manifest", dir.display()))?;
        ensure!(m.format == ORACLE_FORMAT, "{}: oracle format {:?}, this gate reads {ORACLE_FORMAT:?}", dir.display(), m.format);
        ensure!(m.set == set, "{}: an oracle bundle of the {} set, not {set}", dir.display(), m.set);
        Ok(Self { dir: dir.to_path_buf(), set: m.set, run: m.run, files: m.files })
    }

    /// A file of the bundle, after its size and sha256 digest match the manifest.
    pub fn read(&self, rel: &str) -> Result<Vec<u8>> {
        use sha2::Digest;
        ensure!(Path::new(rel).components().all(|c| matches!(c, Component::Normal(_))), "{rel} is not a plain relative path");
        let rec = self.files.get(rel).with_context(|| format!("{}: the manifest lists no {rel}", self.dir.display()))?;
        let path = self.dir.join(rel);
        let bytes = read_regular(&path, rec.bytes)?;
        ensure!(bytes.len() as u64 == rec.bytes, "{} is {} bytes, the manifest says {}", path.display(), bytes.len(), rec.bytes);
        let got = hex(&sha2::Sha256::digest(&bytes));
        ensure!(got == rec.sha256, "{} has sha256 digest {got}, the manifest says {}", path.display(), rec.sha256);
        Ok(bytes)
    }

    pub fn prompts(&self) -> Result<Vec<Vec<u32>>> {
        let v: serde_json::Value = serde_json::from_slice(&self.read("prompts.json")?).context("prompts.json is not JSON")?;
        serde_json::from_value(v.get(&self.set).cloned().with_context(|| format!("prompts.json has no {} set", self.set))?)
            .with_context(|| format!("prompts.json's {} set is not lists of token ids", self.set))
    }

    /// The reference for prompt `n` of this bundle's set, checked against `prompts.json`'s ids.
    pub fn reference(&self, n: usize, ids: &[u32]) -> Result<Dump> {
        self.dump(&format!("reference/{}/{n}.safetensors", self.set), ids)
    }

    /// The fixed set's second reference run for prompt `n`, the one the floor compares.
    pub fn floor_run(&self, n: usize, ids: &[u32]) -> Result<Dump> {
        ensure!(self.set == "fixed", "the floor runs are in the fixed bundle");
        self.dump(&format!("floor/fixed/{n}.safetensors"), ids)
    }

    fn dump(&self, rel: &str, ids: &[u32]) -> Result<Dump> {
        let d = Dump::parse(&self.dir.join(rel), &self.read(rel)?)?;
        ensure!(d.input_ids == ids, "{}: input_ids differ from prompts.json", self.dir.join(rel).display());
        // The pipe returns bf16 activations, so a reference in another format would charge the
        // engine for rounding the reference never had. The oracle writes the model's dtype, bf16.
        ensure!(d.hidden_bf16, "{}: activations must be BF16, the format the step pipe returns", self.dir.join(rel).display());
        Ok(d)
    }

    pub fn floor(&self) -> Result<Floor> {
        ensure!(self.set == "fixed", "floor.json is in the fixed bundle");
        serde_json::from_slice(&self.read("floor.json")?).context("floor.json is not a noise floor")
    }
}

/// The floor over every position must reproduce `floor.json`, figure for figure.
pub fn check_floor(recorded: &Floor, recomputed: &Floor) -> Result<()> {
    // Both finite first: `inf <= inf` would otherwise accept a corrupt floor run.
    let close = |a: f64, b: f64| a.is_finite() && b.is_finite() && (a - b).abs() <= FLOOR_MATCH * a.abs().max(b.abs());
    ensure!(recorded.per_layer_error.len() == recomputed.per_layer_error.len() && recorded.per_layer_rel_rms.len() == recomputed.per_layer_rel_rms.len(),
        "floor.json has {} and {} layer boundaries, the floor runs {}", recorded.per_layer_error.len(), recorded.per_layer_rel_rms.len(), recomputed.per_layer_error.len());
    let per_layer = |name: &str, a: &[f64], b: &[f64]| -> Vec<(String, f64, f64)> { a.iter().zip(b).enumerate().map(|(i, (&a, &b))| (format!("{name}[{i}]"), a, b)).collect() };
    let mut pairs = per_layer("per_layer_error", &recorded.per_layer_error, &recomputed.per_layer_error);
    pairs.extend(per_layer("per_layer_rel_rms", &recorded.per_layer_rel_rms, &recomputed.per_layer_rel_rms));
    pairs.extend([
        ("top1_agreement".into(), recorded.top1_agreement, recomputed.top1_agreement),
        ("mean_abs_logprob_diff".into(), recorded.mean_abs_logprob_diff, recomputed.mean_abs_logprob_diff),
        ("p99_abs_logprob_diff".into(), recorded.p99_abs_logprob_diff, recomputed.p99_abs_logprob_diff),
        ("mean_loglik_diff".into(), recorded.mean_loglik_diff, recomputed.mean_loglik_diff),
    ]);
    let off: Vec<String> = pairs.iter().filter(|(_, a, b)| !close(*a, *b)).map(|(n, a, b)| format!("{n} {a} against {b}")).collect();
    ensure!(off.is_empty(), "floor.json doesn't match the floor recomputed from the oracle's two runs ({}), so the gate's metrics and the oracle's differ", off.join(", "));
    Ok(())
}

/// The limits for engines observed over the step pipe: the floor of the oracle's two runs over the
/// decode positions, after the same floor over every position has reproduced `floor.json`.
pub fn pipe_limits(fixed: &Bundle) -> Result<(Limits, Floor)> {
    let prompts = fixed.prompts()?;
    ensure!(!prompts.is_empty(), "the fixed set has no prompts");
    let (mut all, mut decode) = (vec![], vec![]);
    for (n, ids) in prompts.iter().enumerate() {
        let (r, o) = (fixed.reference(n, ids)?, fixed.floor_run(n, ids)?);
        all.push(compare(&r, &o.run)?);
        decode.push(compare(&r, &o.restricted(&decode_positions(ids.len())))?);
    }
    check_floor(&fixed.floor()?, &as_floor(&pool(&all)?))?;
    let floor = pool(&decode)?;
    Ok((Limits::from_floor(&floor)?, as_floor(&floor)))
}

// ---- driving an engine over the step pipe ----

/// Something that answers step-pipe request lines (`crate::serve`): a child process, or a
/// `Session` in the same process.
pub trait Transport {
    fn ask(&mut self, request: &str) -> Result<String>;
}

impl<E: StepEngine> Transport for Session<E> {
    fn ask(&mut self, request: &str) -> Result<String> {
        Ok(serde_json::to_string(&self.answer(request))?)
    }
}

/// A recorded transcript of an engine's answers, one line each, in request order: the gate's view of
/// an engine it doesn't run. Each line is read with a length cap, so memory stays at one answer.
pub struct Replay<R> {
    input: R,
    limit: u64,
    answered: usize,
}

impl<R: BufRead> Replay<R> {
    /// Answers from `input`, each at most `limit` bytes ([`ANSWER_LIMIT`] for real engines).
    pub fn new(input: R, limit: u64) -> Self {
        Self { input, limit, answered: 0 }
    }

    /// Errors unless nothing but whitespace follows the last answer used: a transcript with more
    /// answers than requests came from other requests or a misbehaving engine.
    pub fn finish(mut self) -> Result<()> {
        let mut rest = [0u8; 4096];
        loop {
            let n = self.input.read(&mut rest).context("reading the end of the transcript")?;
            if n == 0 {
                return Ok(());
            }
            ensure!(rest[..n].iter().all(|b| b.is_ascii_whitespace()), "the transcript has more than the {} answers the requests asked for", self.answered);
        }
    }
}

impl<R: BufRead> Transport for Replay<R> {
    fn ask(&mut self, _request: &str) -> Result<String> {
        let mut line = Vec::new();
        (&mut self.input).take(self.limit.saturating_add(1)).read_until(b'\n', &mut line).context("reading the transcript")?;
        ensure!(line.len() as u64 <= self.limit, "answer {} of the transcript is longer than {} bytes", self.answered + 1, self.limit);
        ensure!(!line.is_empty(), "the transcript ends after {} answers, before the requests do", self.answered);
        self.answered += 1;
        Ok(String::from_utf8(line).context("the transcript is not UTF-8")?.trim_end().to_string())
    }
}

/// Opens a transcript file as [`read_regular`] opens bundle files: not through a symlink at its last
/// component, never blocking on a FIFO, and only a regular file.
pub fn open_transcript(path: &Path) -> Result<Replay<BufReader<std::fs::File>>> {
    use std::os::unix::fs::OpenOptionsExt;
    let f = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    ensure!(f.metadata()?.is_file(), "{} is not a regular file", path.display());
    Ok(Replay::new(BufReader::new(f), ANSWER_LIMIT))
}

/// Standard base64 (with padding), as `serve::base64` writes it.
pub fn unbase64(s: &str) -> Result<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    }
    let b = s.as_bytes();
    ensure!(b.len() % 4 == 0, "base64 of length {} is not a multiple of 4", b.len());
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for (k, q) in b.chunks(4).enumerate() {
        let last = k + 1 == b.len() / 4;
        let pad = q.iter().rev().take_while(|&&c| c == b'=').count();
        ensure!(pad <= 2 && (pad == 0 || last), "misplaced base64 padding");
        let mut v = 0u32;
        for &c in &q[..4 - pad] {
            v = (v << 6) | val(c).context("a character outside base64")?;
        }
        v <<= 6 * pad as u32;
        let bytes = [(v >> 16) as u8, (v >> 8) as u8, v as u8];
        out.extend_from_slice(&bytes[..3 - pad]);
    }
    Ok(out)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireAnswer {
    id: Option<String>,
    position: Option<usize>,
    top1: Option<u32>,
    #[serde(default, deserialize_with = "present")]
    logprob: Option<Option<f64>>,
    activations: Option<WireActivations>,
    error: Option<String>,
}

/// Keeps a present `null` apart from an absent field.
fn present<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<Option<f64>>, D::Error> {
    Option::<f64>::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireActivations {
    dtype: String,
    hidden: Vec<String>,
}

/// One step answer, checked against the request it answers.
pub(crate) struct Step {
    /// Absent from a score answer.
    pub(crate) top1: Option<u32>,
    /// Absent from a prefill answer; `Some(None)` is the pipe's `null`, a logit that wasn't finite.
    pub(crate) logprob: Option<Option<f64>>,
    pub(crate) hidden: Option<Vec<Vec<f32>>>,
}

/// What a request is, which fixes what its answer must and must not hold.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A top-1 and nothing else.
    Prefill,
    /// A top-1 and the consumed token's logprob.
    Decode,
    /// A logprob and no top-1.
    Score,
}

fn step(t: &mut impl Transport, request: &str, id: &str, position: usize, kind: Kind, boundaries: usize, width: usize) -> Result<Step> {
    parse_step(&t.ask(request)?, request, id, position, kind, boundaries, width)
}

/// Reads the answer line `line` to `request` (named in errors only): a step answer of `kind` for
/// `position` that echoes `id`, with any activations shaped as the reference's. The onboarding
/// judge's timing reads its answers with this too, so there is one reading of the protocol.
pub(crate) fn parse_step(line: &str, request: &str, id: &str, position: usize, kind: Kind, boundaries: usize, width: usize) -> Result<Step> {
    // A derived struct also accepts its fields positionally from a JSON array, so only an object is
    // an answer (`serve::Request::parse` guards requests the same way). JSON text that starts with
    // a brace is an object or not JSON at all.
    ensure!(line.trim_start().starts_with('{'), "the engine's answer to {request} is not a JSON object");
    let a: WireAnswer = serde_json::from_str(line).with_context(|| format!("the engine's answer to {request} is not a step answer"))?;
    if let Some(e) = a.error {
        bail!("the engine refused {request}: {e}");
    }
    ensure!(a.id.as_deref() == Some(id), "the engine echoed id {:?} to {request}", a.id);
    ensure!(a.position == Some(position), "the engine answered position {:?} to {request}, expected {position}", a.position);
    ensure!(a.top1.is_some() == (kind != Kind::Score), "the engine's answer to {request} {}", if kind == Kind::Score { "has a top1, which a score answer does not" } else { "has no top1" });
    ensure!(a.logprob.is_some() == (kind != Kind::Prefill), "the engine's answer to {request} {}", if kind == Kind::Prefill { "has a logprob, which a prefill answer does not" } else { "has no logprob" });
    if let Some(Some(lp)) = a.logprob {
        ensure!(lp <= 0.0, "the engine's answer to {request} has logprob {lp}, above 0, which no probability has");
    }
    let hidden = match a.activations {
        None => None,
        Some(act) => {
            ensure!(act.dtype == "bf16", "activations in {}, expected bf16", act.dtype);
            ensure!(act.hidden.len() == boundaries, "{} activation vectors, the reference has {boundaries} layer boundaries", act.hidden.len());
            Some(
                act.hidden
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let raw = unbase64(s).with_context(|| format!("activation hidden.{i}"))?;
                        ensure!(raw.len() == width * 2, "activation hidden.{i} has {} bytes for a width of {width}", raw.len());
                        Ok(raw.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect())
                    })
                    .collect::<Result<_>>()?,
            )
        }
    };
    Ok(Step { top1: a.top1, logprob: a.logprob, hidden })
}

/// Drives an engine teacher-forced over `ids` with the lines of [`requests`]: a prefill of the first
/// token, a decode of each later one asking for activations, then a score of the [`probe`]. Row p's
/// top-1 comes from the answer to request p, and its logprob from the answer to request p + 1, the
/// first to hold the token at p + 1. `boundaries` and `width` are the reference's, so a
/// wrong-shaped answer is refused at once.
pub fn observe(t: &mut impl Transport, ids: &[u32], boundaries: usize, width: usize) -> Result<Run> {
    observe_over(t, ids, boundaries, width, requests_with(ids, |_| None)?)
}

/// [`observe`] with ids made from the caller's number for each request (`nonce(p)` for request p,
/// called once each, in order; see [`request_id_with`]): for a judge that sends ids an engine
/// can't guess, or that replays answers recorded under them.
pub fn observe_with(t: &mut impl Transport, ids: &[u32], boundaries: usize, width: usize, mut nonce: impl FnMut(usize) -> u64) -> Result<Run> {
    observe_over(t, ids, boundaries, width, requests_with(ids, |p| Some(nonce(p)))?)
}

fn observe_over(t: &mut impl Transport, ids: &[u32], boundaries: usize, width: usize, requests: Vec<(String, String)>) -> Result<Run> {
    let n = ids.len();
    let (mut top1, mut logprob) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let mut hidden: Vec<Vec<f32>> = vec![Vec::with_capacity(n.saturating_sub(1) * width); boundaries];
    let mut final_logits_finite = true;
    for (p, (id, request)) in requests.iter().enumerate() {
        let kind = if p == 0 { Kind::Prefill } else if p < n { Kind::Decode } else { Kind::Score };
        // A score predicts nothing new: its answer names the position the last decode predicted.
        let s = step(t, request, id, (p + 1).min(n), kind, boundaries, width)?;
        top1.extend(s.top1);
        match kind {
            Kind::Prefill => {}
            Kind::Decode => logprob.extend(s.logprob),
            // The finiteness probe: its value is not compared, but `null` means a logit wasn't finite.
            Kind::Score => final_logits_finite = matches!(s.logprob, Some(Some(_))),
        }
        match (kind, s.hidden) {
            (Kind::Decode, None) => bail!("the engine sent no activations for a decode that asked for them"),
            (Kind::Decode, Some(v)) => hidden.iter_mut().zip(v).for_each(|(h, v)| h.extend(v)),
            (_, None) => {}
            (Kind::Prefill, Some(_)) => bail!("the engine sent activations for a prefill"),
            (Kind::Score, Some(_)) => bail!("the engine sent activations for a score"),
        }
    }
    Ok(Run { top1, logprob, positions: decode_positions(n), hidden, width, final_logits_finite })
}

/// The token the score request that closes `ids` names: the prompt's first token. The last
/// position has no successor, so its logprob is a probe only: the pipe answers `null` when any
/// logit isn't finite, which is the one check the last row can get.
pub fn probe(ids: &[u32]) -> u32 {
    ids[0]
}

/// The id of request `p` of the stream for `ids`: 16 hex characters of a digest over `p` and the
/// tokens the engine has been sent once it has read that request, `ids[..=p]` (all of `ids` for the
/// closing score, whose token is the first). The stream is written before any engine runs, so its
/// ids can't be random. Made this way, an id holds nothing of the tokens still to come (two
/// prompts with a common start have the same requests, ids included, until the first token that
/// differs), and the ids an engine echoes name the tokens its answers are for.
pub fn request_id(ids: &[u32], p: usize) -> String {
    request_id_with(ids, p, None)
}

/// [`request_id`] with the caller's number in the digest. With a random `nonce` an engine can't
/// compute the id before it has read the request, and the id is still bound to the tokens sent: an
/// answer recorded for one prompt carries an id no other prompt's request has, under the same
/// numbers.
pub fn request_id_with(ids: &[u32], p: usize, nonce: Option<u64>) -> String {
    use sha2::Digest;
    let sent = &ids[..(p + 1).min(ids.len())];
    let mut h = sha2::Sha256::new();
    h.update(b"sparkforge step request\0");
    h.update((sent.len() as u64).to_le_bytes());
    sent.iter().for_each(|t| h.update(t.to_le_bytes()));
    h.update((p as u64).to_le_bytes());
    match nonce {
        None => h.update([0u8]),
        Some(n) => {
            h.update([1u8]);
            h.update(n.to_le_bytes());
        }
    }
    hex(&h.finalize()[..8])
}

/// The request lines that drive an engine teacher-forced over `ids`, the stream [`observe`] reads
/// answers to: a prefill of the first token, then a decode of each later one asking for
/// activations, then a score of the [`probe`]; `ids.len() + 1` lines. Each ends with its
/// [`request_id`], written by hand because the id must be the line's last field.
pub fn requests(ids: &[u32]) -> Result<Vec<String>> {
    Ok(requests_with(ids, |_| None)?.into_iter().map(|(_, line)| line).collect())
}

/// [`requests`] with each id made by [`request_id_with`] from the caller's number for that request
/// (`nonce(p)` for request p, called once each, in order): each id and its line.
pub fn requests_with(ids: &[u32], mut nonce: impl FnMut(usize) -> Option<u64>) -> Result<Vec<(String, String)>> {
    ensure!(!ids.is_empty(), "an empty prompt");
    (0..=ids.len())
        .map(|p| {
            let id = request_id_with(ids, p, nonce(p));
            let line = match p {
                0 => format!(r#"{{"prefill":[{}],"id":"{id}"}}"#, ids[0]),
                p if p < ids.len() => format!(r#"{{"decode":{},"activations":true,"id":"{id}"}}"#, ids[p]),
                _ => format!(r#"{{"score":{},"id":"{id}"}}"#, probe(ids)),
            };
            Ok((id, line))
        })
        .collect()
}

/// Writes every request line for the fixed bundle at `fixed` and then the held-out bundle, in the
/// order [`gate`] reads their answers, after [`grade`] has passed the reference's own run, so an
/// engine never runs against a bundle the gate would refuse.
pub fn write_requests(fixed: &Path, held_out: Option<&Path>, mut out: impl Write) -> Result<usize> {
    let (fixed, held_out) = open_pair(fixed, held_out)?;
    // The reference's own run, graded on the same path as an engine's answers: any bundle the gate
    // can't judge (a set it can't score, a layer count the limits don't have, a reference that is
    // missing, altered or not BF16) fails here, before an engine runs.
    let own = grade(&fixed, held_out.as_ref(), |_, r| Ok(r.restricted(&decode_positions(r.input_ids.len()))))?;
    ensure!(own.pass, "the oracle's reference fails its own gate, so no engine could pass it:\n{}", own.text());
    let mut lines = 0;
    for b in std::iter::once(&fixed).chain(held_out.as_ref()) {
        for ids in b.prompts()? {
            for r in requests(&ids)? {
                writeln!(out, "{r}")?;
                lines += 1;
            }
        }
    }
    out.flush()?;
    Ok(lines)
}

/// One set graded: every prompt's run from `answer` (given its tokens and its reference) compared with its reference, pooled, and judged against `limits`.
fn grade_set(set: &Bundle, limits: &Limits, answer: &mut impl FnMut(&[u32], &Dump) -> Result<Run>) -> Result<(Metrics, Verdict)> {
    let prompts = set.prompts()?;
    ensure!(!prompts.is_empty(), "the {} set has no prompts", set.set);
    let mut results = vec![];
    for (n, ids) in prompts.iter().enumerate() {
        let r = set.reference(n, ids)?;
        let o = answer(ids, &r).with_context(|| format!("{} prompt {n}", set.set))?;
        results.push(compare(&r, &o)?);
    }
    let m = pool(&results)?;
    let v = judge(&m, limits, Scope::Full).with_context(|| format!("the {} set", set.set))?;
    Ok((m, v))
}

/// The one path from bundles to a report: the limits from the fixed bundle's floor runs, then each
/// set graded with runs from `answer`, the fixed set first. [`gate`] answers from an engine;
/// [`write_requests`] answers from the reference itself.
pub fn grade(fixed: &Bundle, held_out: Option<&Bundle>, mut answer: impl FnMut(&[u32], &Dump) -> Result<Run>) -> Result<Report> {
    let recorded_floor = fixed.floor()?;
    let (limits, floor) = pipe_limits(fixed)?;
    let mut sets = vec![];
    for b in std::iter::once(fixed).chain(held_out) {
        let (metrics, verdict) = grade_set(b, &limits, &mut answer)?;
        sets.push(SetResult { set: b.set.clone(), metrics, verdict });
    }
    let pass = sets.iter().all(|s| s.verdict.pass);
    Ok(Report { oracle_run: fixed.run.clone(), recorded_floor, floor, limits, sets, pass })
}

fn open_pair(fixed: &Path, held_out: Option<&Path>) -> Result<(Bundle, Option<Bundle>)> {
    let fixed = Bundle::open(fixed, "fixed")?;
    let held_out = held_out.map(|d| Bundle::open(d, "held_out")).transpose()?;
    if let Some(h) = &held_out {
        check_pair(&fixed, h)?;
    }
    Ok((fixed, held_out))
}

/// Refuses a fixed and a held-out bundle from different oracle runs, as a killed publication leaves
/// them (`oracle.check_pair`), and a held-out prompt longer than every fixed one: the limits come from
/// the fixed set's noise floor, an engine's error grows with position, and the floor says nothing
/// about positions it never reached (`prompts.tokenize_sets` refuses the same when the oracle runs).
pub fn check_pair(fixed: &Bundle, held_out: &Bundle) -> Result<()> {
    ensure!(fixed.run == held_out.run, "{} (run {}) and {} (run {}) come from different oracle runs; rerun the oracle", fixed.dir.display(), fixed.run, held_out.dir.display(), held_out.run);
    let longest = fixed.prompts()?.iter().map(Vec::len).max().unwrap_or(0);
    for (n, p) in held_out.prompts()?.iter().enumerate() {
        ensure!(p.len() <= longest, "{}: held-out prompt {n} is {} tokens, longer than the longest fixed prompt ({longest}); the limits come from the fixed set's noise floor, which covers only the positions it reaches", held_out.dir.display(), p.len());
    }
    Ok(())
}

/// One prompt set's result.
#[derive(Debug, Serialize)]
pub struct SetResult {
    pub set: String,
    pub metrics: Metrics,
    pub verdict: Verdict,
}

/// The report `sparkforge gate` prints and writes.
#[derive(Debug, Serialize)]
pub struct Report {
    pub oracle_run: String,
    /// `floor.json` as the oracle recorded it, over every position.
    pub recorded_floor: Floor,
    /// The floor over the decode positions, which the limits come from.
    pub floor: Floor,
    pub limits: Limits,
    pub sets: Vec<SetResult>,
    /// Every set passed.
    pub pass: bool,
}

/// The gate over the fixed bundle at `fixed` and, when given, the held-out bundle at `held_out`,
/// for the engine behind `t`. Limits come from the fixed bundle's floor runs.
pub fn gate(t: &mut impl Transport, fixed: &Path, held_out: Option<&Path>) -> Result<Report> {
    let (fixed, held_out) = open_pair(fixed, held_out)?;
    grade(&fixed, held_out.as_ref(), |ids, r| observe(t, ids, r.run.hidden.len(), r.run.width))
}

/// Refuses a report path inside one of the oracle directories, so a report can never replace or
/// add to a bundle the manifest describes.
pub fn refuse_inside(dest: &Path, dirs: &[&Path]) -> Result<()> {
    let parent = match dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let Ok(parent) = parent.canonicalize() else { return Ok(()) };
    for d in dirs {
        let d = d.canonicalize().with_context(|| format!("reading {}", d.display()))?;
        ensure!(!parent.starts_with(&d), "--json {} is inside the oracle bundle {}; refusing to write there", dest.display(), d.display());
    }
    Ok(())
}

impl Report {
    pub fn text(&self) -> String {
        let mut s = format!("correctness gate, oracle run {}: {}\n", self.oracle_run, if self.pass { "PASS" } else { "FAIL" });
        for r in &self.sets {
            s += &format!(
                "{} set ({} prompts, {} positions): {}\n",
                r.set,
                r.metrics.prompts,
                r.metrics.positions,
                if r.verdict.pass { "PASS" } else { "FAIL" }
            );
            for c in &r.verdict.checks {
                let max = c.name.strip_prefix("hidden.").and_then(|r| r.split(' ').next()).and_then(|i| i.parse::<usize>().ok()).and_then(|i| r.metrics.per_layer_error.get(i));
                s += &format!(
                    "  {:<26} {:>12.6e} {} {:>12.6e}  {}{}\n",
                    c.name,
                    c.value,
                    if c.at_least { ">=" } else { "<=" },
                    c.limit,
                    if c.pass { "PASS" } else { "FAIL" },
                    max.map_or(String::new(), |m| format!("  (max error {m:.3e}, information only)"))
                );
            }
        }
        s
    }
}

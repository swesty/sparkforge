//! The judge's acceptance rule and its comparison with the speed bar (spec `model-onboarding`, "A
//! candidate is kept only if it is correct and no slower than the best", "No slower is measured
//! against the best kept engine" and "The bar and the candidate are timed on matching boundaries";
//! `tasks.md` 3.4). Arithmetic on measurements only: nothing here runs an engine or reads a clock.
//!
//! Times are end-to-end seconds for one timed sequence, from the prefill request to the last timed
//! reply, one per repeat; each engine's figure at a bench context is the median over its repeats.
//!
//! **Keeping.** [`decide`] keeps a candidate only when every correctness result passed and, at
//! every context, it is no slower than the best engine kept so far beyond the tolerance. "Best" is
//! tracked as a *relative time*: the first kept engine is 1 at every context, and each later
//! engine's figure is the incumbent's multiplied by the candidate-to-incumbent ratio of the medians
//! measured in one session (so a slow or fast day cancels out). Lower is faster. A candidate is
//! within the tolerance when
//!
//! ```text
//! relative(candidate) <= best * (1 + tolerance)
//! ```
//!
//! Measuring against the best and not against the incumbent is what stops tolerated slowdowns from
//! adding up: at 1%, 10.00 s then 10.09 s then 10.18 s keeps the second (0.9% over the best) and
//! discards the third (1.8% over it, though only 0.9% over its incumbent). With no incumbent the
//! first correct candidate is kept whatever its times.
//!
//! **The bar.** [`against_bar`] says whether a candidate meets the speed bar: vLLM's end-to-end
//! time at each context. The candidate's time carries one pipe round trip per request that vLLM's
//! doesn't, so the run's median null-responder round trip is allowed once per request:
//!
//! ```text
//! median(candidate) <= bar + round_trip * requests
//! ```
//!
//! A candidate at or under the bar itself meets it whatever the round trip. For one over the bar
//! the verdict rests on the allowance, and a null responder can't take longer per request than an
//! engine answering through the same pipe: round trips that add up to that candidate's whole time
//! or more are a calibration that says nothing, which is an `Err` (measure the round trip again),
//! never a verdict. So under one calibration a slower candidate never meets a bar a faster one
//! misses. Meeting the bar ends a run; it has no part in whether a candidate is kept.
//!
//! Both comparisons allow [`ROUNDING`] on top, so a candidate exactly at a limit isn't discarded
//! by the last bit of a product of ratios.
//!
//! Input that can't be judged (a time that isn't a positive finite number, contexts that differ
//! from the run's bench contexts or the bar's, a standing this tolerance couldn't have produced, a
//! tolerance outside [0, 1)) is an `Err`, never a decision.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

/// The relative slack both comparisons allow for floating-point rounding: a candidate is over a
/// limit only when it exceeds it by more than this fraction. It is 10 ns in a 10 s measurement, far
/// below what a timing can resolve.
pub const ROUNDING: f64 = 1e-9;

/// Whether `value` is at most `limit`, allowing [`ROUNDING`].
fn at_most(value: f64, limit: f64) -> bool {
    value <= limit * (1.0 + ROUNDING)
}

/// Whether a standing read back from a record could have been kept under `limit`: [`at_most`] with
/// the slack twice, since a figure kept exactly at its padded limit can come back from JSON one
/// unit in the last place higher.
fn was_at_most(value: f64, limit: f64) -> bool {
    at_most(value, limit * (1.0 + ROUNDING))
}

/// What the judge's checks found for a candidate. Each is `true` only when the check ran and
/// passed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Correctness {
    /// `verify` and the coverage guard, in the candidate container.
    pub verify: bool,
    /// The correctness gate against the oracle on the fixed prompts.
    pub fixed: bool,
    /// The correctness gate against the oracle on the held-out prompts.
    pub held_out: bool,
    /// The gate's top-1 and logprob limits on the timed steps.
    pub timed_steps: bool,
}

impl Correctness {
    /// The checks that didn't pass, by name.
    pub fn failed(&self) -> Vec<&'static str> {
        [("verify", self.verify), ("fixed prompts", self.fixed), ("held-out prompts", self.held_out), ("timed steps", self.timed_steps)]
            .into_iter()
            .filter_map(|(name, pass)| (!pass).then_some(name))
            .collect()
    }
}

/// One bench context's end-to-end times from one session, in seconds, one per repeat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextRuns {
    pub ctx: usize,
    pub candidate_s: Vec<f64>,
    /// Empty when there is no incumbent; otherwise as many as `candidate_s`.
    pub incumbent_s: Vec<f64>,
}

/// One context's relative times (the first kept engine is 1; lower is faster).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Relative {
    /// The incumbent's.
    pub incumbent: f64,
    /// The lowest any kept engine had, the incumbent included.
    pub best: f64,
}

/// Where a run stands: each bench context's relative times, or nothing before the first keep.
/// As JSON it is an object keyed by context. A figure read back can differ from the one written in
/// its last bit (`serde_json` parses floats that closely), far below any tolerance. A record that
/// names a context twice is refused, not read as its last entry.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(into = "BTreeMap<usize, Relative>")]
pub struct Standing {
    contexts: BTreeMap<usize, Relative>,
}

impl Standing {
    /// Before the first keep: no incumbent.
    pub fn none() -> Standing {
        Standing { contexts: BTreeMap::new() }
    }

    /// A standing read back from a record. Refuses figures no sequence of keeps produces under any
    /// tolerance: the first kept engine is 1 and the best only falls, so a best is never above 1;
    /// a kept engine is within the tolerance of the best, and a tolerance is below 1, so an
    /// incumbent is never beyond twice the best (allowing [`ROUNDING`], as the keep did).
    /// [`decide`] checks it against the run's own tolerance.
    pub fn from_contexts(contexts: BTreeMap<usize, Relative>) -> Result<Standing> {
        for (ctx, r) in &contexts {
            ensure!(positive(r.incumbent) && positive(r.best), "the standing at context {ctx} has relative times {} and {}, which aren't positive finite numbers", r.incumbent, r.best);
            ensure!(r.best <= r.incumbent, "the standing at context {ctx} has a best relative time {} above its incumbent's {}", r.best, r.incumbent);
            ensure!(r.best <= 1.0, "the standing at context {ctx} has a best relative time {}, above the first kept engine's 1", r.best);
            ensure!(was_at_most(r.incumbent, r.best * 2.0), "the standing at context {ctx} has an incumbent at {} of a best of {}, further behind than any tolerance keeps", r.incumbent, r.best);
        }
        Ok(Standing { contexts })
    }

    /// Whether an engine has been kept.
    pub fn has_incumbent(&self) -> bool {
        !self.contexts.is_empty()
    }

    pub fn contexts(&self) -> &BTreeMap<usize, Relative> {
        &self.contexts
    }
}

impl<'de> Deserialize<'de> for Standing {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Standing, D::Error> {
        struct Contexts;
        impl<'de> serde::de::Visitor<'de> for Contexts {
            type Value = Standing;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an object of relative times keyed by context")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> std::result::Result<Standing, A::Error> {
                use serde::de::Error;
                let mut contexts = BTreeMap::new();
                while let Some((ctx, relative)) = map.next_entry::<usize, Relative>()? {
                    if contexts.insert(ctx, relative).is_some() {
                        return Err(A::Error::custom(format!("the standing names context {ctx} twice")));
                    }
                }
                Standing::from_contexts(contexts).map_err(A::Error::custom)
            }
        }
        deserializer.deserialize_map(Contexts)
    }
}

impl From<Standing> for BTreeMap<usize, Relative> {
    fn from(s: Standing) -> Self {
        s.contexts
    }
}

/// One context's part of a [`Decision`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ContextVerdict {
    pub ctx: usize,
    /// The candidate's median end-to-end time.
    pub candidate_s: f64,
    /// The incumbent's, from the same session; `None` with no incumbent.
    pub incumbent_s: Option<f64>,
    /// `candidate_s / incumbent_s`.
    pub ratio: Option<f64>,
    /// The candidate's relative time: 1 with no incumbent, else the incumbent's times `ratio`.
    pub relative: f64,
    /// The best relative time before this candidate; `None` with no incumbent.
    pub best: Option<f64>,
    /// `relative / best - 1`: how much slower than the best, as a fraction (negative when faster).
    pub slower_than_best: Option<f64>,
    /// Whether the candidate is no slower than the best beyond the tolerance here. `true` with no
    /// incumbent.
    pub within_tolerance: bool,
}

/// What [`decide`] decided, with the figures behind it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Decision {
    pub keep: bool,
    /// The correctness checks that didn't pass. Any entry discards.
    pub failed_checks: Vec<String>,
    /// The contexts where the candidate is slower than the best beyond the tolerance. Any entry
    /// discards.
    pub too_slow_at: Vec<usize>,
    pub tolerance: f64,
    pub contexts: Vec<ContextVerdict>,
    /// The run's standing with this candidate as the incumbent; `Some` exactly when `keep`.
    pub standing: Option<Standing>,
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// The median of `values`: the middle one, or the mean of the middle two. `values` is not empty.
pub(crate) fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    if v.len() % 2 == 1 {
        v[mid]
    } else {
        v[mid - 1] / 2.0 + v[mid] / 2.0
    }
}

/// The median of one engine's times at one context, after checking each is a time.
fn median_time(times: &[f64], whose: &str, ctx: usize) -> Result<f64> {
    ensure!(!times.is_empty(), "{whose} has no time at context {ctx}");
    for t in times {
        ensure!(positive(*t), "{whose} has the time {t} s at context {ctx}, which isn't a positive finite number");
    }
    Ok(median(times))
}

/// Refuses a list that names a context twice, and returns the contexts it names.
fn contexts_of(runs: &[ContextRuns]) -> Result<BTreeSet<usize>> {
    let mut seen = BTreeSet::new();
    for r in runs {
        ensure!(seen.insert(r.ctx), "context {} is timed twice", r.ctx);
    }
    Ok(seen)
}

/// Decides whether a candidate is kept. `standing` is the run's before this candidate, `bench`
/// the run's bench contexts (from its configuration, not from what was timed), `runs` the
/// session's times at each of them (the incumbent's alongside the candidate's when there is an
/// incumbent), `tolerance` the fraction a candidate may be slower than the best and still be kept.
///
/// `runs` may be empty only for a candidate whose timed steps didn't pass, since one that failed
/// an earlier check is never timed. Every time given is checked whatever the outcome.
pub fn decide(standing: &Standing, bench: &BTreeSet<usize>, correct: Correctness, runs: &[ContextRuns], tolerance: f64) -> Result<Decision> {
    ensure!(tolerance.is_finite() && (0.0..1.0).contains(&tolerance), "the tolerance {tolerance} is not a fraction from 0 up to 1");
    ensure!(!bench.is_empty(), "the run has no bench context");
    if standing.has_incumbent() {
        let known: BTreeSet<usize> = standing.contexts.keys().copied().collect();
        ensure!(&known == bench, "the standing's contexts {known:?} are not the run's bench contexts {bench:?}");
        for (ctx, r) in &standing.contexts {
            ensure!(
                was_at_most(r.incumbent, r.best * (1.0 + tolerance)),
                "the standing at context {ctx} has an incumbent at {} of a best of {}, which a tolerance of {tolerance} never keeps",
                r.incumbent,
                r.best
            );
        }
    }
    let timed = contexts_of(runs)?;
    ensure!(!(runs.is_empty() && correct.timed_steps), "the timed steps are marked as passed, but no context was timed");
    ensure!(runs.is_empty() || &timed == bench, "the contexts timed {timed:?} are not the run's bench contexts {bench:?}");
    let mut contexts = Vec::with_capacity(runs.len());
    for r in runs {
        let candidate_s = median_time(&r.candidate_s, "the candidate", r.ctx)?;
        let verdict = match standing.contexts.get(&r.ctx) {
            None => {
                ensure!(r.incumbent_s.is_empty(), "context {} has incumbent times, but the run has no incumbent", r.ctx);
                ContextVerdict { ctx: r.ctx, candidate_s, incumbent_s: None, ratio: None, relative: 1.0, best: None, slower_than_best: None, within_tolerance: true }
            }
            Some(at) => {
                let incumbent_s = median_time(&r.incumbent_s, "the incumbent", r.ctx)?;
                ensure!(
                    r.incumbent_s.len() == r.candidate_s.len(),
                    "context {} has {} candidate time(s) and {} incumbent time(s); each engine runs each timed sequence once",
                    r.ctx,
                    r.candidate_s.len(),
                    r.incumbent_s.len()
                );
                let ratio = candidate_s / incumbent_s;
                let relative = at.incumbent * ratio;
                ensure!(positive(ratio) && positive(relative), "the candidate's relative time at context {} is {relative}, which isn't a positive finite number", r.ctx);
                ContextVerdict {
                    ctx: r.ctx,
                    candidate_s,
                    incumbent_s: Some(incumbent_s),
                    ratio: Some(ratio),
                    relative,
                    best: Some(at.best),
                    slower_than_best: Some(relative / at.best - 1.0),
                    within_tolerance: at_most(relative, at.best * (1.0 + tolerance)),
                }
            }
        };
        contexts.push(verdict);
    }
    contexts.sort_by_key(|c| c.ctx);
    let failed_checks: Vec<String> = correct.failed().into_iter().map(String::from).collect();
    let too_slow_at: Vec<usize> = contexts.iter().filter(|c| !c.within_tolerance).map(|c| c.ctx).collect();
    let keep = failed_checks.is_empty() && too_slow_at.is_empty();
    let standing = keep.then(|| Standing {
        contexts: contexts.iter().map(|c| (c.ctx, Relative { incumbent: c.relative, best: c.best.map_or(c.relative, |b| b.min(c.relative)) })).collect(),
    });
    Ok(Decision { keep, failed_checks, too_slow_at, tolerance, contexts, standing })
}

/// One context's part of a [`BarVerdict`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BarContext {
    pub ctx: usize,
    /// The candidate's median end-to-end time, as measured.
    pub candidate_s: f64,
    /// The bar's end-to-end time.
    pub bar_s: f64,
    /// `bar_s` plus one round trip per request: the most the candidate may take. Capped at the
    /// largest finite number.
    pub allowed_s: f64,
    /// `candidate_s` less one round trip per request, for the report. `None` when the round trips
    /// add up to the whole measurement or more, which only a candidate at or under the bar itself
    /// can have (for a slower one that calibration is an error).
    pub adjusted_s: Option<f64>,
    pub meets: bool,
}

/// Whether a candidate meets the speed bar.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BarVerdict {
    /// At every context.
    pub meets: bool,
    /// The run's median null-responder round trip, in seconds.
    pub round_trip_s: f64,
    /// Requests per timed sequence: the prefill and each timed step.
    pub requests: usize,
    pub contexts: Vec<BarContext>,
}

/// Compares a candidate's times with the speed bar. `bar_s` is the bar's end-to-end time at each
/// bench context, `round_trip_s` the run's median null-responder round trip and `requests` how
/// many requests one timed sequence makes. Only `candidate_s` of each entry of `runs` is read.
pub fn against_bar(runs: &[ContextRuns], bar_s: &BTreeMap<usize, f64>, round_trip_s: f64, requests: usize) -> Result<BarVerdict> {
    ensure!(round_trip_s.is_finite() && round_trip_s >= 0.0, "the null round trip {round_trip_s} s isn't a time");
    ensure!(requests >= 1, "a timed sequence makes at least one request");
    ensure!(!bar_s.is_empty(), "the speed bar has no context");
    let timed = contexts_of(runs)?;
    let wanted: BTreeSet<usize> = bar_s.keys().copied().collect();
    ensure!(timed == wanted, "the contexts timed {timed:?} are not the speed bar's contexts {wanted:?}");
    // Capped at the largest finite number here and in `allowed_s`: finite inputs can't leave an
    // infinity in a verdict, which would not survive being written as JSON.
    let pipe_s = (round_trip_s * requests as f64).min(f64::MAX);
    let mut contexts = Vec::with_capacity(runs.len());
    for r in runs {
        let candidate_s = median_time(&r.candidate_s, "the candidate", r.ctx)?;
        let bar = *bar_s.get(&r.ctx).context("a timed context the bar lacks")?;
        ensure!(positive(bar), "the speed bar at context {} is {bar} s, which isn't a positive finite number", r.ctx);
        let adjusted_s = (pipe_s < candidate_s).then(|| candidate_s - pipe_s);
        let allowed_s = (bar + pipe_s).min(f64::MAX);
        // Under the bar itself the candidate meets it and the round trip decides nothing.
        let meets = at_most(candidate_s, bar) || {
            ensure!(
                adjusted_s.is_some(),
                "the null round trip of {round_trip_s} s over {requests} requests is {pipe_s} s, the candidate's whole {candidate_s} s at context {} or more, so it can't be the pipe's share of a time over the bar of {bar} s; measure the round trip again",
                r.ctx
            );
            at_most(candidate_s, allowed_s)
        };
        contexts.push(BarContext { ctx: r.ctx, candidate_s, bar_s: bar, allowed_s, adjusted_s, meets });
    }
    contexts.sort_by_key(|c| c.ctx);
    Ok(BarVerdict { meets: contexts.iter().all(|c| c.meets), round_trip_s, requests, contexts })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_median_is_the_middle_time_or_the_mean_of_the_middle_two() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(median(&[7.0]), 7.0);
        // one slow repeat doesn't move it
        assert_eq!(median(&[10.0, 10.1, 99.0]), 10.1);
    }
}

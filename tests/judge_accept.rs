//! The judge's acceptance rule and speed bar comparison (`tasks.md` 3.4; spec `model-onboarding`,
//! "A candidate is kept only if it is correct and no slower than the best", "No slower is measured
//! against the best kept engine", "The bar and the candidate are timed on matching boundaries").
//! Host tests on plain numbers: no engine, no clock, no GPU.
use std::collections::{BTreeMap, BTreeSet};

use sparkforge::judge::accept::{against_bar, ContextRuns, Correctness, Decision, Relative, Standing, ROUNDING};

/// `accept::decide` for a run whose bench contexts are the standing's, or with no incumbent the
/// ones timed.
fn decide(standing: &Standing, correct: Correctness, runs: &[ContextRuns], tolerance: f64) -> anyhow::Result<Decision> {
    let bench: BTreeSet<usize> = if standing.has_incumbent() { standing.contexts().keys().copied().collect() } else { runs.iter().map(|r| r.ctx).collect() };
    sparkforge::judge::accept::decide(standing, &bench, correct, runs, tolerance)
}

fn bench(contexts: &[usize]) -> BTreeSet<usize> {
    contexts.iter().copied().collect()
}

const CORRECT: Correctness = Correctness { verify: true, fixed: true, held_out: true, timed_steps: true };
const TOLERANCE: f64 = 0.01;

/// One context, every repeat taking the same time.
fn runs(ctx: usize, candidate: f64, incumbent: Option<f64>) -> ContextRuns {
    ContextRuns { ctx, candidate_s: vec![candidate; 3], incumbent_s: incumbent.map_or(vec![], |t| vec![t; 3]) }
}

fn first(times: &[(usize, f64)]) -> Standing {
    let all: Vec<ContextRuns> = times.iter().map(|(ctx, t)| runs(*ctx, *t, None)).collect();
    let d = decide(&Standing::none(), CORRECT, &all, TOLERANCE).unwrap();
    assert!(d.keep);
    d.standing.unwrap()
}

fn kept(d: Decision) -> Standing {
    assert!(d.keep, "{d:?}");
    d.standing.unwrap()
}

fn error(r: anyhow::Result<impl std::fmt::Debug>) -> String {
    format!("{:#}", r.unwrap_err())
}

#[test]
fn a_correct_candidate_3_percent_slower_at_one_context_is_discarded() {
    let standing = first(&[(4096, 10.0), (32768, 20.0)]);
    // 3% slower at 4K, faster at 32K
    let d = decide(&standing, CORRECT, &[runs(4096, 10.3, Some(10.0)), runs(32768, 19.0, Some(20.0))], TOLERANCE).unwrap();
    assert!(!d.keep);
    assert_eq!(d.too_slow_at, vec![4096]);
    assert!(d.failed_checks.is_empty());
    assert_eq!(d.standing, None);
    let at = &d.contexts[0];
    assert_eq!((at.ctx, at.within_tolerance), (4096, false));
    assert!((at.slower_than_best.unwrap() - 0.03).abs() < 1e-12, "{at:?}");
    assert!(d.contexts[1].within_tolerance);
}

#[test]
fn tolerated_slowdowns_dont_add_up() {
    // 10.00 s, then 10.09 s, then 10.18 s at 4K; the other context never changes.
    let standing = first(&[(4096, 10.00), (32768, 20.0)]);
    let second = decide(&standing, CORRECT, &[runs(4096, 10.09, Some(10.00)), runs(32768, 20.0, Some(20.0))], TOLERANCE).unwrap();
    assert!(second.keep, "0.9% slower than the best is within 1%: {second:?}");
    let standing = kept(second);
    let at = standing.contexts()[&4096];
    assert!((at.incumbent - 1.009).abs() < 1e-12 && at.best == 1.0, "{at:?}");
    // 10.18 s is 0.9% slower than its incumbent and 1.8% slower than the best
    let third = decide(&standing, CORRECT, &[runs(4096, 10.18, Some(10.09)), runs(32768, 20.0, Some(20.0))], TOLERANCE).unwrap();
    assert!(!third.keep);
    assert_eq!(third.too_slow_at, vec![4096]);
    let c = &third.contexts[0];
    assert!((c.ratio.unwrap() - 10.18 / 10.09).abs() < 1e-12);
    assert!((c.slower_than_best.unwrap() - 0.018).abs() < 1e-12, "{c:?}");
    // The same engine on a day when everything runs 5% slower is judged the same: only the ratio
    // within the session counts.
    let slow_day = decide(&standing, CORRECT, &[runs(4096, 10.18 * 1.05, Some(10.09 * 1.05)), runs(32768, 21.0, Some(21.0))], TOLERANCE).unwrap();
    assert!(!slow_day.keep);
    // and a candidate as fast as the incumbent is kept, without moving the best
    let same = kept(decide(&standing, CORRECT, &[runs(4096, 10.09, Some(10.09)), runs(32768, 20.0, Some(20.0))], TOLERANCE).unwrap());
    assert_eq!(same, standing);
}

#[test]
fn a_faster_candidate_becomes_the_best_and_later_ones_are_measured_against_it() {
    let standing = first(&[(4096, 10.0)]);
    let standing = kept(decide(&standing, CORRECT, &[runs(4096, 8.0, Some(10.0))], TOLERANCE).unwrap());
    assert_eq!(standing.contexts()[&4096], Relative { incumbent: 0.8, best: 0.8 });
    // 0.5% slower than the new best: kept, and the best stays
    let standing = kept(decide(&standing, CORRECT, &[runs(4096, 8.04, Some(8.0))], TOLERANCE).unwrap());
    let at = standing.contexts()[&4096];
    assert!(at.best == 0.8 && (at.incumbent - 0.804).abs() < 1e-12, "{at:?}");
    // another 0.8% on top is 1.3% over the best
    assert!(!decide(&standing, CORRECT, &[runs(4096, 8.04 * 1.008, Some(8.04))], TOLERANCE).unwrap().keep);
}

#[test]
fn a_faster_candidate_that_failed_a_check_is_discarded() {
    let standing = first(&[(4096, 10.0)]);
    let fast = [runs(4096, 5.0, Some(10.0))];
    for (wrong, name) in [
        (Correctness { held_out: false, ..CORRECT }, "held-out prompts"),
        (Correctness { verify: false, ..CORRECT }, "verify"),
        (Correctness { fixed: false, ..CORRECT }, "fixed prompts"),
        (Correctness { timed_steps: false, ..CORRECT }, "timed steps"),
    ] {
        let d = decide(&standing, wrong, &fast, TOLERANCE).unwrap();
        assert!(!d.keep, "{name}");
        assert_eq!(d.failed_checks, vec![name.to_string()]);
        assert!(d.too_slow_at.is_empty() && d.standing.is_none());
    }
    // a candidate that failed before it was timed has no times
    let untimed = decide(&standing, Correctness { verify: false, timed_steps: false, ..CORRECT }, &[], TOLERANCE).unwrap();
    assert!(!untimed.keep && untimed.contexts.is_empty());
    // the first engine must be correct too
    assert!(!decide(&Standing::none(), Correctness { held_out: false, ..CORRECT }, &[runs(4096, 1.0, None)], TOLERANCE).unwrap().keep);
}

#[test]
fn the_first_correct_candidate_is_kept_whatever_its_times() {
    for t in [0.001, 10.0, 1.0e6] {
        let d = decide(&Standing::none(), CORRECT, &[runs(32768, t * 2.0, None), runs(4096, t, None)], TOLERANCE).unwrap();
        assert!(d.keep);
        let standing = d.standing.unwrap();
        assert!(standing.has_incumbent());
        assert_eq!(standing.contexts().keys().copied().collect::<Vec<_>>(), vec![4096, 32768]);
        assert!(standing.contexts().values().all(|r| *r == Relative { incumbent: 1.0, best: 1.0 }));
        assert_eq!(d.contexts.iter().map(|c| c.ctx).collect::<Vec<_>>(), vec![4096, 32768]);
    }
}

#[test]
fn each_engines_figure_is_the_median_of_its_repeats() {
    let standing = first(&[(4096, 10.0)]);
    // One repeat of the candidate hit a hiccup. Its median equals the incumbent's.
    let r = ContextRuns { ctx: 4096, candidate_s: vec![10.0, 30.0, 10.0], incumbent_s: vec![10.0, 10.0, 10.0] };
    let d = decide(&standing, CORRECT, &[r], TOLERANCE).unwrap();
    assert!(d.keep);
    assert_eq!((d.contexts[0].candidate_s, d.contexts[0].incumbent_s), (10.0, Some(10.0)));
    // Two repeats slow: the median is slow.
    let r = ContextRuns { ctx: 4096, candidate_s: vec![10.5, 10.5, 10.0], incumbent_s: vec![10.0, 10.0, 10.0] };
    assert!(!decide(&standing, CORRECT, &[r], TOLERANCE).unwrap().keep);
}

#[test]
fn input_that_cant_be_judged_is_an_error() {
    let standing = first(&[(4096, 10.0), (32768, 20.0)]);
    let both = |c4: f64, i4: f64| vec![runs(4096, c4, Some(i4)), runs(32768, 20.0, Some(20.0))];
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(error(decide(&standing, CORRECT, &both(bad, 10.0), TOLERANCE)).contains("the candidate has the time"), "{bad}");
        assert!(error(decide(&standing, CORRECT, &both(10.0, bad), TOLERANCE)).contains("the incumbent has the time"), "{bad}");
        // a failed candidate's times are checked too
        assert!(decide(&standing, Correctness { fixed: false, ..CORRECT }, &both(bad, 10.0), TOLERANCE).is_err(), "{bad}");
    }
    for bad in [-0.01, 1.0, 2.0, f64::NAN, f64::INFINITY] {
        assert!(error(decide(&standing, CORRECT, &both(10.0, 10.0), bad)).contains("tolerance"), "{bad}");
    }
    // a missing context, an extra one, one named twice
    assert!(error(decide(&standing, CORRECT, &[runs(4096, 10.0, Some(10.0))], TOLERANCE)).contains("are not the run's bench contexts"));
    let extra = [runs(4096, 10.0, Some(10.0)), runs(32768, 20.0, Some(20.0)), runs(65536, 40.0, Some(40.0))];
    assert!(error(decide(&standing, CORRECT, &extra, TOLERANCE)).contains("are not the run's bench contexts"));
    let twice = [runs(4096, 10.0, Some(10.0)), runs(4096, 9.0, Some(10.0)), runs(32768, 20.0, Some(20.0))];
    assert!(error(decide(&standing, CORRECT, &twice, TOLERANCE)).contains("timed twice"));
    // no repeats, or a different number for each engine
    let none = [ContextRuns { ctx: 4096, candidate_s: vec![], incumbent_s: vec![10.0] }, runs(32768, 20.0, Some(20.0))];
    assert!(error(decide(&standing, CORRECT, &none, TOLERANCE)).contains("has no time"));
    let uneven = [ContextRuns { ctx: 4096, candidate_s: vec![10.0, 10.0], incumbent_s: vec![10.0] }, runs(32768, 20.0, Some(20.0))];
    assert!(error(decide(&standing, CORRECT, &uneven, TOLERANCE)).contains("each engine runs each timed sequence once"));
    let no_incumbent = [ContextRuns { ctx: 4096, candidate_s: vec![10.0], incumbent_s: vec![] }, runs(32768, 20.0, Some(20.0))];
    assert!(error(decide(&standing, CORRECT, &no_incumbent, TOLERANCE)).contains("the incumbent has no time"));
    // incumbent times with no incumbent, and a pass on timed steps that were never timed
    assert!(error(decide(&Standing::none(), CORRECT, &[runs(4096, 10.0, Some(10.0))], TOLERANCE)).contains("the run has no incumbent"));
    assert!(error(decide(&standing, CORRECT, &[], TOLERANCE)).contains("no context was timed"));
    assert!(error(sparkforge::judge::accept::decide(&Standing::none(), &bench(&[4096]), CORRECT, &[], TOLERANCE)).contains("no context was timed"));
    assert!(error(sparkforge::judge::accept::decide(&Standing::none(), &bench(&[]), CORRECT, &[runs(4096, 10.0, None)], TOLERANCE)).contains("no bench context"));
}

#[test]
fn a_standing_round_trips_through_json_and_a_bad_one_is_refused() {
    let standing = kept(decide(&first(&[(4096, 10.0), (32768, 20.0)]), CORRECT, &[runs(4096, 9.0, Some(10.0)), runs(32768, 20.1, Some(20.0))], TOLERANCE).unwrap());
    let text = serde_json::to_string(&standing).unwrap();
    // serde_json reads a float to within one unit in the last place, not always to the bit
    let back = serde_json::from_str::<Standing>(&text).unwrap();
    assert_eq!(back.contexts().keys().collect::<Vec<_>>(), standing.contexts().keys().collect::<Vec<_>>());
    for (ctx, r) in standing.contexts() {
        let b = back.contexts()[ctx];
        assert!((b.incumbent - r.incumbent).abs() <= 2.0 * f64::EPSILON && (b.best - r.best).abs() <= 2.0 * f64::EPSILON, "{ctx}: {b:?} {r:?}");
    }
    assert_eq!(serde_json::from_str::<Standing>("{}").unwrap(), Standing::none());
    for bad in [
        r#"{"4096": {"incumbent": 0.9, "best": 1.0}}"#,  // a best no keep produced
        r#"{"4096": {"incumbent": 1.0, "best": 0.25}}"#, // further behind the best than any tolerance keeps
        r#"{"4096": {"incumbent": 2.1, "best": 1.0}}"#,
        r#"{"4096": {"incumbent": 0.0, "best": 0.0}}"#,
        r#"{"4096": {"incumbent": -1.0, "best": -2.0}}"#,
        r#"{"4096": {"incumbent": 1.0}}"#,
        r#"{"4096": {"incumbent": 1.0, "best": 1.0, "extra": 1}}"#,
    ] {
        assert!(serde_json::from_str::<Standing>(bad).is_err(), "{bad}");
    }
    assert!(Standing::from_contexts(BTreeMap::from([(4096, Relative { incumbent: f64::NAN, best: 1.0 })])).is_err());
    // a decision serializes with its figures
    let d = decide(&standing, CORRECT, &[runs(4096, 9.5, Some(9.0)), runs(32768, 20.1, Some(20.1))], TOLERANCE).unwrap();
    let v = serde_json::to_value(&d).unwrap();
    assert_eq!(v["keep"], false);
    assert_eq!(v["too_slow_at"], serde_json::json!([4096]));
    assert_eq!(v["standing"], serde_json::Value::Null);
}

/// "Equal work meets the bar": a control taking exactly the bar's time plus one round trip per
/// request meets it; one taking 5% longer misses it.
#[test]
fn equal_work_meets_the_bar_and_5_percent_longer_misses_it() {
    let bar = BTreeMap::from([(4096, 10.9), (32768, 22.42)]);
    let (round_trip, requests) = (0.000_137, 257); // a prefill and 256 timed steps
    let control = |scale: f64| -> Vec<ContextRuns> { bar.iter().map(|(ctx, b)| runs(*ctx, (b + round_trip * requests as f64) * scale, None)).collect() };
    let equal = against_bar(&control(1.0), &bar, round_trip, requests).unwrap();
    assert!(equal.meets && equal.contexts.iter().all(|c| c.meets), "{equal:?}");
    assert!((equal.contexts[0].adjusted_s.unwrap() - 10.9).abs() < 1e-9);
    let slower = against_bar(&control(1.05), &bar, round_trip, requests).unwrap();
    assert!(!slower.meets && slower.contexts.iter().all(|c| !c.meets));
    // without the allowance the equal control would miss: the round trips are what separates them
    assert!(!against_bar(&control(1.0), &bar, 0.0, requests).unwrap().meets);
    // slow at one context only is a miss
    let mut mixed = control(1.0);
    mixed[1].candidate_s = vec![30.0; 3];
    let v = against_bar(&mixed, &bar, round_trip, requests).unwrap();
    assert!(!v.meets && v.contexts[0].meets && !v.contexts[1].meets);
    // the median over repeats is what is compared
    let mut noisy = control(1.0);
    noisy[0].candidate_s[2] = 99.0;
    assert!(against_bar(&noisy, &bar, round_trip, requests).unwrap().meets);
}

#[test]
fn a_bar_comparison_that_cant_be_made_is_an_error() {
    let bar = BTreeMap::from([(4096, 10.0)]);
    let ok = [runs(4096, 10.0, None)];
    assert!(error(against_bar(&ok, &BTreeMap::new(), 0.0, 257)).contains("no context"));
    assert!(error(against_bar(&ok, &BTreeMap::from([(4096, 10.0), (32768, 20.0)]), 0.0, 257)).contains("are not the speed bar's contexts"));
    assert!(error(against_bar(&[runs(8192, 10.0, None)], &bar, 0.0, 257)).contains("are not the speed bar's contexts"));
    assert!(error(against_bar(&ok, &bar, 0.0, 0)).contains("at least one request"));
    for bad in [-0.001, f64::NAN, f64::INFINITY] {
        assert!(error(against_bar(&ok, &bar, bad, 257)).contains("isn't a time"), "{bad}");
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(error(against_bar(&ok, &BTreeMap::from([(4096, bad)]), 0.0, 257)).contains("the speed bar at context 4096"), "{bad}");
        assert!(error(against_bar(&[runs(4096, bad, None)], &bar, 0.0, 257)).contains("the candidate has the time"), "{bad}");
    }
}

use sparkforge::judge::accept::decide as decide_for;

/// Review finding fp:b174939e1bcb: the run's bench contexts come from its configuration, so a first
/// candidate timed at only some of them can't be kept and can't set the list.
#[test]
fn a_first_candidate_timed_at_part_of_the_bench_is_an_error() {
    let both = bench(&[4096, 32768]);
    let e = error(decide_for(&Standing::none(), &both, CORRECT, &[runs(4096, 10.0, None)], TOLERANCE));
    assert!(e.contains("are not the run's bench contexts"), "{e}");
    let e = error(decide_for(&Standing::none(), &bench(&[4096]), CORRECT, &[runs(4096, 10.0, None), runs(32768, 20.0, None)], TOLERANCE));
    assert!(e.contains("are not the run's bench contexts"), "{e}");
    let first = kept(decide_for(&Standing::none(), &both, CORRECT, &[runs(4096, 10.0, None), runs(32768, 20.0, None)], TOLERANCE).unwrap());
    // a standing from a run with other contexts is refused too
    let e = error(decide_for(&first, &bench(&[4096]), CORRECT, &[runs(4096, 10.0, Some(10.0))], TOLERANCE));
    assert!(e.contains("the standing's contexts"), "{e}");
    // even for a candidate that wasn't timed
    assert!(decide_for(&first, &bench(&[4096]), Correctness { verify: false, timed_steps: false, ..CORRECT }, &[], TOLERANCE).is_err());
}

/// Review finding fp:c51bbe573125: exactly 1% slower than the best is within a 1% tolerance, though
/// the product of the two ratios lands one bit above the limit.
#[test]
fn a_candidate_exactly_at_the_tolerance_is_kept_whatever_the_rounding() {
    let standing = first(&[(4096, 12.5)]);
    let standing = kept(decide(&standing, CORRECT, &[runs(4096, 12.578125, Some(12.5))], TOLERANCE).unwrap());
    let at = standing.contexts()[&4096];
    assert!(at.incumbent * (12.625 / 12.578125) > at.best * 1.01, "this sequence no longer lands above the limit; pick another");
    let third = decide(&standing, CORRECT, &[runs(4096, 12.625, Some(12.578125))], TOLERANCE).unwrap();
    assert!(third.keep, "{third:?}");
    // measurably above the limit is still discarded: 1 microsecond in 12.6 s
    assert!(!decide(&standing, CORRECT, &[runs(4096, 12.625001, Some(12.578125))], TOLERANCE).unwrap().keep);
    // and the bar's limit is inclusive in the same way
    let bar = BTreeMap::from([(4096, 12.5)]);
    assert!(against_bar(&[runs(4096, 12.5 * (1.0 + 1e-12), None)], &bar, 0.0, 257).unwrap().meets);
    assert!(!against_bar(&[runs(4096, 12.500001, None)], &bar, 0.0, 257).unwrap().meets);
}

/// Review finding fp:4b848bea4a80: round trips that add up to more than the candidate's whole time
/// leave no adjusted figure, and the verdict is still the documented comparison.
#[test]
fn round_trips_longer_than_the_measurement_still_give_a_verdict() {
    let v = against_bar(&[runs(4096, 1.0, None)], &BTreeMap::from([(4096, 1.1)]), 0.00390625, 257).unwrap();
    assert!(v.meets);
    assert_eq!(v.contexts[0].adjusted_s, None);
    assert_eq!(v.contexts[0].allowed_s, 1.1 + 0.00390625 * 257.0);
    // a miss is still a miss
    let v = against_bar(&[runs(4096, 3.0, None)], &BTreeMap::from([(4096, 1.1)]), 0.00390625, 257).unwrap();
    assert!(!v.meets && v.contexts[0].adjusted_s.is_some());
}

/// Review finding fp:c916f50aded0: a standing whose incumbent is further behind the best than this
/// run's tolerance keeps is a damaged record, not a reason to discard a candidate.
#[test]
fn a_standing_the_tolerance_couldnt_produce_is_an_error() {
    let behind = Standing::from_contexts(BTreeMap::from([(4096, Relative { incumbent: 1.05, best: 1.0 })])).unwrap();
    let e = error(decide(&behind, CORRECT, &[runs(4096, 10.0, Some(10.0))], TOLERANCE));
    assert!(e.contains("never keeps"), "{e}");
    // the same standing is what a 5% tolerance produces
    assert!(decide(&behind, CORRECT, &[runs(4096, 10.0, Some(10.0))], 0.05).unwrap().keep);
    // one kept exactly at the tolerance reloads and is judged
    let edge = kept(decide(&first(&[(4096, 12.5)]), CORRECT, &[runs(4096, 12.625, Some(12.5))], TOLERANCE).unwrap());
    let back: Standing = serde_json::from_str(&serde_json::to_string(&edge).unwrap()).unwrap();
    assert!(decide(&back, CORRECT, &[runs(4096, 12.625, Some(12.625))], TOLERANCE).unwrap().keep);
}

/// Review finding fp:0e5f2cf1ba98: whatever `decide` keeps, its standing reloads and judges the
/// next candidate, also at a tolerance just below 1 with the candidate at the limit.
#[test]
fn a_standing_kept_at_the_highest_tolerance_reloads() {
    let tolerance = 0.999999999;
    let edge = kept(decide(&first(&[(4096, 10.0)]), CORRECT, &[runs(4096, 20.0, Some(10.0))], tolerance).unwrap());
    assert_eq!(edge.contexts()[&4096], Relative { incumbent: 2.0, best: 1.0 });
    let back: Standing = serde_json::from_str(&serde_json::to_string(&edge).unwrap()).unwrap();
    assert!(decide(&back, CORRECT, &[runs(4096, 20.0, Some(20.0))], tolerance).unwrap().keep);
    // further behind than any tolerance keeps is still refused
    assert!(serde_json::from_str::<Standing>(r#"{"4096": {"incumbent": 2.00001, "best": 1.0}}"#).is_err());
}

#[test]
fn an_allowance_that_overflows_is_reported_as_the_largest_finite_number() {
    // Finite inputs whose sum, or whose product, is past the largest double (fp:b6a2629c0d77).
    for (bar, round_trip) in [(1.0e308, 4.0e305), (1.0e308, 1.0e308)] {
        let v = against_bar(&[runs(4096, 1.0, None)], &BTreeMap::from([(4096, bar)]), round_trip, 257).unwrap();
        assert!(v.meets && v.contexts[0].meets, "{round_trip}");
        assert_eq!((v.contexts[0].allowed_s, v.contexts[0].adjusted_s), (f64::MAX, None), "{round_trip}");
        // The verdict is still numbers when written out.
        let json = serde_json::to_value(&v).unwrap();
        assert!(json["contexts"][0]["allowed_s"].is_number(), "{json}");
    }
    // A candidate over the bar with such a round trip is still the calibration error.
    let e = error(against_bar(&[runs(4096, 2.0, None)], &BTreeMap::from([(4096, 1.1)]), 1.0e308, 257));
    assert!(e.contains("measure the round trip again"), "{e}");
}

/// Review findings fp:1896f60b8b1c and fp:636839194238: a calibration whose round trips add up to
/// the whole time of a candidate over the bar is an error, not a pass and not a miss, so a slower
/// candidate never meets a bar that a faster one misses under the same calibration.
#[test]
fn an_unusable_calibration_is_an_error_for_a_candidate_over_the_bar() {
    let bar = BTreeMap::from([(4096, 1.1)]);
    // 2.0078125 s of round trips: more than the 2.0 s candidate's whole time, less than the 2.01 s one's
    let e = error(against_bar(&[runs(4096, 2.0, None)], &bar, 0.0078125, 257));
    assert!(e.contains("measure the round trip again"), "{e}");
    // The slower candidate is judged, and whatever it gets the faster one never got a miss.
    assert!(against_bar(&[runs(4096, 2.01, None)], &bar, 0.0078125, 257).unwrap().meets);
    // a usable one gives the allowance: 0.9 s of round trips in a 2.0 s measurement
    let v = against_bar(&[runs(4096, 2.0, None)], &bar, 0.9 / 257.0, 257).unwrap();
    assert!(v.meets && v.contexts[0].adjusted_s.is_some(), "{v:?}");
    // Over a sweep of candidates under one calibration, once one misses no slower one meets.
    let mut missed = false;
    for k in 0..400 {
        let t = 0.5 + 0.01 * f64::from(k);
        if let Ok(v) = against_bar(&[runs(4096, t, None)], &bar, 0.0078125, 257) {
            assert!(!(missed && v.meets), "{t} s meets after a faster candidate missed");
            missed |= !v.meets;
        }
    }
    assert!(missed);
}

/// Review finding fp:5e1be94e67e8: a standing kept exactly at its padded limit and read back one
/// unit in the last place higher is still judged at the same tolerance; one materially over isn't.
#[test]
fn a_standing_survives_the_last_bit_of_a_json_round_trip() {
    let tolerance = 8.0 * f64::EPSILON;
    let limit = (1.0 + tolerance) * (1.0 + ROUNDING);
    let up = f64::from_bits(limit.to_bits() + 1);
    let back = Standing::from_contexts(BTreeMap::from([(4096, Relative { incumbent: up, best: 1.0 })])).unwrap();
    assert!(decide(&back, CORRECT, &[runs(4096, 10.0, Some(10.0))], tolerance).is_ok());
    let over = Standing::from_contexts(BTreeMap::from([(4096, Relative { incumbent: limit * (1.0 + 3.0 * ROUNDING), best: 1.0 })])).unwrap();
    assert!(error(decide(&over, CORRECT, &[runs(4096, 10.0, Some(10.0))], tolerance)).contains("never keeps"));
}

/// Review finding fp:1e75263a0802: the first kept engine is 1 and the best only falls, so a record
/// with a best above 1 is refused; an incumbent above 1 with a best of 1 is an ordinary standing.
#[test]
fn a_best_above_the_first_kept_engine_is_refused() {
    let e = serde_json::from_str::<Standing>(r#"{"4096": {"incumbent": 1.02, "best": 1.01}}"#).unwrap_err().to_string();
    assert!(e.contains("above the first kept engine's 1"), "{e}");
    let ok: Standing = serde_json::from_str(r#"{"4096": {"incumbent": 1.005, "best": 1.0}}"#).unwrap();
    assert!(decide(&ok, CORRECT, &[runs(4096, 10.0, Some(10.0))], TOLERANCE).unwrap().keep);
}

/// Review finding fp:9a43b04e7baa: a record naming a context twice is refused in either order, not
/// read as its last entry.
#[test]
fn a_standing_naming_a_context_twice_is_refused() {
    let a = r#""4096": {"incumbent": 1.004, "best": 0.995}"#;
    let b = r#""4096": {"incumbent": 1.004, "best": 1.0}"#;
    for text in [format!("{{{a}, {b}}}"), format!("{{{b}, {a}}}")] {
        let e = serde_json::from_str::<Standing>(&text).unwrap_err().to_string();
        assert!(e.contains("names context 4096 twice"), "{e}");
    }
}

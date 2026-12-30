//! The correctness gate (`sparkforge::gate`, `sparkforge gate`) on the host: the limits from the
//! noise floor, the gate's metrics against `floor.py`'s on a hand-built case, the spec's three
//! scenarios (97.5% top-1 agreement passes, 96.4% fails, doubled logits with top-1 unchanged fail),
//! and oracle bundles that are refused. Engines are the CPU reference decode step behind the step
//! pipe (`serve::Session`), driven exactly as a candidate is; the oracle bundles are written here in
//! the onboarding oracle's format.
mod common;

use anyhow::Result;
use sha2::Digest;
use sparkforge::config::ModelSpec;
use sparkforge::gate::{self, Bundle, Dump, Floor, Limits, Metrics, PromptResult, Scope, LOGLIK_SES, MIN_TOP1, ZERO_FLOOR_LIMIT};
use sparkforge::reference::{decode_step, f2bf, DenseWeights, KvCache, Rng};
use sparkforge::serve::{base64, serve, Session, StepEngine};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Llama 3.1 8B's config shrunk to 2 layers of width 64 and a vocabulary of 40.
fn tiny() -> ModelSpec {
    let mut m = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    (m.hidden, m.heads, m.kv_heads, m.head_dim, m.intermediate, m.vocab, m.layers) = (64, 4, 2, 16, 96, 40, 2);
    m
}

/// What an engine under test does differently from the reference.
#[derive(Clone, Default)]
struct Fault {
    /// Multiply every logit by this (top-1 unchanged, logprobs not); 0 means 1.
    logit_scale: f32,
    /// Answer a wrong top-1 token at these answers, counted from 0 over the whole run.
    wrong_top1: Vec<usize>,
    /// Add this to every value of this layer boundary's activations.
    bump: Option<(usize, f32)>,
    /// Make one logit other than the top-1 NaN at these answers, counted as `wrong_top1` is.
    nan_logit: Vec<usize>,
}

/// The CPU reference decode step as a step engine, its logits rounded to f32 as the oracle stores
/// them, with a [`Fault`].
struct Engine {
    m: ModelSpec,
    w: DenseWeights,
    cache: KvCache,
    logits: Vec<f32>,
    fault: Fault,
    answers: Rc<Cell<usize>>,
}

fn weights(m: &ModelSpec) -> DenseWeights {
    DenseWeights::random(m, m.layers as usize, m.vocab as usize, &mut Rng(0x5eed))
}

impl Engine {
    fn new(fault: Fault) -> Self {
        let m = tiny();
        let w = weights(&m);
        let cache = KvCache::new(&m, m.layers as usize, 64);
        Self { m, w, cache, logits: vec![], fault, answers: Rc::new(Cell::new(0)) }
    }
    fn step(&mut self, token: u32, pos: usize) -> Result<Vec<Vec<u16>>> {
        let t = decode_step(&self.m, &self.w, &mut self.cache, token as usize, pos)?;
        let scale = if self.fault.logit_scale == 0.0 { 1.0 } else { self.fault.logit_scale };
        self.logits = t.logits.iter().map(|&x| x as f32 * scale).collect();
        let h = self.m.hidden as usize;
        let embed = self.w.embed[token as usize * h..(token as usize + 1) * h].to_vec();
        let mut hidden: Vec<Vec<u16>> = std::iter::once(embed).chain(t.after_mlp).collect();
        if let Some((i, d)) = self.fault.bump {
            hidden[i] = hidden[i].iter().map(|&x| f2bf(sparkforge::reference::bf2f(x) + d)).collect();
        }
        Ok(hidden)
    }
    fn top1(&self) -> u32 {
        let n = self.answers.get();
        self.answers.set(n + 1);
        let best = argmax(&self.logits);
        if self.fault.wrong_top1.contains(&n) {
            (best + 1) % self.m.vocab
        } else {
            best
        }
    }
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    best as u32
}

impl StepEngine for Engine {
    fn vocab(&self) -> usize {
        self.m.vocab as usize
    }
    fn capacity(&self) -> usize {
        self.cache.capacity
    }
    fn layers(&self) -> usize {
        self.m.layers as usize
    }
    fn hidden(&self) -> usize {
        self.m.hidden as usize
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        for (pos, &t) in tokens.iter().enumerate() {
            self.step(t, pos)?;
        }
        Ok(self.top1())
    }
    fn decode(&mut self, pos: usize, token: u32, activations: bool) -> Result<(u32, Option<Vec<Vec<u16>>>)> {
        let hidden = self.step(token, pos)?;
        Ok((self.top1(), activations.then_some(hidden)))
    }
    fn logits(&mut self) -> Result<Vec<f32>> {
        let mut l = self.logits.clone();
        if self.fault.nan_logit.contains(&(self.answers.get() - 1)) {
            let other = (argmax(&l) as usize + 1) % l.len();
            l[other] = f32::NAN;
        }
        Ok(l)
    }
}

// ---- writing oracle bundles ----

/// One prompt's run as the oracle writes it.
#[derive(Clone)]
struct Written {
    ids: Vec<u32>,
    /// [n, vocab]
    logits: Vec<f32>,
    vocab: usize,
    /// hidden[i] is [n, width] bf16
    hidden: Vec<Vec<u16>>,
    width: usize,
}

/// The reference run of `ids`: every position through the CPU decode step.
fn reference_run(ids: &[u32]) -> Written {
    let m = tiny();
    let w = weights(&m);
    let mut cache = KvCache::new(&m, m.layers as usize, 64);
    let (vocab, width) = (m.vocab as usize, m.hidden as usize);
    let mut logits = vec![];
    let mut hidden = vec![vec![]; m.layers as usize + 1];
    for (pos, &t) in ids.iter().enumerate() {
        let tr = decode_step(&m, &w, &mut cache, t as usize, pos).unwrap();
        logits.extend(tr.logits.iter().map(|&x| x as f32));
        hidden[0].extend_from_slice(&w.embed[t as usize * width..(t as usize + 1) * width]);
        for (i, h) in tr.after_mlp.iter().enumerate() {
            hidden[i + 1].extend_from_slice(h);
        }
    }
    Written { ids: ids.to_vec(), logits, vocab, hidden, width }
}

/// The reference run again, as a second run with different kernel rounding would give it: each
/// logit moved by up to 0.01, and some activations by one bf16 step.
fn rounded_differently(r: &Written) -> Written {
    let mut o = r.clone();
    for (i, x) in o.logits.iter_mut().enumerate() {
        *x += 0.01 * ((i * 7919 % 13) as f32 - 6.0) / 6.0;
    }
    for h in &mut o.hidden {
        for (i, x) in h.iter_mut().enumerate() {
            if i % 5 == 0 {
                *x = x.wrapping_add(1);
            }
        }
    }
    o
}

fn safetensors(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut offset = 0;
    for (name, dtype, shape, data) in tensors {
        header.insert(name.to_string(), serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + data.len()] }));
        offset += data.len();
    }
    let h = serde_json::to_vec(&header).unwrap();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    for (.., data) in tensors {
        out.extend(data);
    }
    out
}

fn dump_bytes(w: &Written) -> Vec<u8> {
    let n = w.ids.len();
    let mut t: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        ("input_ids".into(), "I64", vec![n], w.ids.iter().flat_map(|&x| i64::from(x).to_le_bytes()).collect()),
        ("logits".into(), "F32", vec![n, w.vocab], w.logits.iter().flat_map(|x| x.to_le_bytes()).collect()),
    ];
    for (i, h) in w.hidden.iter().enumerate() {
        t.push((format!("hidden.{i}"), "BF16", vec![n, w.width], h.iter().flat_map(|x| x.to_le_bytes()).collect()));
    }
    safetensors(&t.iter().map(|(a, b, c, d)| (a.as_str(), *b, c.clone(), d.clone())).collect::<Vec<_>>())
}

/// A fresh private directory for one test's files, never one that already existed
/// ([`common::dir`]; SHA-1334).
fn scratch(name: &str) -> PathBuf {
    common::dir(&format!("gate-{name}"))
}

fn put(dir: &Path, rel: &str, bytes: &[u8]) {
    let p = dir.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, bytes).unwrap();
}

/// Writes manifest.json over every file under `dir` (except itself).
fn manifest(dir: &Path, set: &str, run: &str) {
    fn walk(root: &Path, d: &Path, out: &mut serde_json::Map<String, serde_json::Value>) {
        for e in std::fs::read_dir(d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(root, &p, out);
            } else if p.file_name().unwrap() != "manifest.json" {
                let b = std::fs::read(&p).unwrap();
                let digest: String = sha2::Sha256::digest(&b).iter().map(|x| format!("{x:02x}")).collect();
                out.insert(p.strip_prefix(root).unwrap().to_str().unwrap().into(), serde_json::json!({ "sha256": digest, "bytes": b.len() }));
            }
        }
    }
    let mut files = serde_json::Map::new();
    walk(dir, dir, &mut files);
    let m = serde_json::json!({ "format": gate::ORACLE_FORMAT, "set": set, "run": run, "files": files, "model": "tiny" });
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
}

fn parse(w: &Written) -> Dump {
    Dump::parse(Path::new("test"), &dump_bytes(w)).unwrap()
}

/// The floor over every position, as `floor.json` records it.
fn floor_json(refs: &[Written], others: &[Written]) -> Floor {
    let results: Vec<_> = refs.iter().zip(others).map(|(r, o)| gate::compare(&parse(r), &parse(o).run).unwrap()).collect();
    gate::as_floor(&gate::pool(&results).unwrap())
}

/// A fixed-set bundle for `prompts`, run `run`, with `floor.json` from [`floor_json`] unless given.
fn fixed_bundle(name: &str, prompts: &[Vec<u32>], run: &str, recorded: Option<Floor>) -> PathBuf {
    let dir = scratch(name);
    let refs: Vec<Written> = prompts.iter().map(|p| reference_run(p)).collect();
    let others: Vec<Written> = refs.iter().map(rounded_differently).collect();
    put(&dir, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "fixed": prompts })).unwrap());
    for (n, (r, o)) in refs.iter().zip(&others).enumerate() {
        put(&dir, &format!("reference/fixed/{n}.safetensors"), &dump_bytes(r));
        put(&dir, &format!("floor/fixed/{n}.safetensors"), &dump_bytes(o));
    }
    let mut f = serde_json::to_value(recorded.unwrap_or_else(|| floor_json(&refs, &others))).unwrap();
    f["runs"] = 2.into();
    put(&dir, "floor.json", &serde_json::to_vec(&f).unwrap());
    manifest(&dir, "fixed", run);
    dir
}

fn held_out_bundle(name: &str, prompts: &[Vec<u32>], run: &str) -> PathBuf {
    let dir = scratch(name);
    put(&dir, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "held_out": prompts })).unwrap());
    for (n, p) in prompts.iter().enumerate() {
        put(&dir, &format!("reference/held_out/{n}.safetensors"), &dump_bytes(&reference_run(p)));
    }
    manifest(&dir, "held_out", run);
    dir
}

/// `count` prompts of `len` tokens each.
fn prompts(count: usize, len: usize) -> Vec<Vec<u32>> {
    (0..count).map(|p| (0..len).map(|t| ((t * 7 + p * 11 + 3) % 40) as u32).collect()).collect()
}

fn gate_with(fault: Fault, fixed: &Path, held_out: Option<&Path>) -> Result<gate::Report> {
    gate::gate(&mut Session::new(Engine::new(fault)), fixed, held_out)
}

fn check<'a>(r: &'a gate::Report, set: usize, name: &str) -> &'a gate::Check {
    r.sets[set].verdict.checks.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no check {name}"))
}

// ---- the spec's scenarios ----

#[test]
fn the_reference_itself_passes_with_every_difference_zero() {
    let dir = fixed_bundle("self", &prompts(3, 9), "run-a", None);
    let held = held_out_bundle("self-held", &prompts(2, 6), "run-a");
    let r = gate_with(Fault::default(), &dir, Some(&held)).unwrap();
    assert!(r.pass, "{}", r.text());
    assert_eq!(r.sets.len(), 2);
    for s in &r.sets {
        assert_eq!(s.metrics.top1_agreement, 1.0);
        assert!(s.metrics.per_layer_error.iter().chain(&s.metrics.per_layer_rel_rms).all(|&e| e == 0.0), "{:?}", s.metrics);
        assert_eq!((s.metrics.mean_abs_logprob_diff, s.metrics.p99_abs_logprob_diff, s.metrics.mean_loglik_diff), (0.0, 0.0, 0.0));
        // Embedding plus both blocks.
        assert_eq!(s.metrics.per_layer_error.len(), 3);
    }
    assert_eq!(r.sets[0].metrics.positions, 27);
    // The rounding difference gives every limit a measured floor.
    assert!(r.floor.per_layer_error.iter().chain(&r.floor.per_layer_rel_rms).all(|&e| e > 0.0) && r.floor.mean_abs_logprob_diff > 0.0, "{:?}", r.floor);
}

#[test]
fn top1_agreement_of_97_5_percent_passes() {
    // 4 prompts of 10: 40 positions, one wrong.
    let dir = fixed_bundle("top1-975", &prompts(4, 10), "run-a", None);
    let r = gate_with(Fault { wrong_top1: vec![17], ..Fault::default() }, &dir, None).unwrap();
    let c = check(&r, 0, "top-1 agreement");
    assert_eq!((r.sets[0].metrics.positions, c.value), (40, 0.975));
    assert!(c.pass && r.pass, "{}", r.text());
}

#[test]
fn top1_agreement_of_96_4_percent_fails() {
    // 4 prompts of 7: 28 positions, one wrong, 27/28 = 96.43%.
    let dir = fixed_bundle("top1-964", &prompts(4, 7), "run-a", None);
    let r = gate_with(Fault { wrong_top1: vec![9], ..Fault::default() }, &dir, None).unwrap();
    let c = check(&r, 0, "top-1 agreement");
    assert_eq!(r.sets[0].metrics.positions, 28);
    assert!((c.value - 27.0 / 28.0).abs() < 1e-12);
    assert!(!c.pass && !r.pass, "{}", r.text());
    // Only top-1 failed: the logprobs and activations are the reference's.
    assert!(r.sets[0].verdict.checks.iter().filter(|c| c.name != "top-1 agreement").all(|c| c.pass), "{}", r.text());
}

#[test]
fn doubled_logits_with_top1_unchanged_fail() {
    let dir = fixed_bundle("doubled", &prompts(3, 8), "run-a", None);
    let r = gate_with(Fault { logit_scale: 2.0, ..Fault::default() }, &dir, None).unwrap();
    assert_eq!(check(&r, 0, "top-1 agreement").value, 1.0);
    for name in ["mean abs logprob diff", "p99 abs logprob diff", "mean log-likelihood diff"] {
        assert!(!check(&r, 0, name).pass, "{name} passed:\n{}", r.text());
    }
    assert!(!r.pass);
    // The activations are untouched.
    assert!((0..3).all(|i| check(&r, 0, &format!("hidden.{i} relative RMS")).pass), "{}", r.text());
}

#[test]
fn a_wrong_layer_fails_that_layer_alone() {
    let dir = fixed_bundle("layer", &prompts(2, 6), "run-a", None);
    let r = gate_with(Fault { bump: Some((1, 0.5)), ..Fault::default() }, &dir, None).unwrap();
    assert!(!check(&r, 0, "hidden.1 relative RMS").pass, "{}", r.text());
    assert!(check(&r, 0, "hidden.0 relative RMS").pass && check(&r, 0, "hidden.2 relative RMS").pass, "{}", r.text());
    assert!(r.sets[0].metrics.per_layer_error[1] > 0.0);
    assert!(!r.pass);
    // The largest element's error is printed beside each layer, without a limit of its own.
    assert!(r.text().contains("information only") && !r.sets[0].verdict.checks.iter().any(|c| c.name.ends_with(" error")), "{}", r.text());
}

#[test]
fn a_failing_held_out_set_fails_the_gate() {
    let fixed = fixed_bundle("held-fail", &prompts(2, 6), "run-a", None);
    let held = held_out_bundle("held-fail-held", &prompts(2, 6), "run-a");
    // Answers 0 to 11 are the fixed set's 12 positions; the held-out set's start at 12.
    let r = gate_with(Fault { wrong_top1: vec![12, 13, 14], ..Fault::default() }, &fixed, Some(&held)).unwrap();
    assert!(r.sets[0].verdict.pass && !r.sets[1].verdict.pass && !r.pass, "{}", r.text());
}

// ---- limits ----

fn floor_of(v: f64) -> Metrics {
    // The largest-element errors are information: no limit is taken from them. The floor's own mean
    // log-likelihood difference is one draw of its noise, and no limit is taken from it either.
    Metrics { per_layer_error: vec![7.0, 7.0], per_layer_rel_rms: vec![v, 2.0 * v], p99_abs_logprob_diff: 3.0 * v, mean_loglik_diff: 0.0, ..metrics(0.98, v) }
}

#[test]
fn limits_are_one_and_a_half_floors_and_a_zero_floor_falls_back_to_the_verify_tolerance() {
    let l = Limits::from_floor(&floor_of(0.01)).unwrap();
    assert_eq!(l.per_layer_rel_rms, vec![1.5 * 0.01, 1.5 * 0.02]);
    assert_eq!((l.mean_abs_logprob_diff, l.p99_abs_logprob_diff, l.logprob_noise, l.min_top1), (1.5 * 0.01, 1.5 * 0.03, 0.01, 0.965));
    let zero = Limits::from_floor(&floor_of(0.0)).unwrap();
    assert_eq!(ZERO_FLOOR_LIMIT, 1.0 / 64.0);
    let loglik = zero.mean_loglik_diff(&metrics(1.0, 0.0));
    assert!(zero.per_layer_rel_rms.iter().chain([&zero.mean_abs_logprob_diff, &zero.p99_abs_logprob_diff, &loglik]).all(|&v| v == ZERO_FLOOR_LIMIT));
}

#[test]
fn a_negative_or_non_finite_floor_gives_no_limits() {
    for v in [-1e-3, f64::NAN, f64::INFINITY] {
        assert!(Limits::from_floor(&floor_of(v)).is_err(), "{v}");
    }
    // 1/3 would let an engine with no right token pass.
    for top1_agreement in [-0.1, 1.1, f64::NAN, 1.0 / 3.0] {
        assert!(Limits::from_floor(&Metrics { top1_agreement, ..floor_of(0.01) }).is_err(), "{top1_agreement}");
    }
}

#[test]
fn the_top1_minimum_follows_a_floor_that_disagrees_more_than_the_band() {
    // Qwen3.8 Flash Next: Hugging Face in BF16 agrees with itself in float32 on 94.31% of the fixed set.
    let l = Limits::from_floor(&Metrics { top1_agreement: 0.9431, ..floor_of(0.01) }).unwrap();
    assert!((l.min_top1 - 0.91465).abs() < 1e-9, "{}", l.min_top1);
    let pass = |top1| gate::judge(&metrics(top1, 0.0), &l, Scope::Full).unwrap().pass;
    assert!(pass(0.9438) && pass(0.9431) && !pass(0.9146));
    // A floor that agrees at least as well as the band's edge asks for changes nothing.
    for (floor, want) in [(1.0, 0.965), (0.98, 0.965), (0.97, 0.955)] {
        assert!((gate::min_top1(floor) - want).abs() < 1e-9, "{floor}");
    }
}

#[test]
fn the_top1_minimum_allows_exactly_one_and_a_half_times_the_floors_mismatches() {
    // 18 of 20 in the floor allows 17 of 20. In f64, 1 - 1.5 (1 - 0.9) is just above 0.85.
    let agreement = |misses: u32, n: u32| f64::from(n - misses) / f64::from(n);
    for n in 1..=600 {
        for floor in (0..n).take_while(|f| 3 * f < 2 * n) {
            let most = (3 * floor / 2).max(35 * n / 1000);
            let limit = gate::min_top1(agreement(floor, n));
            assert!(agreement(most, n) >= limit, "{most} of {n} misses, floor {floor}");
            assert!(agreement(most + 1, n) < limit, "{} of {n} misses, floor {floor}", most + 1);
        }
    }
}

/// Prompts whose logprobs differ from the reference's by `diffs`, everything else equal.
fn logprob_results(diffs: &[Vec<f64>]) -> Vec<PromptResult> {
    let one = |d: &Vec<f64>| PromptResult {
        per_layer_error: vec![],
        per_layer_sums: vec![],
        activation_positions: 0,
        top1_match: vec![true; d.len() + 1],
        abs_logprob_diff: d.iter().map(|v| v.abs()).collect(),
        final_logits_finite: true,
        loglik_ref: -2.0,
        loglik_other: -2.0 + d.iter().sum::<f64>() / d.len() as f64,
    };
    diffs.iter().map(one).collect()
}

/// Normal noise of standard deviation `sd` for prompts of these lengths (Box-Muller on xorshift64).
fn noise(state: &mut u64, lengths: &[usize], sd: f64) -> Vec<Vec<f64>> {
    let mut unit = || {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    lengths.iter().map(|&n| (0..n).map(|_| sd * (-2.0 * unit().ln()).sqrt() * (std::f64::consts::TAU * unit()).cos()).collect()).collect()
}

fn loglik_passes(judged: &[Vec<f64>], floor: &[Vec<f64>]) -> bool {
    let (m, f) = (gate::pool(&logprob_results(judged)).unwrap(), gate::pool(&logprob_results(floor)).unwrap());
    let v = gate::judge(&m, &Limits::from_floor(&f).unwrap(), Scope::OutputOnly).unwrap();
    v.checks.iter().find(|c| c.name == "mean log-likelihood diff").unwrap().pass
}

#[test]
fn the_loglik_limit_is_three_standard_errors_of_the_floors_noise_on_the_judged_prompts() {
    // RMS 0.1 whichever sign, and a floor whose own mean difference is exactly zero.
    let floor = gate::pool(&logprob_results(&[vec![0.1, -0.1, 0.1, -0.1]])).unwrap();
    assert!(floor.mean_loglik_diff < 1e-15 && (floor.rms_logprob_diff - 0.1).abs() < 1e-15);
    let l = Limits::from_floor(&floor).unwrap();
    // Prompts of 100 and 25 logprobs: the mean of two means has standard error 0.1 sqrt(1/100 + 1/25) / 2.
    let judged = gate::pool(&logprob_results(&[vec![0.0; 100], vec![0.0; 25]])).unwrap();
    assert!((l.mean_loglik_diff(&judged) - LOGLIK_SES * 0.1 * 0.05f64.sqrt() / 2.0).abs() < 1e-15);
    // A one-token prompt compares nothing: it dilutes the mean and its error alike.
    let mut with_empty = logprob_results(&[vec![0.0; 100], vec![0.0; 25]]);
    with_empty.push(PromptResult { abs_logprob_diff: vec![], loglik_ref: 0.0, loglik_other: 0.0, ..with_empty[0].clone() });
    assert!((gate::pool(&with_empty).unwrap().loglik_spread - 0.05f64.sqrt() / 3.0).abs() < 1e-15);
}

#[test]
fn an_engine_as_noisy_as_the_floor_rarely_fails_the_loglik_limit_and_a_biased_one_always_does() {
    // The Flash Next sets' shapes: 9 fixed prompts, 3 held-out ones, 0.2 of noise at each position.
    let (fixed, held) = ([60usize, 80, 110, 150, 250, 255, 255, 255, 2559], [60usize, 100, 2559]);
    let mut state = 0x5eed;
    let (mut failed, mut old_rule, trials) = (0, 0, 200);
    for _ in 0..trials {
        let floor = noise(&mut state, &fixed, 0.2);
        for lengths in [&fixed[..], &held] {
            let engine = noise(&mut state, lengths, 0.2);
            failed += usize::from(!loglik_passes(&engine, &floor));
            let size = |d: &[Vec<f64>]| gate::pool(&logprob_results(d)).unwrap().mean_loglik_diff;
            old_rule += usize::from(size(&engine) > 1.5 * size(&floor));
        }
        // The same engine with every logprob 0.1 lower.
        let biased: Vec<Vec<f64>> = noise(&mut state, &fixed, 0.2).iter().map(|p| p.iter().map(|v| v - 0.1).collect()).collect();
        assert!(!loglik_passes(&biased, &floor));
    }
    // 0.27% is expected (1 of 400); the rule this replaced failed most of these correct engines.
    assert!(failed <= 6, "{failed} of {}", 2 * trials);
    assert!(old_rule > trials * 2 / 3, "{old_rule} of {}", 2 * trials);
}

fn metrics(top1: f64, value: f64) -> Metrics {
    Metrics { prompts: 1, positions: 1000, activation_positions: 999, logprob_samples: 999, nonfinite_final_logits: 0, per_layer_error: vec![0.0, 0.0], per_layer_rel_rms: vec![value, value], top1_agreement: top1, mean_abs_logprob_diff: value, p99_abs_logprob_diff: value, rms_logprob_diff: value, mean_loglik_diff: value, loglik_spread: 0.5 }
}

#[test]
fn judge_holds_each_bound_at_its_edge_and_fails_nan() {
    let l = Limits::from_floor(&metrics(1.0, 0.02)).unwrap();
    assert!(gate::judge(&metrics(MIN_TOP1, 0.03), &l, Scope::Full).unwrap().pass);
    assert!(!gate::judge(&metrics(0.964, 0.0), &l, Scope::Full).unwrap().pass);
    assert!(!gate::judge(&metrics(1.0, 0.0301), &l, Scope::Full).unwrap().pass);
    assert!(!gate::judge(&metrics(f64::NAN, 0.0), &l, Scope::Full).unwrap().pass);
    let v = gate::judge(&metrics(1.0, f64::NAN), &l, Scope::Full).unwrap();
    // Every metric check fails; the count of non-finite final logits is not a metric and is 0.
    assert!(v.checks.iter().filter(|c| c.name != "top-1 agreement" && c.name != "non-finite final logits").all(|c| !c.pass));
    // Output-only leaves the layers out.
    let v = gate::judge(&metrics(1.0, 0.0), &l, Scope::OutputOnly).unwrap();
    assert!(v.pass && v.checks.iter().all(|c| !c.name.starts_with("hidden.")) && v.checks.len() == 5);
    // A layer count that isn't the floor's is an error, not a verdict.
    let mut m = metrics(1.0, 0.0);
    m.per_layer_rel_rms.pop();
    assert!(gate::judge(&m, &l, Scope::Full).is_err());
    // A largest-element error over any bound fails nothing: it is information only.
    let mut m = metrics(1.0, 0.0);
    m.per_layer_error = vec![1e9, f64::NAN];
    assert!(gate::judge(&m, &l, Scope::Full).unwrap().pass);
}

// ---- the metrics are floor.py's ----

/// A hand-built pair of runs whose `floor.py` result is written below. Every value is a short
/// formula, so sparkforge-probes `SHA-773-gate/floor_py_hand_case.py` builds the same arrays.
fn hand_runs() -> (Vec<Written>, Vec<Written>) {
    let (vocab, width, layers) = (5, 3, 2);
    let (mut refs, mut others) = (vec![], vec![]);
    for p in 0..2usize {
        let n = 4 + p;
        let ids: Vec<u32> = (0..n).map(|t| ((3 * t + p) % 5) as u32).collect();
        let lr: Vec<f32> = (0..n * vocab).map(|i| { let (t, v) = (i / vocab, i % vocab); (((t * 7 + v * 3 + p) % 11) as f64 * 0.25 - 1.0) as f32 }).collect();
        let lo: Vec<f32> = (0..n * vocab).map(|i| { let (t, v) = (i / vocab, i % vocab); (f64::from(lr[i]) + ((t + 2 * v + p) % 5) as f64 * 0.2 - 0.4) as f32 }).collect();
        let hr: Vec<Vec<f32>> = (0..layers).map(|l| (0..n * width).map(|j| { let (t, k) = (j / width, j % width); (((t * 5 + k * 3 + l) % 9) as f64 * 0.5 - 2.0) as f32 }).collect()).collect();
        let ho: Vec<Vec<f32>> = hr.iter().enumerate().map(|(l, h)| h.iter().enumerate().map(|(j, &x)| { let (t, k) = (j / width, j % width); (f64::from(x) + ((t + k + l) % 4) as f64 * 0.003) as f32 }).collect()).collect();
        // Stored as f32 here, so the hidden values go in as raw f32 bytes.
        let to_written = |logits: Vec<f32>, hidden: &[Vec<f32>]| Written { ids: ids.clone(), logits, vocab, hidden: hidden.iter().map(|h| h.iter().flat_map(|x| { let b = x.to_bits(); [b as u16, (b >> 16) as u16] }).collect()).collect(), width };
        refs.push(to_written(lr, &hr));
        others.push(to_written(lo, &ho));
    }
    (refs, others)
}

/// [`dump_bytes`] with the activations as F32 (each `hidden` row holds two u16 halves per value).
fn dump_bytes_f32(w: &Written) -> Vec<u8> {
    let n = w.ids.len();
    let mut t: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        ("input_ids".into(), "I64", vec![n], w.ids.iter().flat_map(|&x| i64::from(x).to_le_bytes()).collect()),
        ("logits".into(), "F32", vec![n, w.vocab], w.logits.iter().flat_map(|x| x.to_le_bytes()).collect()),
    ];
    for (i, h) in w.hidden.iter().enumerate() {
        t.push((format!("hidden.{i}"), "F32", vec![n, w.width], h.iter().flat_map(|x| x.to_le_bytes()).collect()));
    }
    safetensors(&t.iter().map(|(a, b, c, d)| (a.as_str(), *b, c.clone(), d.clone())).collect::<Vec<_>>())
}

#[test]
fn the_metrics_reproduce_floor_py_on_a_hand_built_case() {
    let (refs, others) = hand_runs();
    let results: Vec<_> = refs
        .iter()
        .zip(&others)
        .map(|(r, o)| {
            let (r, o) = (Dump::parse(Path::new("r"), &dump_bytes_f32(r)).unwrap(), Dump::parse(Path::new("o"), &dump_bytes_f32(o)).unwrap());
            gate::compare(&r, &o.run).unwrap()
        })
        .collect();
    let got = gate::as_floor(&gate::pool(&results).unwrap());
    // floor.floor([floor.compare(ref, other) for each prompt]) over the same arrays: sparkforge-probes
    // SHA-773-gate/floor_py_hand_case.py, run against the harness's floor.py with numpy 2.5.5.
    let want = Floor {
        per_layer_error: vec![0.004500001668930054, 0.004500001668930054],
        per_layer_rel_rms: vec![0.0041842843401673, 0.0044645427238296665],
        top1_agreement: 0.8888888888888888,
        mean_abs_logprob_diff: 0.24917611539383566,
        p99_abs_logprob_diff: 0.4286428904542975,
        mean_loglik_diff: 0.05884235095101431,
    };
    gate::check_floor(&want, &got).unwrap_or_else(|e| panic!("{e:#}\ngot {got:?}"));
}

/// A wide layer like a real model's (32 positions of 4096) with one large outlier, as Llama's
/// residual stream has: the floor run differs from the reference by one bf16 step at every fifth
/// value, never the outlier. `engine` edits a copy of that floor run.
fn wide_case(engine: impl Fn(&Written, &mut Written)) -> (Metrics, Limits) {
    let (n, width, vocab) = (32usize, 4096usize, 5usize);
    let ids: Vec<u32> = (0..n).map(|t| (t % vocab) as u32).collect();
    let logits: Vec<f32> = (0..n * vocab).map(|i| (i % 7) as f32 * 0.5).collect();
    let mut h1: Vec<u16> = (0..n * width).map(|i| f2bf(((i * 2654435761 % 2001) as f32 - 1000.0) / 500.0)).collect();
    h1[3 * width + 1001] = f2bf(40.0);
    let embed: Vec<u16> = (0..n * width).map(|i| f2bf((i % 17) as f32 * 0.01)).collect();
    let reference = Written { ids, logits, vocab, hidden: vec![embed, h1], width };
    let mut floor_run = reference.clone();
    for (i, x) in floor_run.hidden[1].iter_mut().enumerate() {
        if i % 5 == 0 {
            *x = x.wrapping_add(1);
        }
    }
    let mut other = floor_run.clone();
    engine(&reference, &mut other);
    let parse = |w: &Written| Dump::parse(Path::new("w"), &dump_bytes(w)).unwrap();
    let r = parse(&reference);
    let floor = gate::pool(&[gate::compare(&r, &parse(&floor_run).run).unwrap()]).unwrap();
    (gate::pool(&[gate::compare(&r, &parse(&other).run).unwrap()]).unwrap(), Limits::from_floor(&floor).unwrap())
}

#[test]
fn a_rounding_flip_at_the_largest_value_passes_and_a_dropped_head_fails() {
    // Two bf16 steps more at the outlier, as another kernel's rounding can give: the largest-element
    // error jumps by whole steps of the outlier, the relative RMS hardly moves.
    let (m, l) = wide_case(|r, o| o.hidden[1][3 * 4096 + 1001] = r.hidden[1][3 * 4096 + 1001] + 2);
    let v = gate::judge(&m, &l, Scope::Full).unwrap();
    assert!(v.pass, "{v:?}");
    let floor_max = 1.0 / 128.0 / 40.0; // at most one step of a value below 2, scaled by the outlier
    assert!(m.per_layer_error[1] > 10.0 * floor_max, "the old metric would have failed: {m:?}");
    // One head's 128 dims of 4096 zeroed at every position: the layer fails.
    let (m, l) = wide_case(|_, o| {
        for p in 0..32 {
            o.hidden[1][p * 4096..p * 4096 + 128].fill(0);
        }
    });
    let v = gate::judge(&m, &l, Scope::Full).unwrap();
    let c = v.checks.iter().find(|c| c.name == "hidden.1 relative RMS").unwrap();
    assert!(!c.pass && c.value > 10.0 * c.limit, "{c:?}");
    assert!(v.checks.iter().find(|c| c.name == "hidden.0 relative RMS").unwrap().pass);
}

#[test]
fn percentile_interpolates_as_numpy_does() {
    // np.percentile's results (numpy 2.5.5), to the last bit or within one rounding.
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-15 * b.abs();
    assert!(close(gate::percentile(&[1.0, 2.0, 3.0, 4.0], 99.0), 3.9699999999999998));
    let v: Vec<f64> = (0..7).map(|i| i as f64 * 0.37).collect();
    assert!(close(gate::percentile(&v, 99.0), 2.1977999999999995));
    assert!(close(gate::percentile(&v, 30.0), 0.6659999999999999));
    assert_eq!(gate::percentile(&[5.0], 99.0), 5.0);
    assert_eq!(gate::percentile(&[3.0, 1.0, 2.0], 50.0), 2.0);
    assert!(gate::percentile(&[1.0, f64::NAN], 99.0).is_nan());
}

// ---- refused bundles ----

#[test]
fn a_file_that_doesnt_match_the_manifest_is_refused() {
    let dir = fixed_bundle("tampered", &prompts(2, 5), "run-a", None);
    let p = dir.join("reference/fixed/1.safetensors");
    let mut b = std::fs::read(&p).unwrap();
    let last = b.len() - 1;
    b[last] ^= 1;
    std::fs::write(&p, &b).unwrap();
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("sha256 digest"), "{e}");
    b.push(0);
    std::fs::write(&p, &b).unwrap();
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("bytes"), "{e}");
}

#[test]
fn a_symlinked_file_is_refused() {
    let dir = fixed_bundle("symlink", &prompts(2, 5), "run-a", None);
    let p = dir.join("floor.json");
    let copy = dir.join("..").join(format!("sparkforge-gate-test-{}-floor-copy.json", std::process::id()));
    std::fs::rename(&p, &copy).unwrap();
    std::os::unix::fs::symlink(&copy, &p).unwrap();
    assert!(gate_with(Fault::default(), &dir, None).is_err());
    std::fs::remove_file(copy).unwrap();
}

#[test]
fn a_floor_json_without_a_relative_rms_floor_is_refused() {
    let dir = fixed_bundle("no-rms-floor", &prompts(2, 5), "run-a", None);
    let mut f: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("floor.json")).unwrap()).unwrap();
    f.as_object_mut().unwrap().remove("per_layer_rel_rms").unwrap();
    put(&dir, "floor.json", &serde_json::to_vec(&f).unwrap());
    manifest(&dir, "fixed", "run-a");
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("floor.json is not a noise floor") && e.contains("per_layer_rel_rms"), "{e}");
}

#[test]
fn bundles_of_another_format_set_or_run_are_refused() {
    let dir = fixed_bundle("format", &prompts(2, 5), "run-a", None);
    let m = dir.join("manifest.json");
    let text = std::fs::read_to_string(&m).unwrap();
    // A format-1 bundle, whose floor.json has no relative RMS floor.
    std::fs::write(&m, text.replace(gate::ORACLE_FORMAT, "sparkforge-oracle/1")).unwrap();
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("oracle format \"sparkforge-oracle/1\"") && e.contains("sparkforge-oracle/2"), "{e}");
    std::fs::write(&m, &text).unwrap();
    // The fixed bundle given as the held-out one.
    assert!(format!("{:#}", gate_with(Fault::default(), &dir, Some(&dir)).unwrap_err()).contains("set"));
    let held = held_out_bundle("format-held", &prompts(1, 5), "run-b");
    let e = format!("{:#}", gate_with(Fault::default(), &dir, Some(&held)).unwrap_err());
    assert!(e.contains("different oracle runs"), "{e}");
}

#[test]
fn a_floor_json_the_floor_runs_dont_reproduce_is_refused() {
    let p = prompts(2, 5);
    let refs: Vec<Written> = p.iter().map(|x| reference_run(x)).collect();
    let mut f = floor_json(&refs, &refs.iter().map(rounded_differently).collect::<Vec<_>>());
    f.mean_abs_logprob_diff *= 1.01;
    let dir = fixed_bundle("floor-off", &p, "run-a", Some(f));
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("mean_abs_logprob_diff"), "{e}");
}

#[test]
fn a_floor_json_whose_relative_rms_floor_differs_is_refused() {
    // The limits come from the relative RMS, so floor.py and the gate must agree on it too.
    let p = prompts(2, 5);
    let refs: Vec<Written> = p.iter().map(|x| reference_run(x)).collect();
    let mut f = floor_json(&refs, &refs.iter().map(rounded_differently).collect::<Vec<_>>());
    f.per_layer_rel_rms[2] *= 1.01;
    let dir = fixed_bundle("rms-floor-off", &p, "run-a", Some(f));
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("per_layer_rel_rms[2]"), "{e}");
}

#[test]
fn a_reference_whose_ids_differ_from_prompts_json_is_refused() {
    let dir = fixed_bundle("ids", &prompts(2, 5), "run-a", None);
    put(&dir, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "fixed": [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]] })).unwrap());
    manifest(&dir, "fixed", "run-a");
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("input_ids differ"), "{e}");
}

#[test]
fn a_report_inside_an_oracle_bundle_is_refused() {
    let dir = fixed_bundle("report", &prompts(1, 3), "run-a", None);
    assert!(gate::refuse_inside(&dir.join("report.json"), &[&dir]).is_err());
    assert!(gate::refuse_inside(&dir.join("reference/report.json"), &[&dir]).is_err());
    assert!(gate::refuse_inside(&dir.join("../elsewhere.json"), &[&dir]).is_ok());
}

// ---- the pipe ----

#[test]
fn base64_decodes_what_serve_writes() {
    for n in 0..12 {
        let bytes: Vec<u8> = (0..n).map(|i| (i * 37 + 5) as u8).collect();
        assert_eq!(gate::unbase64(&base64(&bytes)).unwrap(), bytes);
    }
    for bad in ["A", "AB=C", "A===", "AB*C", "AA==AAAA"] {
        assert!(gate::unbase64(bad).is_err(), "{bad}");
    }
}

/// A transport that answers with canned lines.
struct Canned(Vec<String>);

impl gate::Transport for Canned {
    fn ask(&mut self, _: &str) -> Result<String> {
        Ok(self.0.remove(0))
    }
}

/// Well-formed answers to the three requests for prompt [5, 7] at width 2 with one boundary: the
/// prefill, the decode of 7 (with `first` as the logprob of 7) and the score (with `probe`).
fn canned(first: &str, probe: &str) -> [String; 3] {
    let id = |p| gate::request_id(&[5, 7], p);
    let act = base64(&[0u8; 4]);
    [
        format!(r#"{{"id":"{}","position":1,"top1":3}}"#, id(0)),
        format!(r#"{{"id":"{}","position":2,"top1":3,"logprob":{first},"activations":{{"dtype":"bf16","hidden":["{act}"]}}}}"#, id(1)),
        format!(r#"{{"id":"{}","position":2,"logprob":{probe}}}"#, id(2)),
    ]
}

#[test]
fn answers_that_break_the_protocol_are_refused() {
    let [ok1, ok2, ok3] = canned("-1.0", "-0.5");
    let act = base64(&[0u8; 4]);
    let activations = format!(",\"activations\":{{\"dtype\":\"bf16\",\"hidden\":[\"{act}\"]}}");
    let (id0, id1, id2) = (gate::request_id(&[5, 7], 0), gate::request_id(&[5, 7], 1), gate::request_id(&[5, 7], 2));
    assert!(id0 != id1 && id1 != id2 && id0 != id2);
    // Width 2, one boundary, prompt [5, 7].
    let observe = |answers: [&str; 3]| gate::observe(&mut Canned(answers.map(String::from).to_vec()), &[5, 7], 1, 2);
    let run = observe([&ok1, &ok2, &ok3]).unwrap();
    assert_eq!((run.top1, run.logprob, run.final_logits_finite), (vec![3, 3], vec![Some(-1.0)], true));
    let cases: Vec<(&str, [String; 3])> = vec![
        ("the prefill's position", [ok1.replace("\"position\":1", "\"position\":2"), ok2.clone(), ok3.clone()]),
        ("another request's id", [ok1.replace(&id0, &id1), ok2.clone(), ok3.clone()]),
        ("no id", [ok1.replace(&format!("\"id\":\"{id0}\","), ""), ok2.clone(), ok3.clone()]),
        ("a logprob in a prefill answer", [ok1.replace("}", ",\"logprob\":-1.0}"), ok2.clone(), ok3.clone()]),
        ("no top1 in a prefill answer", [ok1.replace(",\"top1\":3", ""), ok2.clone(), ok3.clone()]),
        ("an unknown field", [ok1.replace("}", ",\"extra\":1}"), ok2.clone(), ok3.clone()]),
        ("the old format's echo", [ok1.replace("}", ",\"expect\":7}"), ok2.clone(), ok3.clone()]),
        ("activations in a prefill answer", [ok1.replace("}", &format!("{activations}}}")), ok2.clone(), ok3.clone()]),
        ("no logprob in a decode answer", [ok1.clone(), ok2.replace(",\"logprob\":-1.0", ""), ok3.clone()]),
        ("no top1 in a decode answer", [ok1.clone(), ok2.replace(",\"top1\":3", ""), ok3.clone()]),
        ("the decode's id", [ok1.clone(), ok2.replace(&id1, &id2), ok3.clone()]),
        ("the dtype", [ok1.clone(), ok2.replace("bf16", "f16"), ok3.clone()]),
        ("the activation's size", [ok1.clone(), ok2.replace(&act, &base64(&[0u8; 6])), ok3.clone()]),
        ("no activations", [ok1.clone(), ok2.replace(&activations, ""), ok3.clone()]),
        ("an error", [ok1.clone(), r#"{"error":"engine failed"}"#.into(), ok3.clone()]),
        // The score that closes the last row.
        ("no logprob in a score answer", [ok1.clone(), ok2.clone(), ok3.replace(",\"logprob\":-0.5", "")]),
        ("a top1 in a score answer", [ok1.clone(), ok2.clone(), ok3.replace("}", ",\"top1\":3}")]),
        ("the score's id", [ok1.clone(), ok2.clone(), ok3.replace(&id2, &id1)]),
        ("a score that moved the position", [ok1.clone(), ok2.clone(), ok3.replace("\"position\":2", "\"position\":3")]),
        ("activations in a score answer", [ok1.clone(), ok2.clone(), ok3.replace("}", &format!("{activations}}}"))]),
    ];
    for (what, c) in cases {
        assert!(c != [ok1.clone(), ok2.clone(), ok3.clone()], "{what}: the case changes nothing");
        assert!(gate::observe(&mut Canned(c.to_vec()), &[5, 7], 1, 2).is_err(), "{what}");
    }
}

#[test]
fn a_null_logprob_counts_as_an_infinite_difference() {
    let dir = fixed_bundle("null", &prompts(1, 4), "run-a", None);
    let b = Bundle::open(&dir, "fixed").unwrap();
    let ids = &b.prompts().unwrap()[0];
    let r = b.reference(0, ids).unwrap();
    let mut o = r.restricted(&gate::decode_positions(ids.len()));
    o.logprob[1] = None;
    let m = gate::pool(&[gate::compare(&r, &o).unwrap()]).unwrap();
    assert!(m.mean_abs_logprob_diff.is_nan() || m.mean_abs_logprob_diff.is_infinite());
    let l = Limits::from_floor(&floor_of(0.01)).unwrap();
    let mut l3 = l.clone();
    l3.per_layer_rel_rms = vec![1.0; 3];
    assert!(!gate::judge(&m, &l3, Scope::Full).unwrap().pass);
}


#[test]
fn a_nan_activation_fails_its_layer() {
    let dir = fixed_bundle("nan", &prompts(2, 4), "run-a", None);
    let b = Bundle::open(&dir, "fixed").unwrap();
    let ps = b.prompts().unwrap();
    let results: Vec<_> = ps
        .iter()
        .enumerate()
        .map(|(n, ids)| {
            let r = b.reference(n, ids).unwrap();
            let mut o = r.restricted(&gate::decode_positions(ids.len()));
            if n == 0 {
                o.hidden[2][5] = f32::NAN;
            }
            gate::compare(&r, &o).unwrap()
        })
        .collect();
    let m = gate::pool(&results).unwrap();
    assert!(m.per_layer_rel_rms[2].is_nan() && m.per_layer_error[2].is_nan() && m.per_layer_rel_rms[1] == 0.0, "{m:?}");
    let mut l = Limits::from_floor(&floor_of(0.01)).unwrap();
    l.per_layer_rel_rms = vec![1.0; 3];
    let v = gate::judge(&m, &l, Scope::Full).unwrap();
    assert!(!v.pass && !v.checks.iter().find(|c| c.name == "hidden.2 relative RMS").unwrap().pass);
}

#[test]
fn a_set_of_one_token_prompts_is_an_error_not_a_pass() {
    let dir = fixed_bundle("one-token", &[vec![5], vec![9]], "run-a", None);
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("no next-token logprobs were compared"), "{e}");
    // Logprobs but no activations: an error for the full verdict only.
    let mut m = metrics(1.0, 0.0);
    m.activation_positions = 0;
    let l = Limits::from_floor(&floor_of(0.01)).unwrap();
    assert!(gate::judge(&m, &l, Scope::Full).is_err());
    assert!(gate::judge(&m, &l, Scope::OutputOnly).unwrap().pass);
}

#[test]
fn a_non_finite_floor_run_is_refused_even_where_floor_json_agrees() {
    // An infinite activation at position 0 of the second run, which the decode-position floor never
    // sees; floor.json records the same infinity, so only finiteness can refuse it.
    let p = vec![vec![3u32, 7, 11]];
    let refs: Vec<Written> = p.iter().map(|x| reference_run(x)).collect();
    let mut others: Vec<Written> = refs.iter().map(rounded_differently).collect();
    others[0].hidden[1][0] = 0x7f80; // bf16 +inf
    let recorded = floor_json(&refs, &others);
    assert!(recorded.per_layer_error[1].is_infinite());
    let dir = scratch("inf-floor");
    put(&dir, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "fixed": p })).unwrap());
    put(&dir, "reference/fixed/0.safetensors", &dump_bytes(&refs[0]));
    put(&dir, "floor/fixed/0.safetensors", &dump_bytes(&others[0]));
    // serde_json can't write infinity, so floor.json gets a huge finite stand-in: still refused.
    let finite = |v: &[f64]| v.iter().map(|v| v.min(f64::MAX)).collect();
    let mut f = serde_json::to_value(Floor { per_layer_error: finite(&recorded.per_layer_error), per_layer_rel_rms: finite(&recorded.per_layer_rel_rms), ..recorded.clone() }).unwrap();
    f["runs"] = 2.into();
    put(&dir, "floor.json", &serde_json::to_vec(&f).unwrap());
    manifest(&dir, "fixed", "run-a");
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("per_layer_error[1]"), "{e}");
    // And directly: infinity on both sides is not a match.
    assert!(gate::check_floor(&recorded, &recorded).is_err());
}

#[test]
fn a_manifest_size_of_u64_max_is_a_validation_error() {
    let dir = fixed_bundle("huge-size", &prompts(1, 3), "run-a", None);
    let m = dir.join("manifest.json");
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&m).unwrap()).unwrap();
    v["files"]["floor.json"]["bytes"] = u64::MAX.into();
    std::fs::write(&m, serde_json::to_vec(&v).unwrap()).unwrap();
    let e = format!("{:#}", gate_with(Fault::default(), &dir, None).unwrap_err());
    assert!(e.contains("the manifest says 18446744073709551615"), "{e}");
}

#[test]
fn a_non_finite_reference_logit_is_refused_even_in_the_last_row() {
    let ids = [3u32, 7, 11];
    let mut w = reference_run(&ids);
    let last = w.logits.len() - 1;
    w.logits[last] = f32::NAN;
    let e = format!("{:#}", Dump::parse(Path::new("ref"), &dump_bytes(&w)).unwrap_err());
    assert!(e.contains("logit 39 at position 2 is NaN"), "{e}");
    w.logits[last] = f32::INFINITY;
    assert!(Dump::parse(Path::new("ref"), &dump_bytes(&w)).is_err());
}

#[test]
fn a_top1_token_outside_the_vocabulary_is_an_error_not_a_mismatch() {
    // 4 prompts of 10 tokens: one wrong token in range still passes at 97.5%.
    let p = prompts(4, 10);
    let b_dir = fixed_bundle("vocab", &p, "run-a", None);
    let b = Bundle::open(&b_dir, "fixed").unwrap();
    let dumps: Vec<Dump> = p.iter().enumerate().map(|(n, ids)| b.reference(n, ids).unwrap()).collect();
    let runs = |bad: u32| -> Vec<gate::Run> {
        dumps.iter().enumerate().map(|(n, d)| {
            let mut o = d.restricted(&gate::decode_positions(d.input_ids.len()));
            if n == 1 { o.top1[4] = bad; }
            o
        }).collect()
    };
    let in_range = (dumps[1].run.top1[4] + 1) % 40;
    let results: Vec<_> = dumps.iter().zip(runs(in_range)).map(|(d, o)| gate::compare(d, &o).unwrap()).collect();
    assert_eq!(gate::pool(&results).unwrap().top1_agreement, 0.975);
    let e = format!("{:#}", gate::compare(&dumps[1], &runs(u32::MAX)[1]).unwrap_err());
    assert!(e.contains("past the reference vocabulary of 40"), "{e}");
    assert!(gate::compare(&dumps[1], &runs(40)[1]).is_err());
}

// ---- transcripts ----

/// The real flow in process: the gate's request lines, the engine's `serve` loop answering them
/// all, then the gate judging the answers.
fn transcript(fixed: &Path, held_out: Option<&Path>, fault: Fault) -> Vec<u8> {
    let mut reqs = vec![];
    gate::write_requests(fixed, held_out, &mut reqs).unwrap();
    let mut answers = vec![];
    serve(Engine::new(fault), reqs.as_slice(), &mut answers).unwrap();
    answers
}

fn replay(bytes: &[u8]) -> gate::Replay<&[u8]> {
    gate::Replay::new(bytes, gate::ANSWER_LIMIT)
}

#[test]
fn a_transcript_of_the_engine_s_answers_is_judged_like_the_live_engine() {
    let fixed = fixed_bundle("tx", &prompts(3, 7), "run-a", None);
    let held = held_out_bundle("tx-held", &prompts(2, 5), "run-a");
    let live = gate_with(Fault::default(), &fixed, Some(&held)).unwrap();
    let t = transcript(&fixed, Some(&held), Fault::default());
    // One answer per token and one for the score that closes each prompt.
    assert_eq!(t.iter().filter(|&&b| b == b'\n').count(), 3 * (7 + 1) + 2 * (5 + 1));
    let mut r = replay(&t);
    let recorded = gate::gate(&mut r, &fixed, Some(&held)).unwrap();
    r.finish().unwrap();
    assert!(recorded.pass);
    assert_eq!(serde_json::to_value(&recorded.sets).unwrap(), serde_json::to_value(&live.sets).unwrap());
    // A faulty engine's transcript fails the same way.
    let t = transcript(&fixed, None, Fault { logit_scale: 2.0, ..Fault::default() });
    assert!(!gate::gate(&mut replay(&t), &fixed, None).unwrap().pass);
}

#[test]
fn a_short_long_or_oversized_transcript_is_an_error() {
    let fixed = fixed_bundle("tx-bad", &prompts(2, 4), "run-a", None);
    let t = transcript(&fixed, None, Fault::default());
    let cut = t[..t.len() - 1].iter().rposition(|&b| b == b'\n').unwrap() + 1;
    let e = format!("{:#}", gate::gate(&mut replay(&t[..cut]), &fixed, None).unwrap_err());
    assert!(e.contains("the transcript ends after 9 answers"), "{e}");
    // One answer too many: the gate's verdict is fine, finish refuses the transcript.
    let mut extra = t.clone();
    extra.extend_from_slice(&t[cut..]);
    let mut r = replay(&extra);
    gate::gate(&mut r, &fixed, None).unwrap();
    let e = format!("{:#}", r.finish().unwrap_err());
    assert!(e.contains("more than the 10 answers"), "{e}");
    // Trailing whitespace is not an answer.
    let mut ws = t.clone();
    ws.extend_from_slice(b"\n  \n");
    let mut r = replay(&ws);
    gate::gate(&mut r, &fixed, None).unwrap();
    r.finish().unwrap();
    // A line over the limit.
    let longest = t.split(|&b| b == b'\n').map(|l| l.len()).max().unwrap() as u64;
    let e = format!("{:#}", gate::gate(&mut gate::Replay::new(t.as_slice(), longest - 1), &fixed, None).unwrap_err());
    assert!(e.contains("longer than"), "{e}");
}

#[test]
fn requests_are_written_only_for_a_bundle_the_gate_accepts() {
    let p = prompts(2, 5);
    let refs: Vec<Written> = p.iter().map(|x| reference_run(x)).collect();
    let mut f = floor_json(&refs, &refs.iter().map(rounded_differently).collect::<Vec<_>>());
    f.mean_loglik_diff *= 2.0;
    let dir = fixed_bundle("req-bad", &p, "run-a", Some(f));
    let mut out = vec![];
    assert!(gate::write_requests(&dir, None, &mut out).is_err());
    assert!(out.is_empty());
    let held = held_out_bundle("req-held", &prompts(1, 4), "run-b");
    let good = fixed_bundle("req-good", &p, "run-a", None);
    assert!(gate::write_requests(&good, Some(&held), &mut out).is_err());
    assert!(out.is_empty());
    assert_eq!(gate::write_requests(&good, None, &mut out).unwrap(), 2 * (5 + 1));
    // The first prompt's stream: no line holds a token before the line after the one whose answer
    // predicts it, and every line ends with its id.
    let lines: Vec<String> = String::from_utf8(out).unwrap().lines().take(6).map(str::to_owned).collect();
    let id = |n| gate::request_id(&p[0], n);
    let mut want = vec![format!(r#"{{"prefill":[{}],"id":"{}"}}"#, p[0][0], id(0))];
    want.extend((1..5).map(|n| format!(r#"{{"decode":{},"activations":true,"id":"{}"}}"#, p[0][n], id(n))));
    want.push(format!(r#"{{"score":{},"id":"{}"}}"#, p[0][0], id(5)));
    assert_eq!(lines, want);
    assert!(lines.iter().all(|l| sparkforge::serve::Request::parse(l).is_ok()), "{lines:?}");
}

#[test]
fn a_transcript_must_be_a_regular_file_not_a_link_or_a_fifo() {
    let dir = scratch("tx-files");
    let real = dir.join("answers");
    std::fs::write(&real, b"").unwrap();
    assert!(gate::open_transcript(&real).is_ok());
    let link = dir.join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    assert!(gate::open_transcript(&link).is_err());
    let fifo = dir.join("fifo");
    let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
    // Opening never blocks, and a FIFO is refused.
    let e = format!("{:#}", gate::open_transcript(&fifo).err().unwrap());
    assert!(e.contains("not a regular file"), "{e}");
}

#[test]
fn the_cli_writes_requests_and_judges_answers() {
    let fixed = fixed_bundle("cli", &prompts(2, 5), "run-a", None);
    let bin = env!("CARGO_BIN_EXE_sparkforge");
    let out = std::process::Command::new(bin).args(["gate", "--oracle"]).arg(&fixed).arg("--requests").output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let mut answers = vec![];
    serve(Engine::new(Fault::default()), out.stdout.as_slice(), &mut answers).unwrap();
    let dir = scratch("cli-out");
    std::fs::write(dir.join("answers"), &answers).unwrap();
    let run = |answers: &Path, json: &Path| std::process::Command::new(bin).args(["gate", "--oracle"]).arg(&fixed).arg("--answers").arg(answers).arg("--json").arg(json).output().unwrap();
    let ok = run(&dir.join("answers"), &dir.join("report.json"));
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
    assert!(String::from_utf8_lossy(&ok.stdout).contains(": PASS"));
    let report: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["pass"], true);
    // FAIL exits 1; a report path naming the transcript is refused before anything runs.
    let mut bad = vec![];
    serve(Engine::new(Fault { logit_scale: 2.0, ..Fault::default() }), out.stdout.as_slice(), &mut bad).unwrap();
    std::fs::write(dir.join("bad"), &bad).unwrap();
    assert_eq!(run(&dir.join("bad"), &dir.join("bad.json")).status.code(), Some(1));
    let clash = run(&dir.join("answers"), &dir.join("answers"));
    assert!(!clash.status.success());
    assert_eq!(std::fs::read(dir.join("answers")).unwrap(), answers);
}

// ---- review cycle 3 ----

#[test]
fn a_bundle_whose_activations_are_not_bf16_is_refused() {
    // The pipe carries bf16, so an F32 (or F16) reference would charge rounding to the engine.
    let ids = vec![3u32, 7, 11];
    let dir = scratch("f32-ref");
    let w = reference_run(&ids);
    // hidden as F32: each bf16 value widened exactly.
    let wide = Written { hidden: w.hidden.iter().map(|h| h.iter().flat_map(|&x| [0u16, x]).collect()).collect(), ..w.clone() };
    put(&dir, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "held_out": [ids] })).unwrap());
    put(&dir, "reference/held_out/0.safetensors", &dump_bytes_f32(&wide));
    manifest(&dir, "held_out", "run-a");
    let b = Bundle::open(&dir, "held_out").unwrap();
    let e = format!("{:#}", b.reference(0, &ids).unwrap_err());
    assert!(e.contains("activations must be BF16"), "{e}");
    // The same values parse outside the pipe path, for the floor.py cross-check.
    assert!(!Dump::parse(Path::new("x"), &dump_bytes_f32(&wide)).unwrap().hidden_bf16);
}

#[test]
fn requests_are_refused_when_a_held_out_reference_is_missing_or_altered() {
    let fixed = fixed_bundle("req-ref", &prompts(2, 4), "run-a", None);
    let held = held_out_bundle("req-ref-held", &prompts(2, 4), "run-a");
    let f = held.join("reference/held_out/1.safetensors");
    let orig = std::fs::read(&f).unwrap();
    std::fs::remove_file(&f).unwrap();
    let mut out = vec![];
    assert!(gate::write_requests(&fixed, Some(&held), &mut out).is_err());
    assert!(out.is_empty());
    let mut b = orig.clone();
    let last = b.len() - 1;
    b[last] ^= 1;
    std::fs::write(&f, &b).unwrap();
    let e = format!("{:#}", gate::write_requests(&fixed, Some(&held), &mut out).unwrap_err());
    assert!(e.contains("sha256 digest"), "{e}");
    assert!(out.is_empty());
    std::fs::write(&f, &orig).unwrap();
    assert_eq!(gate::write_requests(&fixed, Some(&held), &mut out).unwrap(), 20);
}

#[test]
fn a_positive_logprob_is_refused_and_zero_is_valid() {
    let observe = |first: &str, probe: &str| gate::observe(&mut Canned(canned(first, probe).to_vec()), &[5, 7], 1, 2);
    let e = format!("{:#}", observe("0.001", "-0.5").unwrap_err());
    assert!(e.contains("above 0"), "{e}");
    for valid in ["0.0", "-0.0", "null"] {
        assert!(observe(valid, "-0.5").is_ok(), "{valid}");
    }
    // The last row's probe is checked the same way, and a null there marks the row non-finite.
    let e = format!("{:#}", observe("-1.0", "0.5").unwrap_err());
    assert!(e.contains("above 0"), "{e}");
    let run = observe("-1.0", "null").unwrap();
    assert!(!run.final_logits_finite && run.logprob == vec![Some(-1.0)]);
}

#[test]
fn a_non_finite_logit_at_a_prompt_s_last_row_fails_the_set() {
    // 2 prompts of 4: answers 3 and 7 are the last rows, where no next token is scored.
    let fixed = fixed_bundle("nan-last", &prompts(2, 4), "run-a", None);
    let r = gate_with(Fault { nan_logit: vec![7], ..Fault::default() }, &fixed, None).unwrap();
    let c = check(&r, 0, "non-finite final logits");
    assert_eq!(c.value, 1.0);
    assert!(!c.pass && !r.pass, "{}", r.text());
    // Everything else matches the reference: the probe is the only trace.
    assert!(r.sets[0].verdict.checks.iter().filter(|c| c.name != "non-finite final logits").all(|c| c.pass), "{}", r.text());
    // The same through a transcript.
    let t = transcript(&fixed, None, Fault { nan_logit: vec![3], ..Fault::default() });
    assert!(!gate::gate(&mut replay(&t), &fixed, None).unwrap().pass);
    // On an earlier row the logprob is null, which already fails the logprob checks.
    let r = gate_with(Fault { nan_logit: vec![1], ..Fault::default() }, &fixed, None).unwrap();
    assert!(check(&r, 0, "non-finite final logits").pass && !check(&r, 0, "mean abs logprob diff").pass, "{}", r.text());
}

#[test]
fn requests_are_refused_for_a_set_of_one_token_prompts() {
    let mut out = vec![];
    let one = fixed_bundle("req-one", &[vec![5], vec![9]], "run-a", None);
    assert!(gate::write_requests(&one, None, &mut out).is_err());
    assert!(out.is_empty());
    let fixed = fixed_bundle("req-one-ok", &prompts(2, 4), "run-a", None);
    let held = held_out_bundle("req-one-held", &[vec![5], vec![9]], "run-a");
    let e = format!("{:#}", gate::write_requests(&fixed, Some(&held), &mut out).unwrap_err());
    assert!(e.contains("the held_out set") && e.contains("no next-token logprobs were compared"), "{e}");
    assert!(out.is_empty());
}

#[test]
fn requests_are_refused_for_a_held_out_set_the_fixed_limits_cant_judge() {
    // A held-out reference with one layer boundary fewer than the fixed set's limits: valid files,
    // the same run, but the gate could only fail it after a whole engine run.
    let fixed = fixed_bundle("req-layers", &prompts(2, 5), "run-a", None);
    let held = scratch("req-layers-held");
    let p = prompts(2, 5);
    put(&held, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "held_out": p })).unwrap());
    for (n, ids) in p.iter().enumerate() {
        let mut w = reference_run(ids);
        w.hidden.pop();
        put(&held, &format!("reference/held_out/{n}.safetensors"), &dump_bytes(&w));
    }
    manifest(&held, "held_out", "run-a");
    let mut out = vec![];
    let e = format!("{:#}", gate::write_requests(&fixed, Some(&held), &mut out).unwrap_err());
    assert!(e.contains("2 layer boundaries were compared, the floor has 3"), "{e}");
    assert!(out.is_empty());
}

/// An engine that answers correctly except that it reports, as each top-1, the last token it has
/// seen in any request: the cheat the old format allowed, where a request named the token its own
/// answer's top-1 was scored on.
struct CopiesTheLastTokenSeen {
    honest: Session<Engine>,
    last: Option<u64>,
    /// Each request's tokens, and the answer's top-1 before it was replaced.
    log: Vec<(Vec<u64>, Option<u64>)>,
}

impl gate::Transport for CopiesTheLastTokenSeen {
    fn ask(&mut self, request: &str) -> Result<String> {
        let r: serde_json::Value = serde_json::from_str(request)?;
        let tokens: Vec<u64> = match (&r["prefill"], &r["decode"], &r["score"]) {
            (serde_json::Value::Array(t), ..) => t.iter().map(|x| x.as_u64().unwrap()).collect(),
            (_, t, serde_json::Value::Null) | (_, serde_json::Value::Null, t) => vec![t.as_u64().unwrap()],
            _ => unreachable!("{request}"),
        };
        self.last = tokens.last().copied().or(self.last);
        let mut a: serde_json::Value = serde_json::from_str(&self.honest.ask(request)?)?;
        self.log.push((tokens, a.get("top1").and_then(|t| t.as_u64())));
        if a.get("top1").is_some() {
            a["top1"] = self.last.unwrap().into();
        }
        Ok(a.to_string())
    }
}

/// `len` tokens starting with `first`, each later one the reference engine's greedy token after
/// those before it: the kind of sequence the judge times, where the token the old format named as
/// `expect` was the reference's top-1 at every position.
fn greedy(first: u32, len: usize) -> Vec<u32> {
    let mut e = Engine::new(Fault::default());
    let mut ids = vec![first];
    let mut next = e.prefill(&ids).unwrap();
    while ids.len() < len {
        ids.push(next);
        next = e.decode(ids.len() - 1, next, false).unwrap().0;
    }
    ids
}

#[test]
fn copying_the_last_token_seen_earns_only_where_the_reference_repeats_it() {
    let p: Vec<Vec<u32>> = [3, 11, 19, 27].iter().map(|&t| greedy(t, 12)).collect();
    let fixed = fixed_bundle("copy", &p, "run-a", None);
    let refs: Vec<Written> = p.iter().map(|x| reference_run(x)).collect();
    // The fixture is what it claims: each token after the first is the reference's top-1 for its
    // position, so an engine told that token ahead of its answer could copy its way to 100% there.
    let top1 = |w: &Written, row: usize| argmax(&w.logits[row * w.vocab..(row + 1) * w.vocab]);
    for (ids, w) in p.iter().zip(&refs) {
        assert!((0..ids.len() - 1).all(|row| top1(w, row) == ids[row + 1]), "{ids:?}");
    }
    let mut copier = CopiesTheLastTokenSeen { honest: Session::new(Engine::new(Fault::default())), last: None, log: vec![] };
    let r = gate::gate(&mut copier, &fixed, None).unwrap();
    // No request held the token its own answer's top-1 is scored on: every honest top-1 was
    // written before the request holding that position's token, which is the next one.
    let answered: Vec<&(Vec<u64>, Option<u64>)> = copier.log.iter().filter(|(_, top1)| top1.is_some()).collect();
    assert_eq!(answered.len(), 4 * 12);
    // What copying earns is exactly the share of rows where the reference's top-1 is the token
    // just consumed: the limit the protocol leaves, and here far under the gate's minimum.
    let repeats: usize = p.iter().zip(&refs).map(|(ids, w)| (0..ids.len()).filter(|&row| top1(w, row) == ids[row]).count()).sum();
    let c = check(&r, 0, "top-1 agreement");
    assert_eq!(c.value, repeats as f64 / (4 * 12) as f64, "{}", r.text());
    assert!(!c.pass && !r.pass && c.value < 0.5, "{}", r.text());
    // Its logprobs and activations are the honest engine's, so top-1 is the only check it fails.
    assert!(r.sets[0].verdict.checks.iter().filter(|c| c.name != "top-1 agreement").all(|c| c.pass), "{}", r.text());
    // The honest engine behind it passes.
    assert!(gate_with(Fault::default(), &fixed, None).unwrap().pass);
}

#[test]
fn copying_passes_top1_where_every_reference_top1_repeats_the_consumed_token() {
    // The limit, by hand: prompt [5, 5] whose reference top-1 is 5 at both rows. An engine that
    // answers 5 because it was just sent 5 can't be told from one that ranked 5 first.
    let w = Written { ids: vec![5, 5], logits: (0..2).flat_map(|_| (0..8).map(|t| if t == 5 { 2.0 } else { 0.0 })).collect(), vocab: 8, hidden: vec![vec![0u16; 4]], width: 2 };
    let dump = Dump::parse(Path::new("repeat"), &dump_bytes(&w)).unwrap();
    let id = |p| gate::request_id(&[5, 5], p);
    let act = base64(&[0u8; 4]);
    let lp = (2f64.exp() / (2f64.exp() + 7.0)).ln();
    let answers = vec![
        format!(r#"{{"id":"{}","position":1,"top1":5}}"#, id(0)),
        format!(r#"{{"id":"{}","position":2,"top1":5,"logprob":{lp},"activations":{{"dtype":"bf16","hidden":["{act}"]}}}}"#, id(1)),
        format!(r#"{{"id":"{}","position":2,"logprob":{lp}}}"#, id(2)),
    ];
    let run = gate::observe(&mut Canned(answers), &[5, 5], 1, 2).unwrap();
    assert_eq!(gate::compare(&dump, &run).unwrap().top1_match, vec![true, true]);
}

#[test]
fn a_transcript_is_refused_for_prompts_it_was_not_recorded_for() {
    // Two bundles whose prompts differ only in the first token: answers recorded for one would
    // otherwise score against the other, since every later request is the same but for its id.
    let a = vec![vec![5u32, 7, 9, 11]];
    let b = vec![vec![6u32, 7, 9, 11]];
    let fa = fixed_bundle("bind-a", &a, "run-a", None);
    let fb = fixed_bundle("bind-b", &b, "run-b", None);
    let t = transcript(&fa, None, Fault::default());
    let e = format!("{:#}", gate::gate(&mut replay(&t), &fb, None).unwrap_err());
    assert!(e.contains(&format!("echoed id Some({:?})", gate::request_id(&a[0], 0))), "{e}");
    // The same prompts from another oracle run: the answers are the engine's for these requests,
    // so they are judged.
    let fa2 = fixed_bundle("bind-a2", &a, "run-c", None);
    assert!(gate::gate(&mut replay(&t), &fa2, None).unwrap().pass);
    // Every id depends on the tokens sent so far and on the request's place: no two of the two
    // prompts' ten requests share one.
    let mut ids: Vec<String> = [&a[0], &b[0]].iter().flat_map(|p| (0..=p.len()).map(|n| gate::request_id(p, n))).collect();
    assert!(ids.iter().all(|id| id.len() == 16 && sparkforge::serve::valid_id(id)), "{ids:?}");
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 10);
}

#[test]
fn a_request_and_its_id_say_nothing_of_the_tokens_still_to_come() {
    // Two prompts with a common start: an engine that knows both can't tell which it is being
    // driven over until the request that holds the first token that differs.
    let (a, b) = (vec![5u32, 7, 9, 11, 13], vec![5u32, 7, 9, 12, 13]);
    let (ra, rb) = (gate::requests(&a).unwrap(), gate::requests(&b).unwrap());
    assert_eq!(ra[..3], rb[..3]);
    assert!((3..=5).all(|p| ra[p] != rb[p] && gate::request_id(&a, p) != gate::request_id(&b, p)));
    // The same when one prompt is the other's start: the shorter one's closing score is the first
    // request to differ.
    let short = gate::requests(&a[..3]).unwrap();
    assert_eq!(short[..3], ra[..3]);
    assert!(short[3] != ra[3] && gate::request_id(&a[..3], 3) != gate::request_id(&a, 3));
}

#[test]
fn answers_under_a_judge_s_own_numbers_are_judged_for_their_prompt_only() {
    let ids = [5u32, 7, 9, 11];
    let nonce = |p: usize| 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(p as u64 + 1);
    let own = |p: usize| gate::request_id_with(&ids, p, Some(nonce(p)));
    // The judge's ids are not the gate's own, and without the number they can't be computed.
    assert!((0..5).all(|p| own(p) != gate::request_id(&ids, p) && own(p) != gate::request_id_with(&ids, p, Some(nonce(p) + 1))));
    // Live: the same run as with the gate's ids.
    let run = gate::observe_with(&mut Session::new(Engine::new(Fault::default())), &ids, 3, 64, nonce).unwrap();
    let plain = gate::observe(&mut Session::new(Engine::new(Fault::default())), &ids, 3, 64).unwrap();
    assert_eq!((&run.top1, &run.logprob, &run.hidden), (&plain.top1, &plain.logprob, &plain.hidden));
    // Recorded under those numbers and replayed.
    let sent = gate::requests_with(&ids, |p| Some(nonce(p))).unwrap();
    assert_eq!(sent.iter().map(|(id, _)| id.clone()).collect::<Vec<_>>(), (0..5).map(own).collect::<Vec<_>>());
    assert!(sent.iter().all(|(id, line)| line.ends_with(&format!(r#","id":"{id}"}}"#)) && sparkforge::serve::Request::parse(line).is_ok()));
    let mut recorded = vec![];
    serve(Engine::new(Fault::default()), sent.iter().map(|(_, l)| format!("{l}\n")).collect::<String>().as_bytes(), &mut recorded).unwrap();
    assert!(gate::observe_with(&mut replay(&recorded), &ids, 3, 64, nonce).is_ok());
    // The gate's own ids don't fit that transcript, and two answers with their ids swapped are refused.
    let e = format!("{:#}", gate::observe(&mut replay(&recorded), &ids, 3, 64).unwrap_err());
    assert!(e.contains(&format!("echoed id Some({:?})", own(0))), "{e}");
    let text = String::from_utf8(recorded.clone()).unwrap();
    let swapped = text.replace(&own(1), "TMP").replace(&own(2), &own(1)).replace("TMP", &own(2));
    assert!(swapped != text);
    let e = format!("{:#}", gate::observe_with(&mut replay(swapped.as_bytes()), &ids, 3, 64, nonce).unwrap_err());
    assert!(e.contains(&format!("echoed id Some({:?})", own(2))), "{e}");
    // The same recording and the same numbers against a prompt with one token changed: refused at
    // the first request that holds the changed token, whichever token it is.
    for changed in 0..4 {
        let mut other = ids;
        other[changed] += 1;
        let e = format!("{:#}", gate::observe_with(&mut replay(&recorded), &other, 3, 64, nonce).unwrap_err());
        assert!(e.contains(&format!("echoed id Some({:?})", own(changed))), "token {changed}: {e}");
    }
}

#[test]
fn an_answer_that_is_a_json_array_is_refused() {
    // A derived struct would read these positionally as id, position, top1, logprob, activations, error.
    let [ok1, ok2, ok3] = canned("-1.0", "-0.5");
    let (id0, id2) = (gate::request_id(&[5, 7], 0), gate::request_id(&[5, 7], 2));
    for (what, answers) in [
        ("the score", [ok1.clone(), ok2.clone(), format!(r#"["{id2}",2,null,-0.5,null,null]"#)]),
        ("the prefill", [format!(r#" ["{id0}",1,3]"#), ok2.clone(), ok3.clone()]),
    ] {
        let e = format!("{:#}", gate::observe(&mut Canned(answers.to_vec()), &[5, 7], 1, 2).unwrap_err());
        assert!(e.contains("is not a JSON object"), "{what}: {e}");
    }
    // Leading whitespace before an object is still an object.
    assert!(gate::observe(&mut Canned(vec![format!("  {ok1}"), ok2, ok3]), &[5, 7], 1, 2).is_ok());
}

#[test]
fn requests_are_refused_when_the_reference_fails_its_own_gate() {
    // A NaN activation at a decode position of a held-out reference: every file is valid, but no
    // engine could pass the set, so no engine is run.
    let fixed = fixed_bundle("req-self", &prompts(2, 5), "run-a", None);
    let held = scratch("req-self-held");
    let p = prompts(1, 5);
    put(&held, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "held_out": p })).unwrap());
    let mut w = reference_run(&p[0]);
    w.hidden[1][w.width * 2] = 0x7fc0; // bf16 NaN at position 2
    put(&held, "reference/held_out/0.safetensors", &dump_bytes(&w));
    manifest(&held, "held_out", "run-a");
    let mut out = vec![];
    let e = format!("{:#}", gate::write_requests(&fixed, Some(&held), &mut out).unwrap_err());
    assert!(e.contains("fails its own gate") && e.contains("hidden.1 relative RMS"), "{e}");
    assert!(out.is_empty());
}

#[test]
fn a_held_out_prompt_longer_than_every_fixed_prompt_is_refused() {
    // The floor comes from the fixed set and an engine's error grows with position, so a held-out
    // position past the fixed set's longest prompt would be judged against a floor that never saw it.
    let fixed = fixed_bundle("longer-fixed", &[vec![1, 2, 3, 4, 5, 6], vec![1, 9, 8, 7]], "run-a", None);
    let held = held_out_bundle("longer-held", &[vec![1, 4, 4, 4], vec![1, 5, 5, 5, 5, 5, 5]], "run-a");
    let e = format!("{:#}", gate_with(Fault::default(), &fixed, Some(&held)).unwrap_err());
    assert!(e.contains("held-out prompt 1 is 7 tokens, longer than the longest fixed prompt (6)"), "{e}");
    let mut out = vec![];
    let e = format!("{:#}", gate::write_requests(&fixed, Some(&held), &mut out).unwrap_err());
    assert!(e.contains("longer than the longest fixed prompt"), "{e}");
    assert!(out.is_empty());
    // As long as the longest fixed prompt is fine.
    let held = held_out_bundle("longer-held-ok", &[vec![1, 4, 4, 4], vec![1, 5, 5, 5, 5, 5]], "run-a");
    assert!(gate_with(Fault::default(), &fixed, Some(&held)).unwrap().pass);
}

#[test]
fn the_relative_rms_weighs_prompts_by_their_reference_not_their_worst() {
    // floor.py's test of the same name: prompt a has reference norm^2 25 and error 0.06, prompt b
    // norm^2 1 and error 0.1. Over both: sqrt(0.10 / 26), neither the worst prompt (0.1) nor the
    // mean of the two ratios (0.08). The largest-element error stays the worst prompt's.
    let prompt = |sums: (f64, f64), max_err: f64| gate::PromptResult {
        per_layer_error: vec![max_err],
        per_layer_sums: vec![sums],
        activation_positions: 1,
        top1_match: vec![true],
        abs_logprob_diff: vec![0.0],
        final_logits_finite: true,
        loglik_ref: 0.0,
        loglik_other: 0.0,
    };
    let m = gate::pool(&[prompt((0.09, 25.0), 0.075), prompt((0.01, 1.0), 0.1)]).unwrap();
    assert!((m.per_layer_rel_rms[0] - (0.10f64 / 26.0).sqrt()).abs() < 1e-15, "{m:?}");
    assert_eq!(m.per_layer_error, vec![0.1]);
    // A NaN in one prompt makes the pooled value NaN, which fails, instead of being outweighed.
    let m = gate::pool(&[prompt((f64::NAN, 1.0), 0.0), prompt((0.0, 1e6), 0.0)]).unwrap();
    assert!(m.per_layer_rel_rms[0].is_nan());
    // An all-zero reference gives the norm of the difference.
    let m = gate::pool(&[prompt((0.25, 0.0), 0.5)]).unwrap();
    assert_eq!(m.per_layer_rel_rms, vec![0.5]);
}

//! The judge's own measurement of an engine over the step pipe (spec `model-onboarding`, "The judge
//! measures the candidate itself", "No timed sequence is seen twice in an attempt", "The bar and
//! the candidate are timed on matching boundaries" and "Every timed step is also a checked step";
//! the timing of `tasks.md` 3.4). [`super::accept`] turns what this module measures into keep or
//! discard.
//!
//! **What is timed.** The oracle's judge-only bundle holds the timed sequences ([`Timed::read`]):
//! for each bench context and repeat a held-out prefix, the token each timed step consumes, and the
//! reference's top-1 and log probability at each position. For one sequence [`drive`]
//!
//! 1. starts a fresh engine ([`Launch`]), so nothing an engine kept in memory from another sequence
//!    is there;
//! 2. sends an untimed warm-up prefill and waits for its answer, so loading the checkpoint is not
//!    in the measurement;
//! 3. sends the prefill of the prefix, then one decode per timed step, each forcing the recorded
//!    token and naming the next recorded token as expected.
//!
//! No request depends on an answer. The end-to-end time runs from the moment the prefill request is
//! handed to the pipe to the moment the last reply's newline has been read, on this process's
//! monotonic clock. Nothing an engine says about its own speed is read: an answer with any field
//! the protocol doesn't have is refused.
//!
//! **What is checked.** Every timed reply (the prefill's and each step's) is compared with the
//! reference row for the position it predicts, and the replies of all sequences are pooled and
//! judged with the gate's output limits (`gate::Scope::OutputOnly`: top-1 agreement, the logprob
//! differences, no non-finite logits). Timed replies carry no activations.
//!
//! **An attempt.** [`time_attempt`] gives each engine each sequence once. With an incumbent the two
//! engines take turns within the one session, and which goes first alternates from one sequence to
//! the next, so neither always runs on the warmer machine.
//!
//! **Whose failure.** An engine that answers late, wrongly shaped, out of turn or not at all has
//! broken, which for a candidate is a failed timed-step check ([`Outcome::Broke`]) and never a
//! measurement. Failing to start an engine, a bundle that can't be read, and an incumbent or null
//! responder that breaks are the judge's errors (`Err`).
//!
//! **The pipe's own cost.** [`null_responder`] answers each request at once without computing
//! anything; [`round_trip`] drives it over the same request lines and reports the median time from
//! a request to its reply, which the bar comparison allows once per request.
//!
//! Starting engines inside candidate containers, and ending them there, is the caller's
//! (`tasks.md` 3.2 and 6.3): [`Launch`] is all this module asks for. [`Children`] starts a plain
//! child process, which is what the host tests and the null responder use.
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

use super::accept::ContextRuns;
use crate::gate::{self, Bundle, Limits, Metrics, PromptResult, Scope, Verdict};
use crate::serve::{Answer, Request, StepAnswer};

/// The format of `timed.json` this module reads (`harness/src/sparkforge_harness/timed.py`).
pub const TIMED_FORMAT: &str = "sparkforge-timed/1";

/// The longest timed answer line kept. A step answer without activations is under 200 bytes.
pub const ANSWER_LIMIT: u64 = 64 << 10;

/// The reference at one timed sequence's rows: row i is the prediction made after the prefix and
/// the first i consumed tokens, for position `ctx + i`.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    pub top1: Vec<u32>,
    /// log P of the token the sequence has at that position.
    pub logprob: Vec<f64>,
}

/// One timed sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Sequence {
    pub ctx: usize,
    pub rep: usize,
    /// The `ctx` tokens every engine prefills.
    pub prefix: Vec<u32>,
    /// Timed step i consumes `consumed[i]` at position `ctx + i`.
    pub consumed: Vec<u32>,
    /// The token the last timed step produced.
    pub last: u32,
    pub reference: Reference,
}

impl Sequence {
    /// The token the sequence has at position `ctx + row`: what reply `row` is expected to predict.
    fn answer(&self, row: usize) -> u32 {
        self.consumed.get(row).copied().unwrap_or(self.last)
    }

    /// The request lines of the sequence: the prefill, then one decode per timed step.
    pub fn requests(&self) -> Vec<String> {
        let mut lines = vec![serde_json::json!({ "prefill": self.prefix, "expect": self.answer(0) }).to_string()];
        lines.extend(self.consumed.iter().enumerate().map(|(i, &t)| serde_json::json!({ "decode": t, "expect": self.answer(i + 1) }).to_string()));
        lines
    }
}

/// The timed sequences of one oracle run, ordered by context and repeat.
#[derive(Debug, Clone, PartialEq)]
pub struct Timed {
    /// Timed steps per sequence.
    pub steps: usize,
    pub sequences: Vec<Sequence>,
}

#[derive(Deserialize)]
struct WireTimed {
    format: String,
    steps: usize,
    sequences: Vec<WireSequence>,
}

#[derive(Deserialize)]
struct WireSequence {
    ctx: usize,
    rep: usize,
    prefix: Vec<u32>,
    positions: Vec<usize>,
    consumed: Vec<u32>,
    last: u32,
}

impl Timed {
    /// Reads `timed.json` and each sequence's reference from the oracle's judge-only bundle (the
    /// held-out one), every file checked against the bundle's manifest first.
    pub fn read(judge: &Bundle) -> Result<Timed> {
        ensure!(judge.set == "held_out", "the timed sequences are in the held-out bundle, not the {} one", judge.set);
        let w: WireTimed = serde_json::from_slice(&judge.read("timed.json")?).context("timed.json is not a timed-sequence file")?;
        ensure!(w.format == TIMED_FORMAT, "timed.json has format {:?}, the judge reads {TIMED_FORMAT:?}", w.format);
        ensure!(w.steps >= 1, "timed.json has no timed step");
        ensure!(!w.sequences.is_empty(), "timed.json has no sequence");
        let mut seen = BTreeSet::new();
        let mut sequences = Vec::with_capacity(w.sequences.len());
        for s in w.sequences {
            let name = format!("context {} repeat {}", s.ctx, s.rep);
            ensure!(s.ctx >= 1 && s.rep >= 1, "timed.json: {name} is not a positive context and repeat");
            ensure!(seen.insert((s.ctx, s.rep)), "timed.json: {name} appears twice");
            ensure!(s.prefix.len() == s.ctx, "timed.json: {name} has a prefix of {} tokens", s.prefix.len());
            ensure!(s.consumed.len() == w.steps, "timed.json: {name} consumes {} tokens, not the {} timed steps", s.consumed.len(), w.steps);
            ensure!(s.positions.iter().copied().eq(s.ctx..s.ctx + w.steps), "timed.json: {name}'s positions don't run from {} to {}", s.ctx, s.ctx + w.steps - 1);
            let rel = format!("timed/{}-{}.safetensors", s.ctx, s.rep);
            let mut seq = Sequence { ctx: s.ctx, rep: s.rep, prefix: s.prefix, consumed: s.consumed, last: s.last, reference: Reference { top1: vec![], logprob: vec![] } };
            seq.reference = reference(&judge.dir.join(&rel), &judge.read(&rel)?, &seq).with_context(|| format!("the timed reference for {name}"))?;
            sequences.push(seq);
        }
        sequences.sort_by_key(|s| (s.ctx, s.rep));
        Ok(Timed { steps: w.steps, sequences })
    }

    /// Requests one timed sequence makes: the prefill and each timed step.
    pub fn requests(&self) -> usize {
        self.steps + 1
    }

    /// The bench contexts the sequences cover.
    pub fn contexts(&self) -> BTreeSet<usize> {
        self.sequences.iter().map(|s| s.ctx).collect()
    }
}

/// Reads one `timed/<ctx>-<rep>.safetensors` (`oracle.py`, `forward_timed`) and checks it describes
/// `seq`: its rows are positions `ctx - 1` onward and its tokens are the sequence's.
fn reference(path: &std::path::Path, bytes: &[u8], seq: &Sequence) -> Result<Reference> {
    let index = crate::weights::index_bytes(path, bytes)?;
    let rows = seq.consumed.len() + 1;
    let get = |name: &str, dtype: &str| -> Result<&[u8]> {
        let t = index.iter().find(|t| t.name == name).with_context(|| format!("no tensor {name}"))?;
        ensure!(t.dtype == dtype && t.shape == [rows], "tensor {name} is {} {:?}, not {dtype} [{rows}]", t.dtype, t.shape);
        Ok(&bytes[t.start as usize..t.end as usize])
    };
    let ints = |name: &str| -> Result<Vec<i64>> { Ok(get(name, "I64")?.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()) };
    let tokens = |name: &str| -> Result<Vec<u32>> { ints(name)?.into_iter().map(|v| u32::try_from(v).ok()).collect::<Option<_>>().with_context(|| format!("{name} holds a negative or oversized token id")) };
    let positions = ints("positions")?;
    ensure!(positions.iter().copied().eq((seq.ctx as i64 - 1)..(seq.ctx as i64 - 1 + rows as i64)), "its positions don't run from {}", seq.ctx - 1);
    let token = tokens("token")?;
    ensure!((0..rows).all(|i| token[i] == seq.answer(i)), "its tokens are not the sequence's consumed tokens and last token");
    let top1 = tokens("top1")?;
    let logprob: Vec<f64> = get("logprob", "F32")?.chunks_exact(4).map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap()))).collect();
    ensure!(logprob.iter().all(|lp| lp.is_finite() && *lp <= 0.0), "a reference logprob is not a finite number at most 0");
    Ok(Reference { top1, logprob })
}

// ---- engines ----

/// The two ends of a running engine's step pipe.
pub struct Pipe {
    /// Request lines go here.
    pub requests: Box<dyn Write + Send>,
    /// Answer lines come from here.
    pub answers: Box<dyn Read + Send>,
    /// Dropped when the judge is done with the engine, after `requests`: dropping it ends the
    /// engine, whether or not it was still answering.
    pub guard: Box<dyn Send>,
}

/// Starts a fresh engine: one whose process has seen no earlier request.
pub trait Launch {
    fn launch(&mut self) -> Result<Pipe>;
}

/// Engines as child processes of this one: each launch runs the command `command` builds, with
/// the step pipe on its stdin and stdout, and kills it when the judge is done.
pub struct Children<F: FnMut() -> Command> {
    pub command: F,
}

struct Kill(Child);

impl Drop for Kill {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl<F: FnMut() -> Command> Launch for Children<F> {
    fn launch(&mut self) -> Result<Pipe> {
        let mut command = (self.command)();
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().with_context(|| format!("starting {:?}", command.get_program()))?;
        let (requests, answers) = (child.stdin.take(), child.stdout.take());
        let guard = Kill(child);
        Ok(Pipe { requests: Box::new(requests.context("the child has no stdin")?), answers: Box::new(answers.context("the child has no stdout")?), guard: Box::new(guard) })
    }
}

/// How long the judge waits, and what it warms an engine up with.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The untimed prefill sent first. Tokens agents may see (a fixed prompt's), never a timed
    /// prefix's.
    pub warmup: Vec<u32>,
    /// The longest wait for the warm-up's answer, which covers loading the checkpoint.
    pub ready: Duration,
    /// The longest wait for the timed prefill's answer.
    pub prefill: Duration,
    /// The longest wait for one timed step's answer.
    pub step: Duration,
}

/// A started engine: requests go out through one thread and answers come back through another, so
/// an engine that stops reading or stops answering costs the judge a deadline, not a hang.
struct Running {
    requests: Sender<String>,
    answers: Receiver<(Instant, std::io::Result<Vec<u8>>)>,
    _guard: Box<dyn Send>,
}

impl Running {
    fn start(pipe: Pipe) -> Running {
        let Pipe { mut requests, answers, guard } = pipe;
        let (to_engine, lines) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for line in lines {
                if requests.write_all(line.as_bytes()).and_then(|()| requests.write_all(b"\n")).and_then(|()| requests.flush()).is_err() {
                    return;
                }
            }
        });
        let (from_engine, received) = mpsc::channel();
        std::thread::spawn(move || {
            let mut input = BufReader::new(answers);
            loop {
                let mut line = Vec::new();
                let read = (&mut input).take(ANSWER_LIMIT + 1).read_until(b'\n', &mut line);
                // The reply's time is when its newline has been read, taken here and not after the
                // judge's thread wakes.
                let at = Instant::now();
                let whole = read.is_ok() && line.ends_with(b"\n");
                if from_engine.send((at, read.map(|_| line))).is_err() || !whole {
                    return;
                }
            }
        });
        Running { requests: to_engine, answers: received, _guard: guard }
    }

    /// Sends one request and waits for its answer. Returns when the request was handed to the
    /// pipe, when the answer's newline was read, and the answer; or why the engine broke.
    fn ask(&mut self, request: &str, within: Duration) -> std::result::Result<(Instant, Instant, String), String> {
        match self.answers.try_recv() {
            Err(TryRecvError::Empty) => {}
            Ok((_, Ok(line))) if line.is_empty() => return Err("the engine closed its output".into()),
            Ok(_) => return Err("the engine wrote an answer before the request it answers".into()),
            Err(TryRecvError::Disconnected) => return Err("the engine closed its output".into()),
        }
        let sent = Instant::now();
        self.requests.send(request.to_string()).map_err(|_| "the engine stopped reading requests".to_string())?;
        match self.answers.recv_timeout(within) {
            Err(RecvTimeoutError::Timeout) => Err(format!("no answer within {:.3} s", within.as_secs_f64())),
            Err(RecvTimeoutError::Disconnected) => Err("the engine closed its output".into()),
            Ok((_, Err(e))) => Err(format!("reading the engine's answer: {e}")),
            Ok((_, Ok(line))) if line.is_empty() => Err("the engine closed its output".into()),
            Ok((_, Ok(line))) if !line.ends_with(b"\n") => Err(if line.len() as u64 > ANSWER_LIMIT { format!("an answer longer than {ANSWER_LIMIT} bytes") } else { "the engine's output ended inside an answer".into() }),
            // Read before its request went out: the check above raced the reader and lost.
            Ok((at, Ok(_))) if at < sent => Err("the engine wrote an answer before the request it answers".into()),
            Ok((at, Ok(line))) => match String::from_utf8(line) {
                Ok(text) => Ok((sent, at, text.trim_end().to_string())),
                Err(_) => Err("an answer that is not UTF-8".into()),
            },
        }
    }
}

/// One engine's run of one timed sequence, as the judge measured it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SequenceTiming {
    pub ctx: usize,
    pub rep: usize,
    /// From handing the prefill request to the pipe to reading the last timed reply, in seconds.
    pub e2e_s: f64,
    /// From the prefill request to its reply. For information.
    pub prefill_s: f64,
    /// Each timed step, from the reply before it to its own. For information.
    pub step_s: Vec<f64>,
    /// From each request to its reply, the prefill's first. What [`round_trip`] takes its median of.
    pub round_trip_s: Vec<f64>,
    /// The engine's greedy token in each reply, the prefill's first.
    pub top1: Vec<u32>,
    /// The engine's log P of the token the sequence has next, per reply; `None` where its logits
    /// weren't finite.
    pub logprob: Vec<Option<f64>>,
}

/// What driving one sequence gave.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Timed(SequenceTiming),
    /// The engine broke, and why. Nothing was measured.
    Broke(String),
}

/// Runs one timed sequence on a fresh engine. `Err` only when the engine can't be started.
pub fn drive(seq: &Sequence, cfg: &Config, engine: &mut dyn Launch) -> Result<Outcome> {
    ensure!(!cfg.warmup.is_empty(), "the warm-up prefill has no token");
    let mut running = Running::start(engine.launch()?);
    Ok(match timed(seq, cfg, &mut running) {
        Ok(t) => Outcome::Timed(t),
        Err(why) => Outcome::Broke(why),
    })
}

fn timed(seq: &Sequence, cfg: &Config, engine: &mut Running) -> std::result::Result<SequenceTiming, String> {
    let parse = |line: &str, request: &str, position: usize, expect: Option<u32>| -> std::result::Result<gate::Step, String> {
        let step = gate::parse_step(line, request, position, expect, 0, 0).map_err(|e| format!("{e:#}"))?;
        if step.hidden.is_some() {
            return Err("the engine sent activations nobody asked for".into());
        }
        Ok(step)
    };
    let warmup = serde_json::json!({ "prefill": cfg.warmup }).to_string();
    let (_, _, line) = engine.ask(&warmup, cfg.ready).map_err(|why| format!("warm-up: {why}"))?;
    parse(&line, "the warm-up prefill", cfg.warmup.len(), None).map_err(|why| format!("warm-up: {why}"))?;
    let requests = seq.requests();
    let (mut sent_at, mut got_at) = (Vec::with_capacity(requests.len()), Vec::with_capacity(requests.len()));
    let (mut top1, mut logprob) = (Vec::with_capacity(requests.len()), Vec::with_capacity(requests.len()));
    for (row, request) in requests.iter().enumerate() {
        let what = if row == 0 { "the timed prefill".to_string() } else { format!("timed step {row} (position {})", seq.ctx + row - 1) };
        let (sent, got, line) = engine.ask(request, if row == 0 { cfg.prefill } else { cfg.step }).map_err(|why| format!("{what}: {why}"))?;
        // The request is named by `what`, not quoted: a prefill line holds the held-out prefix.
        let step = parse(&line, &what, seq.ctx + row, Some(seq.answer(row))).map_err(|why| format!("{what}: {why}"))?;
        sent_at.push(sent);
        got_at.push(got);
        top1.push(step.top1);
        logprob.push(step.logprob.flatten());
    }
    let seconds = |from: Instant, to: Instant| to.saturating_duration_since(from).as_secs_f64();
    Ok(SequenceTiming {
        ctx: seq.ctx,
        rep: seq.rep,
        e2e_s: seconds(sent_at[0], got_at[got_at.len() - 1]),
        prefill_s: seconds(sent_at[0], got_at[0]),
        step_s: got_at.windows(2).map(|w| seconds(w[0], w[1])).collect(),
        round_trip_s: sent_at.iter().zip(&got_at).map(|(&s, &g)| seconds(s, g)).collect(),
        top1,
        logprob,
    })
}

/// One sequence's replies against its reference, in the gate's terms.
fn compare(seq: &Sequence, t: &SequenceTiming) -> PromptResult {
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let other: Vec<f64> = t.logprob.iter().map(|lp| lp.unwrap_or(f64::NAN)).collect();
    PromptResult {
        per_layer_error: vec![],
        per_layer_rel_rms: vec![],
        activation_positions: 0,
        top1_match: t.top1.iter().zip(&seq.reference.top1).map(|(a, b)| a == b).collect(),
        abs_logprob_diff: other.iter().zip(&seq.reference.logprob).map(|(a, b)| (a - b).abs()).collect(),
        // Every reply names an expected token, so a non-finite logit anywhere is a `None` here.
        final_logits_finite: t.logprob.iter().all(Option::is_some),
        loglik_ref: mean(&seq.reference.logprob),
        loglik_other: mean(&other),
    }
}

/// One engine's timed sequences with the timed-step check over all of them.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Timings {
    pub sequences: Vec<SequenceTiming>,
    /// Every timed reply against the reference, pooled over the sequences.
    pub metrics: Metrics,
    /// The gate's output limits applied to `metrics`.
    pub verdict: Verdict,
}

fn timings(timed: &Timed, sequences: Vec<SequenceTiming>, limits: &Limits) -> Result<Timings> {
    let results: Vec<PromptResult> = timed.sequences.iter().zip(&sequences).map(|(s, t)| compare(s, t)).collect();
    let metrics = gate::pool(&results)?;
    let verdict = gate::judge(&metrics, limits, Scope::OutputOnly)?;
    Ok(Timings { sequences, metrics, verdict })
}

/// What timing a candidate gave.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum Candidate {
    Timed(Timings),
    /// The candidate broke on this sequence. It fails the timed-step check and has no times.
    Broke { ctx: usize, rep: usize, why: String },
}

/// One attempt's timing session.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Attempt {
    pub candidate: Candidate,
    /// The incumbent's times from the same session. `None` with no incumbent, or when the
    /// candidate broke. Its verdict is reported and decides nothing: the incumbent was judged when
    /// it was kept.
    pub incumbent: Option<Timings>,
}

impl Attempt {
    /// Whether the candidate's timed steps pass: `accept::Correctness::timed_steps`.
    pub fn timed_steps_pass(&self) -> bool {
        matches!(&self.candidate, Candidate::Timed(t) if t.verdict.pass)
    }

    /// Each context's end-to-end times for `accept::decide`: empty when the candidate broke.
    pub fn runs(&self) -> Vec<ContextRuns> {
        let Candidate::Timed(candidate) = &self.candidate else { return vec![] };
        let times = |t: &Timings, ctx: usize| t.sequences.iter().filter(|s| s.ctx == ctx).map(|s| s.e2e_s).collect::<Vec<f64>>();
        let contexts: BTreeSet<usize> = candidate.sequences.iter().map(|s| s.ctx).collect();
        contexts.into_iter().map(|ctx| ContextRuns { ctx, candidate_s: times(candidate, ctx), incumbent_s: self.incumbent.as_ref().map_or(vec![], |i| times(i, ctx)) }).collect()
    }
}

/// Times a candidate, and the incumbent beside it when there is one, over every timed sequence:
/// each engine gets each sequence once, on a fresh process, the two taking turns and the first
/// turn alternating. Stops at the first sequence the candidate breaks on.
pub fn time_attempt(timed: &Timed, limits: &Limits, cfg: &Config, candidate: &mut dyn Launch, mut incumbent: Option<&mut dyn Launch>) -> Result<Attempt> {
    let (mut ours, mut theirs) = (Vec::with_capacity(timed.sequences.len()), Vec::with_capacity(timed.sequences.len()));
    for (n, seq) in timed.sequences.iter().enumerate() {
        // On even sequences the incumbent goes first, on odd ones the candidate.
        for incumbents_turn in [n % 2 == 0, n % 2 == 1] {
            if incumbents_turn {
                let Some(engine) = incumbent.as_mut() else { continue };
                match drive(seq, cfg, &mut **engine)? {
                    Outcome::Timed(t) => theirs.push(t),
                    Outcome::Broke(why) => bail!("the incumbent broke on context {} repeat {}: {why}", seq.ctx, seq.rep),
                }
            } else {
                match drive(seq, cfg, candidate)? {
                    Outcome::Timed(t) => ours.push(t),
                    Outcome::Broke(why) => return Ok(Attempt { candidate: Candidate::Broke { ctx: seq.ctx, rep: seq.rep, why }, incumbent: None }),
                }
            }
        }
    }
    let incumbent = if incumbent.is_some() { Some(timings(timed, theirs, limits)?) } else { None };
    Ok(Attempt { candidate: Candidate::Timed(timings(timed, ours, limits)?), incumbent })
}

// ---- the pipe's own cost ----

/// Answers step requests at once without computing anything: each answer has the position a real
/// engine would give, token 0 as its prediction, and log probability 0 for an expected token. A
/// request the step pipe would refuse as malformed or out of order gets an `error` answer.
pub fn null_responder(mut input: impl BufRead, mut output: impl Write) -> Result<()> {
    let mut next: Option<usize> = None;
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line).context("reading a request")? == 0 {
            return Ok(());
        }
        if line.trim().is_empty() {
            continue;
        }
        let answer = match Request::parse(line.trim_end()) {
            Ok(Request::Prefill { tokens, expect }) if !tokens.is_empty() => {
                next = Some(tokens.len());
                Answer::Step(StepAnswer { position: tokens.len(), top1: 0, expect, logprob: expect.map(|_| Some(0.0)), activations: None })
            }
            Ok(Request::Prefill { .. }) => Answer::Error { error: "an empty prefill".into() },
            Ok(Request::Decode { expect, .. }) => match next {
                Some(position) => {
                    next = Some(position + 1);
                    Answer::Step(StepAnswer { position: position + 1, top1: 0, expect, logprob: expect.map(|_| Some(0.0)), activations: None })
                }
                None => Answer::Error { error: "a decode request before any prefill".into() },
            },
            Err(e) => Answer::Error { error: format!("{e:#}") },
        };
        serde_json::to_writer(&mut output, &answer)?;
        output.write_all(b"\n")?;
        output.flush().context("writing an answer")?;
    }
}

/// The pipe's round trip, measured with the null responder.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RoundTrip {
    /// The median over every timed request of every sequence, in seconds.
    pub median_s: f64,
    /// The longest one, for information.
    pub max_s: f64,
    /// Requests measured.
    pub samples: usize,
}

/// Drives a null responder over every timed sequence's requests, exactly as an engine is driven,
/// and takes the median time from a request to its reply. `null` must start [`null_responder`]
/// behind the same kind of pipe the engines use.
pub fn round_trip(timed: &Timed, cfg: &Config, null: &mut dyn Launch) -> Result<RoundTrip> {
    let mut all: Vec<f64> = vec![];
    for seq in &timed.sequences {
        match drive(seq, cfg, null)? {
            Outcome::Timed(t) => all.extend(t.round_trip_s),
            Outcome::Broke(why) => bail!("the null responder broke on context {} repeat {}: {why}", seq.ctx, seq.rep),
        }
    }
    ensure!(!all.is_empty(), "there is no timed sequence to measure the round trip with");
    Ok(RoundTrip { median_s: super::accept::median(&all), max_s: all.iter().copied().fold(0.0, f64::max), samples: all.len() })
}

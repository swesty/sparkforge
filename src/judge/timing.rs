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
//! the protocol doesn't have is refused. The answer pipe must be empty when a request goes out and
//! hold exactly one line when its answer is read, and each deadline counts from its request.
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
//! measurement. The recorded reason is in the judge's words; whatever the engine wrote stays in a
//! field that is never serialized, since an engine can echo the held-out prefix it was sent. Failing to start an engine, a bundle that can't be read, and an incumbent or null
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
use std::io::{BufRead, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Sender};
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
        let (mut seen, mut prefixes) = (BTreeSet::new(), BTreeSet::new());
        let mut sequences = Vec::with_capacity(w.sequences.len());
        for s in w.sequences {
            let name = format!("context {} repeat {}", s.ctx, s.rep);
            ensure!(s.ctx >= 1 && s.rep >= 1, "timed.json: {name} is not a positive context and repeat");
            ensure!(seen.insert((s.ctx, s.rep)), "timed.json: {name} appears twice");
            ensure!(s.prefix.len() == s.ctx, "timed.json: {name} has a prefix of {} tokens", s.prefix.len());
            // One prefix under two repeats would show an engine the same sequence twice.
            ensure!(prefixes.insert(s.prefix.clone()), "timed.json: {name} has the same prefix as an earlier sequence, so it is no separate repeat");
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
    pub answers: Box<dyn Answers>,
    /// Dropped when the judge is done with the engine, after `requests`: dropping it ends the
    /// engine, whether or not it was still answering.
    pub guard: Box<dyn Send>,
}

/// Where an engine's answers come from: something to read with a file descriptor to `poll`, such
/// as a child's stdout or a socket.
pub trait Answers: Read + std::os::fd::AsFd + Send {}

impl<T: Read + std::os::fd::AsFd + Send> Answers for T {}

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
    /// The untimed prefill sent first. Tokens agents may see (a fixed prompt's), whose first
    /// token is no timed prefix's first token (so without the BOS token the prefixes start with).
    pub warmup: Vec<u32>,
    /// The longest wait for the warm-up's answer, which covers loading the checkpoint.
    pub ready: Duration,
    /// The longest wait for the timed prefill's answer.
    pub prefill: Duration,
    /// The longest wait for one timed step's answer.
    pub step: Duration,
}

/// Why an engine broke.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Broke {
    /// In the judge's words only: nothing here is text the engine chose.
    pub why: String,
    /// The engine's own words (an error answer's text, a parser's complaint about its answer), for
    /// the judge's log. It can repeat anything the engine was sent, a held-out prefix included, so
    /// it is never serialized.
    #[serde(skip)]
    pub detail: String,
}

impl Broke {
    fn new(why: impl Into<String>) -> Broke {
        Broke { why: why.into(), detail: String::new() }
    }

    fn during(mut self, what: &str) -> Broke {
        self.why = format!("{what}: {}", self.why);
        self
    }
}

/// A started engine. Requests go out through a thread of their own, and the judge reads the
/// answers itself after `poll` says there is something to read, so an engine that stops reading or
/// stops answering costs the judge a deadline, not a hang, and nothing an engine writes is read or
/// kept before the judge asks for it.
struct Running {
    requests: Sender<String>,
    answers: Box<dyn Answers>,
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
        Running { requests: to_engine, answers, _guard: guard }
    }

    /// Whether the answer pipe has something to read (bytes, or its end) within `wait`.
    fn readable(&self, wait: Duration) -> std::io::Result<bool> {
        use std::os::fd::AsRawFd;
        let mut fd = libc::pollfd { fd: self.answers.as_fd().as_raw_fd(), events: libc::POLLIN, revents: 0 };
        // Rounded up, so a wait shorter than a millisecond still waits.
        let ms = i32::try_from(wait.as_nanos().div_ceil(1_000_000)).unwrap_or(i32::MAX);
        loop {
            // SAFETY: `fd` is one valid pollfd for the duration of the call.
            let n = unsafe { libc::poll(&mut fd, 1, ms) };
            if n >= 0 {
                return Ok(n > 0);
            }
            let e = std::io::Error::last_os_error();
            if e.kind() != std::io::ErrorKind::Interrupted {
                return Err(e);
            }
        }
    }

    /// Sends one request and waits for its answer. Returns when the request was handed to the
    /// pipe, when the answer's newline was read, and the answer; or why the engine broke.
    ///
    /// The answer pipe must be empty when the request goes out and must hold exactly one line
    /// when the answer is read, so an answer written ahead of its request is refused, whenever the
    /// judge's thread happens to run. The deadline counts from the request.
    fn ask(&mut self, request: &str, within: Duration) -> std::result::Result<(Instant, Instant, String), Broke> {
        let io = |e: std::io::Error| Broke { why: "reading the engine's answers failed".into(), detail: e.to_string() };
        let mut chunk = [0u8; 4096];
        if self.readable(Duration::ZERO).map_err(io)? {
            return Err(Broke::new(match self.answers.read(&mut chunk) {
                Ok(0) => "the engine closed its output",
                _ => "the engine wrote output before the request it answers",
            }));
        }
        let sent = Instant::now();
        let deadline = sent + within;
        let late = || Broke::new(format!("no answer within {:.3} s", within.as_secs_f64()));
        self.requests.send(request.to_string()).map_err(|_| Broke::new("the engine stopped reading requests"))?;
        let mut line = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || !self.readable(left).map_err(io)? {
                return Err(late());
            }
            let n = match self.answers.read(&mut chunk) {
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io(e)),
            };
            // The reply's time: its newline has just been read.
            let at = Instant::now();
            if n == 0 {
                return Err(Broke::new(if line.is_empty() { "the engine closed its output" } else { "the engine's output ended inside an answer" }));
            }
            line.extend_from_slice(&chunk[..n]);
            if let Some(end) = line.iter().position(|&b| b == b'\n') {
                if end + 1 != line.len() {
                    return Err(Broke::new("the engine wrote more than the one answer to its request"));
                }
                if at > deadline {
                    return Err(late());
                }
                // Nothing may be queued behind the answer either: after the last reply no request
                // follows to find it. (An end of output here is left for the next request to report.)
                if self.readable(Duration::ZERO).map_err(io)? && !matches!(self.answers.read(&mut chunk), Ok(0)) {
                    return Err(Broke::new("the engine wrote more than the one answer to its request"));
                }
                line.truncate(end);
                return match String::from_utf8(line) {
                    Ok(text) => Ok((sent, at, text.trim_end().to_string())),
                    Err(_) => Err(Broke::new("an answer that is not UTF-8")),
                };
            }
            if line.len() as u64 > ANSWER_LIMIT {
                return Err(Broke::new(format!("an answer longer than {ANSWER_LIMIT} bytes")));
            }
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
    /// The engine's greedy token in each reply, the prefill's first. Not serialized, like
    /// `logprob`: where the engine agrees with the reference these are the held-out sequence's own
    /// tokens. The pooled metrics are what a record carries.
    #[serde(skip)]
    pub top1: Vec<u32>,
    /// The engine's log P of the token the sequence has next, per reply; `None` where its logits
    /// weren't finite.
    #[serde(skip)]
    pub logprob: Vec<Option<f64>>,
}

/// What driving one sequence gave.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Timed(SequenceTiming),
    /// The engine broke. Nothing was measured.
    Broke(Broke),
}

/// Runs one timed sequence on a fresh engine. `Err` only when the engine can't be started.
pub fn drive(seq: &Sequence, cfg: &Config, engine: &mut dyn Launch) -> Result<Outcome> {
    ensure!(!cfg.warmup.is_empty(), "the warm-up prefill has no token");
    // The warm-up goes to the same process as the timed prefill, so an engine that keeps its
    // cache could reuse whatever leading tokens the two share. They may share none.
    ensure!(
        cfg.warmup[0] != seq.prefix[0],
        "the warm-up prefill starts with the same token as the timed prefix of context {} repeat {}, so its work could be reused inside the measurement",
        seq.ctx,
        seq.rep
    );
    let mut running = Running::start(engine.launch()?);
    Ok(match timed(seq, cfg, &mut running) {
        Ok(t) => Outcome::Timed(t),
        Err(broke) => Outcome::Broke(broke),
    })
}

fn timed(seq: &Sequence, cfg: &Config, engine: &mut Running) -> std::result::Result<SequenceTiming, Broke> {
    // The reason is worded here from what kind of answer it was; the engine's text and the
    // parser's complaint, which quotes the answer's own field names, go to `detail` only.
    let parse = |line: &str, request: &str, position: usize, expect: Option<u32>| -> std::result::Result<gate::Step, Broke> {
        let answer = serde_json::from_str::<serde_json::Value>(line);
        let detail = match gate::parse_step(line, request, position, expect, 0, 0) {
            Ok(step) if step.hidden.is_some() => return Err(Broke::new("the engine sent activations nobody asked for")),
            Ok(step) => return Ok(step),
            Err(e) => format!("{e:#}"),
        };
        let why = match answer {
            Err(_) => "an answer that is not JSON",
            Ok(v) if v.get("error").is_some() => "the engine answered with an error",
            Ok(_) => "an answer that is not the step answer its request calls for",
        };
        Err(Broke { why: why.into(), detail })
    };
    let warmup = serde_json::json!({ "prefill": cfg.warmup }).to_string();
    let (_, _, line) = engine.ask(&warmup, cfg.ready).map_err(|b| b.during("warm-up"))?;
    parse(&line, "the warm-up prefill", cfg.warmup.len(), None).map_err(|b| b.during("warm-up"))?;
    let requests = seq.requests();
    let (mut sent_at, mut got_at) = (Vec::with_capacity(requests.len()), Vec::with_capacity(requests.len()));
    let (mut top1, mut logprob) = (Vec::with_capacity(requests.len()), Vec::with_capacity(requests.len()));
    for (row, request) in requests.iter().enumerate() {
        let what = if row == 0 { "the timed prefill".to_string() } else { format!("timed step {row} (position {})", seq.ctx + row - 1) };
        let (sent, got, line) = engine.ask(request, if row == 0 { cfg.prefill } else { cfg.step }).map_err(|b| b.during(&what))?;
        // The request is named by `what`, not quoted: a prefill line holds the held-out prefix.
        let step = parse(&line, &what, seq.ctx + row, Some(seq.answer(row))).map_err(|b| b.during(&what))?;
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
    Broke { ctx: usize, rep: usize, broke: Broke },
}

/// One attempt's timing session.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Attempt {
    pub candidate: Candidate,
    /// The incumbent's times from the same session. `None` with no incumbent, or when the
    /// candidate broke. Its timed steps passed: an incumbent that fails them is an error.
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
                    Outcome::Broke(b) => bail!("the incumbent broke on context {} repeat {}: {} ({})", seq.ctx, seq.rep, b.why, b.detail),
                }
            } else {
                match drive(seq, cfg, candidate)? {
                    Outcome::Timed(t) => ours.push(t),
                    Outcome::Broke(broke) => return Ok(Attempt { candidate: Candidate::Broke { ctx: seq.ctx, rep: seq.rep, broke }, incumbent: None }),
                }
            }
        }
    }
    let incumbent = if incumbent.is_some() { Some(timings(timed, theirs, limits)?) } else { None };
    // An incumbent whose answers are wrong in this session did other work than the engine that
    // was kept, so its times are no baseline.
    if let Some(Timings { verdict, .. }) = &incumbent {
        let failed: Vec<&str> = verdict.checks.iter().filter(|c| !c.pass).map(|c| c.name.as_str()).collect();
        ensure!(verdict.pass, "the incumbent fails the timed-step check in this session ({}), so its times can't be the baseline", failed.join(", "));
    }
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
            Outcome::Broke(b) => bail!("the null responder broke on context {} repeat {}: {} ({})", seq.ctx, seq.rep, b.why, b.detail),
        }
    }
    ensure!(!all.is_empty(), "there is no timed sequence to measure the round trip with");
    Ok(RoundTrip { median_s: super::accept::median(&all), max_s: all.iter().copied().fold(0.0, f64::max), samples: all.len() })
}

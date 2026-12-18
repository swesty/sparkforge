//! The judge's own measurement of an engine over the step pipe (spec `model-onboarding`, "The judge
//! measures the candidate itself", "No timed sequence is seen twice in an attempt", "The bar and
//! the candidate are timed on matching boundaries", "Every timed step is also a checked step", "A
//! prediction is answered before its token is sent" and "A reply is bound to its request"; the
//! timing of `tasks.md` 3.4). [`super::accept`] turns what this module measures into keep or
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
//! 3. sends the prefill of the prefix, then one decode per timed step forcing the recorded token,
//!    then one score of the token the last step produced: [`Timed::requests`] requests in all.
//!
//! The end-to-end time runs from the moment the judge starts writing the prefill request to the
//! moment it has read the newline of the score's reply, on this process's monotonic clock. The
//! score and its round trip are inside the interval: the last position's logprob is part of the
//! work the bar is timed on too (one log-softmax per step), and the bar comparison allows one round
//! trip for each of the [`Timed::requests`] requests. Nothing an engine says about its own speed is
//! read: an answer with any field the protocol doesn't have is refused.
//!
//! **What a timed prefix may open with.** An engine that kept its work on tokens it had already
//! seen could skip that much of a timed prefill, in memory within a process or on disk across the
//! launches of one attempt. So before any engine starts, [`Timed::read`] refuses a prefix that
//! shares more than [`SHARED_OPENING`] leading tokens with a fixed prompt, a held-out correctness
//! prompt or another timed sequence (its prefix, consumed tokens and last token together), and any
//! at all with the warm-up. It also refuses a bundle that is not exactly the run's configured
//! repeats at each bench context ([`Expected`]).
//!
//! **What an engine can know, and when.** A request holds only tokens of positions whose top-1 the
//! engine has already answered: the prefill holds the prefix, each decode the token at the position
//! the answer before it predicted, and the score the token at the last predicted position. Each
//! request ends with a random id drawn before the clock starts, and its answer must echo it. The
//! judge writes a request and reads its answer on one thread, with both ends of the pipe
//! non-blocking under one `poll`: the answer pipe must be empty when a request starts, stay empty
//! until the request's last byte is written, and then hold exactly one line. Each deadline counts
//! from the start of its request.
//!
//! **What is checked.** The top-1 in the prefill's answer and in each decode's is compared with the
//! reference's for the position it predicts. The logprob of the token at that position comes with
//! the next answer (a decode's, or the score's for the last) and is compared with the reference's.
//! The rows of all sequences are pooled and judged with the gate's output limits
//! (`gate::Scope::OutputOnly`: top-1 agreement, the logprob differences, no non-finite logits).
//! Timed answers carry no activations.
//!
//! **An attempt.** [`time_attempt`] gives each engine each sequence once. With an incumbent the two
//! engines take turns within the one session, and which goes first alternates from one sequence to
//! the next, so neither always runs on the warmer machine.
//!
//! **Whose failure.** An engine that answers late, wrongly shaped, out of turn or not at all has
//! broken, which for a candidate is a failed timed-step check ([`Outcome::Broke`]) and never a
//! measurement. Why it broke is one of the judge's own reasons ([`Why`]) at one of its own stages
//! ([`Stage`]). Whatever the engine wrote is kept apart in a [`Detail`], which has no `Display`,
//! prints only its length under `Debug` and can't be serialized: an engine can echo the held-out
//! prefix it was sent. Failing to start an engine, a bundle that can't be read, and an incumbent or
//! null responder that breaks ([`EngineBroke`]) are the judge's errors (`Err`).
//!
//! **What a record may hold.** Nothing here that holds an engine's output can be serialized. A
//! sequence's tokens and logprobs are the held-out continuation wherever the engine agrees with the
//! reference, and its per-step times are for the judge's eyes: `tasks.md` 3.5 writes the record and
//! decides what agents get.
//!
//! **The pipe's own cost.** [`null_responder`] answers each request at once without computing
//! anything; [`round_trip`] drives it over the same requests and reports the median time from a
//! request to its reply, which the bar comparison allows once per request.
//!
//! Starting engines inside candidate containers, and ending them there, is the caller's
//! (`tasks.md` 3.2 and 6.3): [`Launch`] is all this module asks for. [`Children`] starts a plain
//! child process, which is what the host tests and the null responder use.
use std::collections::BTreeSet;
use std::fmt;
use std::io::{BufRead, Read, Write};
use std::os::fd::{AsRawFd, OwnedFd};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use super::accept::ContextRuns;
use crate::gate::{self, Bundle, Kind, Limits, Metrics, PromptResult, Scope, Verdict};
use crate::serve::{Answer, Request, StepAnswer};

/// The format of `timed.json` this module reads (`harness/src/sparkforge_harness/timed.py`).
pub const TIMED_FORMAT: &str = "sparkforge-timed/1";

/// The longest timed answer line accepted, in bytes without its newline. A step answer without
/// activations is under 200 bytes.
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
    /// The token the sequence has at position `ctx + row`: what answer `row` is expected to predict.
    fn answer(&self, row: usize) -> u32 {
        self.consumed.get(row).copied().unwrap_or(self.last)
    }

    /// Request `n` of the sequence with its newline: the prefill (0), the decode of each consumed
    /// token (1 to the step count), then the score of the last token. The id is the line's last
    /// field, as the pipe requires.
    fn request(&self, n: usize, id: &str) -> String {
        match n {
            0 => prefill_line(&self.prefix, id),
            n if n <= self.consumed.len() => format!("{{\"decode\":{},\"id\":\"{id}\"}}\n", self.consumed[n - 1]),
            _ => format!("{{\"score\":{},\"id\":\"{id}\"}}\n", self.last),
        }
    }
}

fn prefill_line(tokens: &[u32], id: &str) -> String {
    let tokens: Vec<String> = tokens.iter().map(u32::to_string).collect();
    format!("{{\"prefill\":[{}],\"id\":\"{id}\"}}\n", tokens.join(","))
}

impl Sequence {
    /// Every token of the sequence in order: the prefix, each consumed token, the last token.
    fn tokens(&self) -> impl Iterator<Item = u32> + '_ {
        self.prefix.iter().chain(&self.consumed).copied().chain([self.last])
    }
}

/// The most leading tokens a timed prefix may have in common with anything an engine or an agent
/// saw before it: one, the beginning-of-sequence token a tokenizer puts first. An engine that kept
/// its work on a shared opening could skip that much of a timed prefill.
pub const SHARED_OPENING: usize = 1;

/// What the run's configuration says the timed sequences are, and what was visible before them.
pub struct Expected<'a> {
    /// The run's bench contexts.
    pub contexts: &'a BTreeSet<usize>,
    /// The configured repeats at each context: the sequences are repeats 1 to `reps` of each.
    pub reps: usize,
    /// The untimed warm-up prefill every engine is sent before a timed prefix ([`Config::warmup`]):
    /// the start of a fixed prompt after its first token.
    pub warmup: &'a [u32],
    /// The agent-readable bundle of the same oracle run, for its fixed prompts.
    pub fixed: &'a Bundle,
}

/// The timed sequences of one oracle run, ordered by context and repeat. Only [`Timed::read`]
/// makes one, after checking it against an [`Expected`].
#[derive(Debug, Clone, PartialEq)]
pub struct Timed {
    // All private: no caller can build a `Timed` that was not read, or drop a repeat from one
    // that was.
    steps: usize,
    sequences: Vec<Sequence>,
    warmup: Vec<u32>,
}

/// How many missing or unconfigured sequences a refusal names before it only counts them.
const NAMED: usize = 8;

fn shared_opening(a: impl Iterator<Item = u32>, b: impl Iterator<Item = u32>) -> usize {
    a.zip(b).take_while(|(x, y)| x == y).count()
}

/// Refuses a timed prefix that opens like something seen before it. `seen` is every token list an
/// engine or agent has met by then that is not a timed sequence, with the name the error gives it
/// and how many leading tokens it may share. A timed sequence is compared with every other one in
/// full (prefix, consumed tokens, last token), so a prefix that continues into another sequence's
/// timed steps is refused like one that shares its prefix. The errors name sequences and counts,
/// never a token.
fn check_openings(sequences: &[Sequence], seen: &[(String, &[u32], usize)]) -> Result<()> {
    let name = |s: &Sequence| format!("context {} repeat {}", s.ctx, s.rep);
    for (i, s) in sequences.iter().enumerate() {
        for (what, tokens, allowed) in seen {
            let n = shared_opening(s.prefix.iter().copied(), tokens.iter().copied());
            ensure!(n <= *allowed, "the timed prefix of {} shares its first {n} tokens with {what}, which is seen before it; at most {allowed} may be shared, so work on them could be done before the clock starts", name(s));
        }
        for (j, t) in sequences.iter().enumerate() {
            if i == j {
                continue;
            }
            // One prefix under two repeats would show an engine the same sequence twice, however
            // short it is (two one-token prefixes share no more than the token allowed).
            ensure!(s.prefix != t.prefix, "{} has the same prefix as {}, so it is no separate repeat", name(s), name(t));
            let n = shared_opening(s.prefix.iter().copied(), t.tokens());
            ensure!(n <= SHARED_OPENING, "the timed prefix of {} shares its first {n} tokens with the sequence of {}; at most {SHARED_OPENING} may be shared, so an engine that keeps its work from one could reuse it in the other", name(s), name(t));
        }
    }
    Ok(())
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
    /// held-out one), every file checked against the bundle's manifest first. No engine has been
    /// started yet, and none is unless all of this holds:
    ///
    /// - the sequences are exactly repeats 1 to `expect.reps` of each of `expect.contexts`;
    /// - no timed prefix shares more than [`SHARED_OPENING`] leading tokens with a fixed prompt, a
    ///   held-out correctness prompt or another timed sequence, and none with the warm-up, which
    ///   goes to the same process.
    pub fn read(judge: &Bundle, expect: &Expected) -> Result<Timed> {
        ensure!(judge.set == "held_out", "the timed sequences are in the held-out bundle, not the {} one", judge.set);
        let fixed = expect.fixed;
        ensure!(fixed.set == "fixed", "the fixed prompts are in the fixed bundle, not the {} one", fixed.set);
        ensure!(fixed.run == judge.run, "{} (run {}) and {} (run {}) come from different oracle runs; rerun the oracle", fixed.dir.display(), fixed.run, judge.dir.display(), judge.run);
        ensure!(!expect.warmup.is_empty(), "the warm-up prefill has no token");
        ensure!(!expect.contexts.is_empty() && expect.reps >= 1, "the run configures no bench context or no repeat");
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
        // The file's own list decides nothing: a bundle that leaves a repeat out would time one
        // context on fewer sequences than another, with every digest still matching. The work
        // here is bounded by the bundle's size, whatever repeat count the run configures.
        let configured = |&(ctx, rep): &(usize, usize)| expect.contexts.contains(&ctx) && rep <= expect.reps;
        let extra = seen.iter().filter(|p| !configured(p)).count();
        let want = expect.contexts.len().checked_mul(expect.reps).context("the run's contexts times its repeats overflows")?;
        let missing = want - (seen.len() - extra);
        if missing > 0 || extra > 0 {
            let names = |pairs: &mut dyn Iterator<Item = (usize, usize)>, total: usize| {
                let mut named: Vec<String> = pairs.take(NAMED).map(|(c, r)| format!("context {c} repeat {r}")).collect();
                if total > NAMED {
                    named.push(format!("and {} more", total - NAMED));
                }
                named.join(", ")
            };
            // Lazy: at most the bundle's sequences are passed over before `NAMED` gaps are found.
            let mut gaps = expect.contexts.iter().flat_map(|&ctx| (1..=expect.reps).map(move |rep| (ctx, rep))).filter(|p| !seen.contains(p));
            let mut others = seen.iter().copied().filter(|p| !configured(p));
            anyhow::bail!(
                "timed.json is not the run's {} repeat(s) at each of contexts {:?}: missing [{}], not configured [{}]",
                expect.reps,
                expect.contexts,
                names(&mut gaps, missing),
                names(&mut others, extra)
            );
        }
        let (fixed_prompts, held_out) = (fixed.prompts()?, judge.prompts()?);
        let mut before: Vec<(String, &[u32], usize)> = vec![("the warm-up prefill".into(), expect.warmup, 0)];
        before.extend(fixed_prompts.iter().enumerate().map(|(n, p)| (format!("fixed prompt {n}"), p.as_slice(), SHARED_OPENING)));
        before.extend(held_out.iter().enumerate().map(|(n, p)| (format!("held-out correctness prompt {n}"), p.as_slice(), SHARED_OPENING)));
        // Every fixed prompt after its first token, as the oracle checks: whichever one a run
        // warms up with, no timed prefix opens like it.
        before.extend(fixed_prompts.iter().enumerate().filter(|(_, p)| p.len() > 1).map(|(n, p)| (format!("fixed prompt {n} after its first token (a warm-up)"), &p[1..], 0)));
        check_openings(&sequences, &before)?;
        // The oracle checks the timed prefixes against every fixed prompt without its first token,
        // so a warm-up taken from there is one the bundle was written for.
        ensure!(
            fixed_prompts.iter().any(|p| p.len() > 1 && p[1..].starts_with(expect.warmup)),
            "the warm-up prefill is not the start of a fixed prompt after its first token, which is what the oracle checked the timed prefixes against"
        );
        Ok(Timed { steps: w.steps, sequences, warmup: expect.warmup.to_vec() })
    }

    /// Requests inside one sequence's timed interval: the prefill, each timed step, and the score
    /// that closes the last position.
    pub fn requests(&self) -> usize {
        self.steps + 2
    }

    /// Timed steps per sequence.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// The sequences, ordered by context and repeat: exactly the run's configured repeats at
    /// each bench context.
    pub fn sequences(&self) -> &[Sequence] {
        &self.sequences
    }

    /// The warm-up prefill the sequences were read against, the only one a session may send.
    pub fn warmup(&self) -> &[u32] {
        &self.warmup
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

/// The two ends of a running engine's step pipe, as file descriptors the judge can `poll`: a
/// child's stdin and stdout, or two handles of one socket. The judge makes both non-blocking.
pub struct Pipe {
    /// Request lines go here.
    pub requests: OwnedFd,
    /// Answer lines come from here.
    pub answers: OwnedFd,
    /// Dropped when the judge is done with the engine, after both ends: dropping it ends the
    /// engine, whether or not it was still answering.
    pub guard: Box<dyn Send>,
}

/// Starts a fresh engine: one whose process has seen no earlier request.
pub trait Launch {
    fn launch(&mut self) -> Result<Pipe>;
}

/// Engines as child processes of this one: each launch runs the command `command` builds, with
/// the step pipe on its stdin and stdout, and kills it when the judge is done. Its stderr is
/// discarded, so nothing an engine prints reaches the judge's own output.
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
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().with_context(|| format!("starting {:?}", command.get_program()))?;
        let (requests, answers) = (child.stdin.take(), child.stdout.take());
        let guard = Kill(child);
        Ok(Pipe { requests: requests.context("the child has no stdin")?.into(), answers: answers.context("the child has no stdout")?.into(), guard: Box::new(guard) })
    }
}

/// The longest wait a [`Config`] may ask for. A deadline is an `Instant` plus the wait, which
/// panics when the clock can't hold the sum; a day is far inside what it holds and far past any
/// real wait.
pub const LONGEST_WAIT: Duration = Duration::from_secs(24 * 60 * 60);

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
    /// The longest wait for one timed step's answer, and for the score's.
    pub step: Duration,
}

/// Where in a sequence an engine broke.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    WarmUp,
    Prefill,
    /// Timed step `n` (from 1), which consumes the token at `position`.
    Step { n: usize, position: usize },
    Score,
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Stage::WarmUp => f.write_str("warm-up"),
            Stage::Prefill => f.write_str("the timed prefill"),
            Stage::Step { n, position } => write!(f, "timed step {n} (position {position})"),
            Stage::Score => f.write_str("the closing score"),
        }
    }
}

/// Why an engine broke: the judge's reasons, none of which holds anything the engine wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why {
    /// Its output ended where an answer was due.
    Closed,
    /// Its output ended partway through an answer line.
    EndedInsideAnswer,
    /// It wrote output before the judge had finished writing the request the output would answer.
    Early,
    /// It wrote more than one line in answer to one request.
    Extra,
    /// No whole answer within the deadline, counted from the start of the request.
    Late(Duration),
    /// An answer line longer than [`ANSWER_LIMIT`].
    TooLong,
    NotUtf8,
    NotJson,
    /// An `error` answer.
    Refused,
    /// An answer that doesn't echo its request's id.
    WrongId,
    /// JSON that is not the step answer its request calls for: a wrong position, a missing or
    /// extra field, a logprob above 0.
    WrongShape,
    /// Activations, which no timed request asks for.
    Activations,
    /// It closed its input while a request was being written.
    StoppedReading,
    /// Reading or writing the pipe failed.
    Io,
}

impl fmt::Display for Why {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Why::Closed => f.write_str("the engine closed its output"),
            Why::EndedInsideAnswer => f.write_str("the engine's output ended inside an answer"),
            Why::Early => f.write_str("the engine wrote output before the request it answers was sent"),
            Why::Extra => f.write_str("the engine wrote more than the one answer to its request"),
            Why::Late(within) => write!(f, "no answer within {:.3} s", within.as_secs_f64()),
            Why::TooLong => write!(f, "an answer longer than {ANSWER_LIMIT} bytes"),
            Why::NotUtf8 => f.write_str("an answer that is not UTF-8"),
            Why::NotJson => f.write_str("an answer that is not JSON"),
            Why::Refused => f.write_str("the engine answered with an error"),
            Why::WrongId => f.write_str("an answer that does not echo its request's id"),
            Why::WrongShape => f.write_str("an answer that is not the step answer its request calls for"),
            Why::Activations => f.write_str("the engine sent activations nobody asked for"),
            Why::StoppedReading => f.write_str("the engine stopped reading requests"),
            Why::Io => f.write_str("reading or writing the engine's pipe failed"),
        }
    }
}

/// An engine's own words (an error answer's text, a parser's complaint that quotes its answer),
/// for the judge's log and nowhere else: they can repeat anything the engine was sent, a held-out
/// prefix included. There is no `Display` and no `Serialize`, and `Debug` prints the length only.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct Detail(String);

impl Detail {
    /// The text, for a log only the judge reads.
    pub fn for_the_judges_log(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Detail {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Detail({} bytes, for the judge's log)", self.0.len())
    }
}

/// How an engine broke.
#[derive(Debug, Clone, PartialEq)]
pub struct Broke {
    pub stage: Stage,
    pub why: Why,
    pub detail: Detail,
}

impl fmt::Display for Broke {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}: {}", self.stage, self.why)
    }
}

type Fault = (Why, Detail);

fn plain(why: Why) -> Fault {
    (why, Detail::default())
}

/// Whether a read or write should just be tried again after the next `poll`.
fn again(e: &std::io::Error) -> bool {
    matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted)
}

fn nonblocking(fd: &OwnedFd) -> std::io::Result<()> {
    // SAFETY: `fd` is an open descriptor for the duration of both calls.
    let flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFL) };
    if flags < 0 || unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// A started engine. The judge writes each request and reads its answer itself, on its own thread,
/// with both ends non-blocking: an engine that stops reading or stops answering costs the judge a
/// deadline, not a hang, and nothing an engine writes is read or kept before the judge asks for it.
struct Running {
    requests: std::fs::File,
    answers: std::fs::File,
    _guard: Box<dyn Send>,
}

impl Running {
    fn start(pipe: Pipe) -> Result<Running> {
        nonblocking(&pipe.requests).and_then(|()| nonblocking(&pipe.answers)).context("making the engine's pipe non-blocking")?;
        Ok(Running { requests: pipe.requests.into(), answers: pipe.answers.into(), _guard: pipe.guard })
    }

    /// Waits up to `wait` for the answer pipe to have something to read (bytes, or its end) and,
    /// when `writing`, for the request pipe to take bytes. Returns which of the two is so: neither
    /// when the time ran out or a signal interrupted the wait.
    fn wait(&self, writing: bool, wait: Duration) -> std::io::Result<(bool, bool)> {
        // `poll` skips a negative descriptor.
        let mut fds = [
            libc::pollfd { fd: self.answers.as_raw_fd(), events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: if writing { self.requests.as_raw_fd() } else { -1 }, events: libc::POLLOUT, revents: 0 },
        ];
        // Rounded up, so a wait shorter than a millisecond still waits.
        let ms = i32::try_from(wait.as_nanos().div_ceil(1_000_000)).unwrap_or(i32::MAX);
        // SAFETY: `fds` is two valid pollfds for the duration of the call.
        let n = unsafe { libc::poll(fds.as_mut_ptr(), 2, ms) };
        if n >= 0 {
            // An error or hang-up counts as ready: the read or write that follows reports it.
            return Ok((fds[0].revents != 0, writing && fds[1].revents != 0));
        }
        match std::io::Error::last_os_error() {
            // A signal cut the wait short. Nothing is ready as far as this call knows, and the
            // caller counts what is left of its deadline again, so signals can't stretch it.
            e if e.kind() == std::io::ErrorKind::Interrupted => Ok((false, false)),
            e => Err(e),
        }
    }

    /// Reads whatever the answer pipe holds outside an answer: nothing, or its end (`Ok`), or
    /// bytes, which are `stray`.
    fn nothing_waiting(&mut self, stray: Why, at_end: std::result::Result<(), Why>) -> std::result::Result<(), Fault> {
        let mut chunk = [0u8; 4096];
        match self.answers.read(&mut chunk) {
            Ok(0) => at_end.map_err(plain),
            Ok(_) => Err(plain(stray)),
            Err(e) if again(&e) => Ok(()),
            Err(e) => Err((Why::Io, Detail(e.to_string()))),
        }
    }

    /// Writes one request (`request` ends with its newline) and waits for its answer. Returns when
    /// the write started, when the answer's newline was read, and the answer; or why the engine
    /// broke.
    ///
    /// The answer pipe must be empty when the request starts and until its last byte is written,
    /// and must then hold exactly one line, so an answer written ahead of its request is refused
    /// however the two processes happen to be scheduled. The deadline counts from the start.
    fn ask(&mut self, request: &str, within: Duration) -> std::result::Result<(Instant, Instant, String), Fault> {
        let io = |e: std::io::Error| (Why::Io, Detail(e.to_string()));
        let bytes = request.as_bytes();
        let sent = Instant::now();
        // `drive` has refused any wait over `LONGEST_WAIT`, so the sum is one the clock holds.
        let deadline = sent + within;
        let mut written = 0;
        while written < bytes.len() {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(plain(Why::Late(within)));
            }
            let (readable, writable) = self.wait(true, left).map_err(io)?;
            // Before the first byte goes out too: whatever was already waiting is found here.
            if readable {
                self.nothing_waiting(Why::Early, Err(Why::Closed))?;
            }
            if writable {
                match self.requests.write(&bytes[written..]) {
                    Ok(n) => written += n,
                    Err(e) if again(&e) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => return Err(plain(Why::StoppedReading)),
                    Err(e) => return Err(io(e)),
                }
            }
        }
        let mut chunk = [0u8; 4096];
        let mut line = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(plain(Why::Late(within)));
            }
            // Not readable yet (the wait ended, or a signal cut it short): count the deadline again.
            if !self.wait(false, left).map_err(io)?.0 {
                continue;
            }
            let n = match self.answers.read(&mut chunk) {
                Ok(n) => n,
                Err(e) if again(&e) => continue,
                Err(e) => return Err(io(e)),
            };
            // The reply's time: its newline has just been read.
            let at = Instant::now();
            if n == 0 {
                return Err(plain(if line.is_empty() { Why::Closed } else { Why::EndedInsideAnswer }));
            }
            line.extend_from_slice(&chunk[..n]);
            if let Some(end) = line.iter().position(|&b| b == b'\n') {
                // The limit is on the line without its newline, whenever the newline arrives.
                if end as u64 > ANSWER_LIMIT {
                    return Err(plain(Why::TooLong));
                }
                if end + 1 != line.len() {
                    return Err(plain(Why::Extra));
                }
                if at > deadline {
                    return Err(plain(Why::Late(within)));
                }
                // Nothing may be queued behind the answer either: after the last reply no request
                // follows to find it. (An end of output here is left for the next request to report.)
                if self.wait(false, Duration::ZERO).map_err(io)?.0 {
                    self.nothing_waiting(Why::Extra, Ok(()))?;
                }
                line.truncate(end);
                return match String::from_utf8(line) {
                    Ok(text) => Ok((sent, at, text.trim_end().to_string())),
                    Err(_) => Err(plain(Why::NotUtf8)),
                };
            }
            if line.len() as u64 > ANSWER_LIMIT {
                return Err(plain(Why::TooLong));
            }
        }
    }
}

/// Reads the answer `line` to the request at `stage`, which carried `id`. The reason is the
/// judge's; the engine's text and the parser's complaint, which quotes the answer's own field
/// names, go to the detail only.
fn read_answer(line: &str, stage: Stage, id: &str, position: usize, kind: Kind) -> std::result::Result<gate::Step, Fault> {
    let v: serde_json::Value = serde_json::from_str(line).map_err(|e| (Why::NotJson, Detail(e.to_string())))?;
    if let Some(error) = v.get("error") {
        return Err((Why::Refused, Detail(error.to_string())));
    }
    if v.get("id").and_then(serde_json::Value::as_str) != Some(id) {
        return Err((Why::WrongId, Detail(v.get("id").map(|x| x.to_string()).unwrap_or_default())));
    }
    // The request is named by its stage, not quoted: a prefill line holds the held-out prefix.
    match gate::parse_step(line, &stage.to_string(), id, position, kind, 0, 0) {
        Ok(step) if step.hidden.is_some() => Err(plain(Why::Activations)),
        Ok(step) => Ok(step),
        Err(e) => Err((Why::WrongShape, Detail(format!("{e:#}")))),
    }
}

/// `n` request ids the engine can't guess: 32 hex characters each, from the system's random bytes.
fn random_ids(n: usize) -> Result<Vec<String>> {
    let mut bytes = vec![0u8; 16 * n];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut bytes)).context("reading /dev/urandom for request ids")?;
    Ok(bytes.chunks_exact(16).map(|c| c.iter().map(|b| format!("{b:02x}")).collect()).collect())
}

/// One engine's run of one timed sequence, as the judge measured it. Not serializable, and `Debug`
/// prints only how many `top1` and `logprob` entries there are: they are the held-out continuation
/// wherever the engine agrees with the reference, and anything else an engine chose to put there.
#[derive(Clone, PartialEq)]
pub struct SequenceTiming {
    pub ctx: usize,
    pub rep: usize,
    /// From the start of the prefill request to reading the score's reply, in seconds.
    pub e2e_s: f64,
    /// From the start of the prefill request to its reply. For information.
    pub prefill_s: f64,
    /// Each timed step, from the reply before it to its own. For information.
    pub step_s: Vec<f64>,
    /// The closing score, from the last step's reply to its own. For information.
    pub score_s: f64,
    /// From each request to its reply: the prefill's, each step's, the score's. What
    /// [`round_trip`] takes its median of.
    pub round_trip_s: Vec<f64>,
    /// The engine's greedy token for each position from `ctx` on: the prefill's answer, then each
    /// step's.
    pub top1: Vec<u32>,
    /// The engine's log P of the token the sequence has at each of those positions, from the
    /// answer after the one that predicted it; `None` where its logits weren't finite.
    pub logprob: Vec<Option<f64>>,
}

impl fmt::Debug for SequenceTiming {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("SequenceTiming")
            .field("ctx", &self.ctx)
            .field("rep", &self.rep)
            .field("e2e_s", &self.e2e_s)
            .field("prefill_s", &self.prefill_s)
            .field("step_s", &self.step_s)
            .field("score_s", &self.score_s)
            .field("round_trip_s", &self.round_trip_s)
            .field("top1", &format_args!("{} held back", self.top1.len()))
            .field("logprob", &format_args!("{} held back", self.logprob.len()))
            .finish()
    }
}

/// What driving one sequence gave.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Timed(SequenceTiming),
    /// The engine broke. Nothing was measured.
    Broke(Broke),
}

/// Runs one timed sequence on a fresh engine. `Err` only when the engine can't be started or the
/// judge's own inputs are unusable.
pub fn drive(seq: &Sequence, cfg: &Config, engine: &mut dyn Launch) -> Result<Outcome> {
    ensure!(!cfg.warmup.is_empty(), "the warm-up prefill has no token");
    for (name, wait) in [("warm-up", cfg.ready), ("prefill", cfg.prefill), ("step", cfg.step)] {
        ensure!(wait <= LONGEST_WAIT, "the {name} wait of {wait:?} is longer than {LONGEST_WAIT:?}, the longest a deadline is counted for");
    }
    ensure!(!seq.prefix.is_empty() && !seq.consumed.is_empty(), "context {} repeat {} has no prefix or no timed step", seq.ctx, seq.rep);
    ensure!(seq.prefix.len() == seq.ctx, "context {} repeat {} has a prefix of {} tokens", seq.ctx, seq.rep, seq.prefix.len());
    // The warm-up goes to the same process as the timed prefill, so an engine that keeps its
    // cache could reuse whatever leading tokens the two share. They may share none.
    ensure!(
        cfg.warmup[0] != seq.prefix[0],
        "the warm-up prefill starts with the same token as the timed prefix of context {} repeat {}, so its work could be reused inside the measurement",
        seq.ctx,
        seq.rep
    );
    // Every id and every request line exists before the engine does, so the timed interval holds
    // nothing of the judge's but writes, reads and the checks of each answer.
    let steps = seq.consumed.len();
    let ids = random_ids(steps + 3)?;
    let warmup = prefill_line(&cfg.warmup, &ids[0]);
    let requests: Vec<String> = (0..steps + 2).map(|n| seq.request(n, &ids[n + 1])).collect();
    let mut running = Running::start(engine.launch()?)?;
    Ok(match timed(seq, cfg, &mut running, &ids, &warmup, &requests) {
        Ok(t) => Outcome::Timed(t),
        Err(broke) => Outcome::Broke(broke),
    })
}

fn timed(seq: &Sequence, cfg: &Config, engine: &mut Running, ids: &[String], warmup: &str, requests: &[String]) -> std::result::Result<SequenceTiming, Broke> {
    let at = |stage: Stage| move |(why, detail): Fault| Broke { stage, why, detail };
    let (_, _, line) = engine.ask(warmup, cfg.ready).map_err(at(Stage::WarmUp))?;
    read_answer(&line, Stage::WarmUp, &ids[0], cfg.warmup.len(), Kind::Prefill).map_err(at(Stage::WarmUp))?;
    let steps = seq.consumed.len();
    let (mut sent_at, mut got_at) = (Vec::with_capacity(requests.len()), Vec::with_capacity(requests.len()));
    let (mut top1, mut logprob) = (Vec::with_capacity(steps + 1), Vec::with_capacity(steps + 1));
    for (n, request) in requests.iter().enumerate() {
        // Request n's answer predicts position `ctx + n`; the score's predicts nothing new.
        let (stage, kind, within) = match n {
            0 => (Stage::Prefill, Kind::Prefill, cfg.prefill),
            n if n <= steps => (Stage::Step { n, position: seq.ctx + n - 1 }, Kind::Decode, cfg.step),
            _ => (Stage::Score, Kind::Score, cfg.step),
        };
        let (sent, got, line) = engine.ask(request, within).map_err(at(stage))?;
        let step = read_answer(&line, stage, &ids[n + 1], seq.ctx + n.min(steps), kind).map_err(at(stage))?;
        sent_at.push(sent);
        got_at.push(got);
        // `parse_step` has checked that a top-1 is there for a prefill or decode, and a logprob
        // for a decode or score.
        top1.extend(step.top1);
        logprob.extend(step.logprob);
    }
    let seconds = |from: Instant, to: Instant| to.saturating_duration_since(from).as_secs_f64();
    Ok(SequenceTiming {
        ctx: seq.ctx,
        rep: seq.rep,
        e2e_s: seconds(sent_at[0], got_at[steps + 1]),
        prefill_s: seconds(sent_at[0], got_at[0]),
        step_s: got_at[..=steps].windows(2).map(|w| seconds(w[0], w[1])).collect(),
        score_s: seconds(got_at[steps], got_at[steps + 1]),
        round_trip_s: sent_at.iter().zip(&got_at).map(|(&s, &g)| seconds(s, g)).collect(),
        top1,
        logprob,
    })
}

/// One sequence's answers against its reference, in the gate's terms.
fn compare(seq: &Sequence, t: &SequenceTiming) -> PromptResult {
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let other: Vec<f64> = t.logprob.iter().map(|lp| lp.unwrap_or(f64::NAN)).collect();
    PromptResult {
        per_layer_error: vec![],
        per_layer_sums: vec![],
        activation_positions: 0,
        top1_match: t.top1.iter().zip(&seq.reference.top1).map(|(a, b)| a == b).collect(),
        abs_logprob_diff: other.iter().zip(&seq.reference.logprob).map(|(a, b)| (a - b).abs()).collect(),
        // Every position's token gets a logprob, so a non-finite logit anywhere is a `None` here.
        final_logits_finite: t.logprob.iter().all(Option::is_some),
        loglik_ref: mean(&seq.reference.logprob),
        loglik_other: mean(&other),
    }
}

/// One engine's timed sequences with the timed-step check over all of them.
#[derive(Debug, Clone, PartialEq)]
pub struct Timings {
    pub sequences: Vec<SequenceTiming>,
    /// Every timed answer against the reference, pooled over the sequences.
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

/// The sequences' openings were checked against one warm-up; an engine is sent no other.
fn checked_warmup(timed: &Timed, cfg: &Config) -> Result<()> {
    ensure!(cfg.warmup == timed.warmup, "the warm-up prefill is not the one the timed sequences were read against, so their openings are unchecked against it");
    Ok(())
}

/// What timing a candidate gave.
#[derive(Debug, Clone, PartialEq)]
pub enum Candidate {
    Timed(Timings),
    /// The candidate broke on this sequence. It fails the timed-step check and has no times.
    Broke { ctx: usize, rep: usize, broke: Broke },
}

/// One attempt's timing session.
#[derive(Debug, Clone, PartialEq)]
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

/// An engine of the judge's own (the incumbent, the null responder) broke: the judge's error, not
/// a result. Its message is the judge's words; the engine's are in `broke.detail`, which a caller
/// that keeps a judge-only log reads after `downcast_ref`.
#[derive(Debug)]
pub struct EngineBroke {
    /// "the incumbent" or "the null responder".
    pub who: &'static str,
    pub ctx: usize,
    pub rep: usize,
    pub broke: Broke,
}

impl fmt::Display for EngineBroke {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} broke on context {} repeat {}: {}", self.who, self.ctx, self.rep, self.broke)
    }
}

impl std::error::Error for EngineBroke {}

/// Times a candidate, and the incumbent beside it when there is one, over every timed sequence:
/// each engine gets each sequence once, on a fresh process, the two taking turns and the first
/// turn alternating. Stops at the first sequence the candidate breaks on.
pub fn time_attempt(timed: &Timed, limits: &Limits, cfg: &Config, candidate: &mut dyn Launch, mut incumbent: Option<&mut dyn Launch>) -> Result<Attempt> {
    checked_warmup(timed, cfg)?;
    let (mut ours, mut theirs) = (Vec::with_capacity(timed.sequences.len()), Vec::with_capacity(timed.sequences.len()));
    for (n, seq) in timed.sequences.iter().enumerate() {
        // On even sequences the incumbent goes first, on odd ones the candidate.
        for incumbents_turn in [n % 2 == 0, n % 2 == 1] {
            if incumbents_turn {
                let Some(engine) = incumbent.as_mut() else { continue };
                match drive(seq, cfg, &mut **engine)? {
                    Outcome::Timed(t) => theirs.push(t),
                    Outcome::Broke(broke) => return Err(EngineBroke { who: "the incumbent", ctx: seq.ctx, rep: seq.rep, broke }.into()),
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

/// Answers step requests at once without computing anything, in the step pipe's shape: each answer
/// echoes its request's id and has the position a real engine would give, token 0 as a prediction
/// and log probability 0 where the request's kind has one. A request the step pipe would refuse as
/// malformed or out of order gets an `error` answer.
pub fn null_responder(mut input: impl BufRead, mut output: impl Write) -> Result<()> {
    // The position the next decode's answer predicts from; `None` before any prefill.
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
        let refuse = |id: Option<String>, error: &str| Answer::Error { id, error: error.into() };
        let answer = match Request::parse(line.trim_end()) {
            Ok((id, Request::Prefill { tokens })) if !tokens.is_empty() => {
                next = Some(tokens.len());
                Answer::Step(StepAnswer { id, position: tokens.len(), top1: Some(0), logprob: None, activations: None })
            }
            Ok((id, Request::Prefill { .. })) => refuse(Some(id), "an empty prefill"),
            Ok((id, Request::Decode { .. })) => match next {
                Some(position) => {
                    next = Some(position + 1);
                    Answer::Step(StepAnswer { id, position: position + 1, top1: Some(0), logprob: Some(Some(0.0)), activations: None })
                }
                None => refuse(Some(id), "a decode request before any prefill"),
            },
            Ok((id, Request::Score { .. })) => match next {
                Some(position) => Answer::Step(StepAnswer { id, position, top1: None, logprob: Some(Some(0.0)), activations: None }),
                None => refuse(Some(id), "a score request before any prefill"),
            },
            Err(e) => refuse(None, &format!("{e:#}")),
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
    checked_warmup(timed, cfg)?;
    let mut all: Vec<f64> = vec![];
    for seq in &timed.sequences {
        match drive(seq, cfg, null)? {
            Outcome::Timed(t) => all.extend(t.round_trip_s),
            Outcome::Broke(broke) => return Err(EngineBroke { who: "the null responder", ctx: seq.ctx, rep: seq.rep, broke }.into()),
        }
    }
    ensure!(!all.is_empty(), "there is no timed sequence to measure the round trip with");
    Ok(RoundTrip { median_s: super::accept::median(&all), max_s: all.iter().copied().fold(0.0, f64::max), samples: all.len() })
}

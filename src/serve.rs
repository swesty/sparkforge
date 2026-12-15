//! The step pipe behind `generate --serve-steps`: the onboarding judge drives an engine one forced
//! token at a time, timestamps each answer on the host, and checks it against the oracle (spec
//! `gpu-runtime`, "Decode can be driven one forced token at a time"). The judge protects this module
//! from candidate patches, so the protocol lives here and nowhere else.
//!
//! One JSON object per line on stdin, one answer per line on stdout, in order:
//!
//! ```text
//! {"prefill": [128000, 791, 6864], "id": "00a1"}    consumes positions 0..3, predicts position 3
//! {"decode": 315, "id": "00a2"}                     consumes position 3, predicts position 4
//! {"decode": 9822, "activations": true, "id": "00a3"}   consumes position 4, predicts position 5
//! {"score": 13, "id": "00a4"}                       consumes nothing: log P(13) at position 5
//! ```
//!
//! A prefill starts a new sequence: it consumes its tokens at positions 0 to n-1. A decode request
//! consumes one token at the next position. The answer to either predicts the position after the
//! last token consumed: `position` and the engine's greedy `top1` for it.
//!
//! No request names a token for a position whose `top1` has not been answered, so an engine cannot
//! copy the token it is scored on into its prediction. The token's probability is asked for
//! afterwards. A decode answer also carries `logprob`: the natural-log probability the token it
//! consumed had under the logits of the answer before (one log-softmax in f64 over the whole
//! vocabulary; `null` when any logit is not finite). A `score` request asks the same of one token
//! at the position last predicted, runs no step and moves nothing; it is how the last position of a
//! sequence gets its logprob.
//!
//! Every request carries an `id` (1 to 64 characters of `0-9a-f`, however the JSON string spells
//! them) as its last field, and its answer echoes it. A caller that picks ids at random knows an answer was written after its request was
//! read to the end. An error answer echoes the id when the request could be read that far.
//!
//! A decode request may ask for `activations`: the residual stream at the consumed position at every
//! layer boundary the oracle records (`hidden.0` is the embedding, `hidden.i` the output of decoder
//! block i), each as base64 of little-endian bf16.
//!
//! ```text
//! {"id": "00a1", "position": 3, "top1": 315}
//! {"id": "00a2", "position": 4, "top1": 9822, "logprob": -0.41}
//! {"id": "00a3", "position": 5, "top1": 13, "logprob": -0.07, "activations": {"dtype": "bf16", "hidden": ["<base64>", ...]}}
//! {"id": "00a4", "position": 5, "logprob": -1.3}
//! {"error": "a decode request before any prefill"}
//! ```
//!
//! A request line may be at most `request_limit(capacity)` bytes, enough for a prefill of the whole
//! KV cache; a longer line is drained without being kept and gets one error answer.
//!
//! A request that fails gets an `error` answer and the pipe keeps serving. A refused request
//! (malformed, out of range, out of order) changes nothing; a failure inside the engine ends the
//! sequence, so the next request must be a prefill. Blank lines are not requests and get no answer.
//!
//! Nothing runs ahead of the caller: a step starts only once its request line has been read, and
//! its answer is written and flushed as soon as the step's output is on the host, before the next
//! line is read.
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};

/// An engine the pipe can drive. Implemented for the dense GPU runtime (`Dense`) and, in the host
/// tests, for the CPU reference.
pub trait StepEngine {
    fn vocab(&self) -> usize;
    /// Positions the engine's KV cache holds.
    fn capacity(&self) -> usize;
    fn layers(&self) -> usize;
    fn hidden(&self) -> usize;
    /// Starts a new sequence: runs `tokens` at positions `0..tokens.len()` and returns the greedy
    /// token for position `tokens.len()`.
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32>;
    /// Runs `token` at `pos` and returns the greedy token for `pos + 1` and, when asked, the
    /// residual stream at `pos` at every layer boundary (`layers() + 1` vectors of `hidden()`).
    fn decode(&mut self, pos: usize, token: u32, activations: bool) -> Result<(u32, Option<Vec<Vec<u16>>>)>;
    /// The logits of the last prefill or decode, as f32.
    fn logits(&mut self) -> Result<Vec<f32>>;
}

/// A request line as it arrives.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    prefill: Option<Vec<u32>>,
    decode: Option<u32>,
    score: Option<u32>,
    #[serde(default)]
    activations: bool,
    id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    Prefill { tokens: Vec<u32> },
    Decode { token: u32, activations: bool },
    /// log P(`token`) at the position last predicted. Runs no step.
    Score { token: u32 },
}

/// The longest request id, in characters.
pub const ID_LIMIT: usize = 64;

/// Whether `id` is 1 to [`ID_LIMIT`] characters of `0-9a-f`.
pub fn valid_id(id: &str) -> bool {
    (1..=ID_LIMIT).contains(&id.len()) && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The keys of a JSON object in the order they are written, as decoded strings: `"\u0069d"` is `id`.
struct Keys(Vec<String>);

impl<'de> Deserialize<'de> for Keys {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Keys;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> std::result::Result<Keys, A::Error> {
                let mut keys = vec![];
                while let Some(k) = map.next_key::<String>()? {
                    map.next_value::<serde::de::IgnoredAny>()?;
                    keys.push(k);
                }
                Ok(Keys(keys))
            }
        }
        d.deserialize_map(V)
    }
}

/// The id a request line carries, when the line is an object with a valid one. For error answers:
/// a request refused for another reason still gets its id echoed.
fn id_of(line: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    v.as_object()?.get("id")?.as_str().filter(|id| valid_id(id)).map(str::to_owned)
}

impl Request {
    /// The request on `line` and its id.
    pub fn parse(line: &str) -> Result<(String, Self)> {
        // A derived struct also accepts its fields positionally from a JSON array, so only an object is
        // a request. `Wire` is then read from the text itself, not from the `Value`: a `Value` keeps
        // only the last of repeated keys, while the derived struct refuses a repeated field.
        let v: serde_json::Value = serde_json::from_str(line).context("not a request")?;
        let object = v.as_object().context("not a request: a request is a JSON object")?;
        let w: Wire = serde_json::from_str(line).context("not a request")?;
        // Counted by key, not by value: `{"prefill": null, "decode": 3}` names two operations, though
        // the null deserializes like an omitted field.
        let operations = ["prefill", "decode", "score"].iter().filter(|k| object.contains_key(**k)).count();
        ensure!(operations == 1, "a request names exactly one of `prefill`, `decode` and `score`");
        let id = w.id.context("a request carries an `id`")?;
        ensure!(valid_id(&id), "an `id` is 1 to {ID_LIMIT} characters of 0-9a-f");
        // By the order the keys are written in, whatever their spelling: nothing of the request
        // follows its id.
        let keys: Keys = serde_json::from_str(line).context("not a request")?;
        ensure!(keys.0.last().is_some_and(|k| k == "id"), "`id` is the last field of a request");
        let request = match (w.prefill, w.decode, w.score) {
            (Some(tokens), None, None) => Request::Prefill { tokens },
            (None, Some(token), None) => return Ok((id, Request::Decode { token, activations: w.activations })),
            (None, None, Some(token)) => Request::Score { token },
            _ => bail!("a request names exactly one of `prefill`, `decode` and `score`"),
        };
        ensure!(!w.activations, "activations are returned for decode requests only");
        Ok((id, request))
    }
}

#[derive(Debug, Serialize, PartialEq)]
pub struct Activations {
    pub dtype: String,
    /// `hidden[i]` is boundary `hidden.i`, base64 of little-endian bf16.
    pub hidden: Vec<String>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct StepAnswer {
    /// The request's id.
    pub id: String,
    /// The position predicted: the one after the last token consumed.
    pub position: usize,
    /// The greedy token for `position`. Absent from a score answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top1: Option<u32>,
    /// Present (possibly `null`) in decode and score answers: for a decode, the log probability of
    /// the token it consumed, under the logits before the step; for a score, of the token it names.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprob: Option<Option<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activations: Option<Activations>,
}

#[derive(Debug, Serialize, PartialEq)]
#[serde(untagged)]
pub enum Answer {
    Step(StepAnswer),
    Error {
        /// The request's id, when the line was a request with a valid one.
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        error: String,
    },
}

/// log P(`token`) under `logits`: one log-softmax in f64. `None` when `token` is not an index of
/// `logits`, when any logit is not finite (an infinite or NaN logit elsewhere in the vocabulary would
/// otherwise go unseen), or when the result is not.
pub fn logprob(logits: &[f32], token: usize) -> Option<f64> {
    if token >= logits.len() || !logits.iter().all(|x| x.is_finite()) {
        return None;
    }
    let max = logits.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(f64::from(x)));
    let sum: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    let lp = f64::from(logits[token]) - max - sum.ln();
    lp.is_finite().then_some(lp)
}

/// Standard base64 with padding (RFC 4648 section 4).
pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let n = (b(0) << 16) | (b(1) << 8) | b(2);
        for i in 0..4 {
            out.push(if i <= chunk.len() { ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

/// Default KV cache positions for `generate --serve-steps` when `--capacity` is not given.
pub const DEFAULT_CAPACITY: usize = 8192;

/// The KV cache positions to serve with: `requested` (`--capacity`) if given, which must be 1 to
/// `max_pos` (the model's `max_position_embeddings`), or else `DEFAULT_CAPACITY` bounded by `max_pos`.
pub fn capacity(requested: Option<usize>, max_pos: usize) -> Result<usize> {
    ensure!(max_pos >= 1, "the model has no positions (max_position_embeddings is 0)");
    match requested {
        Some(c) => {
            ensure!((1..=max_pos).contains(&c), "--capacity {c} must be 1 to max_position_embeddings {max_pos}");
            Ok(c)
        }
        None => Ok(DEFAULT_CAPACITY.min(max_pos)),
    }
}

/// One sequence at a time over an engine.
pub struct Session<E> {
    engine: E,
    /// The position the next decode consumes; `None` before the first prefill and after an engine
    /// failure.
    next: Option<usize>,
}

impl<E: StepEngine> Session<E> {
    pub fn new(engine: E) -> Self {
        Self { engine, next: None }
    }

    /// The answer to one request line.
    pub fn answer(&mut self, line: &str) -> Answer {
        match Request::parse(line).and_then(|(id, r)| self.run(&id, r)) {
            Ok(a) => Answer::Step(a),
            Err(e) => Answer::Error { id: id_of(line), error: format!("{e:#}") },
        }
    }

    fn check_token(&self, what: &str, token: u32) -> Result<()> {
        let vocab = self.engine.vocab();
        ensure!((token as usize) < vocab, "{what} token {token} is past the vocabulary of {vocab}");
        Ok(())
    }

    /// log P(`token`) under the logits of the last prefill or decode.
    fn logprob(&mut self, token: u32) -> Result<Option<f64>> {
        let logits = self.engine.logits()?;
        ensure!(logits.len() == self.engine.vocab(), "the engine gave {} logits for a vocabulary of {}", logits.len(), self.engine.vocab());
        Ok(logprob(&logits, token as usize))
    }

    pub fn run(&mut self, id: &str, request: Request) -> Result<StepAnswer> {
        let capacity = self.engine.capacity();
        // Everything is checked before the engine runs, so a refused request changes nothing.
        let (position, top1, logprob, activations) = match request {
            Request::Prefill { tokens } => {
                ensure!(!tokens.is_empty(), "an empty prefill");
                ensure!(tokens.len() <= capacity, "a prefill of {} tokens is past the KV cache's {capacity} positions (--capacity)", tokens.len());
                for &t in &tokens {
                    self.check_token("prefill", t)?;
                }
                self.next = None;
                let top1 = self.engine.prefill(&tokens)?;
                (tokens.len(), Some(top1), None, None)
            }
            Request::Decode { token, activations } => {
                let pos = self.next.context("a decode request before any prefill (or after a failed step, which ends the sequence)")?;
                ensure!(pos < capacity, "position {pos} is past the KV cache's {capacity} positions (--capacity)");
                self.check_token("decode", token)?;
                self.next = None;
                // The consumed token's probability under the prediction it was forced against, read
                // before the step replaces those logits.
                let logprob = self.logprob(token)?;
                let (top1, hidden) = self.engine.decode(pos, token, activations)?;
                (pos + 1, Some(top1), Some(logprob), if activations { Some(self.activations(hidden)?) } else { None })
            }
            Request::Score { token } => {
                let pos = self.next.context("a score request before any prefill (or after a failed step, which ends the sequence)")?;
                self.check_token("scored", token)?;
                self.next = None;
                (pos, None, Some(self.logprob(token)?), None)
            }
        };
        // A prediction the caller could not feed back is the engine's fault: it ends the sequence
        // (`next` is still `None`) instead of going out as an answer.
        if let Some(top1) = top1 {
            let vocab = self.engine.vocab();
            ensure!((top1 as usize) < vocab, "the engine predicted token {top1}, past the vocabulary of {vocab}");
        }
        self.next = Some(position);
        Ok(StepAnswer { id: id.to_owned(), position, top1, logprob, activations })
    }

    fn activations(&self, hidden: Option<Vec<Vec<u16>>>) -> Result<Activations> {
        let hidden = hidden.context("the engine returned no activations")?;
        let (layers, width) = (self.engine.layers(), self.engine.hidden());
        ensure!(hidden.len() == layers + 1, "the engine gave {} activation vectors for {layers} layers (expected {})", hidden.len(), layers + 1);
        let hidden = hidden
            .iter()
            .enumerate()
            .map(|(i, v)| {
                ensure!(v.len() == width, "activation hidden.{i} has {} values, the model's width is {width}", v.len());
                Ok(base64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()))
            })
            .collect::<Result<_>>()?;
        Ok(Activations { dtype: "bf16".into(), hidden })
    }
}

/// The longest request line `serve` keeps, in bytes, for a KV cache of `capacity` positions: room
/// for a prefill of `capacity` token ids of 10 digits each, a comma and a space, plus 4 KiB for the
/// rest of the request.
pub fn request_limit(capacity: usize) -> usize {
    4096 + 16 * capacity
}

enum Frame {
    /// A line (in the buffer, with its newline).
    Line,
    /// A line longer than the limit, drained through its newline and not kept.
    TooLong,
    Eof,
}

/// Reads one newline-terminated line into `buf`, keeping at most `limit` bytes of it.
fn read_frame(input: &mut impl BufRead, buf: &mut Vec<u8>, limit: usize) -> std::io::Result<Frame> {
    buf.clear();
    let (mut any, mut over) = (false, false);
    loop {
        // A read interrupted by a signal is retried, as `BufRead::read_until` does; the bytes kept so
        // far and the framing state stay as they are.
        let available = match input.fill_buf() {
            Ok(available) => available,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if available.is_empty() {
            return Ok(if over { Frame::TooLong } else if any { Frame::Line } else { Frame::Eof });
        }
        any = true;
        let newline = available.iter().position(|&b| b == b'\n');
        let chunk = &available[..newline.map_or(available.len(), |i| i + 1)];
        if !over && buf.len() + chunk.len() > limit {
            over = true;
            buf.clear();
            buf.shrink_to_fit();
        }
        if !over {
            buf.extend_from_slice(chunk);
        }
        let n = chunk.len();
        input.consume(n);
        if newline.is_some() {
            return Ok(if over { Frame::TooLong } else { Frame::Line });
        }
    }
}

/// Answers every request line from `input` on `output`, one line each, flushed before the next
/// request is read. Returns at the end of `input`, or on the first read or write error.
pub fn serve<E: StepEngine>(engine: E, mut input: impl BufRead, mut output: impl Write) -> Result<()> {
    let limit = request_limit(engine.capacity());
    let mut session = Session::new(engine);
    let mut bytes = Vec::new();
    loop {
        // Framed by newline in bytes, so a line that is not UTF-8 gets an error answer instead of
        // ending the pipe, and bounded, so one long line can't exhaust memory.
        let answer = match read_frame(&mut input, &mut bytes, limit).context("reading a request")? {
            Frame::Eof => return Ok(()),
            Frame::TooLong => Answer::Error { id: None, error: format!("not a request: the line is longer than {limit} bytes") },
            Frame::Line => {
                let line = bytes.strip_suffix(b"\n").unwrap_or(&bytes);
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                match std::str::from_utf8(line) {
                    Ok(line) if line.trim().is_empty() => continue,
                    Ok(line) => session.answer(line),
                    Err(e) => Answer::Error { id: None, error: format!("not a request: the line is not UTF-8 ({e})") },
                }
            }
        };
        serde_json::to_writer(&mut output, &answer)?;
        output.write_all(b"\n")?;
        output.flush().context("writing an answer")?;
    }
}

/// The dense GPU runtime (`forward::Runtime`, with prefill enabled and its step graph captured).
#[cfg(feature = "cuda")]
pub struct Dense<'r, 'a> {
    rt: &'r mut crate::forward::Runtime<'a>,
    m: &'a crate::config::ModelSpec,
}

#[cfg(feature = "cuda")]
impl<'r, 'a> Dense<'r, 'a> {
    pub fn new(rt: &'r mut crate::forward::Runtime<'a>, m: &'a crate::config::ModelSpec) -> Self {
        Self { rt, m }
    }
}

#[cfg(feature = "cuda")]
impl StepEngine for Dense<'_, '_> {
    fn vocab(&self) -> usize {
        self.m.vocab as usize
    }
    fn capacity(&self) -> usize {
        self.rt.capacity()
    }
    fn layers(&self) -> usize {
        self.m.layers as usize
    }
    fn hidden(&self) -> usize {
        self.m.hidden as usize
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        // Refused before the runtime is touched, so an empty prompt from a direct caller leaves the
        // runtime as it was.
        let &first = tokens.first().context("an empty prompt")?;
        // Setting position 0 first clears a failed earlier step's stale cursor, which would
        // otherwise refuse the prefill; position 0 attends nothing, so it is always allowed.
        self.rt.set(0, first as usize)?;
        self.rt.prefill(tokens, 0)?;
        // The copy to pageable host memory returns once the prefill before it has finished.
        Ok(self.rt.tokens(tokens.len() - 1, tokens.len())?[0])
    }
    fn decode(&mut self, pos: usize, token: u32, activations: bool) -> Result<(u32, Option<Vec<Vec<u16>>>)> {
        self.rt.set(pos, token as usize)?;
        let hidden = if activations {
            // Plain launches of the same kernels, reading the residual stream back at each boundary.
            let t = self.rt.step_traced()?;
            Some(std::iter::once(t.embed).chain(t.after_mlp).collect())
        } else {
            // The captured graph.
            self.rt.step()?;
            None
        };
        Ok((self.rt.tokens(pos, pos + 1)?[0], hidden))
    }
    fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.rt.logits()?.into_iter().map(crate::reference::bf2f).collect())
    }
}

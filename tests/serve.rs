//! The step pipe (`sparkforge::serve`, behind `generate --serve-steps`) on the host: the request
//! and answer format, teacher-forced logprobs and activations against the CPU reference decode
//! step, refused requests, the end of a sequence after an engine failure, and that no step runs
//! before its request is read or after its answer is due. The GPU side (`serve::Dense`) is checked
//! on a GB10 against `generate`'s greedy output, and by the last test here, which is ignored unless
//! selected with `--ignored` and needs `SPARKFORGE_TEST_SERVE_STEPS_CHECKPOINT` to name a Llama 3.1
//! 8B checkpoint.
use anyhow::{bail, Result};
use serde_json::Value;
use sparkforge::config::ModelSpec;
use sparkforge::reference::{decode_step, DenseWeights, KvCache, Rng};
use sparkforge::serve::{base64, capacity, logprob, request_limit, serve, StepEngine, DEFAULT_CAPACITY};
use std::cell::{Cell, RefCell};
use std::io::{BufRead, Read, Write};
use std::rc::Rc;

/// Llama 3.1 8B's config shrunk to 2 layers of width 64 and a vocabulary of 40.
fn tiny() -> ModelSpec {
    let mut m = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    (m.hidden, m.heads, m.kv_heads, m.head_dim, m.intermediate, m.vocab, m.layers) = (64, 4, 2, 16, 96, 40, 2);
    m
}

/// The CPU reference decode step as a step engine: one embedding row per vocabulary entry.
struct Reference {
    m: ModelSpec,
    w: DenseWeights,
    cache: KvCache,
    logits: Vec<f64>,
}

impl Reference {
    fn new(capacity: usize) -> Self {
        let m = tiny();
        let w = DenseWeights::random(&m, m.layers as usize, m.vocab as usize, &mut Rng(0x5eed));
        let cache = KvCache::new(&m, m.layers as usize, capacity);
        Self { m, w, cache, logits: vec![] }
    }
    fn argmax(&self) -> u32 {
        self.logits.iter().enumerate().fold((0, f64::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0 as u32
    }
}

impl StepEngine for Reference {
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
            self.logits = decode_step(&self.m, &self.w, &mut self.cache, t as usize, pos)?.logits;
        }
        Ok(self.argmax())
    }
    fn decode(&mut self, pos: usize, token: u32, activations: bool) -> Result<(u32, Option<Vec<Vec<u16>>>)> {
        let t = decode_step(&self.m, &self.w, &mut self.cache, token as usize, pos)?;
        self.logits = t.logits;
        let h = self.m.hidden as usize;
        let embed = self.w.embed[token as usize * h..(token as usize + 1) * h].to_vec();
        Ok((self.argmax(), activations.then(|| std::iter::once(embed).chain(t.after_mlp).collect())))
    }
    fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.logits.iter().map(|&x| x as f32).collect())
    }
}

/// Serves `requests` (one per line) and returns every answer line, parsed.
fn run(engine: impl StepEngine, requests: &[&str]) -> Vec<Value> {
    let mut out = vec![];
    serve(engine, requests.join("\n").as_bytes(), &mut out).unwrap();
    String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

/// log P(`token`) written out directly (not through `serve::logprob`): the logits here are small, so
/// no shift is needed.
fn direct_logprob(logits: &[f32], token: usize) -> f64 {
    let z: f64 = logits.iter().map(|&x| f64::from(x).exp()).sum();
    (f64::from(logits[token]).exp() / z).ln()
}

fn bf16_b64(v: &[u16]) -> String {
    base64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

#[test]
fn teacher_forced_steps_answer_the_position_after_the_consumed_token() {
    let prompt = [3u32, 17, 25, 9];
    let (a, b, c) = (11u32, 29u32, 5u32);
    // The reference run, outside the pipe: the logits predicting positions 4, 5 and 6.
    let mut truth = Reference::new(8);
    truth.prefill(&prompt).unwrap();
    let at4 = truth.logits().unwrap();
    let top4 = truth.argmax();
    let (top5, _) = truth.decode(4, a, false).unwrap();
    let at5 = truth.logits().unwrap();
    let (top6, _) = truth.decode(5, b, false).unwrap();
    let at6 = truth.logits().unwrap();
    let want = [direct_logprob(&at4, a as usize), direct_logprob(&at5, b as usize), direct_logprob(&at6, c as usize)];
    // The scenario needs distinct tokens whose reference logprobs differ.
    assert!(want[0] != want[1] && want[1] != want[2] && want[0] != want[2], "{want:?}");

    let answers = run(Reference::new(8), &[
        &format!(r#"{{"prefill": {prompt:?}, "expect": {a}}}"#),
        &format!(r#"{{"decode": {a}, "expect": {b}}}"#),
        &format!(r#"{{"decode": {b}, "expect": {c}}}"#),
    ]);
    assert_eq!(answers.len(), 3);
    for (i, (ans, (top, expect))) in answers.iter().zip([(top4, a), (top5, b), (top6, c)]).enumerate() {
        assert_eq!(ans["position"], 4 + i, "{ans}");
        assert_eq!(ans["top1"], top, "{ans}");
        assert_eq!(ans["expect"], expect, "{ans}");
        let got = ans["logprob"].as_f64().unwrap();
        assert!((got - want[i]).abs() < 1e-12, "position {}: logprob {got}, reference {}", 4 + i, want[i]);
        assert!(ans.get("activations").is_none() && ans.get("error").is_none(), "{ans}");
    }
}

#[test]
fn feeding_back_the_top1_reproduces_greedy_decode() {
    let prompt = [1u32, 2, 3];
    let mut greedy = Reference::new(16);
    let mut want = vec![greedy.prefill(&prompt).unwrap()];
    for pos in 3..12 {
        let last = *want.last().unwrap();
        want.push(greedy.decode(pos, last, false).unwrap().0);
    }
    let mut out = vec![];
    let mut session = sparkforge::serve::Session::new(Reference::new(16));
    let first = session.run(sparkforge::serve::Request::Prefill { tokens: prompt.to_vec(), expect: None }).unwrap();
    out.push(first.top1);
    for _ in 3..12 {
        let token = *out.last().unwrap();
        out.push(session.run(sparkforge::serve::Request::Decode { token, expect: None, activations: false }).unwrap().top1);
    }
    assert_eq!(out, want);
}

#[test]
fn a_decode_returns_the_residual_stream_at_every_oracle_boundary() {
    let prompt = [7u32, 8];
    let mut truth = Reference::new(4);
    truth.prefill(&prompt).unwrap();
    let t = decode_step(&truth.m, &truth.w, &mut truth.cache, 30, 2).unwrap();
    let h = truth.m.hidden as usize;
    let mut want = vec![bf16_b64(&truth.w.embed[30 * h..31 * h])];
    want.extend(t.after_mlp.iter().map(|v| bf16_b64(v)));

    let answers = run(Reference::new(4), &[r#"{"prefill": [7, 8]}"#, r#"{"decode": 30, "activations": true}"#]);
    let acts = &answers[1]["activations"];
    assert_eq!(acts["dtype"], "bf16");
    let hidden: Vec<&str> = acts["hidden"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    // hidden.0 (the embedding) and one per decoder block: layers + 1.
    assert_eq!(hidden.len(), 3);
    assert_eq!(hidden, want);
    // 64 bf16 values are 128 bytes: 43 groups of base64, the last padded.
    assert!(hidden.iter().all(|s| s.len() == 172 && s.ends_with('=')));
    assert!(answers[0].get("activations").is_none());
}

#[test]
fn base64_matches_rfc_4648() {
    for (raw, enc) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg=="), ("fooba", "Zm9vYmE="), ("foobar", "Zm9vYmFy")] {
        assert_eq!(base64(raw.as_bytes()), enc, "{raw:?}");
    }
    assert_eq!(base64(&[0xff, 0xfe, 0xfd, 0x00]), "//79AA==");
}

#[test]
fn logprob_is_one_log_softmax_and_null_when_not_finite() {
    let uniform = vec![0.5f32; 1000];
    assert!((logprob(&uniform, 3).unwrap() + 1000f64.ln()).abs() < 1e-12);
    // Shifted by the maximum, so logits far past exp's range still give the right answer.
    let big = [1.0e4f32, 1.0e4 - 2.0];
    assert!((logprob(&big, 1).unwrap() - (-2.0 - (1.0 + (-2.0f64).exp()).ln())).abs() < 1e-12);
    assert_eq!(logprob(&[0.0, f32::NAN], 0), None);
    assert_eq!(logprob(&[f32::NEG_INFINITY, 0.0], 0), None);
    // A non-finite logit elsewhere in the vocabulary also gives null, though the expected token's
    // log-softmax alone would come out finite (-ln 2 here).
    assert_eq!(logprob(&[0.0, f32::NEG_INFINITY, 0.0], 2), None);
    assert_eq!(logprob(&[0.0, f32::INFINITY, 0.0], 2), None);
    // A token that is not an index of the logits is None, not a panic.
    assert_eq!(logprob(&[0.0], 1), None);
    assert_eq!(logprob(&[], 0), None);
    // serde_json writes the missing value as null.
    let answers = run(Constant { logits: vec![0.0, f32::NAN, 0.0], ..Constant::default() }, &[r#"{"prefill": [1], "expect": 2}"#]);
    assert!(answers[0]["logprob"].is_null() && answers[0]["expect"] == 2, "{}", answers[0]);
    let answers = run(Constant { logits: vec![0.0, f32::NEG_INFINITY, 0.0], ..Constant::default() }, &[r#"{"prefill": [1], "expect": 2}"#]);
    assert!(answers[0]["logprob"].is_null() && answers[0]["expect"] == 2, "{}", answers[0]);
}

#[test]
fn the_default_capacity_fits_the_model_and_an_explicit_one_must() {
    assert_eq!(DEFAULT_CAPACITY, 8192);
    // A 4,096-position model starts without --capacity, at its own limit.
    assert_eq!(capacity(None, 4096).unwrap(), 4096);
    assert_eq!(capacity(None, 131_072).unwrap(), 8192);
    assert_eq!(capacity(Some(4096), 4096).unwrap(), 4096);
    assert_eq!(capacity(Some(1), 4096).unwrap(), 1);
    for bad in [0, 4097] {
        let e = capacity(Some(bad), 4096).unwrap_err().to_string();
        assert!(e.contains(&format!("--capacity {bad} must be 1 to max_position_embeddings 4096")), "{e}");
    }
    assert!(capacity(None, 0).is_err());
}

#[test]
fn a_json_array_is_not_a_request() {
    // A derived struct would read these as the fields prefill, decode, expect, activations.
    let answers = run(Constant::new(16), &[r#"{"prefill": [1, 2]}"#, "[null, 3, null, false]", r#"{"decode": 4}"#]);
    assert!(answers[1]["error"].as_str().unwrap().contains("a request is a JSON object"), "{}", answers[1]);
    assert_eq!(answers[2]["position"], 3, "{}", answers[2]);
}

#[test]
fn a_line_that_is_not_utf8_gets_an_error_and_keeps_the_sequence() {
    let mut out = vec![];
    let input: &[u8] = b"{\"prefill\": [1, 2]}\n\xff\xfe\n{\"decode\": 4}\r\n{\"decode\": 5}";
    serve(Constant::new(16), input, &mut out).unwrap();
    let answers: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(answers.len(), 4, "{answers:?}");
    assert!(answers[1]["error"].as_str().unwrap().contains("not UTF-8"), "{}", answers[1]);
    // A CRLF line ending is accepted, and a last line without a newline is still a request.
    assert_eq!(answers[2]["position"], 3, "{}", answers[2]);
    assert_eq!(answers[3]["position"], 4, "{}", answers[3]);
}

/// A stub engine: every step predicts token 1 from `logits`; `fail_decode` makes the nth decode
/// fail (counting from 0); `lines` (when set) records how many request lines had been read at
/// each prefill and decode.
#[derive(Default)]
struct Constant {
    logits: Vec<f32>,
    capacity: usize,
    decodes: usize,
    fail_decode: Option<usize>,
    lines: Option<Rc<Cell<usize>>>,
    seen: Rc<RefCell<Vec<(String, usize)>>>,
}

impl Constant {
    fn new(capacity: usize) -> Self {
        Self { logits: vec![0.0; 40], capacity, ..Self::default() }
    }
    fn note(&self, what: String) {
        let lines = self.lines.as_ref().map_or(0, |l| l.get());
        self.seen.borrow_mut().push((what, lines));
    }
}

impl StepEngine for Constant {
    fn vocab(&self) -> usize {
        self.logits.len()
    }
    fn capacity(&self) -> usize {
        self.capacity.max(1)
    }
    fn layers(&self) -> usize {
        2
    }
    fn hidden(&self) -> usize {
        4
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        self.note(format!("prefill {tokens:?}"));
        Ok(1)
    }
    fn decode(&mut self, pos: usize, token: u32, activations: bool) -> Result<(u32, Option<Vec<Vec<u16>>>)> {
        self.note(format!("decode {token} at {pos}"));
        self.decodes += 1;
        if self.fail_decode == Some(self.decodes - 1) {
            bail!("device fault");
        }
        Ok((1, activations.then(|| vec![vec![0; 4]; 3])))
    }
    fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.logits.clone())
    }
}

#[test]
fn refused_requests_answer_an_error_and_change_nothing() {
    let engine = Constant::new(64);
    let seen = engine.seen.clone();
    let answers = run(engine, &[
        r#"{"decode": 4}"#,
        r#"{"prefill": [5, 6, 7]}"#,
        "",
        "not json",
        r#"{"prefill": [1], "decode": 2}"#,
        r#"{}"#,
        r#"{"prefill": [1], "activations": true}"#,
        r#"{"prefill": []}"#,
        r#"{"decode": 4, "temperature": 1}"#,
        r#"{"decode": 40}"#,
        r#"{"decode": 4, "expect": 40}"#,
        r#"{"decode": -1}"#,
        r#"{"decode": 4294967296}"#,
        r#"{"prefill": [1, 40]}"#,
        "   ",
        r#"{"decode": 4, "expect": 2}"#,
    ]);
    // Blank lines are not requests: 14 answers for 16 lines.
    assert_eq!(answers.len(), 14);
    let errors: Vec<&str> = answers.iter().filter_map(|a| a["error"].as_str()).collect();
    assert_eq!(errors.len(), 12, "{answers:?}");
    assert!(errors[0].contains("before any prefill"), "{}", errors[0]);
    assert!(errors.iter().any(|e| e.contains("exactly one of")));
    assert!(errors.iter().any(|e| e.contains("decode requests only")));
    assert!(errors.iter().any(|e| e.contains("empty prefill")));
    assert!(errors.iter().any(|e| e.contains("not a request")));
    assert!(errors.iter().any(|e| e.contains("decode token 40 is past the vocabulary of 40")));
    assert!(errors.iter().any(|e| e.contains("expected token 40")));
    assert!(errors.iter().any(|e| e.contains("prefill token 40")));
    // The prefill and the last decode ran, and the refused ones in between moved nothing: the last
    // decode still consumes position 3.
    assert_eq!(answers[1]["position"], 3);
    assert_eq!(answers[13]["position"], 4);
    assert_eq!(answers[13]["top1"], 1);
    assert!((answers[13]["logprob"].as_f64().unwrap() + 40f64.ln()).abs() < 1e-12);
    let calls: Vec<String> = seen.borrow().iter().map(|c| c.0.clone()).collect();
    assert_eq!(calls, ["prefill [5, 6, 7]", "decode 4 at 3"]);
}

#[test]
fn the_kv_cache_capacity_bounds_prefills_and_decodes() {
    let answers = run(Constant::new(6), &[
        r#"{"prefill": [1, 2, 3, 4, 5, 6, 7]}"#,
        r#"{"prefill": [1, 2, 3, 4, 5]}"#,
        r#"{"decode": 9}"#,
        r#"{"decode": 9}"#,
        r#"{"prefill": [1, 2, 3, 4, 5, 6]}"#,
    ]);
    assert!(answers[0]["error"].as_str().unwrap().contains("7 tokens is past the KV cache's 6 positions"));
    assert_eq!(answers[1]["position"], 5);
    // The decode at position 5 fills the cache and predicts position 6; nothing can consume 6.
    assert_eq!(answers[2]["position"], 6);
    assert!(answers[3]["error"].as_str().unwrap().contains("position 6 is past the KV cache's 6 positions"));
    // A prefill of the whole cache is allowed and starts a new sequence.
    assert_eq!(answers[4]["position"], 6);
}

/// `Constant` with the top-1 its prefill and decode report replaced.
struct Predicts {
    inner: Constant,
    prefill: u32,
    decode: u32,
}

impl StepEngine for Predicts {
    fn vocab(&self) -> usize { self.inner.vocab() }
    fn capacity(&self) -> usize { self.inner.capacity() }
    fn layers(&self) -> usize { self.inner.layers() }
    fn hidden(&self) -> usize { self.inner.hidden() }
    fn prefill(&mut self, t: &[u32]) -> Result<u32> { self.inner.prefill(t).map(|_| self.prefill) }
    fn decode(&mut self, p: usize, t: u32, a: bool) -> Result<(u32, Option<Vec<Vec<u16>>>)> { self.inner.decode(p, t, a).map(|(_, h)| (self.decode, h)) }
    fn logits(&mut self) -> Result<Vec<f32>> { self.inner.logits() }
}

#[test]
fn a_prediction_past_the_vocabulary_ends_the_sequence() {
    // The vocabulary is 40, so token 40 could not be fed back: it is an engine error, not an answer.
    let refused = "the engine predicted token 40, past the vocabulary of 40";
    let answers = run(Predicts { inner: Constant::new(16), prefill: 40, decode: 1 }, &[r#"{"prefill": [1]}"#, r#"{"decode": 1}"#]);
    assert_eq!(answers[0]["error"], refused, "{}", answers[0]);
    assert!(answers[1]["error"].as_str().unwrap().contains("before any prefill"), "{}", answers[1]);
    let answers = run(
        Predicts { inner: Constant::new(16), prefill: 39, decode: 40 },
        &[r#"{"prefill": [1]}"#, r#"{"decode": 39}"#, r#"{"decode": 2}"#, r#"{"prefill": [1]}"#],
    );
    assert_eq!((answers[0]["position"].clone(), answers[0]["top1"].clone()), (1.into(), 39.into()), "{}", answers[0]);
    assert_eq!(answers[1]["error"], refused, "{}", answers[1]);
    assert!(answers[2]["error"].as_str().unwrap().contains("before any prefill"), "{}", answers[2]);
    assert_eq!(answers[3]["position"], 1, "{}", answers[3]);
}

#[test]
fn an_engine_failure_ends_the_sequence_until_the_next_prefill() {
    let engine = Constant { fail_decode: Some(1), ..Constant::new(64) };
    let answers = run(engine, &[
        r#"{"prefill": [1, 2]}"#,
        r#"{"decode": 3}"#,
        r#"{"decode": 4}"#,
        r#"{"decode": 5}"#,
        r#"{"prefill": [1]}"#,
        r#"{"decode": 6, "activations": true}"#,
    ]);
    assert_eq!(answers[1]["position"], 3);
    assert_eq!(answers[2]["error"], "device fault");
    assert!(answers[3]["error"].as_str().unwrap().contains("before any prefill"));
    assert_eq!(answers[4]["position"], 1);
    assert_eq!(answers[5]["position"], 2);
    assert_eq!(answers[5]["activations"]["hidden"].as_array().unwrap().len(), 3);
}

#[test]
fn an_engine_returning_the_wrong_activations_is_an_error() {
    struct Short(Constant);
    impl StepEngine for Short {
        fn vocab(&self) -> usize { self.0.vocab() }
        fn capacity(&self) -> usize { self.0.capacity() }
        fn layers(&self) -> usize { 3 }
        fn hidden(&self) -> usize { 4 }
        fn prefill(&mut self, t: &[u32]) -> Result<u32> { self.0.prefill(t) }
        fn decode(&mut self, p: usize, t: u32, a: bool) -> Result<(u32, Option<Vec<Vec<u16>>>)> { self.0.decode(p, t, a) }
        fn logits(&mut self) -> Result<Vec<f32>> { self.0.logits() }
    }
    let answers = run(Short(Constant::new(8)), &[r#"{"prefill": [1]}"#, r#"{"decode": 2, "activations": true}"#]);
    assert!(answers[1]["error"].as_str().unwrap().contains("3 activation vectors for 3 layers (expected 4)"), "{}", answers[1]);
}

/// Hands out one request line per `fill_buf`, and before handing out line n checks that n answer
/// lines have already been written and flushed.
struct OneLineAtATime {
    lines: Vec<Vec<u8>>,
    next: usize,
    offset: usize,
    read: Rc<Cell<usize>>,
    output: Rc<RefCell<Vec<u8>>>,
}

impl Read for OneLineAtATime {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = {
            let src = self.fill_buf()?;
            let n = src.len().min(buf.len());
            buf[..n].copy_from_slice(&src[..n]);
            n
        };
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for OneLineAtATime {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.offset == 0 && self.next < self.lines.len() {
            let answered = self.output.borrow().iter().filter(|&&b| b == b'\n').count();
            assert_eq!(answered, self.next, "line {} was read before the answer to line {} was flushed", self.next + 1, self.next);
            self.read.set(self.next + 1);
        }
        Ok(self.lines.get(self.next).map_or(&[], |l| &l[self.offset..]))
    }
    fn consume(&mut self, n: usize) {
        self.offset += n;
        if self.next < self.lines.len() && self.offset == self.lines[self.next].len() {
            self.next += 1;
            self.offset = 0;
        }
    }
}

/// A buffered writer: written bytes reach the shared output only when flushed, so a reader that
/// checks the shared output sees only flushed answers.
struct Shared {
    pending: Vec<u8>,
    flushed: Rc<RefCell<Vec<u8>>>,
}

impl Write for Shared {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.pending.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.flushed.borrow_mut().append(&mut self.pending);
        Ok(())
    }
}

#[test]
fn each_step_runs_after_its_request_and_is_answered_before_the_next_is_read() {
    let requests = [r#"{"prefill": [1, 2]}"#, r#"{"decode": 3}"#, r#"{"decode": 4, "expect": 5}"#, r#"{"decode": 6, "activations": true}"#];
    let read = Rc::new(Cell::new(0));
    let output = Rc::new(RefCell::new(vec![]));
    let engine = Constant { lines: Some(read.clone()), ..Constant::new(16) };
    let seen = engine.seen.clone();
    let input = OneLineAtATime { lines: requests.iter().map(|r| format!("{r}\n").into_bytes()).collect(), next: 0, offset: 0, read, output: output.clone() };
    serve(engine, input, Shared { pending: vec![], flushed: output.clone() }).unwrap();
    // Step n ran only once line n had been read, and never with line n + 1 read.
    let lines: Vec<usize> = seen.borrow().iter().map(|c| c.1).collect();
    assert_eq!(lines, [1, 2, 3, 4]);
    assert_eq!(String::from_utf8(output.borrow().clone()).unwrap().lines().count(), 4);
}

#[test]
fn a_repeated_field_is_refused_and_keeps_the_sequence() {
    // Read as a `Value`, the last `prefill` (null) would erase the first and leave a decode.
    let answers = run(Constant::new(16), &[r#"{"prefill": [1, 2]}"#, r#"{"prefill": [7], "prefill": null, "decode": 4}"#, r#"{"decode": 4}"#]);
    assert!(answers[1]["error"].as_str().unwrap().contains("duplicate field `prefill`"), "{}", answers[1]);
    assert_eq!(answers[2]["position"], 3, "{}", answers[2]);
}

#[test]
fn an_oversized_line_is_drained_with_one_error_and_keeps_the_sequence() {
    let limit = request_limit(16);
    assert_eq!(limit, 4096 + 16 * 16);
    // 64 MiB without a newline, streamed: the pipe keeps at most `limit` bytes of it.
    let huge = std::io::repeat(b'x').take(64 << 20);
    let input = std::io::BufReader::new(b"{\"prefill\": [1, 2]}\n".chain(huge).chain(&b"\n{\"decode\": 4}\n"[..]));
    let mut out = vec![];
    serve(Constant::new(16), input, &mut out).unwrap();
    let answers: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(answers.len(), 3, "{answers:?}");
    assert_eq!(answers[1]["error"], format!("not a request: the line is longer than {limit} bytes"));
    assert_eq!(answers[2]["position"], 3, "{}", answers[2]);
    // A prefill of the whole cache with the widest token ids fits the limit: it is refused for its
    // vocabulary, not its length.
    let widest = format!(r#"{{"prefill": [{}], "expect": 4294967295}}"#, vec!["4294967295"; 16].join(", "));
    assert!(widest.len() < limit);
    let answers = run(Constant::new(16), &[&widest]);
    assert!(answers[0]["error"].as_str().unwrap().contains("past the vocabulary"), "{}", answers[0]);
}

#[test]
fn a_null_operation_still_counts_as_a_second_operation() {
    let answers = run(Constant::new(16), &[
        r#"{"prefill": [1, 2]}"#,
        r#"{"prefill": null, "decode": 3}"#,
        r#"{"prefill": [5], "decode": null}"#,
        r#"{"prefill": null}"#,
        r#"{"decode": 4}"#,
    ]);
    for a in &answers[1..4] {
        assert!(a["error"].as_str().unwrap().contains("exactly one of `prefill` and `decode`"), "{a}");
    }
    // None of them moved the sequence: the decode still consumes position 2.
    assert_eq!(answers[4]["position"], 3, "{}", answers[4]);
}

/// Hands out `chunks` one per `fill_buf`, and fails once with `Interrupted` before chunk `interrupt_at`.
struct InterruptedOnce {
    chunks: Vec<Vec<u8>>,
    next: usize,
    offset: usize,
    interrupt_at: usize,
    interrupted: bool,
}

impl Read for InterruptedOnce {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = {
            let src = self.fill_buf()?;
            let n = src.len().min(buf.len());
            buf[..n].copy_from_slice(&src[..n]);
            n
        };
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for InterruptedOnce {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.next == self.interrupt_at && self.offset == 0 && !self.interrupted {
            self.interrupted = true;
            return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
        }
        Ok(self.chunks.get(self.next).map_or(&[], |c| &c[self.offset..]))
    }
    fn consume(&mut self, n: usize) {
        self.offset += n;
        if self.next < self.chunks.len() && self.offset == self.chunks[self.next].len() {
            self.next += 1;
            self.offset = 0;
        }
    }
}

#[test]
fn a_read_interrupted_mid_line_is_retried_and_the_line_answered_once() {
    // The decode line arrives in two halves with an interrupted read between them.
    let chunks = [&b"{\"prefill\": [1, 2]}\n"[..], b"{\"deco", b"de\": 4}\n"].map(|c| c.to_vec()).to_vec();
    let input = InterruptedOnce { chunks, next: 0, offset: 0, interrupt_at: 2, interrupted: false };
    let mut out = vec![];
    serve(Constant::new(16), input, &mut out).unwrap();
    let answers: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(answers.len(), 2, "{answers:?}");
    assert_eq!(answers[1]["position"], 3, "{}", answers[1]);
}

/// `serve::Dense` on a GB10, loaded as `generate --serve-steps` loads it, with Llama 3.1 8B at the
/// path in `SPARKFORGE_TEST_SERVE_STEPS_CHECKPOINT` (opt-in: it is ignored unless `--ignored` or
/// `--include-ignored` selects it, and then fails without the checkpoint): an empty prefill is an error that leaves the
/// runtime as it was, both before a sequence and in the middle of one. The prompt and its greedy
/// tokens are `generate --tokens 128000,791,6864,315,9822,374`'s (sparkforge-probes
/// `runs/2026-12-03-SHA-967-llama-3.1-8b-greedy-match-5729ebe`).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GB10 and SPARKFORGE_TEST_SERVE_STEPS_CHECKPOINT; run with --ignored"]
fn dense_refuses_an_empty_prefill_without_touching_the_runtime_on_gb10() {
    let dir = std::env::var_os("SPARKFORGE_TEST_SERVE_STEPS_CHECKPOINT")
        .expect("SPARKFORGE_TEST_SERVE_STEPS_CHECKPOINT must name a Llama 3.1 8B checkpoint directory");
    use sparkforge::forward::{prefill_bytes, runtime_bytes, Kernels, PrefillKernels, Runtime};
    use sparkforge::serve::Dense;
    let dir = sparkforge::weights::resolve_checkpoint_dir(std::path::Path::new(&dir)).unwrap();
    let mut spec = ModelSpec::from_json(&sparkforge::weights::read_config(&dir).unwrap(), None).unwrap();
    let ck = sparkforge::weights::Checkpoint::open_dir(&dir).unwrap();
    spec.resolve_modules(ck.tensors.keys().map(String::as_str)).unwrap();
    let p = sparkforge::plan::build(&spec, &sparkforge::target::GB10, &sparkforge::plan::PlanOpts { prefill_tokens: 2048, ctx: 4096 });
    let m = &p.model;
    let (capacity, chunk) = (64, 64);
    let g = sparkforge::codegen::generate(&p);
    let b = sparkforge::weights::bind(&ck, m).unwrap();
    let rbytes = runtime_bytes(m, p.attn.splits as usize, capacity) + prefill_bytes(m, chunk);
    let admission = sparkforge::weights::admit_runtime(&ck, &b, rbytes).unwrap();
    let e = sparkforge::runtime::Engine::load(&g, "/usr/local/cuda/include").unwrap();
    unsafe { e.ctx().disable_event_tracking() };
    let s = e.ctx().new_stream().unwrap();
    let dd = sparkforge::device_weights::upload_dense(&s, &ck, &b, m, &admission, rbytes).unwrap();
    let mut rt = Runtime::new(&s, Kernels::new(&p, &g, &e).unwrap(), m, &dd, capacity).unwrap();
    rt.enable_prefill(PrefillKernels::new(&p, &g, &e).unwrap(), chunk).unwrap();
    s.synchronize().unwrap();
    drop(admission);
    rt.capture().unwrap();
    let mut dense = Dense::new(&mut rt, m);
    let empty = dense.prefill(&[]).unwrap_err();
    assert!(empty.to_string().contains("an empty prompt"), "{empty:#}");
    assert_eq!(dense.prefill(&[128000, 791, 6864, 315, 9822, 374]).unwrap(), 264);
    // In the middle of a sequence: the next decode continues it.
    dense.prefill(&[]).unwrap_err();
    assert_eq!(dense.decode(6, 264, false).unwrap().0, 3363);
}

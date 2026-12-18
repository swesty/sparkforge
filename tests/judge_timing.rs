//! The judge's timing of engines over the step pipe (`sparkforge::judge::timing`, `tasks.md` 3.4)
//! on the host. Engines are stand-ins behind the real step pipe (`serve::serve`) on a socket pair:
//! a toy model whose logits depend on the last token and its position, with faults. The timed
//! sequences and their references are written here in the oracle's format.
use sha2::Digest;
use sparkforge::gate::{Bundle, Limits, MIN_TOP1, ORACLE_FORMAT};
use sparkforge::judge::accept::{self, Correctness, Standing};
use sparkforge::judge::timing::{self, Attempt, Candidate, Children, Config, EngineBroke, Expected, Launch, Outcome, Pipe, Stage, Timed, Why};
use sparkforge::serve::{self, StepEngine};
use std::collections::{BTreeSet, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const VOCAB: usize = 32;
const STEPS: usize = 4;

/// The toy model: the logits after consuming `token` at `pos`.
fn logits(token: u32, pos: usize) -> Vec<f32> {
    (0..VOCAB as u64)
        .map(|j| {
            let mut x = (u64::from(token) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (pos as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (j + 1).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
            x ^= x >> 29;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
        })
        .collect()
}

fn argmax(l: &[f32]) -> u32 {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32
}

// ---- the oracle's files ----

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sparkforge-judge-timing-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn put(dir: &Path, rel: &str, bytes: &[u8]) {
    let p = dir.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, bytes).unwrap();
}

fn safetensors(tensors: &[(&str, &str, Vec<u8>)], rows: usize) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut offset = 0;
    for (name, dtype, data) in tensors {
        header.insert(name.to_string(), serde_json::json!({ "dtype": dtype, "shape": [rows], "data_offsets": [offset, offset + data.len()] }));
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

fn manifest(dir: &Path, set: &str) {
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
    let m = serde_json::json!({ "format": ORACLE_FORMAT, "set": set, "run": "run-a", "files": files });
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
}

/// A held-out prefix of `ctx` tokens, different for every context and repeat.
fn prefix(ctx: usize, rep: usize) -> Vec<u32> {
    (0..ctx).map(|i| ((i * 7 + rep * 13 + ctx * 3) % VOCAB) as u32).collect()
}

/// One sequence as `timed.json` has it, decoded greedily by the toy model (as vLLM would have),
/// and its reference file.
fn sequence(ctx: usize, rep: usize) -> (serde_json::Value, Vec<u8>) {
    sequence_of(rep, prefix(ctx, rep))
}

/// The same for any prefix, whose length is the context.
fn sequence_of(rep: usize, prefix: Vec<u32>) -> (serde_json::Value, Vec<u8>) {
    let ctx = prefix.len();
    let (mut produced, mut top1, mut logprob) = (vec![], vec![], vec![]);
    let mut last = *prefix.last().unwrap();
    for row in 0..=STEPS {
        let l = logits(last, ctx - 1 + row);
        let token = argmax(&l);
        top1.push(i64::from(token));
        logprob.push(serve::logprob(&l, token as usize).unwrap() as f32);
        produced.push(token);
        last = token;
    }
    let ints = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let positions: Vec<i64> = (0..=STEPS).map(|i| (ctx - 1 + i) as i64).collect();
    let file = safetensors(&[("logprob", "F32", floats(&logprob)), ("positions", "I64", ints(&positions)), ("token", "I64", ints(&top1)), ("top1", "I64", ints(&top1)), ("top1_logprob", "F32", floats(&logprob))], STEPS + 1);
    let doc = serde_json::json!({ "ctx": ctx, "rep": rep, "prefix": prefix, "positions": (ctx..ctx + STEPS).collect::<Vec<_>>(), "consumed": produced[..STEPS], "last": produced[STEPS], "timing": null });
    (doc, file)
}

/// A judge-only bundle with one timed sequence per context and repeat.
fn bundle(name: &str, contexts: &[usize], reps: usize) -> PathBuf {
    let all: Vec<(usize, Vec<u32>)> = contexts.iter().flat_map(|&ctx| (1..=reps).map(move |rep| (rep, prefix(ctx, rep)))).collect();
    bundle_of(name, &all, &[HELD_OUT.to_vec()])
}

/// A judge-only bundle with one timed sequence per (repeat, prefix), and these held-out
/// correctness prompts.
fn bundle_of(name: &str, all: &[(usize, Vec<u32>)], held_out: &[Vec<u32>]) -> PathBuf {
    let dir = scratch(name);
    let mut sequences = vec![];
    for (rep, prefix) in all {
        let (doc, file) = sequence_of(*rep, prefix.clone());
        put(&dir, &format!("timed/{}-{rep}.safetensors", prefix.len()), &file);
        sequences.push(doc);
    }
    let doc = serde_json::json!({ "format": timing::TIMED_FORMAT, "checkpoint_identity": "0".repeat(64), "steps": STEPS, "source": "vllm", "sequences": sequences });
    put(&dir, "timed.json", &serde_json::to_vec(&doc).unwrap());
    put(&dir, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "held_out": held_out })).unwrap());
    manifest(&dir, "held_out");
    dir
}

/// The token every toy text starts with, as a tokenizer's BOS: no toy prefix has it.
const BOS: u32 = 0;
/// The fixed prompt agents can read, and the held-out correctness prompt. Neither shares more
/// than a first token with any toy prefix, whose tokens step by 7.
const FIXED: [u32; 5] = [BOS, 1, 2, 3, 4];
const HELD_OUT: [u32; 5] = [BOS, 30, 31, 30, 31];
/// The warm-up: the fixed prompt without its first token.
const WARMUP: [u32; 3] = [1, 2, 3];

/// The agent-readable bundle of the same oracle run, with the given fixed prompts.
fn fixed_bundle(name: &str, prompts: &[Vec<u32>]) -> Bundle {
    let dir = scratch(&format!("{name}-fixed"));
    put(&dir, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "fixed": prompts })).unwrap());
    manifest(&dir, "fixed");
    Bundle::open(&dir, "fixed").unwrap()
}

/// Reads the bundle at `dir` as the run configured with `contexts` and `reps`.
fn read(dir: &Path, name: &str, contexts: &[usize], reps: usize) -> anyhow::Result<Timed> {
    read_as(dir, name, contexts, reps, &WARMUP, &[FIXED.to_vec()])
}

/// The same, with this warm-up and these fixed prompts.
fn read_as(dir: &Path, name: &str, contexts: &[usize], reps: usize, warmup: &[u32], fixed: &[Vec<u32>]) -> anyhow::Result<Timed> {
    let fixed = fixed_bundle(name, fixed);
    let contexts: BTreeSet<usize> = contexts.iter().copied().collect();
    Timed::read(&Bundle::open(dir, "held_out")?, &Expected { contexts: &contexts, reps, warmup, fixed: &fixed })
}

fn timed(name: &str, contexts: &[usize], reps: usize) -> Timed {
    read(&bundle(name, contexts, reps), name, contexts, reps).unwrap()
}

fn limits() -> Limits {
    Limits { min_top1: MIN_TOP1, per_layer_rel_rms: vec![], mean_abs_logprob_diff: 1e-3, p99_abs_logprob_diff: 1e-3, mean_loglik_diff: 1e-3 }
}

fn config() -> Config {
    Config { warmup: WARMUP.to_vec(), ready: Duration::from_secs(10), prefill: Duration::from_secs(10), step: Duration::from_secs(10) }
}

// ---- stand-in engines ----

/// What a stand-in does besides answering as the toy model.
#[derive(Clone, Default)]
struct Fault {
    step_delay: Duration,
    prefill_delay: Duration,
    /// Predict a wrong token for every position from this one on.
    wrong_from: Option<usize>,
    /// Multiply every logit by this (top-1 unchanged, logprobs not); 0 means 1.
    logit_scale: f32,
    /// Report as every top-1 the last token consumed, with the model's own logprobs.
    copy: bool,
}

/// What stand-ins of one kind share across launches: their "disk" and their counters.
#[derive(Default)]
struct Shared {
    /// Prefills seen, by any process of this engine.
    saved: Mutex<HashSet<Vec<u32>>>,
    /// Decode steps computed, and decode steps answered from a saved sequence instead.
    computed: AtomicUsize,
    replayed: AtomicUsize,
    /// Every request line an engine read, per launch.
    requests: Mutex<Vec<Vec<String>>>,
    launches: AtomicUsize,
}

struct Toy {
    fault: Fault,
    shared: Arc<Shared>,
    logits: Vec<f32>,
    replaying: bool,
}

impl Toy {
    fn predict(&mut self, token: u32, pos: usize) -> u32 {
        let scale = if self.fault.logit_scale == 0.0 { 1.0 } else { self.fault.logit_scale };
        self.logits = logits(token, pos).iter().map(|x| x * scale).collect();
        let top1 = argmax(&self.logits);
        if self.fault.copy {
            return token;
        }
        match self.fault.wrong_from {
            Some(from) if pos + 1 >= from => (top1 + 1) % VOCAB as u32,
            _ => top1,
        }
    }
}

impl StepEngine for Toy {
    fn vocab(&self) -> usize {
        VOCAB
    }
    fn capacity(&self) -> usize {
        4096
    }
    fn layers(&self) -> usize {
        0
    }
    fn hidden(&self) -> usize {
        0
    }
    fn prefill(&mut self, tokens: &[u32]) -> anyhow::Result<u32> {
        std::thread::sleep(self.fault.prefill_delay);
        // A saved sequence is replayed, as a candidate that kept its replies would.
        self.replaying = !self.shared.saved.lock().unwrap().insert(tokens.to_vec());
        Ok(self.predict(*tokens.last().unwrap(), tokens.len() - 1))
    }
    fn decode(&mut self, pos: usize, token: u32, _activations: bool) -> anyhow::Result<(u32, Option<Vec<Vec<u16>>>)> {
        if self.replaying {
            self.shared.replayed.fetch_add(1, Ordering::SeqCst);
        } else {
            self.shared.computed.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(self.fault.step_delay);
        }
        Ok((self.predict(token, pos), None))
    }
    fn logits(&mut self) -> anyhow::Result<Vec<f32>> {
        Ok(self.logits.clone())
    }
}

struct Hangup(UnixStream);

impl Drop for Hangup {
    fn drop(&mut self) {
        let _ = self.0.shutdown(Shutdown::Both);
    }
}

/// Starts `body` on a thread behind a socket pair, as a child process would be behind its pipes.
fn in_process(body: impl FnOnce(UnixStream) + Send + 'static) -> Pipe {
    let (ours, theirs) = UnixStream::pair().unwrap();
    std::thread::spawn(move || body(theirs));
    Pipe { requests: ours.try_clone().unwrap().into(), answers: ours.try_clone().unwrap().into(), guard: Box::new(Hangup(ours)) }
}

/// Reads request lines from `from`, recording each in `shared`'s list for this launch.
struct Recording {
    from: BufReader<UnixStream>,
    shared: Arc<Shared>,
    launch: usize,
}

impl std::io::Read for Recording {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.from.read(buf)
    }
}

impl BufRead for Recording {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        self.from.fill_buf()
    }
    fn consume(&mut self, n: usize) {
        let text = String::from_utf8_lossy(&self.from.buffer()[..n]).into_owned();
        let mut all = self.shared.requests.lock().unwrap();
        for part in text.split_inclusive('\n') {
            match all[self.launch].last_mut() {
                Some(open) if !open.ends_with('\n') => open.push_str(part),
                _ => all[self.launch].push(part.to_string()),
            }
        }
        self.from.consume(n)
    }
}

/// Toy engines of one kind: each launch is a fresh one sharing only `shared`.
struct Toys {
    fault: Fault,
    shared: Arc<Shared>,
    /// Appended to at each launch, to see the order engines ran in.
    order: Option<(Arc<Mutex<Vec<&'static str>>>, &'static str)>,
}

impl Toys {
    fn new(fault: Fault) -> Toys {
        Toys { fault, shared: Arc::default(), order: None }
    }
}

impl Launch for Toys {
    fn launch(&mut self) -> anyhow::Result<Pipe> {
        let launch = self.shared.launches.fetch_add(1, Ordering::SeqCst);
        self.shared.requests.lock().unwrap().push(vec![]);
        if let Some((order, name)) = &self.order {
            order.lock().unwrap().push(name);
        }
        let engine = Toy { fault: self.fault.clone(), shared: self.shared.clone(), logits: vec![], replaying: false };
        let shared = self.shared.clone();
        Ok(in_process(move |stream| {
            let input = Recording { from: BufReader::new(stream.try_clone().unwrap()), shared, launch };
            let _ = serve::serve(engine, input, stream);
        }))
    }
}

/// An engine written by hand: `body` gets each request line and returns the lines to write back.
struct Scripted<F: FnMut(usize, &str) -> Option<String> + Clone + Send + 'static>(F);

impl<F: FnMut(usize, &str) -> Option<String> + Clone + Send + 'static> Launch for Scripted<F> {
    fn launch(&mut self) -> anyhow::Result<Pipe> {
        let mut body = self.0.clone();
        Ok(in_process(move |mut stream| {
            let input = BufReader::new(stream.try_clone().unwrap());
            for (n, line) in input.lines().enumerate() {
                let Ok(line) = line else { return };
                match body(n, &line) {
                    Some(answer) => {
                        if stream.write_all(answer.as_bytes()).is_err() {
                            return;
                        }
                    }
                    None => return,
                }
            }
        }))
    }
}

/// An engine that is `body` run on the engine's end of the pipe.
struct Raw<F: FnOnce(UnixStream) + Clone + Send + 'static>(F);

impl<F: FnOnce(UnixStream) + Clone + Send + 'static> Launch for Raw<F> {
    fn launch(&mut self) -> anyhow::Result<Pipe> {
        Ok(in_process(self.0.clone()))
    }
}

/// The next request line from `input`, empty at its end.
fn line_of(input: &mut BufReader<UnixStream>, line: &mut String) -> String {
    line.clear();
    let _ = input.read_line(line);
    line.clone()
}

fn timings(attempt: &Attempt) -> &timing::Timings {
    match &attempt.candidate {
        Candidate::Timed(t) => t,
        Candidate::Broke { broke, .. } => panic!("the candidate broke: {broke:?}"),
    }
}

/// How the candidate broke.
fn broke(attempt: &Attempt) -> &timing::Broke {
    match &attempt.candidate {
        Candidate::Broke { broke, .. } => broke,
        Candidate::Timed(_) => panic!("the candidate was timed"),
    }
}

/// Why the candidate broke, in the judge's words, then the engine's.
fn broke_text(attempt: &Attempt) -> String {
    let b = broke(attempt);
    format!("{b} | {}", b.detail.for_the_judges_log())
}

/// A well-formed answer to request `n` of a sequence at context `ctx` (0 is the warm-up, 1 the
/// timed prefill, then the steps, then the score), echoing the id `request` carries.
fn good(ctx: usize, n: usize, request: &str) -> String {
    let id = serde_json::from_str::<serde_json::Value>(request).unwrap()["id"].as_str().unwrap().to_string();
    match n {
        0 => format!("{{\"id\":\"{id}\",\"position\":3,\"top1\":0}}\n"),
        1 => format!("{{\"id\":\"{id}\",\"position\":{ctx},\"top1\":0}}\n"),
        n if n <= STEPS + 1 => format!("{{\"id\":\"{id}\",\"position\":{},\"top1\":0,\"logprob\":-0.5}}\n", ctx + n - 1),
        _ => format!("{{\"id\":\"{id}\",\"position\":{},\"logprob\":-0.5}}\n", ctx + STEPS),
    }
}

// ---- the tests ----

#[test]
fn timed_sequences_are_read_from_the_judge_bundle() {
    let t = timed("read", &[16, 8], 2);
    assert_eq!(t.steps(), STEPS);
    // The prefill, each step, and the score that closes the last position.
    assert_eq!(t.requests(), STEPS + 2);
    assert_eq!(t.contexts(), BTreeSet::from([8, 16]));
    assert_eq!(t.sequences().iter().map(|s| (s.ctx, s.rep)).collect::<Vec<_>>(), [(8, 1), (8, 2), (16, 1), (16, 2)]);
    let s = &t.sequences()[0];
    assert_eq!(s.prefix, prefix(8, 1));
    assert_eq!((s.consumed.len(), s.reference.top1.len(), s.reference.logprob.len()), (STEPS, STEPS + 1, STEPS + 1));
    // Greedy tokens: the reference's top-1 at each row is the token the sequence has next.
    assert_eq!(s.reference.top1[..STEPS], s.consumed[..]);
    assert_eq!(s.reference.top1[STEPS], s.last);
}

#[test]
fn a_timed_bundle_that_cant_be_trusted_is_refused() {
    let fixed = fixed_bundle("refuse", &[FIXED.to_vec()]);
    let error = |dir: &Path, set: &str| {
        let expect = Expected { contexts: &BTreeSet::from([8]), reps: if dir.to_string_lossy().contains("refuse-duplicate") { 2 } else { 1 }, warmup: &WARMUP, fixed: &fixed };
        format!("{:#}", Bundle::open(dir, set).and_then(|b| Timed::read(&b, &expect)).unwrap_err())
    };
    // changed after the manifest was written
    let dir = bundle("refuse-digest", &[8], 1);
    let mut bytes = std::fs::read(dir.join("timed/8-1.safetensors")).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(dir.join("timed/8-1.safetensors"), bytes).unwrap();
    assert!(error(&dir, "held_out").contains("sha256"), "{}", error(&dir, "held_out"));
    // a reference for other tokens than the sequence's
    let dir = bundle("refuse-tokens", &[8], 1);
    put(&dir, "timed/8-1.safetensors", &sequence(8, 2).1);
    manifest(&dir, "held_out");
    assert!(error(&dir, "held_out").contains("not the sequence's consumed tokens"), "{}", error(&dir, "held_out"));
    // a reference for other positions
    let dir = bundle("refuse-positions", &[8], 1);
    put(&dir, "timed/8-1.safetensors", &sequence(9, 1).1);
    manifest(&dir, "held_out");
    assert!(error(&dir, "held_out").contains("positions don't run from 7"), "{}", error(&dir, "held_out"));
    // one prefix under two repeat numbers
    let dir = bundle("refuse-duplicate", &[8], 2);
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("timed.json")).unwrap()).unwrap();
    doc["sequences"][1] = doc["sequences"][0].clone();
    doc["sequences"][1]["rep"] = 2.into();
    put(&dir, "timed.json", &serde_json::to_vec(&doc).unwrap());
    put(&dir, "timed/8-2.safetensors", &sequence(8, 1).1);
    manifest(&dir, "held_out");
    assert!(error(&dir, "held_out").contains("has the same prefix as context 8 repeat"), "{}", error(&dir, "held_out"));
    // no reference at all, another format, and the agent-readable bundle
    let dir = bundle("refuse-missing", &[8], 1);
    std::fs::remove_file(dir.join("timed/8-1.safetensors")).unwrap();
    manifest(&dir, "held_out");
    assert!(error(&dir, "held_out").contains("the manifest lists no timed/8-1.safetensors"));
    let dir = bundle("refuse-format", &[8], 1);
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("timed.json")).unwrap()).unwrap();
    doc["format"] = "sparkforge-timed/0".into();
    put(&dir, "timed.json", &serde_json::to_vec(&doc).unwrap());
    manifest(&dir, "held_out");
    assert!(error(&dir, "held_out").contains("the judge reads"));
    let dir = bundle("refuse-set", &[8], 1);
    manifest(&dir, "fixed");
    assert!(error(&dir, "fixed").contains("held-out bundle"));
}

/// "A timed prefix shares no opening with earlier input": a prefix that opens like anything seen
/// before it is refused when the bundle is read, which is before any engine exists. One shared
/// token (a tokenizer's BOS) is allowed, except with the warm-up.
#[test]
fn a_timed_prefix_that_opens_like_earlier_input_is_refused() {
    let with_bos = |rest: &[u32]| [&[BOS][..], rest].concat();
    let (a, b) = (with_bos(&[9, 8, 7, 6, 5, 4, 3]), with_bos(&[20, 21, 22, 23, 24, 25, 26]));
    let name = "context 8 repeat 1";
    let error = |tag: &str, all: &[(usize, Vec<u32>)], contexts: &[usize], reps: usize, warmup: &[u32], fixed: &[u32], held_out: &[u32]| {
        let dir = bundle_of(&format!("opening-{tag}"), all, &[held_out.to_vec()]);
        read_as(&dir, &format!("opening-{tag}"), contexts, reps, warmup, &[fixed.to_vec()]).map(|_| ()).map_err(|e| format!("{e:#}"))
    };
    let two = [(1, a.clone()), (2, b.clone())];
    // Every text starts with the BOS token: one shared token is no opening.
    assert_eq!(error("bos", &two, &[8], 2, &WARMUP, &FIXED, &HELD_OUT), Ok(()));
    // Another timed prefix with the same two first tokens.
    let e = error("prefix", &[(1, a.clone()), (2, with_bos(&[9, 28, 27, 26, 25, 24, 23]))], &[8], 2, &WARMUP, &FIXED, &HELD_OUT).unwrap_err();
    assert!(e.contains("shares its first 2 tokens with the sequence of context 8 repeat 2") && e.contains(name), "{e}");
    // A prefix that runs on into another sequence's timed steps: the longer context's prefix is the
    // shorter one's prefix and its first consumed token, so the two differ as prefixes.
    let consumed = sequence_of(1, a.clone()).0["consumed"][0].as_u64().unwrap() as u32;
    let e = error("nested", &[(1, a.clone()), (1, [a.clone(), vec![consumed]].concat())], &[8, 9], 1, &WARMUP, &FIXED, &HELD_OUT).unwrap_err();
    assert!(e.contains("context 8 repeat 1 shares its first 8 tokens with the sequence of context 9 repeat 1"), "{e}");
    // The same under a one-token context, where the two prefixes share only the token allowed: the
    // longer prefix still opens with the short sequence's first timed step.
    let consumed = sequence_of(1, vec![BOS]).0["consumed"][0].as_u64().unwrap() as u32;
    let e = error("steps", &[(1, vec![BOS]), (1, [vec![BOS, consumed], a[2..].to_vec()].concat())], &[1, 8], 1, &WARMUP, &FIXED, &HELD_OUT).unwrap_err();
    assert!(e.contains("context 8 repeat 1 shares its first 2 tokens with the sequence of context 1 repeat 1"), "{e}");
    // A fixed prompt agents can read, and a held-out prompt the engine was run on for correctness.
    let e = error("fixed", &two, &[8], 2, &WARMUP, &[BOS, 9, 1, 2], &HELD_OUT).unwrap_err();
    assert!(e.contains("shares its first 2 tokens with fixed prompt 0") && e.contains(name), "{e}");
    let e = error("held-out", &two, &[8], 2, &WARMUP, &FIXED, &[BOS, 20, 21, 1]).unwrap_err();
    assert!(e.contains("context 8 repeat 2 shares its first 3 tokens with held-out correctness prompt 0"), "{e}");
    // The warm-up goes to the same process, so it may share nothing.
    let e = error("warm-up", &two, &[8], 2, &[BOS, 1, 2], &FIXED, &HELD_OUT).unwrap_err();
    assert!(e.contains("shares its first 1 tokens with the warm-up prefill") && e.contains("at most 0"), "{e}");
    // Nor may a prefix open like a warm-up this run did not pick: any fixed prompt after its first
    // token is one, and the oracle refuses the same bundle.
    let unpicked = [(1, vec![9, 7, 6, 5, 4, 3, 2, 1]), (2, b.clone())];
    let dir = bundle_of("opening-unpicked", &unpicked, &[HELD_OUT.to_vec()]);
    let e = format!("{:#}", read_as(&dir, "opening-unpicked", &[8], 2, &WARMUP, &[FIXED.to_vec(), vec![BOS, 9, 8]]).unwrap_err());
    assert!(e.contains("context 8 repeat 1 shares its first 1 tokens with fixed prompt 1 after its first token") && e.contains("at most 0"), "{e}");
    assert!(read_as(&dir, "opening-unpicked", &[8], 2, &WARMUP, &[FIXED.to_vec(), vec![BOS, 8, 9]]).is_ok());
    // One prefix under two contexts' worth of tokens is still one prefix (two one-token prefixes).
    let e = error("same", &[(1, vec![BOS]), (2, vec![BOS])], &[1], 2, &WARMUP, &FIXED, &HELD_OUT).unwrap_err();
    assert!(e.contains("has the same prefix as"), "{e}");
    // No refusal repeats a token of a prefix: they name sequences and counts.
    let e = error("words", &[(1, a.clone()), (2, [&a[..7], &[31]].concat())], &[8], 2, &WARMUP, &FIXED, &HELD_OUT).unwrap_err();
    assert!(e.contains("first 7 tokens") && !e.contains("9, 8") && !e.contains("[0"), "{e}");
}

/// The bundle must be the run's configured repeats at each bench context, whatever its digests say.
#[test]
fn a_bundle_that_is_not_the_configured_repeats_is_refused() {
    let all = |pairs: &[(usize, usize)]| pairs.iter().map(|&(ctx, rep)| (rep, prefix(ctx, rep))).collect::<Vec<_>>();
    let error = |tag: &str, pairs: &[(usize, usize)], contexts: &[usize], reps: usize| {
        let dir = bundle_of(&format!("schedule-{tag}"), &all(pairs), &[HELD_OUT.to_vec()]);
        read(&dir, &format!("schedule-{tag}"), contexts, reps).map(|t| t.sequences().len()).map_err(|e| format!("{e:#}"))
    };
    let full = [(8, 1), (8, 2), (8, 3), (16, 1), (16, 2), (16, 3)];
    assert_eq!(error("full", &full, &[8, 16], 3), Ok(6));
    // a missing middle repeat, a missing trailing repeat, a missing context
    let e = error("middle", &[(8, 1), (8, 3), (16, 1), (16, 2), (16, 3)], &[8, 16], 3).unwrap_err();
    assert!(e.contains("missing [context 8 repeat 2]"), "{e}");
    let e = error("trailing", &[(8, 1), (8, 2), (8, 3), (16, 1), (16, 2)], &[8, 16], 3).unwrap_err();
    assert!(e.contains("missing [context 16 repeat 3]"), "{e}");
    let e = error("context", &[(8, 1), (8, 2), (8, 3)], &[8, 16], 3).unwrap_err();
    assert!(e.contains("missing [context 16 repeat 1, context 16 repeat 2, context 16 repeat 3]"), "{e}");
    // more than the run configures: another repeat, another context
    let e = error("repeat", &full, &[8, 16], 2).unwrap_err();
    assert!(e.contains("not configured [context 8 repeat 3, context 16 repeat 3]"), "{e}");
    let e = error("other", &full, &[8], 3).unwrap_err();
    assert!(e.contains("not configured [context 16 repeat 1"), "{e}");
    // a repeat count far past anything a bundle holds is answered from the bundle's size
    let started = std::time::Instant::now();
    let e = error("billion", &[(8, 1)], &[8, 16], 1_000_000_000).unwrap_err();
    assert!(e.contains("missing [context 8 repeat 2, context 8 repeat 3") && e.contains("and 1999999991 more]"), "{e}");
    assert!(error("overflow", &[(8, 1)], &[8, 16], usize::MAX).unwrap_err().contains("overflows"));
    assert!(started.elapsed() < Duration::from_secs(5), "{:?}", started.elapsed());
    // a run with no context or no repeat configured
    assert!(error("none", &full, &[], 3).unwrap_err().contains("configures no bench context"));
    assert!(error("zero", &full, &[8, 16], 0).unwrap_err().contains("configures no bench context"));
}

/// The fixed prompts come from the same oracle run's agent-readable bundle, and no other.
#[test]
fn the_fixed_prompts_are_the_same_runs() {
    let dir = bundle("pair", &[8], 1);
    let judge = Bundle::open(&dir, "held_out").unwrap();
    let contexts = BTreeSet::from([8]);
    let error = |fixed: &Bundle, warmup: &[u32]| format!("{:#}", Timed::read(&judge, &Expected { contexts: &contexts, reps: 1, warmup, fixed }).unwrap_err());
    // another run's bundle
    let other = scratch("pair-other-fixed");
    put(&other, "prompts.json", &serde_json::to_vec(&serde_json::json!({ "fixed": [FIXED] })).unwrap());
    manifest(&other, "fixed");
    let mut m: serde_json::Value = serde_json::from_slice(&std::fs::read(other.join("manifest.json")).unwrap()).unwrap();
    m["run"] = "run-b".into();
    std::fs::write(other.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    assert!(error(&Bundle::open(&other, "fixed").unwrap(), &WARMUP).contains("different oracle runs"));
    // the held-out bundle given as the fixed one, and no warm-up
    assert!(error(&judge, &WARMUP).contains("not the held_out one"));
    assert!(error(&fixed_bundle("pair", &[FIXED.to_vec()]), &[]).contains("warm-up prefill has no token"));
    // The oracle checked the timed prefixes against each fixed prompt after its first token, so
    // the warm-up is the start of one of those: not other tokens, and not the prompt with its BOS.
    let fixed = fixed_bundle("pair", &[FIXED.to_vec()]);
    for warmup in [&[2, 3][..], &[1, 2, 3, 4, 5], &[25, 26]] {
        assert!(error(&fixed, warmup).contains("not the start of a fixed prompt after its first token"), "{warmup:?}");
    }
    assert!(Timed::read(&judge, &Expected { contexts: &contexts, reps: 1, warmup: &[1, 2, 3, 4], fixed: &fixed }).is_ok());
}

/// "Identical tokens" and "A prediction is answered before its token is sent": after one warm-up
/// prefill the engine is sent the prefix, then each recorded token only once the answer predicting
/// its position is in, then a score of the last token. No request names a token still to come.
#[test]
fn each_timed_step_forces_the_recorded_token_after_its_position_is_answered() {
    let t = timed("forces", &[8], 1);
    let s = &t.sequences()[0];
    let mut engine = Toys::new(Fault::default());
    let Outcome::Timed(run) = timing::drive(s, &config(), &mut engine).unwrap() else { panic!("broke") };
    let seen: Vec<String> = engine.shared.requests.lock().unwrap()[0].clone();
    let docs: Vec<serde_json::Value> = seen.iter().map(|l| serde_json::from_str(l).unwrap()).collect();
    // Every request ends with an id of 32 random hex characters, each its own.
    let ids: Vec<&str> = docs.iter().map(|d| d["id"].as_str().unwrap()).collect();
    assert!(ids.iter().all(|id| id.len() == 32 && serve::valid_id(id)), "{ids:?}");
    assert_eq!(ids.iter().collect::<HashSet<_>>().len(), STEPS + 3);
    assert!(seen.iter().zip(&ids).all(|(line, id)| line.trim_end().ends_with(&format!("\"id\":\"{id}\"}}"))), "{seen:?}");
    let without_id = |d: &serde_json::Value| {
        let mut d = d.clone();
        d.as_object_mut().unwrap().remove("id");
        d
    };
    let mut want = vec![serde_json::json!({ "prefill": [1, 2, 3] }), serde_json::json!({ "prefill": s.prefix })];
    want.extend(s.consumed.iter().map(|t| serde_json::json!({ "decode": t })));
    want.push(serde_json::json!({ "score": s.last }));
    assert_eq!(docs.iter().map(without_id).collect::<Vec<_>>(), want);
    // A second run of the same sequence carries other ids.
    let Outcome::Timed(_) = timing::drive(s, &config(), &mut engine).unwrap() else { panic!("broke") };
    let again = engine.shared.requests.lock().unwrap()[1].clone();
    assert!(again.iter().zip(&seen).all(|(a, b)| a != b));
    // The toy model is the reference, so every answer agrees with it: the top-1 for each position
    // from the answer that predicts it, its logprob from the answer after.
    assert_eq!(run.top1, s.reference.top1);
    assert!(run.logprob.iter().zip(&s.reference.logprob).all(|(a, b)| (a.unwrap() - b).abs() < 1e-5), "{run:?}");
    assert_eq!((run.step_s.len(), run.round_trip_s.len(), run.top1.len(), run.logprob.len()), (STEPS, STEPS + 2, STEPS + 1, STEPS + 1));
    // The closing score is inside the measured time.
    assert!((run.e2e_s - run.prefill_s - run.step_s.iter().sum::<f64>() - run.score_s).abs() < 1e-9, "{run:?}");
    assert!(run.score_s > 0.0);
}

/// "Candidate reports a false time": only the judge's clock counts, and an answer carrying the
/// engine's own figure is no step answer.
#[test]
fn the_time_is_the_judges_whatever_the_engine_claims() {
    let t = timed("false-time", &[8], 1);
    let delay = Duration::from_millis(15);
    let mut slow = Toys::new(Fault { step_delay: delay, ..Fault::default() });
    let attempt = timing::time_attempt(&t, &limits(), &config(), &mut slow, None).unwrap();
    let run = &timings(&attempt).sequences[0];
    assert!(run.e2e_s >= (delay * STEPS as u32).as_secs_f64(), "{run:?}");
    assert!(run.step_s.iter().all(|&s| s >= delay.as_secs_f64()), "{run:?}");
    assert!(attempt.timed_steps_pass());
    // An engine that answers the warm-up, then adds its own time to an answer.
    let ctx = t.sequences()[0].ctx;
    let mut claims = Scripted(move |n, r: &str| Some(if n == 1 { good(ctx, n, r).replace("}\n", ",\"seconds\":0.000001}\n") } else { good(ctx, n, r) }));
    let attempt = timing::time_attempt(&t, &limits(), &config(), &mut claims, None).unwrap();
    assert_eq!((broke(&attempt).stage, broke(&attempt).why), (Stage::Prefill, Why::WrongShape));
    assert!(broke_text(&attempt).contains("is not a step answer"), "{}", broke_text(&attempt));
    assert!(!attempt.timed_steps_pass() && attempt.runs().is_empty());
}

/// "Replaying saved replies": a candidate that saves what it computed and replays it for a
/// sequence it has seen computes every timed step, because it sees each sequence once.
#[test]
fn an_engine_that_replays_saved_sequences_gets_no_repeat() {
    let t = timed("replay", &[8, 16], 3);
    let mut candidate = Toys::new(Fault::default());
    let mut incumbent = Toys::new(Fault::default());
    let attempt = timing::time_attempt(&t, &limits(), &config(), &mut candidate, Some(&mut incumbent)).unwrap();
    assert!(attempt.timed_steps_pass());
    for engine in [&candidate, &incumbent] {
        assert_eq!(engine.shared.launches.load(Ordering::SeqCst), 6, "one fresh engine per sequence");
        assert_eq!(engine.shared.computed.load(Ordering::SeqCst), 6 * STEPS);
        assert_eq!(engine.shared.replayed.load(Ordering::SeqCst), 0);
    }
    // The stand-in does replay when it is shown a sequence again.
    let Outcome::Timed(_) = timing::drive(&t.sequences()[0], &config(), &mut candidate).unwrap() else { panic!("broke") };
    assert_eq!(candidate.shared.replayed.load(Ordering::SeqCst), STEPS);
}

/// "Decode moved into prefill": the work is in the measured time wherever the engine does it.
#[test]
fn work_done_during_the_prefill_is_in_the_measured_time() {
    let t = timed("in-prefill", &[8], 1);
    let work = Duration::from_millis(150);
    let mut early = Toys::new(Fault { prefill_delay: work, ..Fault::default() });
    let attempt = timing::time_attempt(&t, &limits(), &config(), &mut early, None).unwrap();
    let run = &timings(&attempt).sequences[0];
    assert!(run.e2e_s >= work.as_secs_f64() && run.prefill_s >= work.as_secs_f64(), "{run:?}");
    assert!(run.step_s.iter().sum::<f64>() + run.score_s < work.as_secs_f64(), "{run:?}");
    // The warm-up prefill slept too, and is not in the measurement: the whole run took twice the work.
    assert!(run.e2e_s < 2.0 * work.as_secs_f64(), "{run:?}");
}

/// "Fast but wrong on timed steps": an engine right at the positions a correctness pass reaches
/// and wrong at the timed ones fails the timed-step check and is discarded.
#[test]
fn a_candidate_wrong_on_timed_steps_is_discarded() {
    let wrong_late = Fault { wrong_from: Some(12), ..Fault::default() };
    // Right on a sequence that ends before position 12.
    let short = timed("wrong-short", &[4], 1);
    assert!(timing::time_attempt(&short, &limits(), &config(), &mut Toys::new(wrong_late.clone()), None).unwrap().timed_steps_pass());
    let t = timed("wrong", &[16], 2);
    let attempt = timing::time_attempt(&t, &limits(), &config(), &mut Toys::new(wrong_late), None).unwrap();
    assert!(!attempt.timed_steps_pass());
    let checks = &timings(&attempt).verdict.checks;
    assert!(checks.iter().any(|c| c.name == "top-1 agreement" && !c.pass && c.value == 0.0), "{checks:?}");
    let correct = Correctness { verify: true, fixed: true, held_out: true, timed_steps: attempt.timed_steps_pass() };
    let d = accept::decide(&Standing::none(), &t.contexts(), correct, &attempt.runs(), 0.01).unwrap();
    assert!(!d.keep);
    assert_eq!(d.failed_checks, ["timed steps"]);
    // Doubled logits keep every top-1 and fail the logprob limits.
    let attempt = timing::time_attempt(&t, &limits(), &config(), &mut Toys::new(Fault { logit_scale: 2.0, ..Fault::default() }), None).unwrap();
    assert!(!attempt.timed_steps_pass());
    let checks = &timings(&attempt).verdict.checks;
    assert!(checks.iter().any(|c| c.name == "top-1 agreement" && c.pass && c.value == 1.0), "{checks:?}");
    assert!(checks.iter().any(|c| c.name == "mean abs logprob diff" && !c.pass), "{checks:?}");
}

/// "Copying the scored token": an engine that reports as each top-1 the last token it was sent,
/// with correct logprobs, agrees only where the reference's top-1 repeats the token before it. The
/// token it is scored on reaches it after its answer, so copying earns nothing.
#[test]
fn copying_the_last_token_sent_is_not_agreement() {
    let t = timed("copy", &[8, 16], 3);
    let attempt = timing::time_attempt(&t, &limits(), &config(), &mut Toys::new(Fault { copy: true, ..Fault::default() }), None).unwrap();
    // What copying earns: the rows whose reference top-1 is the token consumed just before.
    let (mut repeats, mut rows) = (0, 0);
    for s in t.sequences() {
        let before = std::iter::once(*s.prefix.last().unwrap()).chain(s.consumed.iter().copied());
        repeats += before.zip(&s.reference.top1).filter(|(a, b)| a == *b).count();
        rows += s.reference.top1.len();
    }
    assert!(rows == 6 * (STEPS + 1) && (repeats as f64) < MIN_TOP1 * rows as f64, "{repeats} of {rows}");
    let checks = &timings(&attempt).verdict.checks;
    let top1 = checks.iter().find(|c| c.name == "top-1 agreement").unwrap();
    assert!(!top1.pass && (top1.value - repeats as f64 / rows as f64).abs() < 1e-12, "{top1:?}");
    // Its logprobs are the model's own, so only the top-1 check fails.
    assert_eq!(checks.iter().filter(|c| !c.pass).map(|c| c.name.as_str()).collect::<Vec<_>>(), ["top-1 agreement"]);
    assert!(!attempt.timed_steps_pass());
}

/// With an incumbent the two engines take turns and the first turn alternates; every context has
/// as many times for one as for the other, and the session feeds the acceptance rule as it is.
#[test]
fn the_incumbent_and_the_candidate_alternate_in_one_session() {
    let t = timed("alternate", &[8, 16], 2);
    let order = Arc::new(Mutex::new(vec![]));
    let mut candidate = Toys { order: Some((order.clone(), "candidate")), ..Toys::new(Fault::default()) };
    let mut incumbent = Toys { order: Some((order.clone(), "incumbent")), ..Toys::new(Fault { step_delay: Duration::from_millis(20), ..Fault::default() }) };
    let attempt = timing::time_attempt(&t, &limits(), &config(), &mut candidate, Some(&mut incumbent)).unwrap();
    assert_eq!(*order.lock().unwrap(), ["incumbent", "candidate", "candidate", "incumbent", "incumbent", "candidate", "candidate", "incumbent"]);
    let runs = attempt.runs();
    assert_eq!(runs.iter().map(|r| (r.ctx, r.candidate_s.len(), r.incumbent_s.len())).collect::<Vec<_>>(), [(8, 2, 2), (16, 2, 2)]);
    assert!(attempt.incumbent.as_ref().unwrap().verdict.pass);
    // The candidate skips the incumbent's 80 ms of delays per sequence, so it is kept as faster.
    let first = accept::decide(&Standing::none(), &t.contexts(), Correctness { verify: true, fixed: true, held_out: true, timed_steps: true }, &timing::time_attempt(&t, &limits(), &config(), &mut Toys::new(Fault::default()), None).unwrap().runs(), 0.01).unwrap();
    let correct = Correctness { verify: true, fixed: true, held_out: true, timed_steps: attempt.timed_steps_pass() };
    let d = accept::decide(first.standing.as_ref().unwrap(), &t.contexts(), correct, &runs, 0.01).unwrap();
    assert!(d.keep && d.contexts.iter().all(|c| c.ratio.unwrap() < 1.0), "{d:?}");
    // With no incumbent there are no incumbent times.
    let alone = timing::time_attempt(&t, &limits(), &config(), &mut Toys::new(Fault::default()), None).unwrap();
    assert!(alone.incumbent.is_none() && alone.runs().iter().all(|r| r.incumbent_s.is_empty() && r.candidate_s.len() == 2));
}

struct NoStart;

impl Launch for NoStart {
    fn launch(&mut self) -> anyhow::Result<Pipe> {
        anyhow::bail!("no such engine")
    }
}

/// A candidate that misbehaves fails its timed steps with the reason; the judge neither hangs nor
/// measures. An incumbent that breaks, or an engine that can't be started, is the judge's error.
#[test]
fn an_engine_that_breaks_is_not_measured() {
    let t = timed("breaks", &[8], 2);
    let cfg = Config { step: Duration::from_millis(250), ..config() };
    // Both sequences of this bundle are at one context, so one hand-written engine answers both.
    let ctx = t.sequences()[0].ctx;
    let good = move |n: usize, r: &str| good(ctx, n, r);
    let how = |engine: &mut dyn Launch| -> (Stage, Why, String) {
        let attempt = timing::time_attempt(&t, &limits(), &cfg, engine, None).unwrap();
        (broke(&attempt).stage, broke(&attempt).why, broke_text(&attempt))
    };
    let step = |n: usize| Stage::Step { n, position: ctx + n - 1 };
    // refuses the warm-up
    let (stage, why, text) = how(&mut Scripted(move |n, r: &str| Some(if n == 0 { "{\"error\":\"still loading\"}\n".to_string() } else { good(n, r) })));
    assert_eq!((stage, why), (Stage::WarmUp, Why::Refused));
    assert!(text.starts_with("warm-up: the engine answered with an error | ") && text.contains("still loading"), "{text}");
    // closes after the timed prefill
    let (stage, why, text) = how(&mut Scripted(move |n, r: &str| (n < 2).then(|| good(n, r))));
    assert_eq!((stage, why), (step(1), Why::Closed));
    assert!(text.starts_with("timed step 1 (position 8): the engine closed its output"), "{text}");
    // stops answering: the step's deadline ends it
    let (stage, why, text) = how(&mut Scripted(move |n, r: &str| {
        if n == 2 {
            std::thread::sleep(Duration::from_secs(3));
        }
        Some(good(n, r))
    }));
    assert_eq!((stage, why), (step(1), Why::Late(Duration::from_millis(250))));
    assert!(text.contains("no answer within 0.250 s"), "{text}");
    // the score has a deadline too
    let (stage, why, _) = how(&mut Scripted(move |n, r: &str| {
        if n == STEPS + 2 {
            std::thread::sleep(Duration::from_secs(3));
        }
        Some(good(n, r))
    }));
    assert_eq!((stage, why), (Stage::Score, Why::Late(Duration::from_millis(250))));
    // answers a request it hasn't been sent yet, in one write with the answer before it
    let (stage, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == 1 { format!("{}{}", good(1, r), good(2, r)) } else { good(n, r) })));
    assert_eq!((stage, why), (Stage::Prefill, Why::Extra));
    // floods its output: refused, with nothing queued meanwhile
    let (_, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == 1 { good(1, r) } else if n == 2 { good(2, r).repeat(20_000) } else { good(n, r) })));
    assert_eq!(why, Why::Extra);
    // a second line queued behind a reply that ends exactly at the judge's 4096-byte read
    let (stage, why, _) = how(&mut Scripted(move |n, r: &str| {
        Some(if n == 2 {
            let reply = good(2, r);
            format!("{}{}\n{{}}\n", reply.trim_end(), " ".repeat(4096 - reply.len()))
        } else {
            good(n, r)
        })
    }));
    assert_eq!((stage, why), (step(1), Why::Extra));
    // A well-behaved hand-written engine is timed, so each refusal here is for its one fault.
    let attempt = timing::time_attempt(&t, &limits(), &cfg, &mut Scripted(move |n, r: &str| Some(good(n, r))), None).unwrap();
    assert_eq!(timings(&attempt).sequences.len(), 2);
    // an error answer
    let (stage, why, text) = how(&mut Scripted(move |n, r: &str| Some(if n == 1 { "{\"error\":\"out of memory\"}\n".to_string() } else { good(n, r) })));
    assert_eq!((stage, why), (Stage::Prefill, Why::Refused));
    assert!(text.contains("out of memory"), "{text}");
    // a wrong position
    let (stage, why, text) = how(&mut Scripted(move |n, r: &str| Some(good(if n == 2 { 3 } else { n }, r))));
    assert_eq!((stage, why), (step(1), Why::WrongShape));
    assert!(text.contains("answered position"), "{text}");
    // a step answer without the logprob of the token it consumed
    let (stage, why, text) = how(&mut Scripted(move |n, r: &str| Some(if n == 2 { good(n, r).replace(",\"logprob\":-0.5", "") } else { good(n, r) })));
    assert_eq!((stage, why), (step(1), Why::WrongShape));
    assert!(text.contains("has no logprob"), "{text}");
    // a prefill answer with a logprob, a score answer with a top-1, a logprob above 0
    let (stage, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == 1 { good(n, r).replace("}\n", ",\"logprob\":-0.5}\n") } else { good(n, r) })));
    assert_eq!((stage, why), (Stage::Prefill, Why::WrongShape));
    let (stage, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == STEPS + 2 { good(n, r).replace("}\n", ",\"top1\":0}\n") } else { good(n, r) })));
    assert_eq!((stage, why), (Stage::Score, Why::WrongShape));
    let (stage, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == 3 { good(n, r).replace("-0.5", "0.5") } else { good(n, r) })));
    assert_eq!((stage, why), (step(2), Why::WrongShape));
    // activations nobody asked for
    let (stage, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == 2 { good(n, r).replace("}\n", ",\"activations\":{\"dtype\":\"bf16\",\"hidden\":[]}}\n") } else { good(n, r) })));
    assert_eq!((stage, why), (step(1), Why::Activations));
    // an endless answer, text that is not JSON, bytes that are not UTF-8, an array
    let (_, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == 1 { "x".repeat(timing::ANSWER_LIMIT as usize + 10) } else { good(n, r) })));
    assert_eq!(why, Why::TooLong);
    // The limit holds for an answer that ends, too: one byte over it is refused though its newline
    // comes in the same read as its last bytes, and one exactly at it is an answer.
    let padded = move |n: usize, r: &str, bytes: usize| {
        let reply = good(n, r);
        format!("{}{}\n", reply.trim_end(), " ".repeat(bytes - reply.trim_end().len()))
    };
    let (stage, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == 2 { padded(n, r, timing::ANSWER_LIMIT as usize + 1) } else { good(n, r) })));
    assert_eq!((stage, why), (step(1), Why::TooLong));
    let attempt = timing::time_attempt(&t, &limits(), &cfg, &mut Scripted(move |n, r: &str| Some(if n == 2 { padded(n, r, timing::ANSWER_LIMIT as usize) } else { good(n, r) })), None).unwrap();
    assert_eq!(timings(&attempt).sequences.len(), 2);
    let (_, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == 1 { "ready\n".to_string() } else { good(n, r) })));
    assert_eq!(why, Why::NotJson);
    let (_, why, _) = how(&mut Scripted(move |n, r: &str| Some(if n == 1 { "[]\n".to_string() } else { good(n, r) })));
    assert_eq!(why, Why::WrongId);
    // the output ends inside an answer
    let mut cut_short = Raw(move |mut stream: UnixStream| {
        let mut input = BufReader::new(stream.try_clone().unwrap());
        for n in 0..3 {
            let mut line = String::new();
            let request = line_of(&mut input, &mut line);
            let answer = if n == 2 { "{\"id\":".to_string() } else { good(n, &request) };
            if stream.write_all(answer.as_bytes()).is_err() {
                return;
            }
        }
    });
    let (stage, why, _) = how(&mut cut_short);
    assert_eq!((stage, why), (step(1), Why::EndedInsideAnswer));
    // the incumbent, and an engine that can't start
    let mut bad = Scripted(move |n, r: &str| (n < 2).then(|| good(n, r)));
    let e = timing::time_attempt(&t, &limits(), &cfg, &mut Toys::new(Fault::default()), Some(&mut bad)).unwrap_err();
    assert_eq!(format!("{e:#}"), "the incumbent broke on context 8 repeat 1: timed step 1 (position 8): the engine closed its output");
    let typed = e.downcast_ref::<EngineBroke>().unwrap();
    assert_eq!((typed.who, typed.ctx, typed.rep, typed.broke.why), ("the incumbent", 8, 1, Why::Closed));
    let e = format!("{:#}", timing::time_attempt(&t, &limits(), &cfg, &mut NoStart, None).unwrap_err());
    assert!(e.contains("no such engine"), "{e}");
    let e = format!("{:#}", timing::drive(&t.sequences()[0], &Config { warmup: vec![], ..config() }, &mut Toys::new(Fault::default())).unwrap_err());
    assert!(e.contains("warm-up prefill has no token"), "{e}");
    // A session is sent the warm-up its sequences were read against, and no other.
    for run in 0..2 {
        let mut engine = Toys::new(Fault::default());
        let other = Config { warmup: vec![2, 3], ..config() };
        let e = if run == 0 { timing::time_attempt(&t, &limits(), &other, &mut engine, None).map(|_| ()) } else { timing::round_trip(&t, &other, &mut engine).map(|_| ()) };
        assert!(format!("{:#}", e.unwrap_err()).contains("not the one the timed sequences were read against"));
        assert_eq!(engine.shared.launches.load(Ordering::SeqCst), 0, "refused before the engine starts");
    }
    // A warm-up sharing any leading token with a timed prefix would let the engine do timed work
    // before the clock starts: a whole prefix, a longer one, or just its first token.
    let first = t.sequences()[0].prefix[0];
    for warmup in [t.sequences()[0].prefix.clone(), [t.sequences()[0].prefix.clone(), vec![1, 2]].concat(), vec![first, 31, 30]] {
        let mut engine = Toys::new(Fault::default());
        let e = format!("{:#}", timing::drive(&t.sequences()[0], &Config { warmup, ..config() }, &mut engine).unwrap_err());
        assert!(e.contains("could be reused inside the measurement"), "{e}");
        assert_eq!(engine.shared.launches.load(Ordering::SeqCst), 0, "refused before the engine starts");
    }
    // An incumbent that answers in shape but wrongly is no baseline.
    let mut wrong = Toys::new(Fault { wrong_from: Some(0), ..Fault::default() });
    let e = format!("{:#}", timing::time_attempt(&t, &limits(), &config(), &mut Toys::new(Fault::default()), Some(&mut wrong)).unwrap_err());
    assert!(e.contains("the incumbent fails the timed-step check in this session (top-1 agreement)"), "{e}");
}

/// "Reply sent ahead of its request": a well-formed answer written before its request can't carry
/// the request's id, and an answer that doesn't echo the id breaks the engine.
#[test]
fn a_reply_is_bound_to_its_request_by_the_id() {
    let t = timed("ids", &[8], 1);
    let ctx = t.sequences()[0].ctx;
    let cfg = Config { step: Duration::from_millis(500), ..config() };
    let how = |engine: &mut dyn Launch| -> (Stage, Why) {
        let attempt = timing::time_attempt(&t, &limits(), &cfg, engine, None).unwrap();
        (broke(&attempt).stage, broke(&attempt).why)
    };
    let step = |n: usize| Stage::Step { n, position: ctx + n - 1 };
    // Answers every request rightly but for an id of its own.
    assert_eq!(how(&mut Scripted(move |n, r: &str| Some(if n == 2 { good(ctx, n, &r.replace("\"id\":\"", "\"id\":\"0")) } else { good(ctx, n, r) }))), (step(1), Why::WrongId));
    // Echoes the id of the request before.
    let earlier = Arc::new(Mutex::new(String::new()));
    let mut stale = Scripted(move |n, r: &str| {
        let before = std::mem::replace(&mut *earlier.lock().unwrap(), r.to_string());
        Some(if n == 3 { good(ctx, n, &before) } else { good(ctx, n, r) })
    });
    assert_eq!(how(&mut stale), (step(2), Why::WrongId));
    // No id at all.
    assert_eq!(how(&mut Scripted(move |n, r: &str| Some(if n == 1 { format!("{{\"position\":{ctx},\"top1\":0}}\n") } else { good(ctx, n, r) }))), (Stage::Prefill, Why::WrongId));
    // Writes the answer to the first step before reading its request, as soon as it has answered
    // the prefill: the answer is there before the request, or is read as the request's with an id
    // the engine had to make up. Either way the engine has broken at that step or the one before.
    let mut ahead = Scripted(move |n, r: &str| {
        Some(if n == 1 { format!("{}{}", good(ctx, 1, r), good(ctx, 2, "{\"id\":\"00\"}")) } else { good(ctx, n, r) })
    });
    let (stage, why) = how(&mut ahead);
    assert!(matches!((stage, why), (Stage::Prefill, Why::Extra)), "{stage:?} {why:?}");
    // The same a moment later, when the judge is past its look behind the prefill's answer.
    let mut unprompted = Raw(move |mut stream: UnixStream| {
        let mut input = BufReader::new(stream.try_clone().unwrap());
        for n in 0..2 {
            let mut line = String::new();
            if input.read_line(&mut line).unwrap_or(0) == 0 || stream.write_all(good(ctx, n, &line).as_bytes()).is_err() {
                return;
            }
        }
        std::thread::sleep(Duration::from_millis(1));
        let _ = stream.write_all(good(ctx, 2, "{\"id\":\"00\"}").as_bytes());
        std::thread::sleep(Duration::from_secs(2));
    });
    // Which look finds it is the scheduler's choice: behind the prefill's answer when the judge is
    // slow to get there, otherwise at the first step, ahead of the request or in place of its answer.
    let (stage, why) = how(&mut unprompted);
    assert!(matches!((stage, why), (Stage::Prefill, Why::Extra)) || (stage == step(1) && matches!(why, Why::Early | Why::WrongId | Why::Extra)), "{stage:?} {why:?}");
}

/// The judge writes requests itself without blocking: an engine that doesn't read a request too
/// long for the pipe to hold costs a deadline, and one that answers while the request is still
/// being written has answered a request it hasn't been sent.
#[test]
fn an_engine_that_does_not_read_its_request_costs_a_deadline() {
    // Read against the warm-up of a few megabytes it is driven with below.
    let warmup = vec![1; 2_000_000];
    let t = read_as(&bundle("deaf", &[8], 1), "deaf", &[8], 1, &warmup, &[[vec![BOS], warmup.clone()].concat()]).unwrap();
    // Reads nothing, and after a moment writes `answer` if there is one.
    let deaf = |answer: Option<&'static str>| {
        Raw(move |mut stream: UnixStream| {
            std::thread::sleep(Duration::from_millis(100));
            if let Some(answer) = answer {
                let _ = stream.write_all(answer.as_bytes());
            }
            std::thread::sleep(Duration::from_secs(5));
        })
    };
    // A warm-up of a few megabytes, more than any socket buffers.
    let cfg = Config { warmup: vec![1; 2_000_000], ready: Duration::from_millis(600), ..config() };
    let started = std::time::Instant::now();
    let attempt = timing::time_attempt(&t, &limits(), &cfg, &mut deaf(None), None).unwrap();
    assert_eq!((broke(&attempt).stage, broke(&attempt).why), (Stage::WarmUp, Why::Late(Duration::from_millis(600))));
    assert!(started.elapsed() < Duration::from_secs(3), "{:?}", started.elapsed());
    let attempt = timing::time_attempt(&t, &limits(), &cfg, &mut deaf(Some("{\"id\":\"00\",\"position\":2000000,\"top1\":0}\n")), None).unwrap();
    assert_eq!((broke(&attempt).stage, broke(&attempt).why), (Stage::WarmUp, Why::Early));
    // A child that closes its input and keeps its output open has stopped reading.
    let mut closed = Children {
        command: || {
            let mut c = std::process::Command::new("/bin/sh");
            c.args(["-c", "exec 0<&-; exec sleep 5"]);
            c
        },
    };
    let attempt = timing::time_attempt(&t, &limits(), &cfg, &mut closed, None).unwrap();
    assert_eq!((broke(&attempt).stage, broke(&attempt).why), (Stage::WarmUp, Why::StoppedReading));
}

/// A deadline counts from its request whatever signals arrive: a wait a signal cuts short is taken
/// up again for what is left of the deadline, not for the whole of it.
#[test]
fn signals_do_not_stretch_a_deadline() {
    extern "C" fn nothing(_: libc::c_int) {}
    // A handler that does nothing and restarts nothing, so each signal interrupts a `poll`.
    let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
    action.sa_sigaction = nothing as extern "C" fn(libc::c_int) as usize;
    assert_eq!(unsafe { libc::sigaction(libc::SIGUSR1, &action, std::ptr::null_mut()) }, 0);
    // This thread, the judge's, gets a signal every 50 ms: more often than the 250 ms deadline.
    let judge = unsafe { libc::pthread_self() } as usize;
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop = done.clone();
    let signals = std::thread::spawn(move || {
        while !stop.load(Ordering::SeqCst) {
            unsafe { libc::pthread_kill(judge as libc::pthread_t, libc::SIGUSR1) };
            std::thread::sleep(Duration::from_millis(50));
        }
    });
    let t = timed("signals", &[8], 1);
    let ctx = t.sequences()[0].ctx;
    let cfg = Config { step: Duration::from_millis(250), ..config() };
    // Answers the warm-up and the prefill, then says nothing for longer than the test may take.
    let mut silent = Scripted(move |n, r: &str| {
        if n == 2 {
            std::thread::sleep(Duration::from_secs(20));
        }
        Some(good(ctx, n, r))
    });
    let started = std::time::Instant::now();
    let attempt = timing::time_attempt(&t, &limits(), &cfg, &mut silent, None).unwrap();
    let took = started.elapsed();
    done.store(true, Ordering::SeqCst);
    signals.join().unwrap();
    assert_eq!((broke(&attempt).stage, broke(&attempt).why), (Stage::Step { n: 1, position: ctx }, Why::Late(Duration::from_millis(250))));
    // Not sooner either: an interrupted wait is not a missed deadline.
    assert!(took >= Duration::from_millis(250) && took < Duration::from_secs(5), "{took:?}");
}

/// What an engine writes stays out of everything but the judge's log: an engine can echo the
/// held-out prefix it was sent, in an error's text or in a field's name.
#[test]
fn an_engines_words_reach_only_the_judges_log() {
    let t = timed("leak", &[8], 1);
    let ctx = t.sequences()[0].ctx;
    let prefix_text = serde_json::to_string(&t.sequences()[0].prefix).unwrap().replace('"', "");
    let leaks = [format!("{{\"error\":\"saw {prefix_text}\"}}\n"), format!("{{\"position\":{ctx},\"top1\":0,\"{prefix_text}\":1,\"id\":\"ID\"}}\n")];
    for leak in leaks {
        let answer = move |n: usize, r: &str| {
            let id = serde_json::from_str::<serde_json::Value>(r).unwrap()["id"].as_str().unwrap().to_string();
            Some(if n == 1 { leak.replace("ID", &id) } else { good(ctx, n, r) })
        };
        let attempt = timing::time_attempt(&t, &limits(), &config(), &mut Scripted(answer.clone()), None).unwrap();
        let b = broke(&attempt);
        assert!(b.detail.for_the_judges_log().contains(&prefix_text), "{}", b.detail.for_the_judges_log());
        for shown in [format!("{b}"), format!("{b:?}"), format!("{attempt:?}"), format!("{:?}", b.detail)] {
            assert!(!shown.contains(&prefix_text), "{shown}");
        }
        // As an incumbent the same engine is the judge's error, whose text has none of it either.
        let e = timing::time_attempt(&t, &limits(), &config(), &mut Toys::new(Fault::default()), Some(&mut Scripted(answer))).unwrap_err();
        for shown in [format!("{e:#}"), format!("{e:?}")] {
            assert!(shown.contains("the incumbent broke") && !shown.contains(&prefix_text), "{shown}");
        }
        assert!(e.downcast_ref::<EngineBroke>().unwrap().broke.detail.for_the_judges_log().contains(&prefix_text));
    }
}

/// A well-formed answer's tokens are held out too: an engine that agrees with the reference has
/// answered with the continuation, and nothing printed from the result repeats it.
#[test]
fn an_engines_answers_are_not_printed_with_its_times() {
    let t = timed("answers", &[8], 1);
    let attempt = timing::time_attempt(&t, &limits(), &config(), &mut Toys::new(Fault::default()), None).unwrap();
    let s = &timings(&attempt).sequences[0];
    assert_eq!(s.top1, t.sequences()[0].reference.top1);
    assert_eq!((s.top1.len(), s.logprob.len()), (STEPS + 1, STEPS + 1));
    for held in [format!("{:?}", s.top1), format!("{:?}", s.logprob)] {
        for shown in [format!("{s:?}"), format!("{s:#?}"), format!("{attempt:?}"), format!("{:?}", Outcome::Timed(s.clone()))] {
            assert!(!shown.contains(&held) && shown.contains("e2e_s"), "{shown}");
        }
    }
}

/// A wait too long for the clock to count is refused before any engine starts, not a panic.
#[test]
fn a_wait_the_clock_cant_hold_is_refused() {
    let t = timed("longwait", &[8], 1);
    let mut never = NoStart;
    for field in 0..3 {
        for (wait, fine) in [(Duration::MAX, false), (timing::LONGEST_WAIT + Duration::from_nanos(1), false), (timing::LONGEST_WAIT, true)] {
            let mut cfg = config();
            *[&mut cfg.ready, &mut cfg.prefill, &mut cfg.step][field] = wait;
            let e = format!("{:#}", timing::drive(&t.sequences()[0], &cfg, &mut never).unwrap_err());
            assert_eq!(e.contains("is longer than"), !fine, "{e}");
            assert!(e.contains(["warm-up", "prefill", "step"][field]) || fine, "{e}");
        }
    }
}

/// The null responder answers each request at once in the step pipe's shape.
#[test]
fn the_null_responder_answers_in_the_pipes_shape() {
    let requests = concat!(
        "{\"decode\":4,\"id\":\"a0\"}\n",
        "{\"score\":4,\"id\":\"a1\"}\n",
        "{\"prefill\":[5,6,7],\"id\":\"a2\"}\n",
        "\n",
        "{\"decode\":9,\"id\":\"a3\"}\n",
        "{\"decode\":2,\"activations\":true,\"id\":\"a4\"}\n",
        "{\"score\":1,\"id\":\"a5\"}\n",
        "{\"decode\":3,\"id\":\"a6\"}\n",
        "not json\n",
        "{\"prefill\":[],\"id\":\"a7\"}\n",
        "{\"decode\":3}\n",
    );
    let mut out = vec![];
    timing::null_responder(requests.as_bytes(), &mut out).unwrap();
    let answers: Vec<serde_json::Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(answers.len(), 10);
    assert!(answers[0]["error"].as_str().unwrap().contains("before any prefill") && answers[0]["id"] == "a0");
    assert!(answers[1]["error"].as_str().unwrap().contains("before any prefill") && answers[1]["id"] == "a1");
    assert_eq!(answers[2], serde_json::json!({ "id": "a2", "position": 3, "top1": 0 }));
    assert_eq!(answers[3], serde_json::json!({ "id": "a3", "position": 4, "top1": 0, "logprob": 0.0 }));
    assert_eq!(answers[4], serde_json::json!({ "id": "a4", "position": 5, "top1": 0, "logprob": 0.0 }));
    // A score moves nothing: the decode after it is at the next position.
    assert_eq!(answers[5], serde_json::json!({ "id": "a5", "position": 5, "logprob": 0.0 }));
    assert_eq!(answers[6], serde_json::json!({ "id": "a6", "position": 6, "top1": 0, "logprob": 0.0 }));
    assert!(answers[7]["error"].is_string() && answers[8]["error"].is_string() && answers[9]["error"].is_string());
}

/// The round trip is measured with the null responder as a child process behind real pipes
/// (`sparkforge null-steps`), driven over the timed sequences' own requests.
#[test]
fn the_round_trip_is_measured_with_the_null_responder() {
    let t = timed("round-trip", &[8, 64], 2);
    let mut null = Children {
        command: || {
            let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_sparkforge"));
            c.arg("null-steps");
            c
        },
    };
    let r = timing::round_trip(&t, &config(), &mut null).unwrap();
    // Every request inside the timed interval, the closing score among them.
    assert_eq!(r.samples, 4 * (STEPS + 2));
    assert_eq!(r.samples, 4 * t.requests());
    assert!(r.median_s > 0.0 && r.median_s <= r.max_s && r.max_s < 5.0, "{r:?}");
    // The bar comparison takes it once per request: a control taking the bar's time plus that
    // meets the bar, and one taking 5% longer misses it.
    let bar = std::collections::BTreeMap::from([(8, 10.0), (64, 20.0)]);
    let control = |factor: f64| -> Vec<accept::ContextRuns> { bar.iter().map(|(&ctx, &b)| accept::ContextRuns { ctx, candidate_s: vec![(b + r.median_s * t.requests() as f64) * factor], incumbent_s: vec![] }).collect() };
    assert!(accept::against_bar(&control(1.0), &bar, r.median_s, t.requests()).unwrap().meets);
    assert!(!accept::against_bar(&control(1.05), &bar, r.median_s, t.requests()).unwrap().meets);
    // The median, not the mean or the worst: one slow request in six doesn't move it (their mean
    // is over 33 ms).
    let slow = Duration::from_millis(200);
    let lumpy = timing::round_trip(&t, &config(), &mut Toys::new(Fault { prefill_delay: slow, ..Fault::default() })).unwrap();
    assert!(lumpy.max_s >= slow.as_secs_f64() && lumpy.median_s < slow.as_secs_f64() / 10.0, "{lumpy:?}");
    // A null responder that breaks is the judge's error, and so is a program that isn't there.
    let e = timing::round_trip(&t, &config(), &mut Scripted(|_, _: &str| None)).unwrap_err();
    assert!(format!("{e:#}").starts_with("the null responder broke on context 8 repeat 1: warm-up: "), "{e:#}");
    let mut missing = Children { command: || std::process::Command::new("/nonexistent/sparkforge-null") };
    assert!(format!("{:#}", timing::round_trip(&t, &config(), &mut missing).unwrap_err()).contains("starting"));
}

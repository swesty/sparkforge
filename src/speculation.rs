//! Whether `generate` speculates (design D5, D6; spec speculative-decoding): `--mtp <k>` drafts k
//! tokens a round with the checkpoint's MTP layer, `--drafter <dir>` with a separate DFlash2 checkpoint. Both
//! need the PLE table resident. Decided before any weight is read, so a refusal costs nothing.
use crate::config::ModelSpec;
use crate::drafter::{BlockShape, DrafterSpec};
use crate::load_plan::PleMode;
use crate::plan::{Plan, MAX_MTP_DRAFTS};
use anyhow::{bail, Context, Result};

/// How `generate` decodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decode {
    /// One token per step. `reason` says why speculation was asked for and is off.
    Plain { reason: Option<String> },
    /// `drafts` tokens a round from the MTP layer; `index_share` reuses the first draft's
    /// indexer selection for the rest; `draft_head` asks for the 4-bit copy of `lm_head` to score
    /// drafts with ([`with_draft_head`]).
    Mtp { drafts: u32, index_share: bool, draft_head: bool },
    /// Rounds of `shape` from a separate block drafter, or with `auto` of as many of its drafts as [`CountRule`] picks each round;
    /// `draft_head` as for `Mtp`.
    Block { shape: BlockShape, auto: bool, draft_head: bool },
}

/// The option that asks for speculation, if one does. Refuses both at once.
pub fn drafting_option(mtp: bool, drafter: bool) -> Result<Option<&'static str>> {
    match (mtp, drafter) {
        (true, true) => bail!("--mtp and --drafter each choose what drafts: give one of them"),
        (true, false) => Ok(Some("--mtp")),
        (false, true) => Ok(Some("--drafter")),
        (false, false) => Ok(None),
    }
}

/// The PLE mode `generate` runs in: `--ple` when given, else resident when it speculates and on disk
/// otherwise. Plain decode takes either: resident, its prompt chunks copy their PLE rows on the device
/// (SHA-1458).
pub fn ple_mode(drafting: Option<&str>, ple: Option<PleMode>) -> PleMode {
    match ple {
        Some(mode) => mode,
        None if drafting.is_some() => PleMode::Resident,
        None => PleMode::Disk,
    }
}

/// Refuses `--check`, `--bench-ctx` and `--bench-prefill` with a drafting option, whether or not speculation
/// then runs: with `--ple disk` it turns off, and the benchmark must not quietly run plain decode.
pub fn refuse_benchmarks(drafting: Option<&str>, check: usize, bench_ctx: &[usize], bench_prefill: &[usize]) -> Result<()> {
    if let Some(option) = drafting.filter(|_| check > 0 || !bench_ctx.is_empty() || !bench_prefill.is_empty()) {
        bail!("{option} decodes text without reference checks or benchmarks: drop --check, --bench-ctx and --bench-prefill");
    }
    Ok(())
}

const PLE_ON_DISK: &str = "speculation is off because the PLE table is on disk (--ple disk): the verify rows' PLE rows are found on the GPU only when it is resident; decoding one token per step";

/// The decode `generate` runs for model `m` given `--mtp`, `--mtp-index-share on|off`,
/// `--mtp-draft-head on|off` (on when not given) and the PLE mode. Index sharing is the flag when given, else the checkpoint's
/// `index_share_for_mtp_iteration`, else on: the default vLLM's `Qwen4ExpTextConfig` gives a
/// config that does not set it (design D6). Refuses `--mtp` outside 1..=[`MAX_MTP_DRAFTS`] and on
/// a model with no MTP layer, and `--mtp-index-share` or `--mtp-draft-head` without `--mtp`. With the PLE table on disk,
/// speculation is off and `reason` names it.
pub fn choose(m: &ModelSpec, mtp: Option<u32>, index_share: Option<bool>, draft_head: Option<bool>, ple: PleMode) -> Result<Decode> {
    let Some(k) = mtp else {
        if index_share.is_some() {
            bail!("--mtp-index-share applies with --mtp");
        }
        if draft_head.is_some() {
            bail!("--mtp-draft-head applies with --mtp or --drafter");
        }
        return Ok(Decode::Plain { reason: None });
    };
    if !(1..=MAX_MTP_DRAFTS).contains(&k) {
        bail!("--mtp {k} is outside 1..{MAX_MTP_DRAFTS}: the drafts per speculative round");
    }
    let Some(h) = m.hybrid.as_ref().filter(|h| h.mtp_layers > 0) else {
        bail!("{} has no MTP layer, so it cannot draft with --mtp", m.arch);
    };
    if ple == PleMode::Disk {
        return Ok(Decode::Plain { reason: Some(PLE_ON_DISK.into()) });
    }
    Ok(Decode::Mtp { drafts: k, index_share: index_share.or(h.mtp_index_share).unwrap_or(true), draft_head: draft_head.unwrap_or(true) })
}

/// Drafts a round with `--drafter` when `--drafts` is not given: the fastest of 3 to 7 on average over the fleet's 8 A/B
/// prompts on spark-5, from 8-row blocks (sparkforge-probes `SHA-884-generate`).
pub const BLOCK_DRAFTS: u32 = 5;

/// `--drafts`: a count for every round, or `auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Drafts {
    Auto,
    Fixed(u32),
}

impl std::str::FromStr for Drafts {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        if s == "auto" { return Ok(Self::Auto); }
        s.parse().map(Self::Fixed).map_err(|_| "expected auto or a number from 1 to 7".into())
    }
}

/// The drafts `--drafts auto` chooses between, and what a round of each takes in ms from one read of the host to the next (measured
/// on spark-5, sparkforge-probes `SHA-1545-draft-scores/logs/cost.log`). A table 10% flatter or steeper moves the throughput by at most 0.3 points
/// (`SHA-1545-draft-scores`), so it need not follow every kernel change.
pub const AUTO_DRAFTS: [u32; 4] = [2, 4, 6, 7];
pub const AUTO_ROUND_MS: [f64; 4] = [46.8, 54.0, 61.7, 65.6];

/// Picks each round's drafts under `--drafts auto` (OpenSpec change `choose-draft-count-per-round`, D6): the count whose expected
/// tokens, less what the run emits in that count's round time, are the most. It never reads a clock, so a run repeats.
#[derive(Debug, Clone)]
pub struct CountRule {
    tokens: f64,
    ms: f64,
}

impl CountRule {
    /// The chance that the target accepts a draft, given that it accepted those before, is sigmoid(BASE + SLOPE * confidence): rounded
    /// from a fit on 8 prompts' recorded scores.
    const BASE: f64 = -0.5;
    const SLOPE: f64 = 0.7;
    /// The run's rate starts as if this many average rounds had run at `PRIOR_RATE` tokens a ms.
    const PRIOR_ROUNDS: f64 = 16.0;
    const PRIOR_RATE: f64 = 0.064;

    pub fn new() -> Self {
        let ms = Self::PRIOR_ROUNDS * AUTO_ROUND_MS.iter().sum::<f64>() / AUTO_ROUND_MS.len() as f64;
        Self { tokens: Self::PRIOR_RATE * ms, ms }
    }

    /// The rule for a plan whose rounds verify any of `counts`. Refuses one without every count it picks from: its blocks may also
    /// have fewer drafts than the rule reads confidences of.
    pub fn for_counts(counts: &[u32]) -> Result<Self> {
        anyhow::ensure!(AUTO_DRAFTS.iter().all(|k| counts.contains(k)), "the rule picks from {AUTO_DRAFTS:?} drafts, and the plan has rounds of {counts:?}");
        Ok(Self::new())
    }
}

impl Default for CountRule {
    fn default() -> Self { Self::new() }
}

impl Chooser for CountRule {
    fn pick(&mut self, confidence: &[f32], left: usize) -> u32 {
        let rate = self.tokens / self.ms;
        // Tokens expected of k drafts: the target's own, and each draft that all before it lead to.
        let (mut reached, mut expected) = (1.0, vec![1.0]);
        for &c in confidence {
            reached /= 1.0 + (-(Self::BASE + Self::SLOPE * f64::from(c))).exp();
            expected.push(expected[expected.len() - 1] + reached);
        }
        // No count above the smallest that can spend the budget. The smaller count on a tie.
        let enough = AUTO_DRAFTS.iter().position(|&k| k as usize + 1 >= left).unwrap_or(AUTO_DRAFTS.len() - 1);
        let gain = |i: usize| expected[AUTO_DRAFTS[i] as usize] - rate * AUTO_ROUND_MS[i];
        AUTO_DRAFTS[(1..=enough).fold(0, |best, i| if gain(i) > gain(best) { i } else { best })]
    }

    fn saw(&mut self, drafts: u32, emitted: usize) {
        self.tokens += emitted as f64;
        self.ms += AUTO_DRAFTS.iter().position(|&k| k == drafts).map_or(0.0, |i| AUTO_ROUND_MS[i]);
    }
}

/// The decode `generate --drafter` runs for model `m` and a drafter with config `drafter`: `drafts` a round
/// (`--drafts`) from blocks of `rows` (`--drafter-block`). The block is by default the one the drafter was trained
/// with, and the drafts are chosen every round, or from a block too short for that [`BLOCK_DRAFTS`] or as many as it gives. Refuses
/// a drafter that does not fit the model, a shape no kernel has, and `auto` from a short block.
pub fn choose_block(m: &ModelSpec, drafter: &DrafterSpec, drafts: Option<Drafts>, rows: Option<u32>, draft_head: Option<bool>, ple: PleMode) -> Result<Decode> {
    drafter.check_target(m)?;
    let rows = rows.unwrap_or(drafter.trained_block);
    let most = AUTO_DRAFTS[AUTO_DRAFTS.len() - 1];
    let auto = match drafts {
        Some(drafts) => drafts == Drafts::Auto,
        None => rows > most,
    };
    if auto && rows <= most {
        bail!("--drafts auto needs a block of {} rows, because it verifies up to {most} drafts a round: --drafter-block {rows} is too short", most + 1);
    }
    let fixed = match drafts {
        _ if auto => most,
        Some(Drafts::Fixed(k)) => k,
        _ => BLOCK_DRAFTS.min(rows.saturating_sub(1)),
    };
    let shape = BlockShape::new(fixed, Some(rows)).context("--drafts and --drafter-block")?;
    if ple == PleMode::Disk {
        return Ok(Decode::Plain { reason: Some(PLE_ON_DISK.into()) });
    }
    Ok(Decode::Block { shape, auto, draft_head: draft_head.unwrap_or(true) })
}

/// `plan` with the 4-bit copy of `lm_head` its drafts score with, one row at a time or also `widths` at once, or
/// `plan` as it was and why the model cannot have the copy: its drafts then score with the full head.
pub fn with_draft_head(plan: Plan, widths: &[u32]) -> (Plan, Option<String>) {
    match plan.clone().with_draft_head(widths) {
        Ok(copied) => (copied, None),
        Err(e) => (plan, Some(format!("drafts score with the full lm_head: {e:#}"))),
    }
}

/// What one batch of rounds left on the device (design D8): the result ring's slots in order
/// (`[count, tokens..]`, drafts + 2 ints each), how many the batch filled (a round after the run
/// finished fills none) and the finished flag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    pub ring: Vec<i32>,
    pub slots: usize,
    pub finished: bool,
}

/// The device side of a speculative run as the host loop sees it.
pub trait Rounds {
    /// Point the ring at its first slot, replay `rounds` rounds back to back with no host work
    /// between them, then read the ring, its filled slots and the finished flag.
    fn batch(&mut self, rounds: u32) -> Result<Batch>;
    /// The accept kernel's counters: rounds that accepted each draft position, and rounds run.
    fn counters(&mut self) -> Result<(Vec<u64>, u64)>;
}

/// The device side of a run that chooses each round's draft count: every round leaves the next one's drafts, and how sure the
/// drafter is of each.
pub trait ChosenRounds {
    /// Draft the first round's block. The drafts' confidences.
    fn first(&mut self) -> Result<Vec<f32>>;
    /// Replay one round that verifies `drafts` of the drafts there are, then read what it left ([`Batch`] of one round) and the
    /// confidences of the drafts it made for the next one.
    fn round(&mut self, drafts: u32) -> Result<(Batch, Vec<f32>)>;
    /// As [`Rounds::counters`].
    fn counters(&mut self) -> Result<(Vec<u64>, u64)>;
}

/// Chooses how many drafts each round verifies.
pub trait Chooser {
    /// The count for a round whose drafts have these confidences, with `left` tokens of the budget left.
    fn pick(&mut self, confidence: &[f32], left: usize) -> u32;
    /// The round just run verified `drafts` drafts and emitted `emitted` tokens.
    fn saw(&mut self, drafts: u32, emitted: usize);
}

/// How many of `drafts` in a row equal the tokens `next` that plain decode emits from the first draft's position on, and
/// whether the output ended (`next` is shorter than `drafts`) before a draft disagreed, so that the count is only a least.
pub fn agreed(drafts: &[u32], next: &[u32]) -> (usize, bool) {
    let n = drafts.iter().zip(next).take_while(|(a, b)| a == b).count();
    (n, n == next.len() && n < drafts.len())
}

/// Refuses a first output token (the target's, from the prompt) past the vocabulary, as
/// [`run_rounds`] refuses one from a round: it is reported and seeds the first round, even when the
/// budget leaves no round to run.
pub fn check_first_token(first: u32, vocab: u32) -> Result<()> {
    anyhow::ensure!(first < vocab, "the prompt's first output token {first} is past the vocabulary of {vocab}");
    Ok(())
}

/// Rounds in the next batch with `remaining` tokens of budget left: at most
/// [`crate::engine::round::ROUND_BATCH`], and no more than the budget could need if every round
/// emitted all `drafts + 1` tokens, so a run that ends on its budget replays no round past its end.
pub fn batch_rounds(remaining: usize, drafts: u32) -> u32 {
    let most = remaining.div_ceil(drafts as usize + 1).max(1);
    u32::try_from(most).map_or(crate::engine::round::ROUND_BATCH, |m| m.min(crate::engine::round::ROUND_BATCH))
}

/// The rounds of a speculative run: tokens emitted after the first, rounds that emitted them,
/// rounds replayed (past the end when a stop token finished a batch early), rounds that
/// accepted each draft position, and drafts each round accepted, the last round's whole count even
/// when the budget or a stop token cut its tokens short.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    pub tokens: Vec<u32>,
    pub rounds: u64,
    pub replays: u64,
    pub accepted: Vec<u64>,
    pub accepted_by_round: Vec<u32>,
    /// Drafts each round verified.
    pub verified_by_round: Vec<u32>,
}

/// Runs rounds in batches ([`batch_rounds`]) until the device says the run finished, reading the
/// ring once per batch. `budget` is the token budget the header was given and `stops` the stop
/// tokens it was given.
///
/// The ring is held to the accept kernel's own bookkeeping (`finish`), replayed slot by slot: a
/// round that runs emits 1..=drafts + 1 tokens, no more than the budget left, and stops after a
/// stop token; every round before the run's end fills its slot; the run ends with the round that
/// spends the budget or emits a stop token, no slot follows it, and the device's finished flag says the same thing after every batch. A batch that
/// fills no slot must finish. The counters must agree too: a round's count is its accepted drafts
/// plus one, and only the run's last round can be cut short, so each earlier round accepted
/// exactly count - 1 drafts and the last at least that many. `accepted` has one entry per draft
/// position, zeros when no round ran.
pub fn run_rounds(dev: &mut impl Rounds, drafts: u32, budget: usize, vocab: u32, stops: &[u32]) -> Result<Outcome> {
    let mut run = Tally::new(drafts, budget, vocab, stops);
    while !run.ended {
        let n = batch_rounds(run.left(), drafts);
        let b = dev.batch(n)?;
        run.take(&b, n, drafts)?;
    }
    run.finish(|| dev.counters())
}

/// [`run_rounds`] one round at a time, each verifying as many of its block's `most` drafts as `chooser` picks. The device's results
/// are held to the same bookkeeping. A confidence that is not a number means that the drafter's state is broken, and fails the run.
pub fn run_chosen_rounds(dev: &mut impl ChosenRounds, chooser: &mut dyn Chooser, most: u32, budget: usize, vocab: u32, stops: &[u32]) -> Result<Outcome> {
    let mut run = Tally::new(most, budget, vocab, stops);
    let mut confidence = if run.ended { vec![] } else { dev.first()? };
    while !run.ended {
        let at = run.out.rounds + 1;
        anyhow::ensure!(confidence.len() == most as usize && !confidence.iter().any(|c| c.is_nan()), "round {at} has no usable confidence in its {most} drafts: {confidence:?}");
        let drafts = chooser.pick(&confidence, run.left());
        anyhow::ensure!((1..=most).contains(&drafts), "{drafts} drafts were chosen for round {at}, outside 1..={most}");
        let before = run.out.tokens.len();
        let (b, next) = dev.round(drafts)?;
        run.take(&b, 1, drafts)?;
        chooser.saw(drafts, run.out.tokens.len() - before);
        confidence = next;
    }
    run.finish(|| dev.counters())
}

/// The rounds of a run as the host reads them, held to the accept kernel's bookkeeping ([`run_rounds`]).
struct Tally<'s> {
    out: Outcome,
    counts: Vec<usize>,
    /// The run's end as the device's bookkeeping reaches it: the budget spent or a stop token emitted.
    ended: bool,
    /// The most drafts a round verifies, which sets the ring's stride.
    most: u32,
    budget: usize,
    vocab: u32,
    stops: &'s [u32],
}

impl<'s> Tally<'s> {
    fn new(most: u32, budget: usize, vocab: u32, stops: &'s [u32]) -> Self {
        let out = Outcome { tokens: vec![], rounds: 0, replays: 0, accepted: vec![0; most as usize], accepted_by_round: vec![], verified_by_round: vec![] };
        Tally { out, counts: vec![], ended: budget == 0, most, budget, vocab, stops }
    }

    fn left(&self) -> usize { self.budget - self.out.tokens.len() }

    /// Takes what a batch of `n` rounds of `drafts` drafts left.
    fn take(&mut self, b: &Batch, n: u32, drafts: u32) -> Result<()> {
        let (stride, budget, vocab, stops, out) = (self.most as usize + 2, self.budget, self.vocab, self.stops, &mut self.out);
        out.replays += u64::from(n);
        anyhow::ensure!(b.slots <= n as usize && b.ring.len() >= b.slots * stride, "a batch of {n} rounds filled {} ring slots", b.slots);
        anyhow::ensure!(b.finished || b.slots > 0, "a batch of {n} rounds emitted nothing and did not finish");
        for slot in b.ring.chunks(stride).take(b.slots) {
            anyhow::ensure!(!self.ended, "a round filled a ring slot after the run's end (budget spent or a stop token emitted)");
            let left = budget - out.tokens.len();
            let count = usize::try_from(slot[0]).ok().filter(|&c| (1..=drafts as usize + 1).contains(&c))
                .ok_or_else(|| anyhow::anyhow!("a round emitted {} tokens, outside 1..={}", slot[0], drafts + 1))?;
            anyhow::ensure!(count <= left, "a round emitted {count} tokens with {left} of the budget of {budget} left");
            for (i, &t) in slot[1..1 + count].iter().enumerate() {
                let t = u32::try_from(t).ok().filter(|&t| t < vocab).ok_or_else(|| anyhow::anyhow!("a round emitted token {t}, past the vocabulary of {vocab}"))?;
                anyhow::ensure!(i + 1 == count || !stops.contains(&t), "a round emitted tokens past stop token {t}");
                out.tokens.push(t);
            }
            self.ended = count == left || out.tokens.last().is_some_and(|t| stops.contains(t));
            out.rounds += 1;
            out.verified_by_round.push(drafts);
            self.counts.push(count);
        }
        let ended = self.ended;
        anyhow::ensure!(b.finished == ended, "after {} of {budget} tokens the device {} the run, but {}", out.tokens.len(),
            if b.finished { "finished" } else { "did not finish" },
            if ended { "the budget is spent or a stop token was emitted" } else { "the budget is not spent and no stop token was emitted" });
        // A round before the run's end always fills its slot.
        anyhow::ensure!(ended || b.slots == n as usize, "a batch of {n} rounds filled {} ring slots before the run's end", b.slots);
        Ok(())
    }

    /// The run's outcome, once the device's `counters` agree with the ring.
    fn finish(self, counters: impl FnOnce() -> Result<(Vec<u64>, u64)>) -> Result<Outcome> {
        let Tally { mut out, counts, most, budget, .. } = self;
        if budget > 0 {
            let (accepted, rounds) = counters()?;
            anyhow::ensure!(rounds == out.rounds && accepted.len() == most as usize,
                "the device counted {rounds} rounds and {} draft positions; the ring held {} rounds of {most}", accepted.len(), out.rounds);
            // Rounds that accepted draft i + 1: the earlier rounds whose count shows it, and possibly
            // the last round, which accepted at least count - 1 drafts (a prefix of the positions).
            let (&last, earlier) = counts.split_last().expect("a run with a budget emitted a round");
            let (mut last_accepted, mut last_drafts) = (true, 0);
            for (i, &a) in accepted.iter().enumerate() {
                let shown = earlier.iter().filter(|&&c| c >= i + 2).count() as u64;
                let extra = a.checked_sub(shown).filter(|&e| e <= u64::from(last_accepted))
                    .ok_or_else(|| anyhow::anyhow!("the device counted {a} rounds accepting draft {}; the ring shows {shown} before the last", i + 1))?;
                anyhow::ensure!(extra == 1 || last < i + 2, "the device counted {a} rounds accepting draft {}; the last round emitted {last} tokens, so it accepted it", i + 1);
                last_accepted = extra == 1;
                last_drafts += u32::from(last_accepted);
            }
            let verified = out.verified_by_round.last().copied().unwrap_or(0);
            anyhow::ensure!(last_drafts <= verified, "the device counted {last_drafts} accepted drafts in the last round, which verified {verified}");
            out.accepted_by_round = earlier.iter().map(|&c| c as u32 - 1).chain([last_drafts]).collect();
            out.accepted = accepted;
        }
        Ok(out)
    }
}

/// What a speculative run reports (spec speculative-decoding): printed, and written by `--json`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SpecReport {
    /// What drafted: `mtp` or `dflash2`.
    pub drafter: &'static str,
    /// The drafts a round verifies, or the most when they are chosen every round (`verified_by_round`).
    pub drafts: u32,
    /// Rows of the block drafter's block.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_rows: Option<u32>,
    /// With the MTP layer, whether drafts after the first reuse its indexer selection.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_share: Option<bool>,
    /// Whether drafts were scored with the 4-bit copy of `lm_head` (else the full head).
    pub draft_head: bool,
    pub temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub prompt_tokens: usize,
    /// Whether the prompt went in as chunks.
    pub prompt_chunks: bool,
    /// From the prompt to the first round: the target's prompt and the drafter's part of it.
    pub ttft_ms: f64,
    /// With the prompt in chunks, the part of `ttft_ms` the MTP prefill took after them; without
    /// (`--token-by-token`) it runs beside the target's steps and has no time of its own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_prefill_ms: Option<f64>,
    /// Tokens emitted by the rounds (the first token, from the prefill, is not counted).
    pub decode_tokens: usize,
    pub decode_secs: f64,
    pub decode_tok_s: f64,
    pub rounds: u64,
    /// Rounds replayed, rounds included that ran after a stop token finished the run.
    pub replays: u64,
    pub mean_emitted_per_round: f64,
    /// For each draft position, the fraction of the rounds that verified it which accepted it.
    pub acceptance: Vec<f64>,
    /// Drafts each round accepted, in order (the JSON report only; not printed).
    pub accepted_by_round: Vec<u32>,
    /// Drafts each round verified, in order, when they are chosen every round.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_by_round: Option<Vec<u32>>,
    pub output: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub env: Option<crate::results::Env>,
}

impl SpecReport {
    /// The report of a run whose prefill gave `first` after `ttft_ms` (`mtp_prefill_ms` of it the
    /// MTP prefill's after prompt chunks) and whose rounds gave `outcome` in `decode_secs`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(drafts: u32, index_share: bool, draft_head: bool, temperature: f32, seed: Option<u64>, prompt_tokens: usize, ttft_ms: f64,
               mtp_prefill_ms: Option<f64>, first: u32, outcome: &Outcome, decode_secs: f64) -> Self {
        let rounds = outcome.rounds.max(1) as f64;
        Self {
            drafter: "mtp", drafts, block_rows: None, index_share: Some(index_share), draft_head, temperature, seed, prompt_tokens,
            prompt_chunks: mtp_prefill_ms.is_some(), ttft_ms, mtp_prefill_ms,
            decode_tokens: outcome.tokens.len(),
            decode_secs,
            decode_tok_s: if decode_secs > 0.0 { outcome.tokens.len() as f64 / decode_secs } else { 0.0 },
            rounds: outcome.rounds,
            replays: outcome.replays,
            mean_emitted_per_round: if outcome.rounds == 0 { 0.0 } else { outcome.tokens.len() as f64 / rounds },
            acceptance: outcome.accepted.iter().zip(1..).map(|(&a, position)| {
                a as f64 / outcome.verified_by_round.iter().filter(|&&k| k >= position).count().max(1) as f64
            }).collect(),
            accepted_by_round: outcome.accepted_by_round.clone(),
            verified_by_round: None,
            output: std::iter::once(first).chain(outcome.tokens.iter().copied()).collect(),
            env: None,
        }
    }

    /// This report for a run whose drafts came from a block drafter's blocks of `rows` rows.
    pub fn with_block(self, rows: u32, prompt_chunks: bool) -> Self {
        Self { drafter: "dflash2", block_rows: Some(rows), index_share: None, prompt_chunks, ..self }
    }

    /// This report for a run that chose its drafts every round, as `outcome` holds them.
    pub fn with_chosen(self, outcome: &Outcome) -> Self {
        Self { verified_by_round: Some(outcome.verified_by_round.clone()), ..self }
    }

    /// The report's lines as `generate` prints them.
    pub fn lines(&self) -> Vec<String> {
        let acceptance: Vec<String> = self.acceptance.iter().map(|a| format!("{a:.3}")).collect();
        let run = match self.block_rows {
            Some(rows) => {
                let drafts = if self.verified_by_round.is_some() { format!("up to {} drafts a round, chosen every round,", self.drafts) } else { format!("{} drafts a round", self.drafts) };
                format!("--drafter: {drafts} from a block of {rows} rows, {} head", if self.draft_head { "4-bit" } else { "full" })
            }
            None => format!("--mtp {}", self.drafts),
        };
        let prompt = match (self.mtp_prefill_ms, self.prompt_chunks) {
            (Some(mtp), _) => format!(" in chunks; {mtp:.1} ms of it the MTP prefill"),
            (None, true) => " in chunks".into(),
            (None, false) => ", token by token".into(),
        };
        let mut lines = vec![
            format!("Flash Next {run}: {:.1} ms to first token ({} prompt tokens{prompt})", self.ttft_ms, self.prompt_tokens),
            format!("decode: {:.2} tok/s ({} tokens in {:.3} s), {} rounds ({} replayed), {:.3} emitted per round",
                self.decode_tok_s, self.decode_tokens, self.decode_secs, self.rounds, self.replays, self.mean_emitted_per_round),
            format!("acceptance by draft position: {}", acceptance.join(" / ")),
            format!("output ids: {:?}", self.output),
        ];
        if let Some(verified) = &self.verified_by_round {
            let of = |k: u32| format!("{} of {k}", verified.iter().filter(|&&v| v == k).count());
            lines.insert(3, format!("rounds by drafts verified: {}", AUTO_DRAFTS.map(of).join(", ")));
        }
        lines
    }
}

//! Whether `generate` speculates (design D5, D6; spec speculative-decoding): `--mtp <k>` drafts k
//! tokens a round with the checkpoint's MTP layer, which needs the PLE table resident. Decided
//! before any weight is read, so a refusal costs nothing.
use crate::config::ModelSpec;
use crate::load_plan::PleMode;
use crate::plan::{Plan, MAX_MTP_DRAFTS};
use anyhow::{bail, Result};

/// How `generate` decodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decode {
    /// One token per step. `reason` says why speculation was asked for and is off.
    Plain { reason: Option<String> },
    /// `drafts` tokens a round from the MTP layer; `index_share` reuses the first draft's
    /// indexer selection for the rest; `draft_head` asks for the 4-bit copy of `lm_head` to score
    /// drafts with ([`with_draft_head`]).
    Mtp { drafts: u32, index_share: bool, draft_head: bool },
}

/// The PLE mode `generate` runs in: `--ple` when given, else resident with `--mtp` and on disk
/// without. Refuses `--ple resident` without `--mtp`: plain decode gathers its PLE rows from disk.
pub fn ple_mode(mtp: Option<u32>, ple: Option<PleMode>) -> Result<PleMode> {
    Ok(match ple {
        Some(PleMode::Resident) if mtp.is_none() => bail!("--ple resident applies with --mtp: plain decode reads the PLE table from disk"),
        Some(mode) => mode,
        None if mtp.is_some() => PleMode::Resident,
        None => PleMode::Disk,
    })
}

/// Refuses `--check`, `--bench-ctx` and `--bench-prefill` with `--mtp`, whether or not speculation
/// then runs: with `--ple disk` it turns off, and the benchmark must not quietly run plain decode.
pub fn refuse_with_mtp(mtp: Option<u32>, check: usize, bench_ctx: &[usize], bench_prefill: &[usize]) -> Result<()> {
    if mtp.is_some() && (check > 0 || !bench_ctx.is_empty() || !bench_prefill.is_empty()) {
        bail!("--mtp decodes text without reference checks or benchmarks: drop --check, --bench-ctx and --bench-prefill");
    }
    Ok(())
}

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
            bail!("--mtp-draft-head applies with --mtp");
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
        return Ok(Decode::Plain { reason: Some("speculation is off because the PLE table is on disk (--ple disk): the verify rows' PLE rows are found on the GPU only when it is resident; decoding one token per step".into()) });
    }
    Ok(Decode::Mtp { drafts: k, index_share: index_share.or(h.mtp_index_share).unwrap_or(true), draft_head: draft_head.unwrap_or(true) })
}

/// `plan` with the 4-bit copy of `lm_head` its MTP drafts score with, or `plan` as it was and why
/// the model cannot have the copy: its drafts then score with the full head.
pub fn with_draft_head(plan: Plan) -> (Plan, Option<String>) {
    match plan.clone().with_draft_head(&[]) {
        Ok(copied) => (copied, None),
        Err(e) => (plan, Some(format!("MTP drafts score with the full lm_head: {e:#}"))),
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
/// rounds replayed (past the end when a stop token finished a batch early), and rounds that
/// accepted each draft position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    pub tokens: Vec<u32>,
    pub rounds: u64,
    pub replays: u64,
    pub accepted: Vec<u64>,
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
    let stride = drafts as usize + 2;
    let mut out = Outcome { tokens: vec![], rounds: 0, replays: 0, accepted: vec![0; drafts as usize] };
    let mut counts = vec![];
    // The run's end as the device's bookkeeping reaches it: the budget spent or a stop token emitted.
    let mut ended = budget == 0;
    while !ended {
        let n = batch_rounds(budget - out.tokens.len(), drafts);
        let b = dev.batch(n)?;
        out.replays += u64::from(n);
        anyhow::ensure!(b.slots <= n as usize && b.ring.len() >= b.slots * stride, "a batch of {n} rounds filled {} ring slots", b.slots);
        anyhow::ensure!(b.finished || b.slots > 0, "a batch of {n} rounds emitted nothing and did not finish");
        for slot in b.ring.chunks(stride).take(b.slots) {
            anyhow::ensure!(!ended, "a round filled a ring slot after the run's end (budget spent or a stop token emitted)");
            let left = budget - out.tokens.len();
            let count = usize::try_from(slot[0]).ok().filter(|&c| (1..=drafts as usize + 1).contains(&c))
                .ok_or_else(|| anyhow::anyhow!("a round emitted {} tokens, outside 1..={}", slot[0], drafts + 1))?;
            anyhow::ensure!(count <= left, "a round emitted {count} tokens with {left} of the budget of {budget} left");
            for (i, &t) in slot[1..1 + count].iter().enumerate() {
                let t = u32::try_from(t).ok().filter(|&t| t < vocab).ok_or_else(|| anyhow::anyhow!("a round emitted token {t}, past the vocabulary of {vocab}"))?;
                anyhow::ensure!(i + 1 == count || !stops.contains(&t), "a round emitted tokens past stop token {t}");
                out.tokens.push(t);
            }
            ended = count == left || out.tokens.last().is_some_and(|t| stops.contains(t));
            out.rounds += 1;
            counts.push(count);
        }
        anyhow::ensure!(b.finished == ended, "after {} of {budget} tokens the device {} the run, but {}", out.tokens.len(),
            if b.finished { "finished" } else { "did not finish" },
            if ended { "the budget is spent or a stop token was emitted" } else { "the budget is not spent and no stop token was emitted" });
        // A round before the run's end always fills its slot.
        anyhow::ensure!(ended || b.slots == n as usize, "a batch of {n} rounds filled {} ring slots before the run's end", b.slots);
    }
    if budget > 0 {
        let (accepted, rounds) = dev.counters()?;
        anyhow::ensure!(rounds == out.rounds && accepted.len() == drafts as usize,
            "the device counted {rounds} rounds and {} draft positions; the ring held {} rounds of {drafts}", accepted.len(), out.rounds);
        // Rounds that accepted draft i + 1: the earlier rounds whose count shows it, and possibly
        // the last round, which accepted at least count - 1 drafts (a prefix of the positions).
        let (&last, earlier) = counts.split_last().expect("a run with a budget emitted a round");
        let mut last_accepted = true;
        for (i, &a) in accepted.iter().enumerate() {
            let shown = earlier.iter().filter(|&&c| c >= i + 2).count() as u64;
            let extra = a.checked_sub(shown).filter(|&e| e <= u64::from(last_accepted))
                .ok_or_else(|| anyhow::anyhow!("the device counted {a} rounds accepting draft {}; the ring shows {shown} before the last", i + 1))?;
            anyhow::ensure!(extra == 1 || last < i + 2, "the device counted {a} rounds accepting draft {}; the last round emitted {last} tokens, so it accepted it", i + 1);
            last_accepted = extra == 1;
        }
        out.accepted = accepted;
    }
    Ok(out)
}

/// What a speculative run reports (spec speculative-decoding): printed, and written by `--json`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SpecReport {
    pub drafts: u32,
    pub index_share: bool,
    /// Whether drafts were scored with the 4-bit copy of `lm_head` (else the full head).
    pub draft_head: bool,
    pub temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub prompt_tokens: usize,
    /// From the prompt to the first round: the target's prompt and the MTP prefill.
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
    /// For each draft position, the fraction of rounds that accepted it.
    pub acceptance: Vec<f64>,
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
            drafts, index_share, draft_head, temperature, seed, prompt_tokens, ttft_ms, mtp_prefill_ms,
            decode_tokens: outcome.tokens.len(),
            decode_secs,
            decode_tok_s: if decode_secs > 0.0 { outcome.tokens.len() as f64 / decode_secs } else { 0.0 },
            rounds: outcome.rounds,
            replays: outcome.replays,
            mean_emitted_per_round: if outcome.rounds == 0 { 0.0 } else { outcome.tokens.len() as f64 / rounds },
            acceptance: outcome.accepted.iter().map(|&a| if outcome.rounds == 0 { 0.0 } else { a as f64 / rounds }).collect(),
            output: std::iter::once(first).chain(outcome.tokens.iter().copied()).collect(),
            env: None,
        }
    }

    /// The report's lines as `generate --mtp` prints them.
    pub fn lines(&self) -> Vec<String> {
        let acceptance: Vec<String> = self.acceptance.iter().map(|a| format!("{a:.3}")).collect();
        vec![
            match self.mtp_prefill_ms {
                Some(mtp) => format!("Flash Next --mtp {}: {:.1} ms to first token ({} prompt tokens in chunks; {mtp:.1} ms of it the MTP prefill)",
                    self.drafts, self.ttft_ms, self.prompt_tokens),
                None => format!("Flash Next --mtp {}: {:.1} ms to first token ({} prompt tokens, token by token)", self.drafts, self.ttft_ms, self.prompt_tokens),
            },
            format!("decode: {:.2} tok/s ({} tokens in {:.3} s), {} rounds ({} replayed), {:.3} emitted per round",
                self.decode_tok_s, self.decode_tokens, self.decode_secs, self.rounds, self.replays, self.mean_emitted_per_round),
            format!("acceptance by draft position: {}", acceptance.join(" / ")),
            format!("output ids: {:?}", self.output),
        ]
    }
}

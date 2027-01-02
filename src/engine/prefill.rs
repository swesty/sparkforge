//! Host-side plan for ingesting a Flash Next prompt in chunks of many tokens.
//!
//! A chunk runs the decode stages in decode order, each over all of the chunk's tokens. A value that
//! one stage hands to another holds one decode buffer per token, token-major, so the last token's
//! row is exactly what the one-token final mixer and head read. The mixers' `down` value is the one
//! exception: all tokens' activated low-rank rows come first, then all tokens' injections
//! ([`ChunkPlan::injection`]). Streams that only mixers read are in tiles ([`ChunkPlan::tiled`]), and those of a
//! layer's first mixer are not stored at all where its second can make them ([`ChunkPlan::holds`]).
use super::{
    arena::{Arena, Lifetime},
    binding::{BoundDecode, Buffer},
    program::{DecodeProgram, Stage},
};
use crate::moe_prefill::{self, Combine};
use crate::plan::Plan;
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// Tokens in a full prompt chunk (inference-engine design decision 5).
pub const CHUNK_TOKENS: u32 = 16_384;

/// Splits a prompt into chunks of `chunk` tokens and one shorter final chunk. No chunk covers a
/// position past the prompt.
pub fn chunks(prompt: usize, chunk: usize) -> Result<Vec<Range<usize>>> {
    ensure!(prompt > 0 && chunk > 0, "cannot split {prompt} prompt tokens into chunks of {chunk}");
    Ok((0..prompt).step_by(chunk).map(|start| start..prompt.min(start + chunk)).collect())
}

/// Memory for the longest chunk of a prompt, and the stages that have no chunk kernel yet.
#[derive(Debug)]
pub struct ChunkPlan {
    tokens: u32,
    /// Bytes of the low-rank rows before the injections of a mixer's `down` value.
    lowrank_bytes: u64,
    values: Arena,
    /// Bytes with the routed rows added atomically, and in a fixed order.
    moe_scratch: [u64; 2],
    combine: Combine,
    missing: BTreeMap<&'static str, BTreeSet<&'static str>>,
    /// The mixers whose combined streams are in tiles.
    tiled: BTreeSet<Stage>,
    /// The mixers that do not store their combined streams, each with the next mixer, which adds both block outputs.
    held: BTreeMap<Stage, Hold>,
    /// Every value's lifetime if each mixer stored its streams.
    lifetimes: BTreeMap<Buffer, Lifetime>,
}

/// What a mixer that does not store its streams leaves to the next one.
#[derive(Debug, Clone, Copy)]
struct Hold {
    next: Stage,
    /// The next mixer's place in the order of the stages.
    until: usize,
    /// The streams, the block output and the injection that the mixer reads, which the next one reads too.
    inputs: [Buffer; 3],
}

impl ChunkPlan {
    /// Plans chunks of the size `program`'s plan was built for, or of `prompt` tokens if that is
    /// shorter.
    pub fn new(program: &DecodeProgram<'_>, bound: &BoundDecode<'_>, prompt: u32) -> Result<Self> {
        bound.require_complete()?;
        let plan = program.plan;
        let layer = plan.moe_layer_prefill.as_ref().context("a prompt chunk needs a MoE-layer prefill plan")?;
        let grouped = plan.moe_prefill.as_ref().context("a prompt chunk needs a grouped MoE prefill plan")?;
        ensure!(prompt > 0, "a prompt chunk needs at least one token");
        let tokens = layer.tokens.min(prompt);

        let order: BTreeMap<Stage, usize> = program.stages.iter().enumerate().map(|(i, s)| (s.stage, i)).collect();
        // The producing stage's index and the last stage that reads the value.
        let mut lifetimes: BTreeMap<Buffer, Lifetime> = BTreeMap::new();
        let mut missing: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
        for item in &program.stages {
            if let Some(kind) = missing_kernel(plan, item.stage) {
                missing.entry(kind).or_default();
            }
        }
        for launch in &bound.launches {
            let reader = order[&launch.stage];
            for &arg in &launch.args {
                match arg {
                    // The final mixer writes one token's row, into the decode arena.
                    // PLE's own values are in the arena too: its chunk kernels take them from the caller.
                    Buffer::Output(stage, name) | Buffer::View(stage, name, _)
                        if stage != Stage::MixFinal && (stage != launch.stage || matches!(stage, Stage::Ple { .. }) && plan.input_prefill.is_some()) =>
                    {
                        let last = lifetimes.entry(Buffer::Output(stage, name))
                            .or_insert(Lifetime { bytes: 0, first: order[&stage], last: reader });
                        last.last = last.last.max(reader);
                    }
                    Buffer::Layer(_, name) | Buffer::Scratch(name @ "token_history") => {
                        if let Some(state) = missing_kernel(plan, launch.stage).and_then(|kind| missing.get_mut(kind)) {
                            state.insert(name);
                        }
                    }
                    _ => {}
                }
            }
        }
        for launch in &bound.launches {
            for &arg in &launch.args {
                if let Some(value) = lifetimes.get_mut(&arg).filter(|_| matches!(arg, Buffer::Output(..))) {
                    let row = program.arena_bytes_for(launch, arg, 1, 1)?.context("a stage output has no size")?;
                    value.bytes = u64::try_from(row * u128::from(tokens)).context("a chunk value's size overflows")?;
                }
            }
        }
        let is_mixer = |stage| matches!(stage, Stage::MixAttention { .. } | Stage::MixMoe { .. });
        let mut tiled = BTreeSet::new();
        if let Some(mixer) = plan.hc_prefill.as_ref().filter(|m| m.one_pass) {
            tiled.extend(program.stages.iter().map(|item| item.stage).filter(|&s| is_mixer(s)));
            for launch in &bound.launches {
                for &arg in &launch.args {
                    if let Buffer::Output(stage, "wide") | Buffer::View(stage, "wide", _) = arg {
                        if !is_mixer(launch.stage) {
                            tiled.remove(&stage);
                        }
                    }
                }
            }
            for &stage in &tiled {
                let value = lifetimes.get_mut(&Buffer::Output(stage, "wide")).with_context(|| format!("nothing reads the streams of {stage:?}"))?;
                value.bytes = value.bytes / u64::from(tokens) * mixer.stream_tokens(tokens, true);
            }
        }
        if let Some(input) = &plan.input_prefill {
            // The host writes the ids before the first stage reads them.
            lifetimes.insert(Buffer::Output(Stage::Embed, "token_ids"), Lifetime { bytes: u64::from(tokens) * 4, first: 0, last: 0 });
            for item in program.stages.iter().filter(|item| matches!(item.stage, Stage::Ple { .. })) {
                let at = order[&item.stage];
                lifetimes.insert(Buffer::Output(item.stage, "tail"), Lifetime { bytes: input.ring_bytes(), first: at, last: at });
            }
        }
        if let Some(mixer) = &plan.hc_prefill {
            let mut scratch = vec![("factors", u64::from(tokens) * u64::from(mixer.streams) * 4), ("partials", mixer.partial_bytes(tokens))];
            if mixer.unpack || mixer.one_pass {
                scratch.push(("weights", mixer.down_weight_bytes()));
            }
            for item in program.stages.iter().filter(|item| matches!(item.stage, Stage::MixAttention { .. } | Stage::MixMoe { .. })) {
                let at = order[&item.stage];
                // The projection after an attention mixer is all that reads its output, and takes MXFP8.
                if let Some(rows) = lifetimes.get_mut(&Buffer::Output(item.stage, "mixed")).filter(|_| mixer.quantize && matches!(item.stage, Stage::MixAttention { .. })) {
                    rows.bytes = crate::mx8::rows_bytes(u64::from(tokens), u64::from(mixer.hidden));
                }
                lifetimes.extend(scratch.iter().map(|&(name, bytes)| (Buffer::Output(item.stage, name), Lifetime { bytes, first: at, last: at })));
            }
        }
        if let Some(qsa) = &plan.qsa_prefill {
            for item in program.stages.iter().filter(|item| matches!(item.stage, Stage::Qsa { .. })) {
                let at = order[&item.stage];
                lifetimes.extend(qsa.projection_bytes(tokens).into_iter().chain(qsa.scratch(tokens))
                    .map(|(name, bytes)| (Buffer::Output(item.stage, name), Lifetime { bytes, first: at, last: at })));
            }
        }
        if let Some(gdn) = &plan.gdn_prefill {
            for item in program.stages.iter().filter(|item| matches!(item.stage, Stage::Gdn { .. })) {
                let at = order[&item.stage];
                lifetimes.extend(gdn.stage_bytes(tokens)
                    .map(|(name, bytes)| (Buffer::Output(item.stage, name), Lifetime { bytes, first: at, last: at })));
            }
        }
        // A layer's attention mixer leaves its streams to the layer's other mixer if nothing else reads them.
        let mut held = BTreeMap::new();
        for &stage in &tiled {
            let Stage::MixAttention { layer } = stage else { continue };
            let next = Stage::MixMoe { layer };
            let until = *order.get(&next).with_context(|| format!("layer {layer} has no second mixer"))?;
            if lifetimes[&Buffer::Output(stage, "wide")].last != until {
                continue;
            }
            let launch = bound.launches.iter().find(|l| l.stage == stage && l.kernel.entry == "gemv_hc_down_inject").with_context(|| format!("{stage:?} has no down launch"))?;
            let input = |name: &str| launch.kernel.args.iter().position(|&a| a == name).map(|i| launch.args[i]).with_context(|| format!("{stage:?} binds no {name}"));
            held.insert(stage, Hold { next, until, inputs: [input("state")?, input("block_output")?, input("injection")?] });
        }
        let hybrid = plan.model.hybrid.as_ref().context("a prompt chunk needs a hybrid model")?;
        Ok(Self {
            tokens,
            lowrank_bytes: u64::from(tokens) * u64::from(hybrid.hc.lowrank) * 2,
            values: Self::place(&lifetimes, &held)?,
            moe_scratch: [Combine::Atomic, Combine::Ordered].map(|mode| moe_prefill::scratch_bytes(layer, grouped, mode)),
            combine: Combine::Atomic,
            missing,
            tiled,
            held,
            lifetimes,
        })
    }

    /// The values' places with the mixers in `held` storing no streams, and what those read kept for the next mixer.
    fn place(lifetimes: &BTreeMap<Buffer, Lifetime>, held: &BTreeMap<Stage, Hold>) -> Result<Arena> {
        let mut lifetimes = lifetimes.clone();
        for (&stage, hold) in held {
            lifetimes.remove(&Buffer::Output(stage, "wide"));
            for input in hold.inputs {
                let whole = match input {
                    Buffer::Null => continue, // the first mixer after the embedding or PLE has no pending output
                    Buffer::View(from, name, _) => Buffer::Output(from, name),
                    whole => whole,
                };
                let life = lifetimes.get_mut(&whole).with_context(|| format!("{stage:?} reads {whole:?}, which is not a value of the chunk"))?;
                life.last = life.last.max(hold.until);
            }
        }
        Arena::overlay(&lifetimes)
    }

    /// The same chunks with the combined streams of the mixers `stages` stored, in rows, for a reader outside the target's stages.
    pub fn keep_rows(mut self, stages: &[Stage]) -> Result<Self> {
        self.tiled.retain(|stage| !stages.contains(stage));
        self.held.retain(|stage, _| !stages.contains(stage));
        self.values = Self::place(&self.lifetimes, &self.held)?;
        Ok(self)
    }

    /// Whether `stage` is a mixer that does not store its combined streams: the next mixer reads what it read and adds both
    /// block outputs ([`crate::hc_prefill::MixerChunk::held`]).
    pub fn holds(&self, stage: Stage) -> bool {
        self.held.contains_key(&stage)
    }

    /// The mixer before `stage`, if it left its streams to `stage`.
    pub fn held_for(&self, stage: Stage) -> Option<Stage> {
        self.held.iter().find(|(_, hold)| hold.next == stage).map(|(&from, _)| from)
    }

    /// Whether the combined streams that `stage` writes are in tiles ([`crate::hc_prefill::MixerChunk`]): with the one pass, those
    /// that only mixers read. Every other value of the chunk is in rows.
    pub fn tiled(&self, stage: Stage) -> bool {
        self.tiled.contains(&stage)
    }

    /// The same chunks with the routed experts' rows added as `mode` says ([`Combine::Atomic`] unless this is called).
    /// [`Combine::Ordered`] leaves the same bits in every run, and its F32 rows count in [`ChunkPlan::moe_scratch`].
    pub fn with_combine(mut self, mode: Combine) -> Self {
        self.combine = mode;
        self
    }

    /// How a [`super::chunk::ChunkRunner`] made for this plan adds the routed experts' rows.
    pub fn combine(&self) -> Combine {
        self.combine
    }

    /// Tokens in the longest chunk.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }

    /// The values that stages hand to each other and those inside the PLE stage, `tokens` rows each,
    /// the embedding's I32 `token_ids`, the PLE stage's `tail`, each mixer's `factors`, `partials` and,
    /// with the one pass or 12-bit down weights, `weights`, and each GDN and QSA stage's own buffers. What an MXFP8 GEMM
    /// reads, an attention mixer's `mixed` and a GDN or QSA stage's `attention`, is in MXFP8: every token's
    /// values, then every token's scales. Two values share bytes only when no stage needs both.
    pub fn values(&self) -> &Arena {
        &self.values
    }

    /// The injections that the mixer `stage` writes for the next one: `[tokens][streams]` at the end of
    /// its `down` value.
    pub fn injection(&self, stage: Stage) -> Result<Range<u64>> {
        let down = self.values.range(Buffer::Output(stage, "down"))?;
        Ok(down.start + self.lowrank_bytes..down.end)
    }

    /// Bytes of the MoE layer's scratch, one set for all layers.
    pub fn moe_scratch(&self) -> u64 {
        self.moe_scratch[usize::from(self.combine == Combine::Ordered)]
    }

    /// GPU bytes a chunk needs beyond the decode arena: the values and the MoE layer's scratch. Scratch
    /// of the missing kernels is not in it.
    pub fn bytes(&self) -> Result<u64> {
        self.values.bytes().checked_add(self.moe_scratch()).context("prompt chunk memory overflows")
    }

    /// Stages with no chunk kernel, each with the decode state its kernel must leave as
    /// token-by-token ingestion would.
    pub fn missing(&self) -> &BTreeMap<&'static str, BTreeSet<&'static str>> {
        &self.missing
    }

    pub fn require_complete(&self) -> Result<()> {
        let list: Vec<_> = self.missing.iter().map(|(kind, state)| {
            if state.is_empty() {
                kind.to_string()
            } else {
                format!("{kind} (writes {})", state.iter().copied().collect::<Vec<_>>().join(", "))
            }
        }).collect();
        ensure!(list.is_empty(), "Flash Next batched prefill has no chunk kernels for: {}", list.join("; "));
        Ok(())
    }
}

/// The name of `stage`'s kind if no kernel runs it over a chunk. The MoE layer has one
/// (`moe_prefill::layer`), and the embedding and PLE (`input_prefill::InputPrefill`), the mixers
/// (`hc_prefill::HcPrefill`), GDN (`gdn_prefill::GdnPrefill`) and QSA (`qsa_prefill::QsaPrefill`) do when the
/// plan has them; the final mixer and the head run on the last position with their decode kernels.
fn missing_kernel(plan: &Plan, stage: Stage) -> Option<&'static str> {
    match stage {
        Stage::Embed | Stage::Ple { .. } if plan.input_prefill.is_some() => None,
        Stage::Embed => Some("embedding"),
        Stage::Ple { .. } => Some("PLE"),
        Stage::MixAttention { .. } | Stage::MixMoe { .. } if plan.hc_prefill.is_some() => None,
        Stage::MixAttention { .. } | Stage::MixMoe { .. } => Some("HyperConnection mixer"),
        Stage::Gdn { .. } if plan.gdn_prefill.is_some() => None,
        Stage::Gdn { .. } => Some("GDN"),
        Stage::Qsa { .. } if plan.qsa_prefill.is_some() => None,
        Stage::Qsa { .. } => Some("QSA"),
        Stage::Moe { .. } | Stage::MixFinal | Stage::Head => None,
        Stage::Mtp { .. } => Some("MTP layer"),
    }
}

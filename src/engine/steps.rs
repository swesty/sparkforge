//! Flash Next decode behind the step pipe (`generate --serve-steps`): one forced token per replay of
//! the captured decode graph, with the residual stream at every layer boundary read out of the arena
//! afterwards. Every stage output has its own arena range, so the boundaries survive the step and no
//! kernel runs that ordinary decode does not.
use super::{
    binding::{BoundDecode, Buffer, Launch},
    program::Stage,
};
use crate::reference::{bf2f, f2bf};
use anyhow::{ensure, Context, Result};

/// Where one layer boundary's residual stream is after a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// A kernel wrote it.
    Stored(Buffer),
    /// `ple_conv_norm_apply` adds the MoE block before the PLE layer in the same pass as the n-gram
    /// value, so the state between the two is never stored: the host repeats the addition.
    Combined { state: Buffer, block: Buffer, injection: Buffer },
}

/// The boundaries of a decode step, in order: the embedding, then the output of each of `layers`
/// decoder layers, including the hyper-connection update of its MoE block. sparkforge applies that
/// update in the kernel that reads the state next, so that launch says where the result is.
pub fn boundaries(bound: &BoundDecode<'_>, layers: u32) -> Result<Vec<Boundary>> {
    let arg = |launch: &Launch<'_>, name: &str| {
        launch.kernel.args.iter().position(|a| *a == name).map(|i| launch.args[i])
            .with_context(|| format!("{} has no argument {name}", launch.kernel.entry))
    };
    let mut out = vec![Boundary::Stored(Buffer::Output(Stage::Embed, "wide"))];
    for layer in 0..layers {
        let state = Buffer::Output(Stage::MixMoe { layer }, "wide");
        let next = bound.launches.iter()
            .find(|l| l.stage != Stage::MixMoe { layer } && arg(l, "state").is_ok_and(|a| a == state))
            .with_context(|| format!("no launch adds layer {layer}'s MoE block to the residual stream"))?;
        ensure!(arg(next, "block").or_else(|_| arg(next, "block_output"))? == Buffer::Output(Stage::Moe { layer }, "block"),
            "{} does not add layer {layer}'s MoE block", next.kernel.entry);
        out.push(match arg(next, "state_out") {
            Ok(stored) => Boundary::Stored(stored),
            Err(_) => Boundary::Combined { state, block: Buffer::Output(Stage::Moe { layer }, "block"), injection: arg(next, "injection")? },
        });
    }
    Ok(out)
}

/// The hyper-connection update as the kernels compute it: each of the `injection.len()` streams of
/// `state` gains `2 sigmoid(injection / streams) block`, in f32, rounded to BF16.
pub fn combine(state: &[u16], block: &[u16], injection: &[u16]) -> Result<Vec<u16>> {
    let streams = injection.len();
    ensure!(!block.is_empty() && streams > 0 && state.len() == streams * block.len(), "{} state values for {streams} streams of {}", state.len(), block.len());
    Ok(state.chunks_exact(block.len()).zip(injection).flat_map(|(stream, &i)| {
        let gate = 2.0 / (1.0 + (-bf2f(i) / streams as f32).exp());
        stream.iter().zip(block).map(move |(&s, &b)| f2bf(gate.mul_add(bf2f(b), bf2f(s))))
    }).collect())
}

#[cfg(feature = "cuda")]
pub use device::FlashNextSteps;

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::{
        engine::{graph::DecodeGraph, ple::PleHash},
        load_plan::{PleReader, PleTable},
        serve::StepEngine,
        weights::Checkpoint,
    };

    /// The captured decode step and what feeds it one token at a time.
    pub struct FlashNextSteps<'a> {
        graph: DecodeGraph<'a>,
        checkpoint: &'a Checkpoint,
        table: &'a PleTable,
        hash: PleHash<'a>,
        reader: PleReader,
        boundaries: Vec<Boundary>,
        capacity: usize,
        vocab: usize,
        streams: usize,
        width: usize,
        /// The tokens the arena's state has consumed. PLE hashes the last few.
        history: Vec<u32>,
        rows: Vec<u64>,
        packed: Vec<u8>,
    }

    impl<'a> FlashNextSteps<'a> {
        /// `graph` was captured from `bound`, with greedy sampling. Its memory says how many positions fit.
        /// Any sequence it was running is dropped: the engine starts at position zero.
        pub fn new(
            mut graph: DecodeGraph<'a>, bound: &BoundDecode<'_>, model: &crate::config::ModelSpec, checkpoint: &'a Checkpoint, reader: PleReader,
        ) -> Result<Self> {
            let (table, capacity) = (&graph.memory().weights().ple_table, graph.memory().capacity() as usize);
            let hybrid = model.hybrid.as_ref().context("Flash Next steps need a hybrid model")?;
            let streams = hybrid.hc.streams as usize;
            graph.zero_arena()?;
            Ok(Self {
                graph, checkpoint, table, reader, capacity, streams,
                hash: PleHash::new(model, checkpoint, table)?,
                boundaries: boundaries(bound, model.layers)?,
                vocab: model.vocab as usize,
                width: streams * model.hidden as usize,
                history: Vec::with_capacity(capacity),
                rows: Vec::new(),
                packed: vec![0; usize::try_from(table.gather_size(1)?.1)?],
            })
        }

        fn values(&mut self, buffer: Buffer, len: usize) -> Result<Vec<u16>> {
            let bytes = self.graph.read(buffer)?;
            ensure!(bytes.len() >= 2 * len, "{buffer:?} holds {} bytes, not {len} BF16 values", bytes.len());
            Ok(bytes.as_chunks::<2>().0[..len].iter().map(|&b| u16::from_le_bytes(b)).collect())
        }

        /// Gives the graph `token`, the last of `history`, and its PLE rows.
        fn feed(&mut self, token: u32) -> Result<()> {
            self.hash.rows(&self.history, &mut self.rows)?;
            self.reader.gather(self.table, self.checkpoint, &self.rows, &mut self.packed)?;
            self.graph.write_ple_rows(&self.packed)?;
            self.graph.write_header("token", &token.to_le_bytes())
        }

        /// Consumes `token` at the next position and returns the greedy token after it.
        fn step(&mut self, token: u32) -> Result<u32> {
            ensure!(self.history.len() < self.capacity, "no position left of {}", self.capacity);
            ensure!((token as usize) < self.vocab, "token {token} is past the vocabulary of {}", self.vocab);
            self.history.push(token);
            let fed = self.feed(token);
            if fed.is_err() {
                // The graph has not moved, so the position is still free. (After a CUDA failure the graph
                // itself refuses every later step.)
                self.history.pop();
            }
            fed?;
            // SAFETY: `new` and `prefill` put the graph at position zero with an empty `history`, and it
            // advances one position per token of `history`, which stays within the capacity. The token is
            // in the vocabulary (checked above).
            unsafe { self.graph.replay() }?;
            let bytes = self.graph.read(Buffer::Header("token"))?;
            Ok(u32::from_le_bytes(bytes[..4].try_into()?))
        }
    }

    impl StepEngine for FlashNextSteps<'_> {
        fn vocab(&self) -> usize {
            self.vocab
        }
        fn capacity(&self) -> usize {
            self.capacity
        }
        fn layers(&self) -> usize {
            self.boundaries.len() - 1
        }
        fn hidden(&self) -> usize {
            self.width
        }
        /// Runs the prompt through the decode step a token at a time, as `generate --token-by-token` does.
        fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
            self.graph.zero_arena()?;
            self.history.clear();
            let mut next = None;
            for &token in tokens {
                next = Some(self.step(token)?);
            }
            next.context("an empty prompt")
        }
        fn decode(&mut self, pos: usize, token: u32, activations: bool) -> Result<(u32, Option<Vec<Vec<u16>>>)> {
            ensure!(pos == self.history.len(), "a step at position {pos} after {} tokens", self.history.len());
            let next = self.step(token)?;
            if !activations {
                return Ok((next, None));
            }
            let (width, streams) = (self.width, self.streams);
            let hidden = self.boundaries.clone().into_iter().map(|b| match b {
                Boundary::Stored(buffer) => self.values(buffer, width),
                Boundary::Combined { state, block, injection } => combine(&self.values(state, width)?,
                    &self.values(block, width / streams)?, &self.values(injection, streams)?),
            }).collect::<Result<_>>()?;
            Ok((next, Some(hidden)))
        }
        fn logits(&mut self) -> Result<Vec<f32>> {
            Ok(self.values(Buffer::Output(Stage::Head, "logits"), self.vocab)?.into_iter().map(bf2f).collect())
        }
    }
}

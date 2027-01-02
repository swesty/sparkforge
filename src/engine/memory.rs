//! Memory preparation for a bound Flash Next decode program.
use super::{arena::Arena, binding::BoundDecode, prefill::ChunkPlan, program::DecodeProgram};
use crate::{
    drafter::{plan::DrafterPlan, weights::DrafterCheckpoint},
    load_plan::{self, LoadPlan, PleMode, PleReader, PleTable},
    weights::{self, Admission, Checkpoint},
};
use anyhow::{Context, Result};

/// Peak bytes of the engine's largest disk PLE gather with its reader's rings: a whole chunk on
/// `PleReader::CHUNK_THREADS` rings, or one token on one ring without batched ingestion.
pub fn gather_bytes(table: &PleTable, chunk: Option<&ChunkPlan>) -> Result<u64> {
    let (tokens, threads) = chunk.map_or((1, 1), |c| (c.tokens(), PleReader::CHUNK_THREADS));
    table
        .gather_peak_bytes(tokens as usize)?
        .checked_add(PleReader::workspace_bytes(PleReader::MAX_DEPTH, threads))
        .context("disk PLE workspace overflows")
}

/// Bytes of the tables `ple_prefill_rows` reads (`ChunkRunner::read_rows_on_device`): one 8-byte word per
/// hash multiplier (the n-gram size), two per head (rows and first row) and two per shard (weight and scale
/// addresses).
pub fn row_table_bytes(program: &DecodeProgram<'_>, table: &PleTable) -> Result<u64> {
    let ngram = program.plan.model.hybrid.as_ref().context("PLE rows need a hybrid model")?.ple.ngram_size;
    Ok((u64::from(ngram) + 2 * table.heads.len() as u64 + 2 * table.shards.len() as u64) * 8)
}

/// Positions a speculative arena holds for `capacity` committed ones (`drafts + 1` provisional ones
/// past them, parent design decision 8), and the drafts a round.
fn round_room(program: &DecodeProgram<'_>, capacity: u32) -> Result<(u32, u32)> {
    let drafts = program.plan.round_drafts().context("speculative memory needs a drafter planned (--mtp or --drafter)")?;
    let room = capacity
        .checked_add(drafts + 1)
        .filter(|&room| room <= program.plan.model.max_pos)
        .with_context(|| format!("{capacity} positions and {} provisional ones exceed max_position_embeddings {}", drafts + 1, program.plan.model.max_pos))?;
    Ok((room, drafts))
}

pub struct DecodeMemory {
    arena: Arena,
    capacity: u32,
    chunk: Option<ChunkPlan>,
    weights: LoadPlan,
    #[cfg(feature = "cuda")]
    staging: u64,
    overhead: u64,
}

impl DecodeMemory {
    /// With `chunk`, the total also covers batched prompt ingestion: the chunk's own buffers and,
    /// with the PLE table on disk, its PLE gather. A resident table's chunks copy their rows on the
    /// device (`ChunkRunner::read_rows_on_device`), so the total covers the tables that copy reads
    /// ([`row_table_bytes`]), and one token's gather on the host, for decode steps that still read
    /// their rows there (SHA-1458).
    pub fn prepare(
        program: &DecodeProgram<'_>,
        bound: &BoundDecode<'_>,
        checkpoint: &Checkpoint,
        mode: PleMode,
        capacity: u32,
        history_slots: u32,
        chunk: Option<ChunkPlan>,
    ) -> Result<Self> {
        let arena = program.arena(bound, capacity, history_slots)?;
        let weights = load_plan::plan(checkpoint, &program.plan.model, mode)?;
        let args = bound
            .launches
            .iter()
            .flat_map(|launch| launch.args.iter().copied())
            .chain(bound.reads.iter().copied());
        let weights = super::weights::assemble(checkpoint, weights, args.clone())?;
        let names: std::collections::BTreeSet<_> =
            weights.buffers.iter().map(|b| b.name.as_str()).collect();
        for arg in args {
            if let Some(name) = arg.checkpoint_name() {
                anyhow::ensure!(
                    names.contains(name.as_str()),
                    "unallocated decode weight {name}"
                );
            }
        }
        let staging = weights.staging_bytes(checkpoint, weights::STAGING_BYTES);
        let samples = load_plan::samples(&weights, checkpoint);
        let scratch = load_plan::host_scratch_bytes(&weights, checkpoint, staging, &samples);
        let buffers = arena
            .bytes()
            .checked_add(chunk.as_ref().map_or(Ok(0), ChunkPlan::bytes)?)
            .context("decode arena plus prompt chunk overflows")?;
        let overhead = buffers
            .checked_add(scratch)
            .context("decode arena plus loader scratch overflows")?;
        let overhead = if mode == PleMode::Disk {
            let gather = gather_bytes(&weights.ple_table, chunk.as_ref())?;
            overhead.max(
                buffers
                    .checked_add(gather)
                    .context("decode arena plus disk PLE workspace overflows")?,
            )
        } else {
            // Resident: a decode step's host gather, and with prompt chunks the tables their row copy reads.
            let tables = if chunk.is_some() { row_table_bytes(program, &weights.ple_table)? } else { 0 };
            overhead
                .checked_add(gather_bytes(&weights.ple_table, None)?)
                .and_then(|o| o.checked_add(tables))
                .context("decode arena plus a decode step's PLE workspace overflows")?
        };
        weights
            .bytes
            .checked_add(overhead)
            .and_then(|total| total.checked_add(weights::HEADROOM_BYTES))
            .context("decode memory total plus headroom overflows")?;
        Ok(Self {
            arena,
            capacity,
            chunk,
            weights,
            #[cfg(feature = "cuda")]
            staging,
            overhead,
        })
    }

    /// Memory for speculative decode with `drafts` drafts a round (task 2.2; spec weight-loading):
    /// `bound` is [`DecodeProgram::bind_speculation`], so the arena holds the MTP layer's KV and indexer
    /// caches and its widened norms (D11). The PLE table is resident (D5); the arena has
    /// `drafts + 2` conv history slots per GDN layer (slot 0 and one per verify row, D3) and every cache and
    /// ring `drafts + 1` provisional positions past `capacity` (parent design decision 8). The
    /// weights are the plain decode load's, plus the 4-bit copy of `lm_head` when the plan has one
    /// for its drafts (`Plan::with_draft_head`); without the copy the bytes loaded are the same with
    /// and without `--mtp`.
    pub fn prepare_round(
        program: &DecodeProgram<'_>,
        bound: &BoundDecode<'_>,
        checkpoint: &Checkpoint,
        capacity: u32,
    ) -> Result<Self> {
        let (room, drafts) = round_room(program, capacity)?;
        Self::prepare(program, bound, checkpoint, PleMode::Resident, room, drafts + 2, None)
    }

    /// [`Self::prepare_round`] with the prompt in chunks (task 5.5; design D7): the total also covers
    /// the chunk's own buffers and the buffers the MTP prefill reads a prompt of `prompt` tokens'
    /// final streams from ([`super::chunk::StreamsOut::bytes`]). The chunks copy their PLE rows on
    /// the device from the resident table (SHA-1458), so no chunk gather runs on the host.
    pub fn prepare_round_chunked(
        program: &DecodeProgram<'_>,
        bound: &BoundDecode<'_>,
        checkpoint: &Checkpoint,
        capacity: u32,
        chunk: ChunkPlan,
        prompt: u32,
    ) -> Result<Self> {
        let streams = super::chunk::StreamsOut::bytes(program, &chunk, prompt)?;
        let (room, drafts) = round_room(program, capacity)?;
        let mut memory = Self::prepare(program, bound, checkpoint, PleMode::Resident, room, drafts + 2, Some(chunk))?;
        // The MTP prefill's blocks allocate once the chunk's own memory is free: only what they need
        // beyond it adds to the peak.
        let chunk = memory.chunk.as_ref().map_or(Ok(0), ChunkPlan::bytes)?;
        let blocks = super::mtp_blocks::block_bytes(program.plan, prompt)?.saturating_sub(chunk);
        memory.overhead = memory
            .overhead
            .checked_add(streams)
            .and_then(|o| o.checked_add(blocks))
            .context("speculative memory plus prompt chunks overflows")?;
        Ok(memory)
    }

    /// Memory for rounds with the separate drafter `checkpoint`, planned as `drafter` for blocks of `block` rows: `bound`
    /// is [`DecodeProgram::bind_block_speculation`]. The total also covers the drafter's weights, its buffers and its
    /// largest host copy. Refuses a `capacity` whose last block would pass the last position of either model.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_block_round(
        program: &DecodeProgram<'_>,
        bound: &BoundDecode<'_>,
        checkpoint: &Checkpoint,
        capacity: u32,
        chunk: Option<ChunkPlan>,
        (drafter, plan): (&DrafterCheckpoint, &DrafterPlan),
        block: u32,
    ) -> Result<Self> {
        anyhow::ensure!(capacity.checked_add(block).is_some_and(|end| end <= plan.max_pos),
            "{capacity} positions and a block of {block} rows exceed the {} positions both models have", plan.max_pos);
        // The drafter reads the tapped layers' streams by row.
        let taps = program.drafter_places(plan)?.taps;
        let chunk = chunk.map(|c| c.keep_rows(&taps)).transpose()?;
        let (room, drafts) = round_room(program, capacity)?;
        let mut memory = Self::prepare(program, bound, checkpoint, PleMode::Resident, room, drafts + 2, chunk)?;
        memory.overhead = [drafter.copy_bytes(), drafter.overhead_bytes(plan)]
            .iter()
            .try_fold(memory.overhead, |total, &bytes| total.checked_add(bytes))
            .context("speculative memory plus the drafter overflows")?;
        Ok(memory)
    }

    /// This memory with `bytes` more admitted beside it, for what a check keeps while the model is loaded.
    pub fn with_overhead(mut self, bytes: u64) -> Result<Self> {
        self.overhead = self.overhead.checked_add(bytes).context("the admitted memory overflows")?;
        Ok(self)
    }

    pub fn arena(&self) -> &Arena {
        &self.arena
    }

    /// Positions the arena's caches hold, provisional ones included.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn chunk(&self) -> Option<&ChunkPlan> {
        self.chunk.as_ref()
    }

    pub fn weights(&self) -> &LoadPlan {
        &self.weights
    }

    pub fn total_bytes(&self) -> u64 {
        self.weights.bytes + self.overhead
    }

    /// The guard must run before opening the CUDA context. A chunk plan with missing kernels is
    /// refused, because their scratch is not in the total.
    pub fn admit(&self) -> Result<Admission> {
        self.admit_in(&weights::admission_lock()?, weights::mem_available)
    }

    /// [`Self::admit`] with the lock file and the MemAvailable reading given (a test seam).
    pub fn admit_in(&self, lock: &std::path::Path, mem: impl Fn() -> Option<u64>) -> Result<Admission> {
        if let Some(chunk) = &self.chunk {
            chunk.require_complete()?;
        }
        weights::admit(lock, self.weights.bytes, self.overhead, mem, weights::ADMISSION_WAIT)
    }

    #[cfg(feature = "cuda")]
    pub fn allocate(
        &self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        checkpoint: &Checkpoint,
        admission: &Admission,
    ) -> Result<DeviceMemory> {
        // The loader rechecks admission under the lock before allocating weights or arenas.
        let weights = crate::device_weights::load_hybrid(
            stream,
            checkpoint,
            &self.weights,
            admission,
            self.overhead,
            self.staging,
        )?;
        let arena = stream.alloc_zeros::<u8>(usize::try_from(self.arena.bytes())?)?;
        stream.synchronize()?;
        Ok(DeviceMemory { weights, arena })
    }
}

#[cfg(feature = "cuda")]
pub struct DeviceMemory {
    pub weights: crate::device_weights::HybridWeights,
    pub arena: cudarc::driver::CudaSlice<u8>,
}

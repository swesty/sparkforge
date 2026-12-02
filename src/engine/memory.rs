//! Memory preparation for a bound Flash Next decode program.
use super::{arena::Arena, binding::BoundDecode, program::DecodeProgram};
use crate::{
    load_plan::{self, LoadPlan, PleMode},
    weights::{self, Admission, Checkpoint},
};
use anyhow::{Context, Result};

pub struct DecodeMemory {
    arena: Arena,
    weights: LoadPlan,
    #[cfg(feature = "cuda")]
    staging: u64,
    overhead: u64,
}

impl DecodeMemory {
    pub fn prepare(
        program: &DecodeProgram<'_>,
        bound: &BoundDecode<'_>,
        checkpoint: &Checkpoint,
        mode: PleMode,
        capacity: u32,
        state_slots: u32,
    ) -> Result<Self> {
        let arena = program.arena(bound, capacity, state_slots)?;
        let weights = load_plan::plan(checkpoint, &program.plan.model, mode)?;
        let args = bound
            .launches
            .iter()
            .flat_map(|launch| launch.args.iter().copied());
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
        let overhead = arena
            .bytes()
            .checked_add(scratch)
            .context("decode arena plus loader scratch overflows")?;
        let overhead = if mode == PleMode::Disk {
            let gather = weights
                .ple_table
                .gather_peak_bytes(1)?
                .checked_add(crate::load_plan::PleReader::WORKSPACE_BYTES)
                .context("disk PLE workspace overflows")?;
            overhead.max(
                arena
                    .bytes()
                    .checked_add(gather)
                    .context("decode arena plus disk PLE workspace overflows")?,
            )
        } else {
            overhead
        };
        weights
            .bytes
            .checked_add(overhead)
            .and_then(|total| total.checked_add(weights::HEADROOM_BYTES))
            .context("decode memory total plus headroom overflows")?;
        Ok(Self {
            arena,
            weights,
            #[cfg(feature = "cuda")]
            staging,
            overhead,
        })
    }

    pub fn arena(&self) -> &Arena {
        &self.arena
    }

    pub fn weights(&self) -> &LoadPlan {
        &self.weights
    }

    pub fn total_bytes(&self) -> u64 {
        self.weights.bytes + self.overhead
    }

    /// The guard must run before opening the CUDA context.
    pub fn admit(&self) -> Result<Admission> {
        weights::admit(
            &weights::admission_lock()?,
            self.weights.bytes,
            self.overhead,
            weights::mem_available,
            weights::ADMISSION_WAIT,
        )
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

//! Capture and replay a complete pointer-only Flash Next decode launch list.
use super::{
    binding::{BoundDecode, Buffer},
    memory::{DecodeMemory, DeviceMemory},
};
use crate::runtime::Engine;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{
    sys::{CUdeviceptr, CUgraphInstantiate_flags, CUstreamCaptureMode},
    CudaFunction, CudaGraph, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use std::{collections::BTreeMap, sync::Arc};

struct Command<'a> {
    name: &'a str,
    function: &'a CudaFunction,
    config: LaunchConfig,
    pointers: Vec<CUdeviceptr>,
}

/// Owns the device buffers for every captured pointer and borrows the loaded CUDA module.
/// All arena traffic goes through one non-default stream.
pub struct DecodeGraph<'a> {
    graph: CudaGraph,
    stream: Arc<CudaStream>,
    device: DeviceMemory,
    memory: &'a DecodeMemory,
    failed: bool,
}

impl<'a> DecodeGraph<'a> {
    /// Capture one ordered, complete decode step without executing it.
    ///
    /// # Safety
    /// The bound program must match the compiled source in `engine` and the supplied memory.
    /// Every kernel argument must be a device pointer, and its view size, alignment and aliasing
    /// must satisfy the kernel's contract. The caller must relinquish all raw aliases to `device`.
    pub unsafe fn capture(
        engine: &'a Engine,
        stream: Arc<CudaStream>,
        bound: &BoundDecode<'_>,
        memory: &'a DecodeMemory,
        device: DeviceMemory,
    ) -> Result<Self> {
        bound.require_complete()?;
        ensure!(!bound.launches.is_empty(), "decode graph has no launches");
        ensure!(
            !stream.cu_stream().is_null(),
            "decode graph needs a non-default CUDA stream"
        );
        ensure!(
            Arc::ptr_eq(engine.ctx(), stream.context()),
            "decode graph and kernels use different CUDA contexts"
        );
        ensure!(
            Arc::ptr_eq(device.arena.stream(), &stream)
                && device
                    .weights
                    .buffers
                    .iter()
                    .all(|buffer| Arc::ptr_eq(buffer.stream(), &stream)),
            "decode graph needs allocations on its capture stream"
        );
        ensure!(
            device.arena.len() as u64 == memory.arena().bytes(),
            "decode arena size does not match its plan"
        );
        let weights = &memory.weights().buffers;
        ensure!(
            device.weights.buffers.len() == weights.len(),
            "decode weights do not match their plan"
        );

        let mut weight_ptrs = BTreeMap::new();
        for (plan, buffer) in weights.iter().zip(&device.weights.buffers) {
            ensure!(
                buffer.len() as u64 == plan.bytes,
                "wrong device allocation size for {}",
                plan.name
            );
            let (ptr, _) = buffer.device_ptr(&stream);
            ensure!(
                weight_ptrs.insert(plan.name.as_str(), ptr).is_none(),
                "duplicate decode weight {}",
                plan.name
            );
        }
        let (base, _) = device.arena.device_ptr(&stream);
        let resolve = |arg: Buffer| -> Result<CUdeviceptr> {
            if arg == Buffer::Null {
                return Ok(0);
            }
            if let Some(name) = arg.checkpoint_name() {
                return weight_ptrs
                    .get(name.as_str())
                    .copied()
                    .with_context(|| format!("missing allocated decode weight {name}"));
            }
            let range = memory.arena().range(arg)?;
            base.checked_add(range.start)
                .context("decode device pointer overflows")
        };

        // Resolve all potentially fallible metadata before starting stream capture.
        let commands = bound
            .launches
            .iter()
            .map(|launch| {
                let kernel = launch.kernel;
                ensure!(
                    kernel.status == "generated" && kernel.args.len() == launch.args.len(),
                    "{} has no complete launch binding",
                    kernel.entry
                );
                let function = engine
                    .func(&kernel.entry)
                    .with_context(|| format!("missing CUDA function {}", kernel.entry))?;
                let [x, y, z] = kernel.grid;
                Ok(Command {
                    name: &kernel.entry,
                    function,
                    config: LaunchConfig {
                        grid_dim: (x, y, z),
                        block_dim: (kernel.block, 1, 1),
                        shared_mem_bytes: kernel.dyn_smem,
                    },
                    pointers: launch
                        .args
                        .iter()
                        .copied()
                        .map(resolve)
                        .collect::<Result<_>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        stream
            .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .context("begin Flash Next decode graph capture")?;
        let launched = commands.iter().try_for_each(|command| -> Result<()> {
            let mut launch = stream.launch_builder(command.function);
            // Raw pointer values avoid recording cudarc synchronization events inside the graph.
            // The graph owns the allocations and its stream orders all accesses.
            for pointer in &command.pointers {
                launch.arg(pointer);
            }
            unsafe { launch.launch(command.config) }
                .with_context(|| format!("capturing {}", command.name))?;
            Ok(())
        });
        let finished = stream
            .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
        launched?;
        let graph = finished
            .context("end Flash Next decode graph capture")?
            .context("Flash Next decode graph capture recorded no work")?;
        Ok(Self {
            graph,
            stream,
            device,
            memory,
            failed: false,
        })
    }

    /// Initialize one header field, ordered before the next replay on the same stream.
    pub fn write_header(&mut self, name: &'static str, bytes: &[u8]) -> Result<()> {
        self.write_arena(Buffer::Header(name), bytes)
    }

    /// Stage the packed rows for the next disk-backed PLE replay.
    pub fn write_ple_rows(&mut self, bytes: &[u8]) -> Result<()> {
        let (_, expected) = self.memory.weights().ple_table.gather_size(1)?;
        ensure!(
            bytes.len() as u64 == expected,
            "PLE rows need {expected} bytes"
        );
        self.write_arena(Buffer::Scratch("ple_rows"), bytes)
    }

    fn write_arena(&mut self, buffer: Buffer, bytes: &[u8]) -> Result<()> {
        ensure!(
            !self.failed,
            "decode graph is unusable after a CUDA failure"
        );
        let range = self.memory.arena().range(buffer)?;
        ensure!(
            bytes.len() as u64 <= range.end - range.start,
            "{buffer:?} exceeds its arena slot"
        );
        let start = usize::try_from(range.start)?;
        let mut view = self.device.arena.slice_mut(start..start + bytes.len());
        let result = self.stream.memcpy_htod(bytes, &mut view);
        self.failed = result.is_err();
        result.with_context(|| format!("writing decode graph buffer {buffer:?}"))
    }

    /// Enqueue the captured step once, with no individual kernel launches from the host.
    ///
    /// # Safety
    /// The caller must maintain the device state and context limits required by the captured
    /// kernels, including across queued replays and any header updates.
    pub unsafe fn replay(&mut self) -> Result<()> {
        ensure!(
            !self.failed,
            "decode graph is unusable after a CUDA failure"
        );
        let result = self.graph.launch();
        self.failed = result.is_err();
        result.context("replaying Flash Next decode graph")
    }

    /// Read an arena range after all earlier steps on the capture stream.
    pub fn read(&mut self, buffer: Buffer) -> Result<Vec<u8>> {
        ensure!(
            !self.failed,
            "decode graph is unusable after a CUDA failure"
        );
        let range = self.memory.arena().range(buffer)?;
        let view = self
            .device
            .arena
            .slice(usize::try_from(range.start)?..usize::try_from(range.end)?);
        let result = self.stream.memcpy_dtov(&view);
        self.failed = result.is_err();
        result.context("reading Flash Next decode graph buffer")
    }
}

impl Drop for DecodeGraph<'_> {
    fn drop(&mut self) {
        // Raw graph arguments have no cudarc use events. Drain before releasing their allocations.
        let _ = self.stream.synchronize();
    }
}

//! Capture and replay a complete pointer-only Flash Next decode launch list.
use super::{
    binding::{BoundDecode, Buffer},
    memory::{DecodeMemory, DeviceMemory},
};
use crate::codegen::Generated;
use crate::drafter::pass::{Arg, Launch as DrafterLaunch, Step};
use crate::input_prefill::Span;
use crate::runtime::Engine;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{
    sys::{
        self, CUdeviceptr, CUgraph, CUgraphDependencyType, CUgraphEdgeData, CUgraphInstantiate_flags,
        CUgraphNode, CUgraphNodeType, CUstreamCaptureMode, CUstreamCaptureStatus,
        CUstreamUpdateCaptureDependencies_flags,
    },
    CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use std::{collections::BTreeMap, ptr, sync::Arc};

struct Command<'a> {
    name: &'a str,
    function: &'a CudaFunction,
    config: LaunchConfig,
    args: Vec<Arg>,
    /// Captured behind a programmatic edge from the previous launch.
    programmatic: bool,
}

impl Command<'_> {
    /// Launches the kernel on `stream`, or records it if the stream is capturing. Raw pointer values avoid
    /// recording cudarc synchronization events inside a graph.
    unsafe fn launch(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let mut launch = stream.launch_builder(self.function);
        for arg in &self.args {
            match arg {
                Arg::Ptr(pointer) => launch.arg(pointer),
                Arg::Int(value) => launch.arg(value),
            };
        }
        unsafe { launch.launch(self.config) }.with_context(|| format!("launching {}", self.name))?;
        Ok(())
    }
}

/// Launches in a row of one captured program ([`DecodeGraph::capture_parts`]).
pub enum Part<'p, 'a> {
    /// Kernels of the graph's own engine over its memory plan.
    Bound(&'p BoundDecode<'p>),
    /// A block drafter's, their arguments resolved: `engine` is `generated` compiled, and `target` the target's
    /// source and engine, whose kernel scores the drafts.
    Drafter { generated: &'a Generated, engine: &'a Engine, target: (&'a Generated, &'a Engine), launches: &'p [DrafterLaunch] },
}

/// The graph being captured on `stream` and the nodes its next launch will depend on.
unsafe fn capture_frontier(stream: &CudaStream) -> Result<(CUgraph, Vec<CUgraphNode>)> {
    let mut status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    let (mut id, mut graph, mut n) = (0u64, ptr::null_mut(), 0usize);
    let (mut nodes, mut edges) = (ptr::null(), ptr::null());
    sys::cuStreamGetCaptureInfo_v3(stream.cu_stream(), &mut status, &mut id, &mut graph, &mut nodes, &mut edges, &mut n)
        .result()?;
    ensure!(
        status == CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE,
        "decode graph stream is not capturing"
    );
    let frontier = if n == 0 { vec![] } else { std::slice::from_raw_parts(nodes, n).to_vec() };
    Ok((graph, frontier))
}

/// Give the next captured launch a programmatic edge from the kernel captured last. This is the
/// edge a launch with `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` records (cudarc's
/// launch builder has no attributes): the next kernel's CTAs may be scheduled once every CTA of the
/// previous one has called `griddepcontrol.launch_dependents` or exited, and its
/// `griddepcontrol.wait` returns once the previous kernel has completed and its writes are visible.
pub(crate) unsafe fn programmatic_edge(stream: &CudaStream) -> Result<()> {
    let (_, frontier) = capture_frontier(stream)?;
    let [mut node] = frontier[..] else {
        anyhow::bail!("a programmatic edge needs one captured predecessor, found {}", frontier.len());
    };
    let mut kind = CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
    sys::cuGraphNodeGetType(node, &mut kind).result()?;
    ensure!(
        kind == CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL,
        "a programmatic edge needs a kernel predecessor, found {kind:?}"
    );
    let edge = CUgraphEdgeData {
        from_port: sys::CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC as u8,
        to_port: 0,
        type_: CUgraphDependencyType::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC as u8,
        reserved: [0; 5],
    };
    let set = CUstreamUpdateCaptureDependencies_flags::CU_STREAM_SET_CAPTURE_DEPENDENCIES as u32;
    sys::cuStreamUpdateCaptureDependencies_v2(stream.cu_stream(), &mut node, &edge, 1, set).result()?;
    Ok(())
}

/// Programmatic edges in the graph being captured on `stream`.
pub(crate) unsafe fn programmatic_edges(stream: &CudaStream) -> Result<usize> {
    let (graph, _) = capture_frontier(stream)?;
    let mut n = 0usize;
    sys::cuGraphGetEdges_v2(graph, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), &mut n).result()?;
    // A graph of one launch has no edges; the driver refuses a second query with empty arrays.
    if n == 0 {
        return Ok(0);
    }
    let (mut from, mut to) = (vec![ptr::null_mut(); n], vec![ptr::null_mut(); n]);
    let mut data = vec![CUgraphEdgeData { from_port: 0, to_port: 0, type_: 0, reserved: [0; 5] }; n];
    sys::cuGraphGetEdges_v2(graph, from.as_mut_ptr(), to.as_mut_ptr(), data.as_mut_ptr(), &mut n).result()?;
    let programmatic = CUgraphDependencyType::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC as u8;
    Ok(data[..n].iter().filter(|edge| edge.type_ == programmatic).count())
}

/// Nodes in the graph being captured on `stream`.
pub(crate) unsafe fn captured_nodes(stream: &CudaStream) -> Result<usize> {
    let (graph, _) = capture_frontier(stream)?;
    let mut n = 0usize;
    sys::cuGraphGetNodes(graph, ptr::null_mut(), &mut n).result()?;
    Ok(n)
}

/// Owns the device buffers for every captured pointer and borrows the loaded CUDA module.
/// All arena traffic goes through one non-default stream.
pub struct DecodeGraph<'a> {
    graph: CudaGraph,
    /// Further programs captured over the same arena and weights ([`Self::capture_also`]).
    others: Vec<CudaGraph>,
    /// Further memory the captured programs use ([`Self::hold`]).
    held: Vec<CudaSlice<u8>>,
    stream: Arc<CudaStream>,
    device: DeviceMemory,
    memory: &'a DecodeMemory,
    failed: bool,
    programmatic: usize,
}

impl<'a> DecodeGraph<'a> {
    /// Capture one ordered, complete decode step without executing it. With `pdl`, each launch
    /// of a kernel that waits for its predecessor (`Launch::pdl`) is captured behind a
    /// programmatic edge, so it can start during the previous kernel's last wave.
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
        pdl: bool,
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

        let (graph, programmatic) = record(engine, &stream, bound, memory, &device, pdl)?;
        Ok(Self {
            graph,
            others: vec![],
            held: vec![],
            stream,
            device,
            memory,
            failed: false,
            programmatic,
        })
    }

    /// Capture another program over this graph's arena and weights, replayed with
    /// [`Self::replay_also`] by the index returned (0 for the first).
    ///
    /// # Safety
    /// As [`Self::capture`]: `bound` must match the compiled source in `engine` and this graph's
    /// memory plan, whose arena must already hold every buffer `bound` names.
    pub unsafe fn capture_also(&mut self, engine: &'a Engine, bound: &BoundDecode<'_>, pdl: bool) -> Result<usize> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        unsafe { self.capture_parts(engine, &[Part::Bound(bound)], pdl) }
    }

    /// [`Self::capture_also`] of one program made of several lists of launches, in order.
    ///
    /// # Safety
    /// As [`Self::capture_also`] for every list of `engine`'s kernels; a drafter's launches must name memory that
    /// this graph owns or holds ([`Self::hold`]).
    pub unsafe fn capture_parts(&mut self, engine: &'a Engine, parts: &[Part<'_, 'a>], pdl: bool) -> Result<usize> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        // Resolve all potentially fallible metadata before starting stream capture.
        let commands = self.part_commands(engine, parts, pdl)?;
        let (graph, _) = unsafe { record_commands(&self.stream, &commands) }?;
        self.others.push(graph);
        Ok(self.others.len() - 1)
    }

    fn part_commands<'p>(&self, engine: &'p Engine, parts: &'p [Part<'_, 'a>], pdl: bool) -> Result<Vec<Command<'p>>> {
        let mut all = vec![];
        for part in parts {
            match part {
                Part::Bound(bound) => all.extend(commands(engine, &self.stream, bound, self.memory, &self.device, pdl)?),
                Part::Drafter { generated, engine, target, launches } => {
                    for l in *launches {
                        let (source, engine) = if l.step == Step::Head { *target } else { (*generated, *engine) };
                        all.push(Command {
                            name: &l.entry,
                            function: engine.func(&l.entry).with_context(|| format!("missing CUDA function {}", l.entry))?,
                            config: LaunchConfig { grid_dim: l.grid.into(), block_dim: (l.block, 1, 1), shared_mem_bytes: l.smem },
                            args: l.args.clone(),
                            programmatic: pdl && source.pdl.contains(&l.entry),
                        });
                    }
                }
            }
        }
        Ok(all)
    }

    /// Keeps `buffers` allocated as long as the captured programs that use them.
    pub fn hold(&mut self, buffers: Vec<CudaSlice<u8>>) {
        self.held.extend(buffers);
    }

    /// The stream every replay and arena access goes through.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The device memory of `buffer`: a loaded weight by its name in the load plan, or an arena buffer.
    pub fn span(&self, buffer: Buffer) -> Result<Span> {
        if let Some(name) = buffer.checkpoint_name() {
            let at = self.memory.weights().buffers.iter().position(|b| b.name == name).with_context(|| format!("{name} is not a loaded weight"))?;
            let weight = &self.device.weights.buffers[at];
            return Ok(Span { ptr: weight.device_ptr(&self.stream).0, bytes: weight.len() as u64 });
        }
        let range = self.memory.arena().range(buffer)?;
        Ok(Span { ptr: self.arena_address() + range.start, bytes: range.end - range.start })
    }

    /// Enqueue the program [`Self::capture_also`] captured as `index`.
    ///
    /// # Safety
    /// As [`Self::replay`].
    pub unsafe fn replay_also(&mut self, index: usize) -> Result<()> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        let graph = self.others.get(index).with_context(|| format!("no captured program {index}"))?;
        let result = graph.launch();
        self.failed = result.is_err();
        result.context("replaying a Flash Next program")
    }

    /// Launch `bound` once as plain kernel launches on the graph's stream, in order and without
    /// programmatic edges: the reference a captured program is compared against.
    ///
    /// # Safety
    /// As [`Self::capture_also`].
    pub unsafe fn launch(&mut self, engine: &'a Engine, bound: &BoundDecode<'_>) -> Result<()> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        let commands = commands(engine, &self.stream, bound, self.memory, &self.device, false)?;
        let launched = commands.iter().try_for_each(|command| unsafe { command.launch(&self.stream) });
        self.failed = launched.is_err();
        launched
    }

    /// The whole arena, after all earlier work on the stream.
    pub fn read_arena(&mut self) -> Result<Vec<u8>> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        let result = self.stream.memcpy_dtov(&self.device.arena);
        self.failed = result.is_err();
        result.context("reading the decode arena")
    }

    /// Overwrite the whole arena with `bytes` (a [`Self::read_arena`] snapshot), ordered before
    /// the next replay on the same stream.
    pub fn write_arena(&mut self, bytes: &[u8]) -> Result<()> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        ensure!(bytes.len() == self.device.arena.len(), "an arena snapshot of {} bytes for an arena of {}", bytes.len(), self.device.arena.len());
        let result = self.stream.memcpy_htod(bytes, &mut self.device.arena);
        self.failed = result.is_err();
        result.context("writing the decode arena")
    }

    /// The device address of checkpoint tensor `name` as the load placed it (a piece of one of
    /// the load plan's buffers), for tables the host writes (the resident PLE shards).
    pub fn tensor_address(&self, name: &str) -> Result<u64> {
        let plan = &self.memory.weights().buffers;
        for (buffer, device) in plan.iter().zip(&self.device.weights.buffers) {
            if let Some(i) = buffer.pieces.iter().position(|p| matches!(p, crate::load_plan::Piece::Tensor(t) if t == name)) {
                let (base, _) = device.device_ptr(&self.stream);
                return Ok(base + buffer.offsets[i]);
            }
        }
        anyhow::bail!("{name} is not a loaded tensor")
    }

    /// The arena's device address, for tables of device pointers the host writes into it.
    pub fn arena_address(&self) -> u64 {
        let (base, _) = self.device.arena.device_ptr(&self.stream);
        base
    }

    /// Zero the whole arena (the state a fresh allocation starts from), ordered before the next
    /// replay on the same stream.
    pub fn zero_arena(&mut self) -> Result<()> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        let result = self.stream.memset_zeros(&mut self.device.arena);
        self.failed = result.is_err();
        result.context("zeroing the decode arena")
    }

    /// The captured step's memory, for prompt chunks to fill before the first replay. A replay needs
    /// the graph mutably, so it cannot run while this is borrowed.
    pub fn device(&self) -> &DeviceMemory {
        &self.device
    }

    /// The memory plan the arena was allocated from.
    pub fn memory(&self) -> &'a DecodeMemory {
        self.memory
    }

    /// Launches captured behind a programmatic edge.
    pub fn programmatic_edges(&self) -> usize {
        self.programmatic
    }

    /// Initialize one header field, ordered before the next replay on the same stream.
    pub fn write_header(&mut self, name: &'static str, bytes: &[u8]) -> Result<()> {
        self.write(Buffer::Header(name), bytes)
    }

    /// Stage the packed rows for the next disk-backed PLE replay.
    pub fn write_ple_rows(&mut self, bytes: &[u8]) -> Result<()> {
        let (_, expected) = self.memory.weights().ple_table.gather_size(1)?;
        ensure!(
            bytes.len() as u64 == expected,
            "PLE rows need {expected} bytes"
        );
        self.write(Buffer::Scratch("ple_rows"), bytes)
    }

    /// Write the start of an arena buffer, ordered before the next replay on the same stream: a
    /// header field, the PLE rows, or an input the host owns (the MTP layer's row positions).
    pub fn write(&mut self, buffer: Buffer, bytes: &[u8]) -> Result<()> {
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

    /// Copy the first `bytes` bytes of arena buffer `src` to the start of `dst` on the device,
    /// ordered after earlier work and before the next replay on the same stream (the target's
    /// streams into an MTP input row, the pending token into the catch-up's token list).
    pub fn copy(&mut self, src: Buffer, dst: Buffer, bytes: u64) -> Result<()> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        let arena = self.memory.arena();
        let (from, to) = (arena.range(src)?, arena.range(dst)?);
        ensure!(bytes <= from.end - from.start && bytes <= to.end - to.start, "copying {bytes} bytes from {src:?} to {dst:?} exceeds a slot");
        ensure!(from.start + bytes <= to.start || to.start + bytes <= from.start, "{src:?} and {dst:?} overlap");
        let base = self.arena_address();
        // Both ranges lie in the arena, which outlives the stream's queued work.
        let result = unsafe {
            sys::cuMemcpyDtoDAsync_v2(base + to.start, base + from.start, usize::try_from(bytes)?, self.stream.cu_stream()).result()
        };
        self.failed = result.is_err();
        result.with_context(|| format!("copying {src:?} to {dst:?}"))
    }

    /// Copy `bytes` from device address `src` into the arena buffer `dst`, ordered after earlier work
    /// on the stream: memory outside the arena, such as the prompt's final streams (task 5.5).
    ///
    /// # Safety
    /// `src` must be `bytes` of live device memory of this graph's context that no queued work writes
    /// and that stays allocated until the copy has run.
    pub unsafe fn copy_in(&mut self, src: u64, dst: Buffer, bytes: u64) -> Result<()> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        let to = self.memory.arena().range(dst)?;
        ensure!(bytes <= to.end - to.start, "copying {bytes} bytes to {dst:?} exceeds its slot");
        let base = self.arena_address();
        let result = unsafe { sys::cuMemcpyDtoDAsync_v2(base + to.start, src, usize::try_from(bytes)?, self.stream.cu_stream()).result() };
        self.failed = result.is_err();
        result.with_context(|| format!("copying into {dst:?}"))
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

    /// Read device memory outside the arena, after all earlier steps on the capture stream.
    ///
    /// # Safety
    /// `at` must be live device memory of this graph's context that only this stream writes.
    pub unsafe fn read_span(&mut self, at: Span) -> Result<Vec<u8>> {
        ensure!(!self.failed, "decode graph is unusable after a CUDA failure");
        let mut out = vec![0u8; usize::try_from(at.bytes)?];
        let result = self.stream.synchronize().and_then(|()| unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut out, at.ptr) });
        self.failed = result.is_err();
        result.context("reading device memory")?;
        Ok(out)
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

/// Capture `bound` over `device` on `stream` without executing it: the graph and its count of
/// programmatic edges. See [`DecodeGraph::capture`] for the contract.
unsafe fn record(
    engine: &Engine,
    stream: &Arc<CudaStream>,
    bound: &BoundDecode<'_>,
    memory: &DecodeMemory,
    device: &DeviceMemory,
    pdl: bool,
) -> Result<(CudaGraph, usize)> {
    // Resolve all potentially fallible metadata before starting stream capture.
    let commands = commands(engine, stream, bound, memory, device, pdl)?;
    record_commands(stream, &commands)
}

/// `bound`'s launches with every argument resolved to a device address.
fn commands<'e>(
    engine: &'e Engine,
    stream: &Arc<CudaStream>,
    bound: &'e BoundDecode<'_>,
    memory: &DecodeMemory,
    device: &DeviceMemory,
    pdl: bool,
) -> Result<Vec<Command<'e>>> {
    bound.require_complete()?;
    ensure!(!bound.launches.is_empty(), "decode graph has no launches");
    let weights = &memory.weights().buffers;
    let mut weight_ptrs = BTreeMap::new();
    for (plan, buffer) in weights.iter().zip(&device.weights.buffers) {
        ensure!(
            buffer.len() as u64 == plan.bytes,
            "wrong device allocation size for {}",
            plan.name
        );
        let (ptr, _) = buffer.device_ptr(stream);
        ensure!(
            weight_ptrs.insert(plan.name.as_str(), ptr).is_none(),
            "duplicate decode weight {}",
            plan.name
        );
    }
    let (base, _) = device.arena.device_ptr(stream);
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

    bound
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
            let [x, y, z] = launch.grid;
            Ok(Command {
                name: &kernel.entry,
                function,
                config: LaunchConfig {
                    grid_dim: (x, y, z),
                    block_dim: (kernel.block, 1, 1),
                    shared_mem_bytes: kernel.dyn_smem,
                },
                args: launch
                    .args
                    .iter()
                    .copied()
                    .map(|arg| resolve(arg).map(Arg::Ptr))
                    .collect::<Result<_>>()?,
                programmatic: pdl && launch.pdl,
            })
        })
        .collect::<Result<Vec<_>>>()
}

unsafe fn record_commands(stream: &Arc<CudaStream>, commands: &[Command<'_>]) -> Result<(CudaGraph, usize)> {
    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .context("begin Flash Next decode graph capture")?;
    // The first launch has no predecessor in the graph to overlap.
    let expected = commands.iter().skip(1).filter(|command| command.programmatic).count();
    let launched = commands.iter().enumerate().try_for_each(|(i, command)| -> Result<()> {
        if i > 0 && command.programmatic {
            unsafe { programmatic_edge(stream) }
                .with_context(|| format!("programmatic edge to {}", command.name))?;
        }
        // The graph owns the allocations and its stream orders all accesses.
        unsafe { command.launch(stream) }.with_context(|| format!("capturing {}", command.name))
    });
    let counted = launched.and_then(|()| unsafe { programmatic_edges(stream) });
    let finished = stream
        .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
    let programmatic = counted?;
    ensure!(
        programmatic == expected,
        "decode graph recorded {programmatic} programmatic edges for {expected} programmatic launches"
    );
    let graph = finished
        .context("end Flash Next decode graph capture")?
        .context("Flash Next decode graph capture recorded no work")?;
    Ok((graph, programmatic))
}

impl Drop for DecodeGraph<'_> {
    fn drop(&mut self) {
        // Raw graph arguments have no cudarc use events. Drain before releasing their allocations.
        let _ = self.stream.synchronize();
    }
}

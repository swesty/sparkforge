//! The launches of a context append and of a draft pass, as data: which kernel, over which grid, on
//! which device addresses. `verify` runs and checks them one by one, and a graph captures the same
//! list, so there is one place that says what a pass does. Building a list launches nothing, and
//! every buffer, position and row count is checked first.
use super::codegen::{attn_entry, gemm_entry, gemv_entry};
use super::plan::DrafterPlan;
use super::weights::layout;
use super::{BlockShape, MAX_BLOCK_ROWS, MAX_DRAFTS};
use crate::codegen::Generated;
use crate::input_prefill::Span;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

/// The two halves of a layer, each between its own pair of convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Half {
    Attention,
    Mlp,
}

/// What a launch computes, with its layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Step {
    Tap,
    Fc,
    ContextNorm,
    ContextKv,
    ContextRotary,
    ContextAppend,
    BlockRotary,
    Embed,
    Deltas(u32, Half),
    ConvIn(u32, Half),
    Qkv(u32),
    BlockAppend(u32),
    AttnSplits(u32),
    AttnMerge(u32),
    Output(u32),
    GateUp(u32),
    Silu(u32),
    Down(u32),
    ConvOut(u32, Half),
    Head,
    TopK,
    TopKMerge,
    SelectorHidden,
    Select,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arg {
    Ptr(u64),
    Int(i32),
}

/// One kernel launch.
#[derive(Debug, Clone, PartialEq)]
pub struct Launch {
    pub step: Step,
    /// The entry, in the drafter's module, or in the target's for [`Step::Head`].
    pub entry: String,
    pub grid: [u32; 3],
    pub block: u32,
    pub smem: u32,
    pub args: Vec<Arg>,
}

/// The device memory a drafter runs on.
#[derive(Debug, Clone)]
pub struct Memory {
    /// The packed weights, by their names in `weights::layout`.
    pub weights: BTreeMap<String, Span>,
    /// The plan's buffers, by name.
    pub buffers: BTreeMap<&'static str, Span>,
    /// The target's embedding, BF16 `[vocab][H]`, read in place.
    pub embedding: Span,
    /// The target's head in the form the plan names (`DrafterPlan::head`): the arguments of its GEMV
    /// before `x` and `y`, then those after them (the split sums of an NVFP4 GEMV).
    pub head: Vec<Span>,
    pub head_scratch: Vec<Span>,
}

/// A drafter's kernels bound to its memory.
pub struct Pass<'a> {
    plan: &'a DrafterPlan,
    /// Block, shared memory and argument count of each entry; the target's head included.
    entries: BTreeMap<&'a str, (u32, u32, usize, [u32; 3])>,
    memory: Memory,
}

fn check(what: &str, s: Span, bytes: u64) -> Result<()> {
    ensure!(s.bytes >= bytes, "the drafter's {what} holds {} bytes and needs {bytes}", s.bytes);
    ensure!(s.ptr != 0 && s.ptr.is_multiple_of(16), "the drafter's {what} at {:#x} is not 16-byte aligned", s.ptr);
    Ok(())
}

impl Step {
    /// The drafter layer a step belongs to.
    pub fn layer(self) -> Option<u32> {
        match self {
            Step::Deltas(l, _) | Step::ConvIn(l, _) | Step::ConvOut(l, _) | Step::Qkv(l) | Step::BlockAppend(l) | Step::AttnSplits(l)
            | Step::AttnMerge(l) | Step::Output(l) | Step::GateUp(l) | Step::Silu(l) | Step::Down(l) => Some(l),
            _ => None,
        }
    }
}

impl<'a> Pass<'a> {
    /// Binds `plan`'s kernels (`g`) and the head's GEMVs of the target's module (`target`) to
    /// `memory`. Fails, naming the buffer, unless each is there, large enough and aligned.
    pub fn new(plan: &'a DrafterPlan, g: &'a Generated, target: &'a Generated, memory: Memory) -> Result<Self> {
        for p in layout(&plan.spec) {
            check(&p.name, *memory.weights.get(&p.name).with_context(|| format!("no device copy of the drafter's {}", p.name))?, p.bytes())?;
        }
        for b in &plan.buffers {
            check(b.name, *memory.buffers.get(b.name).with_context(|| format!("no device buffer for the drafter's {}", b.name))?, b.bytes)?;
        }
        check("embedding (the target's)", memory.embedding, plan.spec.vocab as u64 * plan.spec.hidden as u64 * 2)?;
        for (what, spans, sizes) in [("head", &memory.head, &plan.head_args), ("head scratch", &memory.head_scratch, &plan.head_scratch)] {
            ensure!(spans.len() == sizes.len(), "the drafter's {} takes {} {what} arguments, not {}", plan.head, sizes.len(), spans.len());
            for (i, (s, &bytes)) in spans.iter().zip(sizes).enumerate() { check(&format!("{what} argument {i} (the target's {})", plan.head), *s, bytes)?; }
        }
        let written: Vec<(&str, Span)> = memory.buffers.iter().map(|(n, s)| (*n, *s)).collect();
        for (i, (name, a)) in written.iter().enumerate() {
            let others = written[i + 1..].iter().map(|(n, s)| (*n, s)).chain(memory.weights.iter().map(|(n, s)| (n.as_str(), s))).chain([("embedding", &memory.embedding)])
                .chain(memory.head.iter().chain(&memory.head_scratch).map(|s| ("head", s)));
            for (other, b) in others {
                ensure!(a.ptr + a.bytes <= b.ptr || b.ptr + b.bytes <= a.ptr, "the drafter's {name} and {other} overlap in device memory");
            }
        }
        let names: Vec<String> = (1..=MAX_DRAFTS).map(|d| plan.head_entry(d)).collect();
        let heads = target.kernels.iter().filter(|k| names.contains(&k.entry));
        let entries = g.kernels.iter().chain(heads).filter(|k| k.status == "generated").map(|k| (k.entry.as_str(), (k.block, k.dyn_smem, k.args.len(), k.grid))).collect();
        Ok(Pass { plan, entries, memory })
    }

    pub fn memory(&self) -> &Memory { &self.memory }

    fn weight(&self, name: &str) -> Arg { Arg::Ptr(self.memory.weights[name].ptr) }

    fn buffer(&self, name: &str) -> Arg { Arg::Ptr(self.memory.buffers[name].ptr) }

    fn launch(&self, step: Step, entry: &str, grid: Option<[u32; 3]>, args: Vec<Arg>) -> Result<Launch> {
        let &(block, smem, count, planned) = self.entries.get(entry).with_context(|| format!("the kernel {entry} was not generated"))?;
        ensure!(args.len() == count, "{entry} takes {count} arguments, not {}", args.len());
        Ok(Launch { step, entry: entry.into(), grid: grid.unwrap_or(planned), block, smem, args })
    }

    fn gemv(&self, step: Step, linear: &str, rows: u32, w: Arg, x: Arg, y: &str) -> Result<Launch> {
        self.launch(step, &gemv_entry(linear, rows), None, vec![w, x, self.buffer(y)])
    }

    fn positions(&self, start: u32, rows: u32) -> Result<()> {
        let end = start as u64 + rows as u64;
        ensure!(end <= self.plan.max_pos as u64, "{rows} drafter rows from position {start} end past the last position, {}", self.plan.max_pos - 1);
        Ok(())
    }

    /// Averages `rows` rows of the target's residual streams (`state`, BF16 `[rows][streams][H]`,
    /// after a tapped layer's whole output is added) into tap `tap` of the context rows.
    pub fn tap(&self, state: Span, tap: u32, rows: u32) -> Result<Launch> {
        let s = &self.plan.spec;
        ensure!((1..=s.window).contains(&rows), "a tap of {rows} rows is not in 1..={}", s.window);
        ensure!((tap as usize) < s.taps.len(), "the drafter has {} taps, there is no tap {tap}", s.taps.len());
        check("tapped state (the target's)", state, rows as u64 * self.plan.streams as u64 * s.hidden as u64 * 2)?;
        self.launch(Step::Tap, "dflash_tap", Some([rows, 1, 1]), vec![Arg::Ptr(state.ptr), self.buffer("taps"), Arg::Int(tap as i32)])
    }

    /// Appends the keys and values of the first `rows` rows of the `taps` buffer, whose first is at
    /// position `start`. The kernels read that position from the `context_position` buffer, so one graph serves
    /// every round, and append nothing if the one they find is outside the model's. Two to
    /// eight rows (a round) go through the GEMVs, any other count up to the window through the GEMMs.
    pub fn context(&self, rows: u32, start: u32) -> Result<Vec<Launch>> {
        let s = &self.plan.spec;
        ensure!((1..=s.window).contains(&rows), "a context of {rows} positions is not in 1..={}", s.window);
        self.positions(start, rows)?;
        let project = |step, linear: &str, x: &str, y: &str| if (2..=MAX_BLOCK_ROWS).contains(&rows) {
            self.gemv(step, linear, rows, self.weight(linear), self.buffer(x), y)
        } else {
            let tile = self.plan.context_gemms.iter().find(|t| t.linear == linear).with_context(|| format!("no context GEMM for {linear}"))?;
            self.launch(step, &gemm_entry(linear), Some([tile.grid(rows), 1, 1]), vec![self.buffer(x), self.weight(linear), self.buffer(y), Arg::Int(rows as i32)])
        };
        let start = self.buffer("context_position");
        Ok(vec![
            project(Step::Fc, "fc", "taps", "context")?,
            self.launch(Step::ContextNorm, "dflash_context_norm", Some([rows, 1, 1]), vec![self.buffer("context"), self.weight("hidden_norm"), self.buffer("context_normed")])?,
            project(Step::ContextKv, "ctx_kv", "context_normed", "context_kv")?,
            self.launch(Step::ContextRotary, "dflash_rotary", Some([rows, 1, 1]), vec![start, self.buffer("rotary")])?,
            self.launch(Step::ContextAppend, "dflash_context_append", Some([s.kv_heads / 8 * s.layers, rows, 1]),
                vec![self.buffer("context_kv"), self.weight("k_norms"), self.buffer("rotary"), start, self.buffer("k_cache"), self.buffer("v_cache")])?,
        ])
    }

    /// Runs a block whose anchor is at position `position` (both read on the device, from `anchor`
    /// and `position`) and leaves its drafts in `drafts`. If the position on the device is outside the
    /// model's, no kernel reads or writes the cache; if the anchor is outside the vocabulary, none reads a
    /// token table for it. The drafts then mean nothing, but are still tokens.
    pub fn draft(&self, shape: BlockShape, position: u32) -> Result<Vec<Launch>> {
        let BlockShape { rows, drafts } = BlockShape::new(shape.drafts, Some(shape.rows))?;
        self.positions(position, rows)?;
        let s = &self.plan.spec;
        let (kv_bytes, hd) = (self.plan.ring as u64 * s.kv_dim() as u64 * 2, s.head_dim as u64 * 2);
        let offset = |a: Arg, bytes: u64| match a { Arg::Ptr(p) => Arg::Ptr(p + bytes), int => int };
        let by_row = |x: u32| Some([x, rows, 1]);
        let (start, table) = (self.buffer("position"), self.buffer("rotary"));
        let b = |name| self.buffer(name);
        let mut v = vec![
            self.launch(Step::BlockRotary, "dflash_rotary", Some([rows, 1, 1]), vec![start, table])?,
            self.launch(Step::Embed, "dflash_embed", Some([rows, 1, 1]), vec![Arg::Ptr(self.memory.embedding.ptr), b("anchor"), self.weight("layers.0.input_norm"), b("residual"), b("normed")])?,
        ];
        for l in 0..s.layers {
            let w = |name: &str| self.weight(&format!("layers.{l}.{name}"));
            let (k_cache, v_cache) = (offset(b("k_cache"), l as u64 * kv_bytes), offset(b("v_cache"), l as u64 * kv_bytes));
            let conv_in = |half, base| self.launch(Step::ConvIn(l, half), "dflash_conv_in", Some([rows, 1, 1]), vec![b("normed"), b("deltas"), base, b("conv")]);
            let conv_out = |half, base, norm| self.launch(Step::ConvOut(l, half), "dflash_conv_out", Some([rows, 1, 1]), vec![b("block_out"), b("deltas"), base, norm, b("residual"), b("normed")]);
            let next = if l + 1 < s.layers { self.weight(&format!("layers.{}.input_norm", l + 1)) } else { self.weight("norm") };
            v.extend([
                self.gemv(Step::Deltas(l, Half::Attention), "conv_deltas", rows, w("attention_conv_deltas"), b("normed"), "deltas")?,
                conv_in(Half::Attention, w("attention_conv_base"))?,
                self.gemv(Step::Qkv(l), "qkv", rows, w("qkv"), b("conv"), "qkv")?,
                self.launch(Step::BlockAppend(l), "dflash_block_append", by_row((s.heads + s.kv_heads) / 8),
                    vec![b("qkv"), w("q_norm"), offset(self.weight("k_norms"), l as u64 * hd), table, start, k_cache, v_cache])?,
                self.launch(Step::AttnSplits(l), &attn_entry(rows), None, vec![b("qkv"), k_cache, v_cache, b("attn_stats"), b("attn_parts"), start])?,
                self.launch(Step::AttnMerge(l), "dflash_attn_merge", by_row(s.heads), vec![b("attn_stats"), b("attn_parts"), b("attn")])?,
                self.gemv(Step::Output(l), "o_proj", rows, w("o_proj"), b("attn"), "block_out")?,
                conv_out(Half::Attention, w("attention_conv_base"), w("mlp_norm"))?,
                self.gemv(Step::Deltas(l, Half::Mlp), "conv_deltas", rows, w("mlp_conv_deltas"), b("normed"), "deltas")?,
                conv_in(Half::Mlp, w("mlp_conv_base"))?,
                self.gemv(Step::GateUp(l), "gate_up", rows, w("gate_up"), b("conv"), "gate_up")?,
                self.launch(Step::Silu(l), "dflash_silu_mul", by_row((s.intermediate / 8).div_ceil(256)), vec![b("gate_up"), b("mlp")])?,
                self.gemv(Step::Down(l), "down", rows, w("down"), b("mlp"), "block_out")?,
                conv_out(Half::Mlp, w("mlp_conv_base"), next)?,
            ]);
        }
        // Row 0 is the anchor; the masks after it draft.
        let hidden = offset(b("normed"), s.hidden as u64 * 2);
        let head = self.memory.head.iter().map(|h| Arg::Ptr(h.ptr)).chain([hidden, b("logits")]).chain(self.memory.head_scratch.iter().map(|h| Arg::Ptr(h.ptr))).collect();
        v.extend([
            self.launch(Step::Head, &self.plan.head_entry(drafts), None, head)?,
            self.launch(Step::TopK, "dflash_topk", Some([self.plan.topk_slices(), drafts, 1]), vec![b("logits"), b("topk_parts")])?,
            self.launch(Step::TopKMerge, "dflash_topk_merge", Some([drafts, 1, 1]), vec![b("topk_parts"), b("candidate_ids"), b("candidate_logits")])?,
            self.gemv(Step::SelectorHidden, "selector_hidden", drafts, self.weight("selector_hidden"), hidden, "selector_hidden")?,
            self.launch(Step::Select, "dflash_select", None, vec![b("candidate_ids"), b("candidate_logits"), b("selector_hidden"), self.weight("predecessors"),
                self.weight("successors"), b("anchor"), b("drafts"), b("confidence"), Arg::Int(drafts as i32)])?,
        ]);
        debug_assert!(drafts <= MAX_DRAFTS);
        Ok(v)
    }
}

/// Launches `l` on `s` with `f`, the function of its entry.
///
/// # Safety
/// `l` must come from a [`Pass`] whose memory is still allocated, `f` must be the loaded function of
/// `l.entry`, and nothing else may use the pass's buffers until the launch has finished.
#[cfg(feature = "cuda")]
pub unsafe fn launch(s: &cudarc::driver::CudaStream, f: &cudarc::driver::CudaFunction, l: &Launch) -> Result<()> {
    arm(&mut s.launch_builder(f), l)
}

/// Adds `l`'s arguments to `b` and launches it.
///
/// # Safety
/// As [`launch`].
#[cfg(feature = "cuda")]
pub unsafe fn arm<'a>(b: &mut cudarc::driver::LaunchArgs<'a>, l: &'a Launch) -> Result<()> {
    use cudarc::driver::PushKernelArg;
    for a in &l.args {
        match a {
            Arg::Ptr(p) => b.arg(p),
            Arg::Int(i) => b.arg(i),
        };
    }
    let cfg = cudarc::driver::LaunchConfig { grid_dim: (l.grid[0], l.grid[1], l.grid[2]), block_dim: (l.block, 1, 1), shared_mem_bytes: l.smem };
    unsafe { b.launch(cfg) }.with_context(|| format!("launching {}", l.entry))?;
    Ok(())
}

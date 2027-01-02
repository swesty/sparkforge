//! A prompt chunk through one of Flash Next's HyperConnection mixers (OpenSpec change
//! `add-hc-prefill`): the pending block output joins the streams, the down product gives the
//! low-rank rows and the next mixer's injection, and the up product gates and averages the streams.
//! Every buffer is checked before the first launch.
use crate::bf12;
use crate::input_prefill::{check, Rows, Span, Use};
use crate::plan::HcPrefillPlan;
use anyhow::{ensure, Context, Result};

/// A mixer matrix stored in 12 bits by thread (`crate::bf12`), as the loader leaves it.
#[derive(Debug, Clone, Copy)]
pub struct PackedRows {
    pub rows: Span,
    pub table: Span,
    pub escapes: Span,
}

/// The down matrix and, in every mixer but the final one, the injection matrix.
#[derive(Debug, Clone, Copy)]
pub enum DownWeights {
    /// BF16 `[lowrank][S x H]` and `[S][S x H]`. The one pass copies them into `weights` first, in the order it reads; the
    /// exact kernels read them where they are. `weights` is scratch that mixers may share, as below.
    Bf16 { down: Span, inject: Option<Span>, weights: Option<Span> },
    /// 12-bit rows, rebuilt into `weights` before the mixer runs.
    Packed { down: PackedRows, inject: Option<PackedRows>, weights: Span },
}

/// One mixer's weights.
#[derive(Debug, Clone, Copy)]
pub struct MixerWeights {
    /// F32 `[S x H]`.
    pub norm: Span,
    pub down: DownWeights,
    /// BF16 `[S x H][lowrank]`.
    pub up: Span,
}

/// The previous stage's output, which the mixer first adds to the streams.
#[derive(Debug, Clone, Copy)]
pub struct Pending {
    /// BF16 `[tokens][H]`.
    pub block: Span,
    /// BF16 `[tokens][S]`, as the previous mixer wrote it.
    pub injection: Span,
}

/// One mixer's buffers for a chunk. `factors` and `partials` are scratch.
#[derive(Debug, Clone, Copy)]
pub struct MixerChunk {
    /// BF16, `[tokens][S][H]` or, if `state_tiled`, `[token / 128][S][column / 32][token % 128][column % 32]` in whole tiles of
    /// 128 tokens ([`HcPrefillPlan::stream_tokens`]).
    pub state: Span,
    pub state_tiled: bool,
    pub pending: Option<Pending>,
    /// The output that was pending at the mixer before this one, if that one had no `state_out`: then `state` is that mixer's too,
    /// and this output joins it before `pending` does.
    pub held: Option<Pending>,
    /// BF16, written: the streams after the pending output is added, in tiles if `out_tiled`. None, with the one pass only, leaves
    /// that to the next mixer, which gets `state` and `pending` as its `state` and `held`.
    pub state_out: Option<Span>,
    pub out_tiled: bool,
    /// F32 `[tokens][S]`, written: each stream's norm factor.
    pub factors: Span,
    /// F32, [`HcPrefillPlan::partial_bytes`].
    pub partials: Span,
    /// BF16 `[tokens][lowrank]`, written: the activated down rows.
    pub activated: Span,
    /// BF16 `[tokens][S]`, written: the next mixer's injection. None for the final mixer.
    pub injection_out: Option<Span>,
    /// `[tokens][H]`, written. Only a plan with `quantize` has the kernel for MXFP8.
    pub out: Rows,
}

/// Fails unless every buffer holds `tokens` tokens and is aligned for the kernels, no written buffer
/// overlaps another, and the injection matrix and its output are both given or both absent. `one_pass` says
/// which version runs: only that one takes tiled streams, and it needs room for the weights in its order.
pub fn check_mixer(plan: &HcPrefillPlan, one_pass: bool, w: &MixerWeights, x: &MixerChunk, tokens: u32) -> Result<()> {
    let u = u64::from;
    let (t, s, h, l) = (u(tokens), u(plan.streams), u(plan.hidden), u(plan.lowrank));
    let wide = s * h;
    ensure!(one_pass || !(x.state_tiled || x.out_tiled), "the exact mixer kernels take streams in rows, not in tiles");
    let streams = |tiled| plan.stream_tokens(tokens, tiled) * wide * 2;
    let mut uses = vec![
        Use("the norm weights", w.norm, wide * 4, 16, false),
        Use("the up matrix", w.up, wide * l * 2, 16, false),
        Use("the state", x.state, streams(x.state_tiled), 16, false),
        Use("the norm factors", x.factors, t * s * 4, 4, true),
        Use("the partial sums", x.partials, plan.partial_bytes(tokens), 16, true),
        Use("the activated rows", x.activated, t * l * 2, 16, true),
    ];
    uses.extend(x.state_out.map(|out| Use("the combined state", out, streams(x.out_tiled), 16, true)));
    ensure!(one_pass || (x.state_out.is_some() && x.held.is_none()), "the exact mixer kernels store the combined state at every mixer");
    ensure!(x.held.is_none() || x.state_out.is_some(), "a mixer that adds a held block output stores its streams");
    ensure!(x.held.is_none() || x.pending.is_some(), "a mixer that adds a held block output has a pending one too");
    uses.extend(x.out.uses(t * h));
    ensure!(plan.quantize || matches!(x.out, Rows::Bf16(_)), "the plan has no kernel that writes a mixer's output in MXFP8");
    let inject = match &w.down {
        DownWeights::Bf16 { down, inject, weights } => {
            uses.push(Use("the down matrix", *down, l * wide * 2, 16, false));
            if one_pass {
                ensure!(plan.repack(), "the plan has no kernel that reorders BF16 down weights");
                uses.push(Use("the reordered weights", weights.context("the one pass needs a buffer for the reordered weights")?, plan.down_weight_bytes(), 16, true));
            }
            uses.extend(inject.map(|i| Use("the injection matrix", i, s * wide * 2, 16, false)));
            inject.is_some()
        }
        DownWeights::Packed { down, inject, weights } => {
            ensure!(plan.unpack, "the plan has no kernel that unpacks 12-bit down weights");
            let mut packed = |names: [&'static str; 3], p: &PackedRows, rows: u32| {
                let (n, k) = (rows as usize, wide as usize);
                uses.push(Use(names[0], p.rows, bf12::rows_bytes(n, k), 16, false));
                uses.push(Use(names[1], p.table, bf12::table_bytes(n), 4, false));
                uses.push(Use(names[2], p.escapes, bf12::escape_bytes(n, k), 4, false));
            };
            packed(["the packed down rows", "the down row table", "the down escapes"], down, plan.lowrank);
            if let Some(i) = inject {
                packed(["the packed injection rows", "the injection row table", "the injection escapes"], i, plan.streams);
            }
            uses.push(Use("the unpacked weights", *weights, (l + if one_pass || inject.is_some() { s } else { 0 }) * wide * 2, 16, true));
            inject.is_some()
        }
    };
    ensure!(inject == x.injection_out.is_some(), "a mixer needs both an injection matrix and an injection output, or neither");
    uses.extend(x.injection_out.map(|i| Use("the injection output", i, t * s * 2, 8, true)));
    if let Some(p) = &x.pending {
        uses.push(Use("the pending block output", p.block, t * h * 2, 16, false));
        uses.push(Use("the pending injection", p.injection, t * s * 2, 2, false));
    }
    if let Some(p) = &x.held {
        uses.push(Use("the held block output", p.block, t * h * 2, 16, false));
        uses.push(Use("the held injection", p.injection, t * s * 2, 2, false));
    }
    check(tokens, 0, plan.tokens, &uses)
}

#[cfg(feature = "cuda")]
pub use device::HcPrefill;

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::codegen::{hc_prefill_launches, Generated, KernelEntry, HC_PREFILL_KERNELS, HC_PREFILL_ONE_PASS_KERNEL, HC_PREFILL_REPACK_KERNEL, HC_PREFILL_SKIP_KERNEL, HC_PREFILL_TWO_KERNEL, HC_PREFILL_UNPACK_KERNEL, HC_PREFILL_UP_MX8_KERNEL};
    use crate::plan::{Plan, HC_PREFILL_UP_COLUMNS};
    use crate::runtime::Engine;
    use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

    type Kernel<'a> = (&'a KernelEntry, &'a CudaFunction);

    /// The mixer prefill kernels of one plan, loaded. Every launch goes to the engine's stream: two
    /// mixers at once would share the down kernel's arrival counters.
    pub struct HcPrefill<'a> {
        pub(crate) plan: &'a HcPrefillPlan,
        engine: &'a Engine,
        /// Whether a mixer runs `hc_prefill_combine_down`, else the exact combine and down.
        pub(crate) one_pass: bool,
        /// That mixer's, in launch order, then the MXFP8 form of its up and any unpack or repack.
        kernels: Vec<Kernel<'a>>,
    }

    impl<'a> HcPrefill<'a> {
        /// The target's mixer. Fails unless `g` is what `p` generates, `e` compiled it, and `p` plans the mixers.
        pub fn new(p: &'a Plan, g: &'a Generated, e: &'a Engine) -> Result<Self> {
            Self::with(p, g, e, p.hc_prefill.as_ref().is_some_and(|x| x.one_pass))
        }

        /// As [`Self::new`], with the kernels that round where decode does, which the plan must have.
        pub fn exact(p: &'a Plan, g: &'a Generated, e: &'a Engine) -> Result<Self> {
            Self::with(p, g, e, false)
        }

        fn with(p: &'a Plan, g: &'a Generated, e: &'a Engine, one_pass: bool) -> Result<Self> {
            crate::prefill::check_origin(p, g, e)?;
            let plan = p.hc_prefill.as_ref().context("the plan has no mixer prefill")?;
            let find = |name: &str| {
                let entry = g.kernels.iter().find(|k| k.entry == name && k.status == "generated").with_context(|| format!("{name} was not generated"))?;
                anyhow::Ok((entry, e.func(name).with_context(|| format!("{name} is not loaded"))?))
            };
            let mixer = if one_pass { hc_prefill_launches(plan) } else { HC_PREFILL_KERNELS.to_vec() };
            let forms = if one_pass { vec![HC_PREFILL_SKIP_KERNEL, HC_PREFILL_TWO_KERNEL] } else { vec![] };
            let kernels = mixer.into_iter().chain(forms).chain(plan.quantize.then_some(HC_PREFILL_UP_MX8_KERNEL)).chain(plan.unpack.then_some(HC_PREFILL_UNPACK_KERNEL))
                .chain((one_pass && plan.repack()).then_some(HC_PREFILL_REPACK_KERNEL)).map(find).collect::<Result<_>>()?;
            Ok(Self { plan, engine: e, one_pass, kernels })
        }

        /// The names of the kernels a mixer that stores its streams and has a BF16 output launches.
        pub(crate) fn names(&self) -> Vec<&'a str> {
            self.kernels.iter().map(|(k, _)| k.entry.as_str()).filter(|k| ![HC_PREFILL_UP_MX8_KERNEL, HC_PREFILL_SKIP_KERNEL, HC_PREFILL_TWO_KERNEL].contains(k)).collect()
        }

        fn kernel(&self, name: &str) -> Result<Kernel<'a>> {
            self.kernels.iter().find(|(k, _)| k.entry == name).copied().with_context(|| format!("the plan has no {name}"))
        }

        /// One mixer over a chunk's first `tokens` tokens.
        ///
        /// # Safety
        ///
        /// Every range must be live device memory of the engine's context until the launches have
        /// finished, and packed weights must be what `crate::bf12` packs by thread.
        pub unsafe fn mixer(&self, w: &MixerWeights, x: &MixerChunk, tokens: u32) -> Result<()> {
            check_mixer(self.plan, self.one_pass, w, x, tokens)?;
            unsafe {
                self.prepare(w)?;
                if self.one_pass {
                    self.combine_down(w, x, tokens)?;
                } else {
                    self.combine(x, tokens)?;
                    self.down(w, x, tokens)?;
                }
                self.up(w, x, tokens)
            }
        }

        // The mixer's launches, for `verify` to time one by one. Each relies on `check_mixer`.

        fn config(k: &KernelEntry, grid: [u32; 3]) -> LaunchConfig {
            LaunchConfig { grid_dim: grid.into(), block_dim: (k.block, 1, 1), shared_mem_bytes: k.dyn_smem }
        }

        /// Puts the down weights where this version's kernels read them: packed ones are rebuilt, and BF16 ones are copied into
        /// the one pass's order.
        pub(crate) unsafe fn prepare(&self, w: &MixerWeights) -> Result<()> {
            let (down, inject, weights) = match &w.down {
                DownWeights::Packed { down, inject, weights } => (down, inject, weights),
                DownWeights::Bf16 { .. } if !self.one_pass => return Ok(()),
                DownWeights::Bf16 { down, inject, weights } => {
                    let (k, f) = self.kernel(HC_PREFILL_REPACK_KERNEL)?;
                    let (inject, to) = (inject.map_or(0, |i| i.ptr), weights.context("the one pass needs a buffer for the reordered weights")?.ptr);
                    unsafe { self.engine.stream().launch_builder(f).arg(&down.ptr).arg(&inject).arg(&to).launch(Self::config(k, k.grid))? };
                    return Ok(());
                }
            };
            let (k, f) = self.kernel(HC_PREFILL_UNPACK_KERNEL)?;
            let (rows, i) = match inject {
                Some(i) => (k.grid[0], [i.rows.ptr, i.table.ptr, i.escapes.ptr]),
                None => (self.plan.lowrank, [0; 3]),
            };
            let stepped = i32::from(self.one_pass);
            unsafe {
                self.engine.stream().launch_builder(f).arg(&down.rows.ptr).arg(&down.table.ptr).arg(&down.escapes.ptr).arg(&i[0]).arg(&i[1]).arg(&i[2])
                    .arg(&weights.ptr).arg(&stepped).launch(Self::config(k, [rows, 1, 1]))?
            };
            Ok(())
        }

        /// Where the exact kernels, which cannot do without it, keep the combined state.
        fn combined(x: &MixerChunk) -> Result<Span> {
            x.state_out.context("the exact mixer kernels store the combined state at every mixer")
        }

        pub(crate) unsafe fn combine(&self, x: &MixerChunk, tokens: u32) -> Result<()> {
            let (k, f) = self.kernel(HC_PREFILL_KERNELS[0])?;
            let out = Self::combined(x)?;
            let (block, injection) = x.pending.map_or((0, 0), |p| (p.block.ptr, p.injection.ptr));
            let count = tokens as i32;
            unsafe {
                self.engine.stream().launch_builder(f).arg(&x.state.ptr).arg(&block).arg(&injection).arg(&out.ptr).arg(&x.factors.ptr).arg(&count)
                    .launch(Self::config(k, [k.grid[0].min(tokens), 1, 1]))?
            };
            Ok(())
        }

        /// The exact kernels' BF16 down and injection rows, the latter null in the final mixer.
        fn down_rows(&self, w: &MixerWeights) -> (u64, u64) {
            match &w.down {
                DownWeights::Bf16 { down, inject, .. } => (down.ptr, inject.map_or(0, |i| i.ptr)),
                DownWeights::Packed { inject, weights, .. } => {
                    let rows = u64::from(self.plan.lowrank) * u64::from(self.plan.streams * self.plan.hidden) * 2;
                    (weights.ptr, if inject.is_some() { weights.ptr + rows } else { 0 })
                }
            }
        }

        /// The one pass in the form `x` needs: storing the streams or not, and adding one block output at most or two.
        pub(crate) unsafe fn combine_down(&self, w: &MixerWeights, x: &MixerChunk, tokens: u32) -> Result<()> {
            let (k, f) = self.kernel(match (&x.state_out, &x.held) {
                (Some(_), None) => HC_PREFILL_ONE_PASS_KERNEL,
                (Some(_), Some(_)) => HC_PREFILL_TWO_KERNEL,
                (None, None) => HC_PREFILL_SKIP_KERNEL,
                (None, Some(_)) => anyhow::bail!("a mixer that adds a held block output stores its streams"),
            })?;
            let weights = match &w.down {
                DownWeights::Bf16 { weights, .. } => weights.context("the one pass needs a buffer for the reordered weights")?,
                DownWeights::Packed { weights, .. } => *weights,
            };
            let [state_tiled, out_tiled] = [x.state_tiled, x.out_tiled].map(i32::from);
            let (block, pending) = x.pending.map_or((0, 0), |p| (p.block.ptr, p.injection.ptr));
            let injection = x.injection_out.map_or(0, |i| i.ptr);
            let grid = [tokens.div_ceil(self.plan.down.tokens) * self.plan.streams, 1, 1];
            let count = tokens as i32;
            let mut b = self.engine.stream().launch_builder(f);
            b.arg(&x.state.ptr);
            if let Some(held) = &x.held {
                b.arg(&held.block.ptr).arg(&held.injection.ptr);
            }
            b.arg(&block).arg(&pending).arg(&w.norm.ptr).arg(&weights.ptr);
            if let Some(out) = &x.state_out {
                b.arg(&out.ptr);
            }
            b.arg(&x.factors.ptr).arg(&x.partials.ptr).arg(&x.activated.ptr).arg(&injection).arg(&count).arg(&state_tiled);
            if x.state_out.is_some() {
                b.arg(&out_tiled);
            }
            unsafe { b.launch(Self::config(k, grid))? };
            Ok(())
        }

        pub(crate) unsafe fn down(&self, w: &MixerWeights, x: &MixerChunk, tokens: u32) -> Result<()> {
            let (k, f) = self.kernel(HC_PREFILL_KERNELS[1])?;
            let (down, inject) = self.down_rows(w);
            let state = Self::combined(x)?;
            let injection = x.injection_out.map_or(0, |i| i.ptr);
            let grid = [tokens.div_ceil(self.plan.down.tokens) * self.plan.streams, 1, 1];
            let count = tokens as i32;
            unsafe {
                self.engine.stream().launch_builder(f).arg(&state.ptr).arg(&x.factors.ptr).arg(&w.norm.ptr).arg(&down).arg(&inject).arg(&x.partials.ptr)
                    .arg(&x.activated.ptr).arg(&injection).arg(&count).launch(Self::config(k, grid))?
            };
            Ok(())
        }

        pub(crate) unsafe fn up(&self, w: &MixerWeights, x: &MixerChunk, tokens: u32) -> Result<()> {
            let (k, f) = self.kernel(if matches!(x.out, Rows::Mx8(_)) { HC_PREFILL_UP_MX8_KERNEL } else { HC_PREFILL_KERNELS[2] })?;
            let grid = [self.plan.hidden / HC_PREFILL_UP_COLUMNS, tokens.div_ceil(self.plan.up.tokens), 1];
            // Streams that were not stored are made here as `combine_down` made them.
            let (state, tiled, pending) = match x.state_out {
                Some(out) => (out.ptr, x.out_tiled, None),
                None => (x.state.ptr, x.state_tiled, x.pending),
            };
            let (block, injection) = pending.map_or((0, 0), |p| (p.block.ptr, p.injection.ptr));
            let (count, tiled) = (tokens as i32, i32::from(tiled));
            let mut b = self.engine.stream().launch_builder(f);
            b.arg(&state).arg(&block).arg(&injection).arg(&x.factors.ptr).arg(&w.norm.ptr).arg(&w.up.ptr).arg(&x.activated.ptr);
            match &x.out {
                Rows::Bf16(out) => b.arg(&out.ptr),
                Rows::Mx8([values, scales]) => b.arg(&values.ptr).arg(&scales.ptr),
            };
            unsafe { b.arg(&count).arg(&tiled).launch(Self::config(k, grid))? };
            Ok(())
        }
    }
}

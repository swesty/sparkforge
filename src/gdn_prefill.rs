//! A prompt chunk through one of Flash Next's Gated DeltaNet layers (OpenSpec change
//! `add-gdn-prefill`): the causal convolution, the gated delta rule and the gated output norm, from
//! the raw rows of `gemm_gdn_in_proj`. A chunk's values live in one arena, so buffers are raw device
//! ranges; every range is checked before the launch.
use crate::input_prefill::{check, Rows, Span, Use};
use crate::plan::GdnPrefillPlan;
use anyhow::Result;

/// One layer's weights, BF16 as the checkpoint stores them.
#[derive(Debug, Clone, Copy)]
pub struct GdnWeights {
    /// `[qkv_rows][4]`, oldest tap first.
    pub conv: Span,
    /// `[value heads]` each.
    pub a_log: Span,
    pub dt_bias: Span,
    /// `[head_dim]`.
    pub norm: Span,
}

/// One layer's buffers for a chunk.
#[derive(Debug, Clone, Copy)]
pub struct GdnChunk {
    /// BF16 `[tokens][in_rows]`: q, k, v, z, a and b as projected, before the convolution.
    pub projection: Span,
    /// Decode's BF16 conv state `[qkv_rows][3]`, oldest first, read and written.
    pub conv_state: Span,
    /// Scratch for the new conv state. Value heads that share a key head read the same channels of
    /// `conv_state`, so none may be written before every block has read them.
    pub conv_tail: Span,
    /// Decode's FP32 state `[value heads][head_dim][head_dim]`, read and written.
    pub state: Span,
    /// `[tokens][out_rows]`, written.
    pub y: Rows,
}

/// Fails unless every buffer holds `tokens` tokens, is aligned for the kernel, and no written
/// buffer overlaps another.
pub fn check_gdn(plan: &GdnPrefillPlan, w: &GdnWeights, x: &GdnChunk, tokens: u32) -> Result<()> {
    let u = u64::from;
    let t = u(tokens);
    let mut uses = vec![
        Use("the convolution filter", w.conv, u(plan.qkv_rows) * 4 * 2, 2, false),
        Use("A_log", w.a_log, u(plan.value_heads) * 2, 2, false),
        Use("dt_bias", w.dt_bias, u(plan.value_heads) * 2, 2, false),
        Use("the output norm", w.norm, u(plan.head_dim) * 2, 2, false),
        Use("the projection", x.projection, t * u(plan.in_rows) * 2, 16, false),
        Use("the convolution state", x.conv_state, plan.conv_state_bytes, 2, true),
        Use("the convolution tail", x.conv_tail, plan.conv_state_bytes, 2, true),
        Use("the recurrent state", x.state, plan.state_bytes, 8, true),
    ];
    uses.extend(x.y.uses(t * u(plan.out_rows)));
    check(tokens, 0, plan.tokens, &uses)
}

#[cfg(feature = "cuda")]
pub use device::GdnPrefill;

#[cfg(feature = "cuda")]
mod device {
    use super::*;
    use crate::codegen::{Generated, KernelEntry, GDN_PREFILL_KERNEL, GDN_PREFILL_MX8_KERNEL};
    use crate::plan::Plan;
    use crate::runtime::Engine;
    use anyhow::Context;
    use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

    /// The Gated DeltaNet prefill kernels of one plan, loaded.
    pub struct GdnPrefill<'a> {
        pub(crate) plan: &'a GdnPrefillPlan,
        engine: &'a Engine,
        /// By the form of the output: BF16, MXFP8.
        kernels: [(&'a KernelEntry, &'a CudaFunction); 2],
    }

    impl<'a> GdnPrefill<'a> {
        /// Fails unless `g` is what `p` generates, `e` compiled it, and `p` plans the kernels.
        pub fn new(p: &'a Plan, g: &'a Generated, e: &'a Engine) -> Result<Self> {
            crate::prefill::check_origin(p, g, e)?;
            let plan = p.gdn_prefill.as_ref().context("the plan has no Gated DeltaNet prefill")?;
            let find = |name: &str| {
                let entry = g.kernels.iter().find(|k| k.entry == name && k.status == "generated").with_context(|| format!("{name} was not generated"))?;
                anyhow::Ok((entry, e.func(name).with_context(|| format!("{name} is not loaded"))?))
            };
            Ok(Self { plan, engine: e, kernels: [find(GDN_PREFILL_KERNEL)?, find(GDN_PREFILL_MX8_KERNEL)?] })
        }

        /// Runs the layer over the chunk's tokens and leaves both states as decode would after them.
        ///
        /// # Safety
        ///
        /// Every range must be live device memory of the engine's context until the work has
        /// finished.
        pub unsafe fn run(&self, w: &GdnWeights, x: &GdnChunk, tokens: u32) -> Result<()> {
            check_gdn(self.plan, w, x, tokens)?;
            let (k, f) = self.kernels[usize::from(matches!(x.y, Rows::Mx8(_)))];
            let (s, tokens) = (self.engine.stream(), tokens as i32);
            let config = LaunchConfig { grid_dim: k.grid.into(), block_dim: (k.block, 1, 1), shared_mem_bytes: k.dyn_smem };
            let mut b = s.launch_builder(f);
            b.arg(&x.projection.ptr).arg(&w.conv.ptr).arg(&x.conv_state.ptr).arg(&w.a_log.ptr).arg(&w.dt_bias.ptr).arg(&w.norm.ptr).arg(&x.state.ptr).arg(&x.conv_tail.ptr);
            match &x.y {
                Rows::Bf16(y) => b.arg(&y.ptr),
                Rows::Mx8([values, scales]) => b.arg(&values.ptr).arg(&scales.ptr),
            };
            unsafe {
                b.arg(&tokens).launch(config)?;
                // On the same stream, so after the last block has read the old state.
                cudarc::driver::result::memcpy_dtod_async(x.conv_state.ptr, x.conv_tail.ptr, self.plan.conv_state_bytes as usize, s.cu_stream())?;
            }
            Ok(())
        }
    }
}

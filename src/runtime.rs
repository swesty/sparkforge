//! GB10 runtime: compile generated source with NVRTC for sm_121a and load the entry points.
//! Feature-gated (`--features cuda`) so the planner/codegen build anywhere.
use crate::codegen::Generated;
use crate::plan::MoeLayerPrefillPlan;
use anyhow::{Context, Result};
use cudarc::driver::sys::CUfunction_attribute_enum;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Dynamic shared memory a kernel may use without opting in.
const DEFAULT_DYN_SMEM: u32 = 48 * 1024;

/// The host and GPU a result came from, for `--json` output: the host side
/// (`results::Env::host_side`) plus this context's device name, the NVIDIA driver, the CUDA
/// driver API and NVRTC versions. A field that can't be read stays `None`.
pub fn cuda_env(ctx: &CudaContext) -> crate::results::Env {
    use crate::results::cuda_version;
    let mut env = crate::results::Env::host_side();
    env.gpu = ctx.name().ok();
    env.nvidia_driver = std::fs::read_to_string("/sys/module/nvidia/version").ok().map(|s| s.trim().to_string());
    let mut v = 0;
    // SAFETY: cuDriverGetVersion writes one int through the pointer and needs no context.
    if unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut v) } == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        env.cuda_driver_api = Some(cuda_version(v));
    }
    let (mut major, mut minor) = (0, 0);
    // SAFETY: nvrtcVersion writes one int through each pointer.
    if unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor) } == cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS {
        env.nvrtc = Some(format!("{major}.{minor}"));
    }
    env
}

/// Compile CUDA source to PTX with the options every generated module uses: NVRTC for `sm_121a`
/// (the `a` target, which the block-scaled FP4 `mma.sync` needs), C++17 and fast math.
pub fn compile(src: &str, cuda_include: &str) -> Result<cudarc::nvrtc::Ptx> {
    let opts = CompileOptions {
        arch: Some("sm_121a"),
        include_paths: vec![cuda_include.to_string()],
        options: vec!["--std=c++17".into(), "--use_fast_math".into()],
        ..Default::default()
    };
    compile_ptx_with_opts(src, opts).context("NVRTC compile")
}

pub struct Engine {
    /// SHA-256 of the source this engine compiled (`codegen::source_digest`): its functions are
    /// that source's, whatever their names. Private, like `funcs`, so neither can be swapped.
    digest: String,
    /// The source compiled, for checks that a launch's plan is the one its kernels were generated
    /// from (`moe_prefill::check_compiled`).
    src: String,
    /// The MoE-layer prefill plan and route BM that `src` last passed [`Engine::check_moe_layer`] with.
    moe_layer_ok: Mutex<Option<(MoeLayerPrefillPlan, u32)>>,
    /// The context the functions were loaded in; private so it can't be swapped for another.
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    funcs: HashMap<String, CudaFunction>,
}

impl Engine {
    pub fn load(g: &Generated, cuda_include: &str) -> Result<Self> {
        let ctx = CudaContext::new(0).context("opening GPU 0")?;
        let (maj, min) = ctx.compute_capability()?;
        anyhow::ensure!((maj, min) == (12, 1), "expected GB10 (cc 12.1), found {maj}.{min}");
        let src = &g.files.iter().find(|(n, _)| n == "model.cu").context("model.cu missing")?.1;
        let ptx = compile(src, cuda_include)?;
        let module = ctx.load_module(ptx)?;
        let mut funcs = HashMap::new();
        for k in g.kernels.iter().filter(|k| k.status == "generated") {
            let f = module.load_function(&k.entry)?;
            // Above 48 KB the launch fails with CUDA_ERROR_INVALID_VALUE unless the function opts in.
            if k.dyn_smem > DEFAULT_DYN_SMEM {
                f.set_attribute(
                    CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    k.dyn_smem as i32,
                )
                .with_context(|| format!("opting {} into {} B dynamic smem", k.entry, k.dyn_smem))?;
            }
            funcs.insert(k.entry.clone(), f);
        }
        let stream = ctx.default_stream();
        Ok(Self { digest: crate::codegen::source_digest(src), src: src.clone(), moe_layer_ok: Mutex::new(None), ctx, stream, module, funcs })
    }

    /// The engine with its launches on a new stream. The default stream cannot be captured into a
    /// graph, so an engine whose launches are captured needs one of its own.
    pub fn on_new_stream(mut self) -> Result<Self> {
        self.stream = self.ctx.new_stream().context("creating the engine's stream")?;
        Ok(self)
    }

    /// The CUDA context the functions were loaded in.
    pub fn ctx(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
    /// The stream the engine launches on: the context's default stream unless
    /// [`Engine::on_new_stream`] replaced it.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
    /// The loaded module.
    pub fn module(&self) -> &Arc<CudaModule> {
        &self.module
    }

    /// The loaded function of a generated kernel.
    pub fn func(&self, name: &str) -> Option<&CudaFunction> {
        self.funcs.get(name)
    }
    /// Functions loaded.
    pub fn len(&self) -> usize {
        self.funcs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.funcs.is_empty()
    }
    /// `codegen::source_digest` of the source compiled.
    pub fn digest(&self) -> &str {
        &self.digest
    }
    /// The source compiled.
    pub fn source(&self) -> &str {
        &self.src
    }

    /// `moe_prefill::check_layer_compiled` on this engine's source. The source never changes, so a plan
    /// that passed is only compared with the next one. Generating it again before every launch took
    /// the CPU longer than the top-k or the route table takes the GPU, so their bench rows showed the CPU's time.
    pub fn check_moe_layer(&self, l: &MoeLayerPrefillPlan, bm: u32) -> Result<()> {
        let mut ok = self.moe_layer_ok.lock().unwrap_or_else(|e| e.into_inner());
        if !ok.as_ref().is_some_and(|(p, b)| (p, *b) == (l, bm)) {
            crate::moe_prefill::check_layer_compiled(&self.src, l, bm)?;
            *ok = Some((l.clone(), bm));
        }
        Ok(())
    }
}

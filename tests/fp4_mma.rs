//! The runtime's NVRTC options accept the block-scaled FP4 tensor-core instruction the grouped
//! prefill GEMMs are built on (`mma.sync kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`).
//! nvcc's `-arch=sm_121a` emits `compute_121` PTX, which refuses it; this checks NVRTC on GB10.
#![cfg(feature = "cuda")]

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};

const SRC: &str = r#"
extern "C" __global__ void mma_fp4_probe(const unsigned* a, const unsigned* b, const unsigned* sfa,
                                         const unsigned* sfb, float* d) {
  const int l = threadIdx.x;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const unsigned short z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a[4 * l]), "r"(a[4 * l + 1]), "r"(a[4 * l + 2]), "r"(a[4 * l + 3]), "r"(b[2 * l]), "r"(b[2 * l + 1]),
        "r"(sfa[l]), "h"(z), "h"(z), "r"(sfb[l]), "h"(z), "h"(z));
  for (int i = 0; i < 4; ++i) d[4 * l + i] = acc[i];
}
"#;

/// Every A value 1.5 (E2M1 0x3), every B value -2 (0xC), A scales 2 (UE4M3 0x40), B scales 0.25
/// (0x28): each of the 16 x 8 outputs is 64 x 1.5 x -2 x 2 x 0.25 = -96, whatever the fragment
/// layout. A wrong scale vector or code type changes the value; a refused instruction fails the
/// compile.
#[test]
fn block_scaled_fp4_mma_compiles_and_runs_through_the_runtime_options() {
    let ptx = sparkforge::runtime::compile(SRC, "/usr/local/cuda/include").expect("NVRTC compiles block-scaled mma");
    let ctx = CudaContext::new(0).unwrap();
    assert_eq!(ctx.compute_capability().unwrap(), (12, 1), "needs a GB10");
    let module = ctx.load_module(ptx).unwrap();
    let f = module.load_function("mma_fp4_probe").unwrap();
    let s = ctx.default_stream();
    let a = s.memcpy_stod(&vec![0x3333_3333u32; 128]).unwrap();
    let b = s.memcpy_stod(&vec![0xCCCC_CCCCu32; 64]).unwrap();
    let sfa = s.memcpy_stod(&vec![0x4040_4040u32; 32]).unwrap();
    let sfb = s.memcpy_stod(&vec![0x2828_2828u32; 32]).unwrap();
    let mut d = s.alloc_zeros::<f32>(128).unwrap();
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
    let mut l = s.launch_builder(&f);
    l.arg(&a).arg(&b).arg(&sfa).arg(&sfb).arg(&mut d);
    // SAFETY: one warp; every pointer covers the 32 lanes' reads and writes above.
    unsafe { l.launch(cfg) }.unwrap();
    let out = s.memcpy_dtov(&d).unwrap();
    assert!(out.iter().all(|&v| v == -96.0), "outputs {:?}", &out[..8]);
}

/// The grouped prefill kernels (SHA-759) of Flash Next's generated source, whose `down` keeps its activations in
/// shared memory, and of Inkling 2 mini's, whose `down` streams them (SHA-1455), compile and load through
/// the engine at both block heights, BM 64 (2,048 prefill tokens) and BM 128 (16,384), with no local
/// memory, so no spill, and two blocks of each GEMM fit an SM with the registers the driver's own
/// compile gave it (SHA-1323).
#[test]
fn grouped_prefill_kernels_load_through_the_engine_without_spilling() {
    use cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES;
    use sparkforge::{codegen, config::ModelSpec, plan, runtime::Engine, target::GB10};
    for (config, stationary, tokens, bm) in [
        ("configs/qwen3.8-flash-next-nvfp4.json", true, 2048, 64),
        ("configs/qwen3.8-flash-next-nvfp4.json", true, 16_384, 128),
        ("configs/inkling-2-mini.json", false, 2048, 64),
        ("configs/inkling-2-mini.json", false, 16_384, 128),
    ] {
        let spec = ModelSpec::from_json(&std::fs::read_to_string(config).unwrap(), None).unwrap();
        let p = plan::build(&spec, &GB10, &plan::PlanOpts { prefill_tokens: tokens, ctx: 4096, verify_rows: vec![], mtp: None });
        let plan = p.moe_prefill.as_ref().unwrap();
        assert_eq!((plan.bm, plan.down_stationary), (bm, stationary), "{config}");
        let g = codegen::generate(&p);
        let e = Engine::load(&g, "/usr/local/cuda/include").unwrap_or_else(|err| panic!("{config}, {tokens} tokens: {err:#}"));
        for k in codegen::MOE_PREFILL_KERNELS {
            let f = e.func(k).unwrap_or_else(|| panic!("{config}, {tokens} tokens: {k} not loaded"));
            let local = f.get_attribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
            eprintln!("{config}, {tokens} tokens: {k}: {} registers, {local} B local", f.num_regs().unwrap());
            assert_eq!(local, 0, "{config}, {tokens} tokens: {k} uses local memory");
            let entry = g.kernels.iter().find(|e| e.entry == k).unwrap();
            if entry.dyn_smem > 0 {
                let regs = u32::try_from(f.num_regs().unwrap()).unwrap();
                let blocks = plan::ctas_per_sm(entry.block, regs, entry.dyn_smem, &GB10);
                assert_eq!(blocks, plan::MOE_PREFILL_BLOCKS_PER_SM, "{config}, {tokens} tokens: {k}: {regs} registers, {} B", entry.dyn_smem);
            }
        }
    }
}

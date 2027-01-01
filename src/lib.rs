//! sparkforge: take a model config, derive every tensor shape, and generate kernels
//! specialized for those shapes on DGX Spark (GB10, compute capability 12.1).
//!
//! Pipeline:  config.json -> ModelSpec -> Plan (shapes + tile/launch choices) -> CUDA source
//!            -> NVRTC (sm_121a) -> cubin cache -> runtime.

pub mod bf12;
pub mod codegen;
pub mod candidate;
pub mod cursor;
pub mod config;
pub mod drafter;
pub mod hc_prefill;
pub mod input_prefill;
pub mod inventory;
pub mod judge;
pub mod modules;
pub mod moe;
pub mod moe_prefill;
pub mod repack;
pub mod fp4;
pub mod mtp_caches;
pub mod mx8;
pub mod hc;
pub mod gdn;
pub mod gdn_prefill;
pub mod estimate;
pub mod engine;
pub mod gaps;
pub mod gate;
pub mod load_plan;
#[cfg(target_os = "linux")]
mod ple_io;
pub mod ple_worker;
pub mod plan;
pub mod ple;
pub mod qsa;
pub mod qsa_prefill;
pub mod reference;
pub mod results;
pub mod serve;
pub mod speculation;
pub mod target;
pub mod tokenizer;
pub mod weights;

#[cfg(feature = "cuda")]
pub mod runtime;
#[cfg(feature = "cuda")]
pub mod verify;
#[cfg(feature = "cuda")]
pub mod device_weights;
#[cfg(feature = "cuda")]
pub mod forward;
#[cfg(feature = "cuda")]
pub mod prefill;
pub mod draft_head;
#[cfg(feature = "cuda")]
pub mod moe_prefill_real;

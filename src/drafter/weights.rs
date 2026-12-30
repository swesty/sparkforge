//! The drafter's checkpoint: every tensor matched to the plan, the matrices its kernels read as
//! one packed from their parts, and its memory admitted before anything is allocated.
use super::plan::DrafterPlan;
use super::DrafterSpec;
use crate::weights::{admission_lock, admit, mem_available, Admission, Checkpoint, ADMISSION_WAIT, STAGING_BYTES};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// One device matrix or vector and the checkpoint tensors whose rows it holds, in order. Tensors are
/// row-major with one row per output, so packing them is copying them end to end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packed {
    pub name: String,
    pub parts: Vec<(String, Vec<usize>)>,
}

impl Packed {
    pub fn bytes(&self) -> u64 { self.parts.iter().map(|(_, s)| s.iter().product::<usize>() as u64 * 2).sum() }
}

/// Everything a drafter load copies. The layers' K and V rows appear twice: in each layer's `qkv`
/// for the block, and in `ctx_kv` for the context (design D3).
pub fn layout(s: &DrafterSpec) -> Vec<Packed> {
    let (h, i) = (s.hidden as usize, s.intermediate as usize);
    let (q, kv, hd) = (s.q_dim() as usize, s.kv_dim() as usize, s.head_dim as usize);
    let one = |name: String, tensor: String, shape: &[usize]| Packed { name, parts: vec![(tensor, shape.to_vec())] };
    let mut v = vec![
        one("fc".into(), "fc.weight".into(), &[h, s.tap_width() as usize]),
        one("hidden_norm".into(), "hidden_norm.weight".into(), &[h]),
        one("norm".into(), "norm.weight".into(), &[h]),
        Packed { name: "ctx_kv".into(), parts: (0..s.layers).flat_map(|l| ["k", "v"].map(|p| (format!("layers.{l}.self_attn.{p}_proj.weight"), vec![kv, h]))).collect() },
        // Together, because the context kernel appends every layer in one launch.
        Packed { name: "k_norms".into(), parts: (0..s.layers).map(|l| (format!("layers.{l}.self_attn.k_norm.weight"), vec![hd])).collect() },
    ];
    for l in 0..s.layers {
        let at = |n: &str| format!("layers.{l}.{n}");
        v.push(Packed { name: at("qkv"), parts: [("q", q), ("k", kv), ("v", kv)].map(|(p, n)| (at(&format!("self_attn.{p}_proj.weight")), vec![n, h])).to_vec() });
        v.push(Packed { name: at("gate_up"), parts: ["gate", "up"].map(|p| (at(&format!("mlp.{p}_proj.weight")), vec![i, h])).to_vec() });
        v.push(one(at("o_proj"), at("self_attn.o_proj.weight"), &[h, q]));
        v.push(one(at("down"), at("mlp.down_proj.weight"), &[h, i]));
        for (side, conv) in [("attention", "attention_conv"), ("mlp", "mlp_conv")] {
            v.push(one(at(&format!("{side}_conv_deltas")), at(&format!("{conv}.kernel_projection.weight")), &[s.conv_deltas() as usize, h]));
            v.push(one(at(&format!("{side}_conv_base")), at(&format!("{conv}.base_kernel")), &[2, 2, h]));
        }
        v.push(one(at("input_norm"), at("input_layernorm.weight"), &[h]));
        v.push(one(at("mlp_norm"), at("post_attention_layernorm.weight"), &[h]));
        v.push(one(at("q_norm"), at("self_attn.q_norm.weight"), &[hd]));
    }
    let (vocab, rank) = (s.vocab as usize, s.selector_rank as usize);
    v.push(one("selector_hidden".into(), "candidate_selector.hidden_projection.weight".into(), &[rank, h]));
    v.push(one("predecessors".into(), "candidate_selector.predecessor_codebook".into(), &[vocab, rank]));
    v.push(one("successors".into(), "candidate_selector.successor_codebook".into(), &[vocab, rank]));
    v
}

/// A drafter checkpoint whose tensors are exactly the ones its config calls for.
pub struct DrafterCheckpoint {
    pub spec: DrafterSpec,
    pub layout: Vec<Packed>,
    checkpoint: Checkpoint,
}

impl std::fmt::Debug for DrafterCheckpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DrafterCheckpoint").field("dir", &self.checkpoint.dir).field("spec", &self.spec).finish_non_exhaustive()
    }
}

impl DrafterCheckpoint {
    /// Opens `dir` (`config.json` and `.safetensors` files only) and matches its tensors to the
    /// config: a missing tensor, another shape or dtype, or a tensor nothing reads is an error
    /// naming it.
    pub fn open(dir: &Path) -> Result<Self> {
        let dir = crate::weights::resolve_checkpoint_dir(dir)?;
        let spec = DrafterSpec::from_json(&crate::weights::read_config(&dir)?)?;
        let checkpoint = Checkpoint::open_dir(&dir)?;
        let layout = layout(&spec);
        let wanted: BTreeMap<&str, &[usize]> = layout.iter().flat_map(|p| &p.parts).map(|(n, s)| (n.as_str(), s.as_slice())).collect();
        for (name, shape) in &wanted {
            let t = checkpoint.tensors.get(*name).with_context(|| format!("the drafter checkpoint has no tensor {name}"))?;
            ensure!(t.dtype == "BF16", "the drafter's tensor {name} is {}, not BF16", t.dtype);
            ensure!(t.shape == *shape, "the drafter's tensor {name} has shape {:?}, its config gives {shape:?}", t.shape);
        }
        if let Some(extra) = checkpoint.tensors.keys().filter(|n| !wanted.contains_key(n.as_str())).min() {
            anyhow::bail!("the drafter checkpoint holds {extra}, which the drafter does not use");
        }
        Ok(DrafterCheckpoint { spec, layout, checkpoint })
    }

    pub fn tensors(&self) -> usize { self.checkpoint.tensors.len() }

    /// The bytes of `packed`, its parts end to end.
    pub fn read(&self, packed: &Packed) -> Result<Vec<u8>> {
        let mut out = vec![0u8; packed.bytes() as usize];
        let mut at = 0;
        for (name, _) in &packed.parts {
            let t = &self.checkpoint.tensors[name];
            let end = at + t.len() as usize;
            self.checkpoint.read_range(t, 0, &mut out[at..end])?;
            at = end;
        }
        Ok(out)
    }

    /// Bytes a load copies to the GPU.
    pub fn copy_bytes(&self) -> u64 { self.layout.iter().map(Packed::bytes).sum() }

    /// Host and device memory a load of `plan` takes beyond the copied weights: the largest packed
    /// matrix or the upload's staging buffer on the host, and every device buffer.
    pub fn overhead_bytes(&self, plan: &DrafterPlan) -> u64 {
        self.layout.iter().map(Packed::bytes).max().unwrap_or(0).max(STAGING_BYTES) + plan.buffer_bytes()
    }

    /// Takes the serialized memory admission for the drafter's weights and buffers. Hold it until
    /// they are allocated.
    pub fn admit(&self, plan: &DrafterPlan) -> Result<Admission> {
        self.admit_with(plan, &admission_lock()?, mem_available)
    }

    /// `admit` at the lock `lock` with `mem` as `MemAvailable`.
    pub fn admit_with(&self, plan: &DrafterPlan, lock: &Path, mem: impl Fn() -> Option<u64>) -> Result<Admission> {
        ensure!(plan.spec == self.spec, "the drafter was planned from another config than its checkpoint's");
        admit(lock, self.copy_bytes(), self.overhead_bytes(plan), mem, ADMISSION_WAIT).context("admitting the drafter's memory")
    }
}

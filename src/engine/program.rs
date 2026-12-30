//! Ordered batch-1 Flash Next decode stages before CUDA launch binding.
use crate::config::LayerKind;
use crate::plan::{hybrid_ctx_bytes, OpClass, Plan};
use anyhow::{bail, ensure, Context, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Embed,
    Ple { layer: u32 },
    MixAttention { layer: u32 },
    Gdn { layer: u32 },
    Qsa { layer: u32 },
    MixMoe { layer: u32 },
    Moe { layer: u32 },
    MixFinal,
    Head,
    /// A part of the MTP layer's program over `rows` rows (`DecodeProgram::bind_mtp`): rows 1 for
    /// a draft, drafts + 1 for the catch-up (design D1). Each width has its own stage outputs.
    Mtp { part: MtpPart, rows: u32 },
}

/// The parts of the MTP layer in program order: the input fusion, the decoder layer's attention
/// mixer, sparse attention, MoE mixer and MoE, the final mixer, and the target's head.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MtpPart {
    Input,
    MixAttention,
    Qsa,
    MixMoe,
    Moe,
    MixFinal,
    Head,
}

impl Stage {
    /// Rows of the stage's launches: an MTP stage's width, otherwise one.
    pub fn rows(self) -> u32 {
        match self {
            Self::Mtp { rows, .. } => rows,
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    Embed,
    Ple,
    Mix,
    MixFinal,
    MixUp,
    Gdn,
    Qsa,
    Moe,
    Head,
}

impl Stage {
    fn includes(self, work: Work) -> bool {
        match self {
            Self::Embed => work == Work::Embed,
            Self::Ple { .. } => work == Work::Ple,
            Self::MixAttention { .. } | Self::MixMoe { .. } => {
                matches!(work, Work::Mix | Work::MixUp)
            }
            Self::Gdn { .. } => work == Work::Gdn,
            Self::Qsa { .. } => work == Work::Qsa,
            Self::Moe { .. } => work == Work::Moe,
            Self::MixFinal => matches!(work, Work::MixFinal | Work::MixUp),
            Self::Head => work == Work::Head,
            // The MTP layer's ops are planned apart (`Plan::mtp`) and never placed here.
            Self::Mtp { .. } => false,
        }
    }
}

fn work(op: &OpClass) -> Result<Work> {
    Ok(match op.name.as_str() {
        "embed_gather" => Work::Embed,
        "hc_down_inject" => Work::Mix,
        "hc_down_final" => Work::MixFinal,
        "hc_up" => Work::MixUp,
        "moe_route_topk" => Work::Moe,
        "lm_head" => Work::Head,
        name if name.starts_with("ple_") => Work::Ple,
        name if name.starts_with("gdn_") => Work::Gdn,
        name if name.starts_with("qsa_") => Work::Qsa,
        name if name == "router"
            || name.starts_with("router_")
            || name.starts_with("expert_")
            || name.starts_with("shared_") =>
        {
            Work::Moe
        }
        name => bail!("Flash Next step program has no stage for {name}"),
    })
}

#[derive(Debug)]
pub struct DecodeStage<'a> {
    pub stage: Stage,
    /// Planner op classes charged to this stage. A class can become multiple launches or fuse
    /// with another class when the manifest is bound.
    pub ops: Vec<&'a OpClass>,
}

#[derive(Debug)]
pub struct DecodeProgram<'a> {
    pub(super) plan: &'a Plan,
    pub stages: Vec<DecodeStage<'a>>,
    pub context_free_bytes: f64,
    pub context_read_bytes: f64,
}

impl<'a> DecodeProgram<'a> {
    /// Resolve the PLE insertion point using the same module identities as the weight loader.
    pub fn from_resolved_plan(plan: &'a Plan) -> Result<Self> {
        let hybrid = plan
            .model
            .hybrid
            .as_ref()
            .context("Flash Next decode needs a hybrid plan")?;
        let resolved = plan
            .model
            .resolved
            .as_ref()
            .context("Flash Next decode needs checkpoint module identities")?;
        let paths = crate::inventory::ple_paths(&resolved.table, hybrid)?;
        let layer = paths
            .module
            .strip_prefix("layers.")
            .and_then(|path| path.strip_suffix(".ple"))
            .with_context(|| {
                format!(
                    "Flash Next decode needs a layer-local PLE module, found {}",
                    paths.module
                )
            })?
            .parse()
            .context("invalid target layer in the checkpoint PLE path")?;
        Self::build(plan, layer)
    }

    /// `ple_layer` is the zero-based target layer resolved from the checkpoint's PLE module.
    /// For the reference checkpoint, config value 2 corresponds to `layers.1.ple`.
    pub fn build(plan: &'a Plan, ple_layer: u32) -> Result<Self> {
        let hybrid = plan
            .model
            .hybrid
            .as_ref()
            .context("Flash Next decode needs a hybrid plan")?;
        let &[configured_ple] = hybrid.ple.layer_ids.as_slice() else {
            bail!("Flash Next decode needs one PLE layer");
        };
        ensure!(
            (ple_layer as usize) < hybrid.schedule.len()
                && (ple_layer == configured_ple
                    || ple_layer.checked_add(1) == Some(configured_ple)),
            "resolved PLE layer {ple_layer} does not match configured layer {configured_ple}"
        );

        let mut stages = vec![Stage::Embed];
        for (layer, kind) in hybrid.schedule.iter().enumerate() {
            let layer = u32::try_from(layer)?;
            if layer == ple_layer {
                stages.push(Stage::Ple { layer });
            }
            stages.push(Stage::MixAttention { layer });
            stages.push(match kind {
                LayerKind::LinearAttention => Stage::Gdn { layer },
                LayerKind::FullAttention => Stage::Qsa { layer },
            });
            stages.extend([Stage::MixMoe { layer }, Stage::Moe { layer }]);
        }
        stages.extend([Stage::MixFinal, Stage::Head]);

        let mut stages: Vec<_> = stages
            .into_iter()
            .map(|stage| DecodeStage {
                stage,
                ops: Vec::new(),
            })
            .collect();
        for op in &plan.ops {
            let work = work(op)?;
            let mut count = 0;
            for stage in stages.iter_mut().filter(|s| s.stage.includes(work)) {
                stage.ops.push(op);
                count += 1;
            }
            // A format split needs a per-layer binding before its class can be scheduled.
            ensure!(
                count != 0 && count == op.per_token,
                "Flash Next step program cannot place {}: {} planned instances for {count} stages",
                op.name,
                op.per_token
            );
        }
        for stage in &stages {
            ensure!(
                !stage.ops.is_empty(),
                "Flash Next step program has no planned ops for {:?}",
                stage.stage
            );
        }

        let context_free_bytes = stages
            .iter()
            .flat_map(|s| &s.ops)
            .map(|op| op.bytes_per_token / f64::from(op.per_token))
            .sum();
        let context_read_bytes = hybrid_ctx_bytes(&plan.model, hybrid, plan.budget.ctx);
        Ok(Self {
            plan,
            stages,
            context_free_bytes,
            context_read_bytes,
        })
    }
}

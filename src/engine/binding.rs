//! Flash Next launch templates. Buffer identities are resolved to arena views before capture.
use super::program::{DecodeProgram, MtpPart, Stage};
use crate::codegen::{Generated, KernelEntry};
use crate::plan::MoePath;
use anyhow::{bail, ensure, Result};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Buffer {
    /// Weight relative to the checkpoint module for this stage.
    Weight(Stage, &'static str),
    /// A model-level checkpoint tensor named by its canonical path.
    ModelWeight(&'static str),
    /// Loader-produced stack of projection rows or their scales.
    Packed(Stage, &'static str),
    /// State with a distinct allocation for each layer.
    Layer(u32, &'static str),
    /// Step-local value. Stage outputs are named by producer; reuse requires liveness analysis.
    Output(Stage, &'static str),
    /// Workspace used by one launch at a time.
    Scratch(&'static str),
    /// Entry in the device step header.
    Header(&'static str),
    /// Byte view into a producer's output.
    View(Stage, &'static str, u64),
    /// A stage's output in the target's verify pass over `rows` rows (design D2): row i of each,
    /// at a fixed stride, is what plain decode's `Output(stage, name)` holds for position P + i.
    Wide(Stage, &'static str, u32),
    /// Byte view into a verify-pass output (`Wide`), usually one row of it.
    RowView(Stage, &'static str, u32, u64),
    /// Byte view into a layer's state: a history slot or a saved block.
    LayerView(u32, &'static str, u64),
    Null,
}

impl Buffer {
    /// Match a physical weight binding against the canonical names in the hybrid load plan.
    /// Packed projection names refer to the assembled loader buffers.
    pub fn checkpoint_name(self) -> Option<String> {
        let (stage, name) = match self {
            Self::Weight(stage, name) | Self::Packed(stage, name) => (stage, name),
            Self::ModelWeight(name) => return Some(name.into()),
            _ => return None,
        };
        let module = match stage {
            Stage::MixAttention { layer } => format!("layers.{layer}.attn_hyper_connection"),
            Stage::MixMoe { layer } => format!("layers.{layer}.mlp_hyper_connection"),
            Stage::MixFinal => "hyper_connection_mixer".into(),
            Stage::Gdn { layer } => format!("layers.{layer}.linear_attn"),
            Stage::Qsa { layer } => format!("layers.{layer}.self_attn"),
            Stage::Moe { layer } => format!("layers.{layer}.mlp"),
            Stage::Ple { layer } => format!("layers.{layer}.ple"),
            Stage::Embed | Stage::Head => return Some(name.into()),
            // The one MTP layer (`plan::plan_mtp` refuses any other count); its draft feeds the
            // target's head.
            Stage::Mtp { part, .. } => match part {
                MtpPart::Input => "mtp".into(),
                MtpPart::MixAttention => "mtp.layers.0.attn_hyper_connection".into(),
                MtpPart::Qsa => "mtp.layers.0.self_attn".into(),
                MtpPart::MixMoe => "mtp.layers.0.mlp_hyper_connection".into(),
                MtpPart::Moe => "mtp.layers.0.mlp".into(),
                MtpPart::MixFinal => "mtp.hyper_connection_mixer".into(),
                MtpPart::Head => return Some(name.into()),
            },
        };
        Some(format!("{module}.{name}"))
    }
}

#[derive(Debug)]
pub struct Launch<'a> {
    pub stage: Stage,
    pub kernel: &'a KernelEntry,
    /// One device pointer per argument, in manifest order.
    pub args: Vec<Buffer>,
    /// The launch grid: the manifest's, or its rows dimension set for a width (the MTP input's
    /// `grid.y`, one row of `argmax_rows`).
    pub grid: [u32; 3],
    /// The kernel waits for its predecessor before touching step data (`Generated::pdl`), so the
    /// graph may capture it behind a programmatic edge.
    pub pdl: bool,
}

#[derive(Debug, Default)]
pub struct BoundDecode<'a> {
    pub launches: Vec<Launch<'a>>,
    pub missing: BTreeSet<String>,
    /// Weights that launches outside this list read, for a memory planned from it (a block drafter's head).
    pub reads: Vec<Buffer>,
}

impl<'a> BoundDecode<'a> {
    /// Append `other`'s launches after this list's, as one program over one arena (the MTP
    /// layer's lists after the step's).
    pub fn extend(&mut self, other: BoundDecode<'a>) {
        self.launches.extend(other.launches);
        self.missing.extend(other.missing);
        self.reads.extend(other.reads);
    }

    pub fn require_complete(&self) -> Result<()> {
        ensure!(
            self.missing.is_empty(),
            "Flash Next decode needs: {}",
            self.missing.iter().map(String::as_str).collect::<Vec<_>>().join(", ")
        );
        Ok(())
    }
}

impl DecodeProgram<'_> {
    /// Bind the reference Flash Next kernel paths. Planned kernels are reported separately so
    /// the partial launch list cannot be mistaken for a complete decode step.
    pub fn bind<'a>(&self, generated: &'a Generated) -> Result<BoundDecode<'a>> {
        self.bind_with_sampling(generated, false)
    }

    /// Select the sampler once when building the graph. Positive temperatures share one schedule.
    pub fn bind_with_sampling<'a>(
        &self,
        generated: &'a Generated,
        temperature_sampling: bool,
    ) -> Result<BoundDecode<'a>> {
        let mut binder = Binder::new(generated, self.plan.target.arch)?;
        let mut add = |stage, entry: &str, args: &[(&str, Buffer)]| {
            if entry == "qsa_sparse_attention" { binder.add_qsa_attention(stage, entry, args) } else { binder.add(stage, entry, args) }
        };

        use Buffer::{Header, Layer, Null, Output, Packed, Scratch, View, Weight};
        let mut state = Output(Stage::Embed, "wide");
        let mut block = Null;
        let mut injection = Null;
        let mut mixed = Null;
        let hybrid = self
            .plan
            .model
            .hybrid
            .as_ref()
            .expect("a decode program has a hybrid plan");
        let model_level_ple_table = self
            .plan
            .model
            .resolved
            .as_ref()
            .is_some_and(|resolved| resolved.table.has("ple_embedding"));
        for item in &self.stages {
            let stage = item.stage;
            let weight = |name| Weight(stage, name);
            let packed = |name| Packed(stage, name);
            let output = |name| Output(stage, name);
            match stage {
                Stage::Embed => {
                    add(
                        stage,
                        "embed_gather",
                        &[
                            ("table", weight("embed_tokens.weight")),
                            ("token", Header("token")),
                            ("pos", Header("position")),
                            ("history", Scratch("token_history")),
                            ("wide", output("wide")),
                        ],
                    )?;
                }
                Stage::Ple { layer } => {
                    // PLE consumes the wide residual after the preceding MLP combine.
                    let scale = if model_level_ple_table {
                        Buffer::ModelWeight("ple_embedding.ngram_embedding.weight_scale_2")
                    } else {
                        weight("ple_embedding.ngram_embedding.weight_scale_2")
                    };
                    add(
                        stage,
                        "ple_ngram_gather",
                        &[
                            ("rows", Scratch("ple_rows")),
                            ("global_scale", scale),
                            ("embedding", output("embedding")),
                        ],
                    )?;
                    add(
                        stage,
                        "gemv_ple_key_proj",
                        &[
                            ("W", weight("key_proj.weight")),
                            ("x", output("embedding")),
                            ("y", output("key")),
                        ],
                    )?;
                    add(
                        stage,
                        "gemv_ple_value_proj",
                        &[
                            ("W", weight("value_proj.weight")),
                            ("x", output("embedding")),
                            ("y", output("value")),
                        ],
                    )?;
                    add(
                        stage,
                        "ple_conv_norm_apply",
                        &[
                            ("state", state),
                            ("block", block),
                            ("injection", injection),
                            ("key", output("key")),
                            ("value", output("value")),
                            ("query_norm", weight("norm_query.weight")),
                            ("key_norm", weight("norm_key.weight")),
                            ("conv_norm", weight("norm_conv.weight")),
                            ("filter", weight("conv1d.weight")),
                            ("position", Header("position")),
                            ("history", Layer(layer, "ple_conv")),
                            ("out", output("wide")),
                        ],
                    )?;
                    state = output("wide");
                    block = Null;
                    injection = Null;
                }
                Stage::MixAttention { .. } | Stage::MixMoe { .. } | Stage::MixFinal => {
                    let final_mix = stage == Stage::MixFinal;
                    let down = if final_mix {
                        "gemv_hc_down_final"
                    } else {
                        "gemv_hc_down_inject"
                    };
                    let rest = [
                        ("state", state),
                        ("block_output", block),
                        ("injection", injection),
                        ("norm_weight", weight("hc_norm.weight")),
                        ("state_out", output("wide")),
                        ("normalized", output("normalized")),
                        ("y", output("down")),
                    ];
                    let packed_down = self
                        .plan
                        .gemv
                        .iter()
                        .any(|g| g.linear == down.strip_prefix("gemv_").expect("a GEMV entry") && g.bf12);
                    if packed_down {
                        // The loader packs both matrices by thread into these buffers; the final
                        // mixer has no injection matrix.
                        let inject = |name| if final_mix { Null } else { packed(name) };
                        let weights = [
                            ("P_down", packed("input_mix_weight_down.weight.bf12_by_thread")),
                            ("table_down", packed("input_mix_weight_down.weight.bf12_table")),
                            ("escapes_down", packed("input_mix_weight_down.weight.bf12_escapes")),
                            ("P_inject", inject("block_inject_weight.weight.bf12_by_thread")),
                            ("table_inject", inject("block_inject_weight.weight.bf12_table")),
                            ("escapes_inject", inject("block_inject_weight.weight.bf12_escapes")),
                        ];
                        add(stage, down, &[weights.as_slice(), &rest].concat())?;
                    } else {
                        let weights = [
                            ("W_down", weight("input_mix_weight_down.weight")),
                            (
                                "W_inject",
                                if final_mix {
                                    Null
                                } else {
                                    weight("block_inject_weight.weight")
                                },
                            ),
                        ];
                        add(stage, down, &[weights.as_slice(), &rest].concat())?;
                    }
                    mixed = output("mixed");
                    add(
                        stage,
                        "gemv_hc_up",
                        &[
                            ("W_up", weight("input_mix_weight_up.weight")),
                            ("down", output("down")),
                            ("normalized", output("normalized")),
                            ("out", mixed),
                        ],
                    )?;
                    state = output("wide");
                    injection = View(stage, "down", u64::from(hybrid.hc.lowrank) * 2);
                }
                Stage::Gdn { layer } => {
                    ensure!(
                        self.plan.gdn.is_some(),
                        "GDN layer {layer} has no fused decode plan"
                    );
                    add(
                        stage,
                        "gemv_gdn_in_proj",
                        &[
                            ("W", packed("in_proj.weight")),
                            ("S", packed("in_proj.weight_scale")),
                            ("x", mixed),
                            ("y", output("projection")),
                            ("conv_w", weight("conv1d.weight")),
                            ("conv_in", Layer(layer, "gdn_conv")),
                            ("conv_out", Layer(layer, "gdn_conv")),
                        ],
                    )?;
                    add(
                        stage,
                        "gdn_recurrence",
                        &[
                            ("in", output("projection")),
                            ("A_log", weight("A_log")),
                            ("dt_bias", weight("dt_bias")),
                            ("norm_w", weight("norm.weight")),
                            ("state_in", Layer(layer, "gdn_state")),
                            ("state_out", Layer(layer, "gdn_state")),
                            ("y", output("attention")),
                        ],
                    )?;
                    block = output("block");
                    add(
                        stage,
                        "gemv_gdn_out_proj",
                        &[
                            ("W", weight("out_proj.weight")),
                            ("S", weight("out_proj.weight_scale")),
                            ("x", output("attention")),
                            ("y", block),
                        ],
                    )?;
                }
                Stage::Qsa { layer } => {
                    add(
                        stage,
                        "gemv_qsa_in_proj",
                        &[
                            ("W", packed("in_proj.weight")),
                            ("S", packed("in_proj.weight_scale")),
                            ("x", mixed),
                            ("y", output("projection")),
                        ],
                    )?;
                    let model = &self.plan.model;
                    let index_offset = (u64::from(model.q_dim())
                        * (1 + u64::from(hybrid.qsa.output_gate))
                        + 2 * u64::from(model.kv_dim()))
                        * 2;
                    add(
                        stage,
                        "qsa_index_prep",
                        &[
                            ("idx_qk", View(stage, "projection", index_offset)),
                            ("q_w", weight("indexer.q_layernorm.weight")),
                            ("k_w", weight("indexer.k_layernorm.weight")),
                            ("raw_ring", Layer(layer, "qsa_raw_ring")),
                            ("comp", Layer(layer, "qsa_compressed_keys")),
                            ("pos_p", Header("position")),
                            ("q_out", output("index_queries")),
                        ],
                    )?;
                    add(
                        stage,
                        "qsa_index_select",
                        &[
                            ("q", output("index_queries")),
                            ("comp", Layer(layer, "qsa_compressed_keys")),
                            ("pos_p", Header("position")),
                            ("scores", Scratch("qsa_scores")),
                            ("counter", Scratch("qsa_counter")),
                            ("selected", output("selected")),
                        ],
                    )?;
                    let keys = Layer(layer, "qsa_k");
                    let values = Layer(layer, "qsa_v");
                    add(
                        stage,
                        "qsa_qk_norm_rope_kv_append",
                        &[
                            ("projection", output("projection")),
                            ("qw", weight("q_norm.weight")),
                            ("kw", weight("k_norm.weight")),
                            ("position", Header("position")),
                            ("q", output("queries")),
                            ("keys", keys),
                            ("values", values),
                        ],
                    )?;
                    add(
                        stage,
                        "qsa_sparse_attention",
                        &[
                            ("q", output("queries")),
                            ("projection", output("projection")),
                            ("selected", output("selected")),
                            ("position", Header("position")),
                            ("keys", keys),
                            ("values", values),
                            ("out", output("attention")),
                        ],
                    )?;
                    block = output("block");
                    add(
                        stage,
                        "gemv_qsa_o_proj",
                        &[
                            ("W", weight("o_proj.weight")),
                            ("S", weight("o_proj.weight_scale")),
                            ("x", output("attention")),
                            ("y", block),
                        ],
                    )?;
                }
                Stage::Moe { .. } => {
                    let Some(moe) = self.plan.moe_layer.as_ref() else {
                        bail!("Flash Next decode has no MoE layer plan");
                    };
                    ensure!(
                        moe.path == MoePath::MixedFused,
                        "Flash Next runtime binding needs the fused mixed MoE path"
                    );
                    add(
                        stage,
                        "moe_router",
                        &[
                            ("W", weight("gate.weight")),
                            ("x", mixed),
                            ("logits", Scratch("router_logits")),
                            ("counter", Scratch("router_counter")),
                            ("ids", output("expert_ids")),
                            ("weights", output("expert_weights")),
                        ],
                    )?;
                    // A BF16 shared expert has no scales: its F9 kernels take no `Ss` (design D10).
                    let shared_bf16 = self.plan.moe_layer.as_ref().is_some_and(|l| l.shared_bf16);
                    let shared_format = |args: &[(&'static str, Buffer)]| -> Vec<(&'static str, Buffer)> {
                        args.iter().copied().filter(|&(name, _)| !(shared_bf16 && name == "Ss")).collect()
                    };
                    add(
                        stage,
                        "moe_mixed_gate_up",
                        &shared_format(&[
                            ("W", weight("experts.gate_up.weight")),
                            ("SF", weight("experts.gate_up.scale")),
                            ("gscale", weight("experts.weight_scale_2")),
                            ("ids", output("expert_ids")),
                            ("x", mixed),
                            ("Ws", packed("shared_gate_up.weight")),
                            ("Ss", packed("shared_gate_up.weight_scale")),
                            ("g", weight("shared_expert_gate.weight")),
                            ("act", output("expert_activations")),
                            ("sg", output("shared_gate")),
                            ("partial", Scratch("moe_gate_up_partials")),
                            ("count", Scratch("moe_gate_up_counters")),
                        ]),
                    )?;
                    block = output("block");
                    add(
                        stage,
                        "moe_mixed_down",
                        &shared_format(&[
                            ("W", weight("experts.down.weight")),
                            ("SF", weight("experts.down.scale")),
                            ("gscale", weight("experts.weight_scale_2")),
                            ("ids", output("expert_ids")),
                            ("weights", output("expert_weights")),
                            ("act", output("expert_activations")),
                            ("Ws", weight("shared_expert.down_proj.weight")),
                            ("Ss", weight("shared_expert.down_proj.weight_scale")),
                            ("sg", output("shared_gate")),
                            ("out", block),
                            ("partial", Scratch("moe_down_partials")),
                            ("count", Scratch("moe_down_counters")),
                        ]),
                    )?;
                }
                Stage::Head => {
                    let head = if self.plan.model.tie_embeddings {
                        "embed_tokens.weight"
                    } else {
                        "lm_head.weight"
                    };
                    let packed_head = self
                        .plan
                        .gemv
                        .iter()
                        .any(|g| g.linear == "lm_head" && g.bf12);
                    if packed_head {
                        // The loader packs lm_head.weight into these three buffers.
                        add(
                            stage,
                            "gemv_lm_head",
                            &[
                                ("P", packed("lm_head.weight.bf12")),
                                ("table", packed("lm_head.weight.bf12_table")),
                                ("escapes", packed("lm_head.weight.bf12_escapes")),
                                ("x", mixed),
                                ("y", output("logits")),
                            ],
                        )?;
                    } else {
                        add(
                            stage,
                            "gemv_lm_head",
                            &[("W", weight(head)), ("x", mixed), ("y", output("logits"))],
                        )?;
                    }
                    if temperature_sampling {
                        let temperature = Header("temperature");
                        let offset = Header("rng_offset");
                        let pos = Header("position");
                        let start = Header("sample_start");
                        let partials = Scratch("sample_partials");
                        add(
                            stage,
                            "sample_temperature_partials",
                            &[
                                ("logits", output("logits")),
                                ("temperature", temperature),
                                ("seed", Header("seed")),
                                ("rng_offset", offset),
                                ("pos", pos),
                                ("sample_start", start),
                                ("partials", partials),
                            ],
                        )?;
                        add(
                            stage,
                            "sample_temperature_advance",
                            &[
                                ("partials", partials),
                                ("temperature", temperature),
                                ("sample_start", start),
                                ("rng_offset", offset),
                                ("token", Header("token")),
                                ("out", Scratch("output_tokens")),
                                ("pos", pos),
                            ],
                        )?;
                    } else {
                        add(
                            stage,
                            "argmax_advance",
                            &[
                                ("logits", output("logits")),
                                ("token", Header("token")),
                                ("out", Scratch("output_tokens")),
                                ("pos", Header("position")),
                            ],
                        )?;
                    }
                }
                Stage::Mtp { .. } => bail!("the decode step program has no MTP stage; bind_mtp binds them"),
            }
        }

        Ok(binder.bound)
    }
}

/// Kernel lookup and argument checks shared by the decode and MTP bindings.
pub(super) struct Binder<'g> {
    generated: &'g Generated,
    entries: BTreeMap<&'g str, &'g KernelEntry>,
    pub(super) bound: BoundDecode<'g>,
}

impl<'g> Binder<'g> {
    pub(super) fn new(generated: &'g Generated, arch: &str) -> Result<Self> {
        ensure!(generated.arch == arch, "decode manifest targets {}", generated.arch);
        let mut entries = BTreeMap::new();
        for kernel in &generated.kernels {
            ensure!(
                entries.insert(kernel.entry.as_str(), kernel).is_none(),
                "duplicate kernel in decode manifest: {}",
                kernel.entry
            );
        }
        Ok(Self { generated, entries, bound: BoundDecode::default() })
    }

    /// Bind a QSA sparse attention entry. The tensor-core form (SHA-1315) takes its split partials
    /// and arrival counters after the per-head form's arguments.
    pub(super) fn add_qsa_attention(&mut self, stage: Stage, entry: &str, args: &[(&str, Buffer)]) -> Result<()> {
        self.add_qsa_attention_grid(stage, entry, args, |grid| grid)
    }

    /// [`Self::add_qsa_attention`] with the launch grid derived from the manifest's.
    pub(super) fn add_qsa_attention_grid(
        &mut self,
        stage: Stage,
        entry: &str,
        args: &[(&str, Buffer)],
        grid: impl FnOnce([u32; 3]) -> [u32; 3],
    ) -> Result<()> {
        let tc = self.entries.get(entry).is_some_and(|k| k.args == crate::codegen::QSA_TC_ARGS);
        let mut all = args.to_vec();
        if tc {
            all.extend([("partials", Buffer::Scratch("qsa_attn_partials")), ("counter", Buffer::Scratch("qsa_attn_counter"))]);
        }
        self.add_grid(stage, entry, &all, grid)
    }

    /// The manifest entry `entry`, when it is generated.
    pub(super) fn generated(&self, entry: &str) -> Option<&'g KernelEntry> {
        self.entries.get(entry).copied().filter(|k| k.status == "generated")
    }

    /// Bind `entry` at its manifest grid, or record it as missing when it is not generated.
    pub(super) fn add(&mut self, stage: Stage, entry: &str, args: &[(&str, Buffer)]) -> Result<()> {
        self.add_grid(stage, entry, args, |grid| grid)
    }

    /// `add` with the launch grid derived from the manifest's.
    pub(super) fn add_grid(
        &mut self,
        stage: Stage,
        entry: &str,
        args: &[(&str, Buffer)],
        grid: impl FnOnce([u32; 3]) -> [u32; 3],
    ) -> Result<()> {
        let Some(&kernel) = self.entries.get(entry).filter(|k| k.status == "generated") else {
            self.bound.missing.insert(entry.to_string());
            return Ok(());
        };
        ensure!(
            kernel
                .args
                .iter()
                .copied()
                .eq(args.iter().map(|&(name, _)| name)),
            "{entry} manifest argument order does not match the runtime binding"
        );
        self.bound.launches.push(Launch {
            stage,
            kernel,
            args: args.iter().map(|&(_, buffer)| buffer).collect(),
            grid: grid(kernel.grid),
            pdl: self.generated.pdl.iter().any(|name| name == entry),
        });
        Ok(())
    }
}

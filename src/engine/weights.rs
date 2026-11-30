//! Replace individual MXFP8 projections with the row stacks read by the decode kernels.
use super::{binding::Buffer, program::Stage};
use crate::load_plan::{self, LoadPlan, Piece};
use crate::weights::Checkpoint;
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeSet, HashMap};

pub fn assemble(
    ck: &Checkpoint,
    mut load: LoadPlan,
    bindings: impl IntoIterator<Item = Buffer>,
) -> Result<LoadPlan> {
    let packed: BTreeSet<_> = bindings
        .into_iter()
        .filter(|b| matches!(b, Buffer::Packed(..)))
        .collect();
    let mut source: Vec<_> = std::mem::take(&mut load.buffers)
        .into_iter()
        .map(Some)
        .collect();
    let by_name: HashMap<_, _> = source
        .iter()
        .enumerate()
        .map(|(i, b)| (b.as_ref().unwrap().name.clone(), i))
        .collect();
    for binding in packed {
        let Buffer::Packed(stage, name) = binding else {
            unreachable!()
        };
        let (stack, leaf) = name
            .split_once('.')
            .context("packed projection needs a tensor suffix")?;
        let members: &[&str] = match (stage, stack) {
            (Stage::Gdn { .. }, "in_proj") => {
                &["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"]
            }
            (Stage::Qsa { .. }, "in_proj") => {
                &["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]
            }
            (Stage::Moe { .. }, "shared_gate_up") => {
                &["shared_expert.gate_proj", "shared_expert.up_proj"]
            }
            _ => anyhow::bail!("unknown packed projection {stage:?} {name}"),
        };
        let dtype = match leaf {
            "weight" => "F8_E4M3",
            "weight_scale" => "U8",
            _ => anyhow::bail!("unknown packed projection component {name}"),
        };
        let dest = binding
            .checkpoint_name()
            .context("packed projection needs a module")?;
        ensure!(
            !by_name.contains_key(&dest),
            "packed projection conflicts with {dest}"
        );
        let module = dest.strip_suffix(name).expect("binding name is the suffix");
        let mut pieces = Vec::with_capacity(members.len());
        let mut columns = None;
        let mut group = None;
        for member in members {
            let key = format!("{module}{member}.{leaf}");
            let index = *by_name
                .get(&key)
                .with_context(|| format!("missing projection {key} for {dest}"))?;
            let input = source[index]
                .take()
                .with_context(|| format!("projection {key} is already packed"))?;
            let [Piece::Tensor(tensor)] = input.pieces.as_slice() else {
                anyhow::bail!("{key} must be one stored tensor");
            };
            let t = &ck.tensors[tensor];
            ensure!(
                t.shape.len() == 2 && t.dtype == dtype,
                "{key} needs a 2D {dtype} tensor"
            );
            let k = t.shape[1];
            ensure!(
                columns.replace(k).is_none_or(|prev| prev == k),
                "{key} has incompatible row width for {dest}"
            );
            group.get_or_insert(input.group);
            pieces.extend(input.pieces);
        }
        load.buffers.push(load_plan::buffer(
            ck,
            dest,
            group.expect("all stacks have members"),
            pieces,
        ));
    }
    load.buffers.extend(source.into_iter().flatten());
    ensure!(
        load.buffers.iter().map(|b| b.bytes).sum::<u64>() == load.bytes,
        "packed weights changed the load budget"
    );
    Ok(load)
}

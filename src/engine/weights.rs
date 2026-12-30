//! Replace individual MXFP8 projections (BF16 in the MTP layer) with the row stacks read by the
//! decode kernels, and a BF16 matrix bound in the 12-bit form with its packed rows and tables; and
//! add the 4-bit copy of a matrix bound as one beside it.
use super::{binding::Buffer, program::{MtpPart, Stage}};
use crate::bf12::Layout;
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
    // A matrix bound as `<tensor>.bf12` (by lane) or `<tensor>.bf12_by_thread` (by thread), with
    // `.bf12_table` and `.bf12_escapes`, is stored in the 12-bit form: its three buffers take the
    // place of its own, at the sizes its shape fixes, its rows laid out for the kernel bound to it.
    let twelve_bit = |b: &Buffer| -> Result<Option<(String, Option<Layout>)>> {
        let Buffer::Packed(_, name) = b else { return Ok(None) };
        let Some((tensor, layout)) = [
            (".bf12", Some(Layout::ByLane)),
            (".bf12_by_thread", Some(Layout::ByThread)),
            (".bf12_table", None),
            (".bf12_escapes", None),
        ]
        .iter()
        .find_map(|(suffix, layout)| name.strip_suffix(suffix).map(|t| (t, *layout))) else {
            return Ok(None);
        };
        let dest = b.checkpoint_name().context("a 12-bit matrix needs a module")?;
        Ok(Some((dest[..dest.len() - (name.len() - tensor.len())].to_string(), layout)))
    };
    let mut layouts: HashMap<String, Layout> = HashMap::new();
    for b in &packed {
        if let Some((canonical, Some(layout))) = twelve_bit(b)? {
            let prev = *layouts.entry(canonical.clone()).or_insert(layout);
            ensure!(prev == layout, "{canonical} is bound in the 12-bit form both {} and {}", prev.name(), layout.name());
        }
    }
    // A matrix bound as `<tensor>.nvfp4`, `.nvfp4_scale` and `.nvfp4_gscale` gets a 4-bit copy. The
    // copy is lossy, so the matrix's own form (BF16 or 12-bit) stays for the kernels that read it.
    // Its source is looked up before the 12-bit form takes the matrix's buffer.
    let copied = |b: &Buffer| -> Option<String> {
        let name = b.checkpoint_name()?;
        [".nvfp4", ".nvfp4_scale", ".nvfp4_gscale"].iter().find_map(|s| name.strip_suffix(s)).map(String::from)
    };
    for canonical in packed.iter().filter_map(copied).collect::<BTreeSet<_>>() {
        let input = by_name
            .get(&canonical)
            .and_then(|&i| source[i].as_ref())
            .with_context(|| format!("missing matrix {canonical} for its 4-bit copy"))?;
        let [Piece::Tensor(stored)] = input.pieces.as_slice() else {
            anyhow::bail!("{canonical} must be one stored tensor");
        };
        let buffers = load_plan::nvfp4_buffers(ck, &canonical, stored, input.group)?;
        ensure!(
            buffers.iter().all(|b| !by_name.contains_key(&b.name)),
            "the 4-bit copy of {canonical} conflicts with a stored tensor"
        );
        load.bytes += buffers.iter().map(|b| b.bytes).sum::<u64>();
        load.buffers.extend(buffers);
    }
    let mut in_12_bits = BTreeSet::new();
    let mut stacked = BTreeSet::new();
    for binding in &packed {
        let Buffer::Packed(stage, name) = binding else {
            unreachable!()
        };
        let stage = *stage;
        if copied(binding).is_some() {
            continue;
        }
        if let Some((canonical, _)) = twelve_bit(binding)? {
            if !in_12_bits.insert(canonical.clone()) {
                continue;
            }
            let layout = *layouts
                .get(&canonical)
                .with_context(|| format!("{canonical}'s 12-bit tables are bound without its rows"))?;
            let index = *by_name
                .get(&canonical)
                .with_context(|| format!("missing matrix {canonical} for its 12-bit form"))?;
            let input = source[index]
                .take()
                .with_context(|| format!("{canonical} is already packed"))?;
            let [Piece::Tensor(stored)] = input.pieces.as_slice() else {
                anyhow::bail!("{canonical} must be one stored tensor");
            };
            let buffers = load_plan::bf12_buffers(ck, &canonical, stored, input.group, layout)?;
            ensure!(
                buffers.iter().all(|b| !by_name.contains_key(&b.name)),
                "the 12-bit form of {canonical} conflicts with a stored tensor"
            );
            // Like a 4-bit copy's, a change to the load's bytes by amounts the tensor's header fixes.
            load.bytes = load.bytes - input.bytes + buffers.iter().map(|b| b.bytes).sum::<u64>();
            load.buffers.extend(buffers);
            continue;
        }
        let (stack, leaf) = name
            .split_once('.')
            .context("packed projection needs a tensor suffix")?;
        let dest = binding
            .checkpoint_name()
            .context("packed projection needs a module")?;
        // The MTP layer binds the same stack at each of its widths.
        if !stacked.insert(dest.clone()) {
            continue;
        }
        let members: &[&str] = match (stage, stack) {
            (Stage::Gdn { .. }, "in_proj") => {
                &["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"]
            }
            (Stage::Qsa { .. } | Stage::Mtp { part: MtpPart::Qsa, .. }, "in_proj") => {
                &["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]
            }
            (Stage::Moe { .. } | Stage::Mtp { part: MtpPart::Moe, .. }, "shared_gate_up") => {
                &["shared_expert.gate_proj", "shared_expert.up_proj"]
            }
            _ => anyhow::bail!("unknown packed projection {stage:?} {name}"),
        };
        // The target's stacks are MXFP8; the MTP layer's are BF16 (design D9), read by its BF16
        // GEMV and by F9's BF16 shared expert (D10).
        let dtype = match (stage, leaf) {
            (Stage::Mtp { .. }, "weight") => "BF16",
            (_, "weight") => "F8_E4M3",
            (Stage::Mtp { .. }, _) => anyhow::bail!("the MTP layer's BF16 stack {name} has no scales"),
            (_, "weight_scale") => "U8",
            _ => anyhow::bail!("unknown packed projection component {name}"),
        };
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

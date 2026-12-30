//! The MTP layer on the checkpoint's real weights (OpenSpec change `add-mtp-speculative-decoding`,
//! task 4.1): the draft program (`DecodeProgram::bind_mtp_from` at one row) captured in front of the
//! target's decode step, fed the step's token and the target's final-mixer input streams from the
//! replay before, over a forced prompt. Replay `r` runs the MTP layer at position `r - 1` on the
//! streams the target left at `r - 1` and the token at `r`, so its draft is a guess at the token
//! the target picks in the same replay; one replay past the prompt drafts after the target's first
//! token.
//!
//! Each boundary is held to an f64 reference from the GPU's own inputs to it, with the weights read
//! from the checkpoint as stored (BF16, NVFP4 with its two scales), so an error points at one
//! stage:
//! - the widened mixer norms, bit for bit;
//! - the input fusion, from the target's streams and the token;
//! - each mixer (combined streams, down rows, mixed output), from the streams, block output and
//!   injection the GPU gave it;
//! - sparse attention: the stacked projection; at every MTP position the K/V bytes appended
//!   (values exactly the E4M3 encoding of the projection, keys at most one code off) and every
//!   completed compressed index key; at the last position the index query, the selection (as a
//!   set: the prompt is short enough that every group is selected), the rotated query, the gated
//!   attention over the GPU's cache and `o_proj`;
//! - the MoE layer: router logits and top-k (a different expert set passes only at a near-tie of
//!   the cutoff), the routed NVFP4 and shared BF16 gate/up activations, the shared gate, and the
//!   combined down from the GPU's activations, weights and gate;
//! - the head: `lm_head` on the final mixer's output and the argmax of the GPU's logits. When the
//!   plan's drafts score with the 4-bit copy, the reference is the copy the host quantizes.
//!
//! The draft's agreement with the target's own token, over every replay, is reported beside the
//! head row: it is what speculative decoding accepts, and the one number here a mis-wired input
//! (a stale stream, a token one position off) would ruin while every boundary still passed.
use super::{max_err_scaled, mtp_input::{gemma_ref, matvec}, par_map, Row};
use crate::codegen::Generated;
use crate::engine::{binding::Buffer, graph::DecodeGraph, memory::DecodeMemory, mtp::{MtpInputs, MTP_NORMS},
    ple::PleHash, program::{DecodeProgram, MtpPart, Stage}};
use crate::fp4::{dequant, e4m3, e4m3_encode};
use crate::hc::{bf16_round, bf2f, Operands};
use crate::load_plan::{PleMode, PleReader};
use crate::plan::Plan;
use crate::runtime::Engine;
use crate::weights::{Checkpoint, TextTensors};
use crate::qsa;
use anyhow::{ensure, Context, Result};

/// Rows of `lm_head` read from the checkpoint at a time for the reference logits.
const HEAD_CHUNK: usize = 8192;

/// A router logit within this fraction of the largest logit's magnitude of the cutoff ranks level
/// with it: a different expert there is a near-tie the GPU's f32 sum may settle either way.
const ROUTER_TIE: f64 = 1e-3;

/// A draft token other than the reference argmax passes when its reference logit is within this
/// fraction of the top logit (BF16 logits are one part in 256 apart).
const HEAD_TIE: f64 = 1.0 / 128.0;

fn u16s(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn gpu(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| bf2f(x) as f32).collect()
}

fn f64s(v: &[u16]) -> Vec<f64> {
    v.iter().map(|&x| bf2f(x)).collect()
}

/// `g * u * sigmoid(g)` in its stable form, as the F9 checks compute it.
fn silu(g: f64, u: f64) -> f64 {
    let e = (-g.abs()).exp();
    if g >= 0.0 { g * u / (1.0 + e) } else { g * u * e / (1.0 + e) }
}

/// The checkpoint's tensors by canonical name.
struct Tensors<'a> {
    ck: &'a Checkpoint,
    names: TextTensors<'a>,
}

impl Tensors<'_> {
    fn bytes(&self, name: &str, dtype: &str) -> Result<Vec<u8>> {
        let t = *self.names.by_name.get(name).with_context(|| format!("the checkpoint has no {name}"))?;
        ensure!(t.dtype == dtype, "{name} is {}, where the MTP check reads {dtype}", t.dtype);
        let mut buf = Vec::new();
        self.ck.read_into(t, &mut buf)?;
        Ok(buf)
    }

    fn bf16(&self, name: &str) -> Result<Vec<u16>> {
        Ok(u16s(&self.bytes(name, "BF16")?))
    }

    fn scalar(&self, name: &str) -> Result<f64> {
        let v = f32s(&self.bytes(name, "F32")?);
        ensure!(v.len() == 1, "{name} holds {} values, not one", v.len());
        Ok(f64::from(v[0]))
    }

    /// Rows `first..first + rows` of the BF16 matrix `name`, `k` wide.
    fn bf16_rows(&self, name: &str, k: usize, first: usize, rows: usize) -> Result<Vec<u16>> {
        let t = *self.names.by_name.get(name).with_context(|| format!("the checkpoint has no {name}"))?;
        ensure!(t.dtype == "BF16", "{name} is {}, where the MTP check reads BF16", t.dtype);
        let mut buf = vec![0u8; rows * k * 2];
        self.ck.read_range(t, (first * k * 2) as u64, &mut buf)?;
        Ok(u16s(&buf))
    }

    /// One NVFP4 matrix as stored: codes, E4M3 block scales and its global scale.
    fn nvfp4(&self, name: &str) -> Result<Nvfp4> {
        Ok(Nvfp4 {
            codes: self.bytes(&format!("{name}.weight"), "U8")?,
            scales: self.bytes(&format!("{name}.weight_scale"), "F8_E4M3")?,
            global: self.scalar(&format!("{name}.weight_scale_2"))?,
        })
    }

    /// A HyperConnection mixer's weights at `module`, with the injection rows when `inject`.
    fn mixer(&self, module: &str, streams: usize, hidden: usize, lowrank: usize, inject: bool) -> Result<Operands> {
        let norm = self.bf16(&format!("{module}.hc_norm.weight"))?.iter().map(|&v| bf2f(v) as f32).collect();
        Ok(Operands {
            streams, hidden, lowrank,
            inject: if inject { streams } else { 0 },
            w_down: self.bf16(&format!("{module}.input_mix_weight_down.weight"))?,
            w_inject: if inject { self.bf16(&format!("{module}.block_inject_weight.weight"))? } else { vec![] },
            w_up: self.bf16(&format!("{module}.input_mix_weight_up.weight"))?,
            norm,
            state: vec![],
            block: vec![0; hidden],
            injection: vec![0; streams],
        })
    }
}

struct Nvfp4 {
    codes: Vec<u8>,
    scales: Vec<u8>,
    global: f64,
}

impl Nvfp4 {
    /// Row `r` of the `k`-wide matrix times `x`, in f64.
    fn row(&self, k: usize, r: usize, x: &[f64]) -> f64 {
        (0..k).map(|j| dequant(&self.codes, &self.scales, k, r, j) * x[j]).sum::<f64>() * self.global
    }
}

/// What the GPU left in one MTP buffer after the last replay.
fn read(graph: &mut DecodeGraph<'_>, part: MtpPart, name: &'static str) -> Result<Vec<u8>> {
    graph.read(Buffer::Output(Stage::Mtp { part, rows: 1 }, name))
}

fn read_token(graph: &mut DecodeGraph<'_>, buffer: Buffer) -> Result<u32> {
    let b = graph.read(buffer)?;
    Ok(u32::from_le_bytes(b[..4].try_into()?))
}

/// A mixer's combined streams, down rows and mixed output against the reference from the GPU's
/// inputs to it (`ops.state`, `ops.block`, `ops.injection`).
fn mixer_errors(ops: &Operands, combine: bool, eps: f64, wide: &[u16], down: &[u16], mixed: &[u16]) -> (f64, f64, f64) {
    let d = ops.down(combine, eps);
    let rounded: Vec<f64> = d.y.iter().map(|&v| bf16_round(v)).collect();
    let up = ops.up(&rounded, &d.normalized);
    (max_err_scaled(&gpu(wide), &d.state_out), max_err_scaled(&gpu(down), &d.y), max_err_scaled(&gpu(mixed), &up))
}

/// Runs the MTP layer's draft program on `ck`'s weights over `prompt` and checks each boundary
/// (module comment). Loads the whole model.
pub fn mtp_layer(p: &Plan, g: &Generated, e: &Engine, ck: &Checkpoint, prompt: &[u32]) -> Result<Vec<Row>> {
    let m = &p.model;
    let hy = m.hybrid.as_ref().context("the MTP layer check needs a hybrid model")?;
    let mt = p.mtp.as_ref().context("the MTP layer check needs the MTP layer planned (--mtp)")?;
    let qi = p.qsa_indexer.as_ref().context("the MTP layer's indexer is not planned")?;
    let router = mt.moe_router.as_ref().context("the MTP router is not planned")?;
    let n = prompt.len();
    let (ratio, budget) = (qi.compress_ratio as usize, qi.group_budget as usize);
    ensure!(n >= 2, "the MTP layer check needs a prompt of at least two tokens");
    ensure!(n < budget * ratio,
        "a prompt of {n} tokens reaches the indexer's budget of {} positions: the check compares the selection as a set, which holds only while every group is selected",
        budget * ratio);
    ensure!(prompt.iter().all(|&t| t < m.vocab), "a prompt token is past the vocabulary of {}", m.vocab);

    // --- the GPU: the draft in front of the target's step, one replay per prompt token and one past it.
    let program = DecodeProgram::from_resolved_plan(p)?;
    let layer = program.mtp_layer();
    let mut bound = program.bind_mtp_load(g)?;
    let inputs = MtpInputs::new(Buffer::Header("token"), Buffer::Output(Stage::MixFinal, "wide"));
    bound.extend(program.bind_mtp_from(g, 1, Some(inputs))?);
    let covers = |part: MtpPart| -> Vec<String> {
        let mut v: Vec<String> = bound.launches.iter().filter(|l| l.stage == Stage::Mtp { part, rows: 1 }).map(|l| l.kernel.entry.clone()).collect();
        v.dedup();
        v
    };
    let mut covered: Vec<(MtpPart, Vec<String>)> = [MtpPart::Input, MtpPart::MixAttention, MtpPart::Qsa, MtpPart::MixMoe, MtpPart::Moe, MtpPart::MixFinal, MtpPart::Head]
        .into_iter().map(|part| (part, covers(part))).collect();
    let mut covers_of = |part: MtpPart| std::mem::take(&mut covered.iter_mut().find(|(p, _)| *p == part).expect("every part listed").1);
    bound.extend(program.bind(g)?);
    bound.require_complete()?;
    // The plan's context, as `generate` sizes its arena from the context it planned for.
    let capacity = p.budget.ctx;
    ensure!(n < capacity as usize, "a prompt of {n} tokens and one replay past it need more than the planned context of {capacity}");
    let memory = DecodeMemory::prepare(&program, &bound, ck, PleMode::Disk, capacity, 1, None)?;
    let table = &memory.weights().ple_table;
    let hash = PleHash::new(m, ck, table)?;
    let mut reader = PleReader::new(PleReader::MAX_DEPTH)?;
    let (row_count, row_bytes) = table.gather_size(1)?;
    let (mut ple_rows, mut packed) = (Vec::with_capacity(row_count), vec![0u8; usize::try_from(row_bytes)?]);
    let admission = memory.admit()?;
    let stream = e.ctx().new_stream()?;
    let device = memory.allocate(&stream, ck, &admission)?;
    drop(admission);
    // The binder and arena use the same manifest, checkpoint and address layout.
    let mut graph = unsafe { DecodeGraph::capture(e, stream, &bound, &memory, device, true)? };
    let (streams, hidden, lowrank) = (hy.hc.streams as usize, m.hidden as usize, hy.hc.lowrank as usize);
    graph.write_header("position", &0u32.to_le_bytes())?;
    // The first replay's draft reads streams no step has written yet: zeros, which norm to zeros.
    graph.write(Buffer::Output(Stage::MixFinal, "wide"), &vec![0u8; streams * hidden * 2])?;
    let positions = Buffer::Output(Stage::Mtp { part: MtpPart::Input, rows: 1 }, "positions");
    let mut history: Vec<u32> = Vec::with_capacity(n + 1);
    // Per MTP position 0..n: the GPU's projection row. Per replay 1..=n: the draft and the target's token.
    let (mut projections, mut drafts, mut targets) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let mut hidden_last = vec![];
    for r in 0..=n {
        let token = match prompt.get(r) {
            Some(&t) => t,
            None => read_token(&mut graph, Buffer::Header("token"))?,
        };
        history.push(token);
        graph.write_header("token", &token.to_le_bytes())?;
        let mut slot = [0u8; 16];
        slot[..4].copy_from_slice(&u32::try_from(r.saturating_sub(1))?.to_le_bytes());
        graph.write(positions, &slot)?;
        hash.rows(&history, &mut ple_rows)?;
        reader.gather(table, ck, &ple_rows, &mut packed)?;
        graph.write_ple_rows(&packed)?;
        if r == n {
            hidden_last = u16s(&graph.read(Buffer::Output(Stage::MixFinal, "wide"))?);
        }
        // One replay per checked position, from position 0; every token is below the vocabulary.
        unsafe { graph.replay() }?;
        if r >= 1 {
            projections.push(u16s(&read(&mut graph, MtpPart::Qsa, "projection")?));
            drafts.push(read_token(&mut graph, Buffer::Output(Stage::Mtp { part: MtpPart::Head, rows: 1 }, "token"))?);
            targets.push(read_token(&mut graph, Buffer::Header("token"))?);
        }
    }
    let y = history[n];
    let rd16 = |graph: &mut DecodeGraph<'_>, part, name| -> Result<Vec<u16>> { Ok(u16s(&read(graph, part, name)?)) };
    let input_wide = rd16(&mut graph, MtpPart::Input, "wide")?;
    let (att_wide, att_down, att_mixed) = (rd16(&mut graph, MtpPart::MixAttention, "wide")?, rd16(&mut graph, MtpPart::MixAttention, "down")?, rd16(&mut graph, MtpPart::MixAttention, "mixed")?);
    let index_queries = rd16(&mut graph, MtpPart::Qsa, "index_queries")?;
    let selected = i32s(&read(&mut graph, MtpPart::Qsa, "selected")?);
    let (queries, attention, qsa_block) = (rd16(&mut graph, MtpPart::Qsa, "queries")?, rd16(&mut graph, MtpPart::Qsa, "attention")?, rd16(&mut graph, MtpPart::Qsa, "block")?);
    let (moe_wide, moe_down, moe_mixed) = (rd16(&mut graph, MtpPart::MixMoe, "wide")?, rd16(&mut graph, MtpPart::MixMoe, "down")?, rd16(&mut graph, MtpPart::MixMoe, "mixed")?);
    let expert_ids = i32s(&read(&mut graph, MtpPart::Moe, "expert_ids")?);
    let expert_weights = f32s(&read(&mut graph, MtpPart::Moe, "expert_weights")?);
    let activations = rd16(&mut graph, MtpPart::Moe, "expert_activations")?;
    let shared_gate = f32s(&read(&mut graph, MtpPart::Moe, "shared_gate")?)[0];
    let moe_block = rd16(&mut graph, MtpPart::Moe, "block")?;
    let (final_wide, final_down, final_mixed) = (rd16(&mut graph, MtpPart::MixFinal, "wide")?, rd16(&mut graph, MtpPart::MixFinal, "down")?, rd16(&mut graph, MtpPart::MixFinal, "mixed")?);
    let logits = rd16(&mut graph, MtpPart::Head, "logits")?;
    let (keys, values) = (graph.read(Buffer::Layer(layer, "qsa_k"))?, graph.read(Buffer::Layer(layer, "qsa_v"))?);
    let compressed = u16s(&graph.read(Buffer::Layer(layer, "qsa_compressed_keys"))?);
    let mut norms = vec![];
    for (_, name) in MTP_NORMS {
        norms.push(f32s(&graph.read(Buffer::Layer(layer, name))?));
    }
    // The weights' and the arena's memory back to the host before the reference reads the checkpoint.
    drop(graph);
    drop(memory);

    // --- the reference.
    let t = Tensors { ck, names: crate::weights::text_tensors(ck)? };
    let eps = m.rms_eps;
    let pos = n - 1;
    let mut rows = vec![];
    let mut push = |case: String, err: f64, covers: Vec<String>| {
        rows.push(Row { kernel: "mtp_layer".into(), case, err, us: None, gbs: None, covers, skipped: false });
    };

    // The widened norms, bit for bit.
    let modules = ["mtp.layers.0.attn_hyper_connection", "mtp.layers.0.mlp_hyper_connection", "mtp.hyper_connection_mixer"];
    let mut widened_off = 0usize;
    for (module, got) in modules.iter().zip(&norms) {
        let want: Vec<f32> = t.bf16(&format!("{module}.hc_norm.weight"))?.iter().map(|&v| bf2f(v) as f32).collect();
        ensure!(got.len() >= want.len(), "the widened {module} norm holds {} values, not {}", got.len(), want.len());
        widened_off += got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    }
    push(format!("real weights, {n}-token prompt: 3 widened mixer norms, {widened_off} values differ"),
        if widened_off == 0 { 0.0 } else { f64::INFINITY }, vec!["mtp_norm_widen".into()]);

    // The input fusion at the last position, from the target's streams and the token after them.
    let table_name = "embed_tokens.weight";
    let embedding = t.bf16_rows(table_name, hidden, y as usize, 1)?;
    let (emb_n, _) = gemma_ref(&embedding, &t.bf16("mtp.pre_fc_norm_embedding.weight")?, eps);
    let (hid_n, _) = gemma_ref(&hidden_last, &t.bf16("mtp.pre_fc_norm_hidden.weight")?, eps);
    let round = |v: &[f64]| -> Vec<u16> { v.iter().map(|&x| crate::hc::f2bf(x)).collect() };
    let e_ref = matvec(&t.bf16("mtp.fc_embedding.weight")?, &round(&emb_n), hidden, hidden);
    let y_ref = matvec(&t.bf16("mtp.fc_hidden.weight")?, &round(&hid_n), hidden, hidden);
    let wide_ref: Vec<f64> = (0..streams * hidden).map(|i| f64::from(bf16_round(y_ref[i]) as f32 + bf16_round(e_ref[i % hidden]) as f32)).collect();
    let input_err = max_err_scaled(&gpu(&input_wide), &wide_ref);
    push(format!("input fusion at pos {pos} (token {y}): {input_err:.1e}"), input_err, covers_of(MtpPart::Input));

    // The attention mixer, from the input streams (no pending block output).
    let mut attn_ops = t.mixer(modules[0], streams, hidden, lowrank, true)?;
    attn_ops.state = input_wide.clone();
    let (aw, ad, am) = mixer_errors(&attn_ops, false, eps, &att_wide, &att_down, &att_mixed);
    push(format!("attention mixer: streams {aw:.1e}, down {ad:.1e}, mixed {am:.1e}"), aw.max(ad).max(am), covers_of(MtpPart::MixAttention));

    // Sparse attention.
    let (heads, kv, d) = (m.heads as usize, m.kv_heads as usize, m.head_dim as usize);
    let (qh, qd) = (qi.heads as usize, qi.head_dim as usize);
    let attn = "mtp.layers.0.self_attn";
    let mut projection_ref = vec![];
    for name in ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"] {
        let w = t.bf16(&format!("{attn}.{name}.weight"))?;
        projection_ref.extend(matvec(&w, &att_mixed, w.len() / hidden, hidden));
    }
    let last = projections.last().context("no MTP position ran")?;
    ensure!(last.len() == projection_ref.len(), "the GPU's projection row holds {} values, the stacked projections {}", last.len(), projection_ref.len());
    let proj_err = max_err_scaled(&gpu(last), &projection_ref);
    let inv = qsa::inv_freq(m.rope_theta, hy.mrope.rotary_dim(m.head_dim));
    let inv_index = qsa::inv_freq(m.rope_theta, qi.rotary_dim);
    let (q_norm, k_norm) = (t.bf16(&format!("{attn}.q_norm.weight"))?, t.bf16(&format!("{attn}.k_norm.weight"))?);
    let (iq_norm, ik_norm) = (t.bf16(&format!("{attn}.indexer.q_layernorm.weight"))?, t.bf16(&format!("{attn}.indexer.k_layernorm.weight"))?);
    let index_at = (2 * heads + 2 * kv) * d;
    // Every MTP position's K/V bytes from the GPU's own projection row at that position.
    let (mut key_near, mut key_far, mut value_off) = (0usize, 0usize, 0usize);
    for (j, proj) in projections.iter().enumerate() {
        for head in 0..kv {
            let k_ref = qsa::qk_norm_rope(&proj[(2 * heads + head) * d..][..d], &k_norm, eps, j, &inv);
            for c in 0..d {
                let i = (j * kv + head) * d + c;
                let (got, want) = (keys[i], e4m3_encode(bf2f(k_ref[c]) as f32));
                if got != want {
                    let near = (got ^ want) & 0x80 == 0 && got.abs_diff(want) == 1 || e4m3(got) == 0.0 && e4m3(want) == 0.0;
                    if near { key_near += 1 } else { key_far += 1 }
                }
                value_off += (values[i] != e4m3_encode(bf2f(proj[(2 * heads + kv + head) * d + c]) as f32)) as usize;
            }
        }
    }
    // Every completed compressed index key from the GPU's raw keys.
    let groups = n / ratio;
    let mut comp_err = 0f64;
    for gi in 0..groups {
        let raws: Vec<&[u16]> = (gi * ratio..(gi + 1) * ratio).map(|j| &projections[j][index_at + qh * qd..][..qd]).collect();
        let want = qsa::compress(&raws, &ik_norm, eps, gi * ratio, &inv_index);
        comp_err = comp_err.max(max_err_scaled(&gpu(&compressed[gi * qd..(gi + 1) * qd]), &f64s(&want)));
    }
    let iq_ref = qsa::prepare_query(&last[index_at..index_at + qh * qd], qd, &iq_norm, eps, pos, &inv_index);
    let iq_err = max_err_scaled(&gpu(&index_queries[..qh * qd]), &f64s(&iq_ref));
    // The selection from the GPU's index query and compressed keys: every group, then the tail.
    let eligible = qsa::eligible(pos, ratio, qi.max_groups as usize);
    let scores: Vec<f32> = qsa::scores(&index_queries[..qh * qd], &compressed[..eligible * qd], qd).iter().map(|&s| s as f32).collect();
    let sel_ref = qsa::select(&scores, pos, ratio, budget, qi.width as usize);
    let live = |v: &[i32]| -> Vec<i32> { let mut l: Vec<i32> = v.iter().copied().take_while(|&x| x >= 0).collect(); l.sort_unstable(); l };
    let width = qi.width as usize;
    let same_set = live(&selected[..width]) == live(&sel_ref) && selected[..width].iter().skip_while(|&&x| x >= 0).all(|&x| x == -1);
    let same_order = selected[..width] == sel_ref[..];
    let q_ref: Vec<f64> = (0..heads).flat_map(|head| qsa::qk_norm_rope(&last[2 * head * d..][..d], &q_norm, eps, pos, &inv)).map(bf2f).collect();
    let q_err = max_err_scaled(&gpu(&queries), &q_ref);
    let attention_ref = qsa::sparse_attention(&queries, last, &selected[..width], pos, &keys, &values, heads, kv, d);
    let att_err = max_err_scaled(&gpu(&attention), &attention_ref);
    let o_ref = matvec(&t.bf16(&format!("{attn}.o_proj.weight"))?, &attention, hidden, heads * d);
    let o_err = max_err_scaled(&gpu(&qsa_block), &o_ref);
    let exact = key_far == 0 && value_off == 0 && same_set;
    let qsa_err = [proj_err, comp_err, iq_err, q_err, att_err, o_err].into_iter().fold(0f64, f64::max);
    push(format!("sparse attention at pos {pos}: projection {proj_err:.1e}; {n} positions' keys {key_near} one code off, {key_far} further, values {value_off} off; \
        {groups} compressed keys {comp_err:.1e}; index query {iq_err:.1e}; selection {} ({}); query {q_err:.1e}; attention {att_err:.1e}; o_proj {o_err:.1e}",
        if same_set { "same set" } else { "DIFFERENT SET" }, if same_order { "same order" } else { "order differs" }),
        if exact { qsa_err } else { f64::INFINITY }, covers_of(MtpPart::Qsa));

    // The MoE mixer, from the attention mixer's streams, the attention block and its injection.
    let mut moe_ops = t.mixer(modules[1], streams, hidden, lowrank, true)?;
    moe_ops.state = att_wide.clone();
    moe_ops.block = qsa_block.clone();
    moe_ops.injection = att_down[lowrank..lowrank + streams].to_vec();
    let (mw, md, mm) = mixer_errors(&moe_ops, true, eps, &moe_wide, &moe_down, &moe_mixed);
    push(format!("MoE mixer: streams {mw:.1e}, down {md:.1e}, mixed {mm:.1e}"), mw.max(md).max(mm), covers_of(MtpPart::MixMoe));

    // The MoE layer from the mixer's output.
    let mlp = "mtp.layers.0.mlp";
    let (experts, topk) = (router.experts as usize, router.topk as usize);
    let x = f64s(&moe_mixed);
    let router_ref = matvec(&t.bf16(&format!("{mlp}.gate.weight"))?, &moe_mixed, experts, hidden);
    let router_f32: Vec<f32> = router_ref.iter().map(|&l| l as f32).collect();
    let (ids_ref, _) = crate::moe::route(&router_f32, topk, router.renormalize);
    let gpu_ids: Vec<u32> = expert_ids[..topk].iter().map(|&i| u32::try_from(i)).collect::<Result<_, _>>().context("a negative expert id")?;
    ensure!(gpu_ids.iter().all(|&i| (i as usize) < experts), "an expert id past {experts}");
    let (routing, routed_ok) = crate::moe::routing_matches(&router_ref, &ids_ref, &gpu_ids, ROUTER_TIE);
    // The GPU's weights against softmax over the reference logits of the GPU's experts.
    let top = gpu_ids.iter().map(|&i| router_ref[i as usize]).fold(f64::NEG_INFINITY, f64::max);
    let denom: f64 = if router.renormalize { gpu_ids.iter().map(|&i| (router_ref[i as usize] - top).exp()).sum() } else { router_ref.iter().map(|&l| (l - top).exp()).sum() };
    let w_ref: Vec<f64> = gpu_ids.iter().map(|&i| (router_ref[i as usize] - top).exp() / denom).collect();
    let w_err = max_err_scaled(&expert_weights[..topk], &w_ref);
    let lp = mt.moe_layer.as_ref().context("the MTP MoE layer is not planned")?;
    let inter = lp.inter as usize;
    let shared_inter = m.moe.as_ref().map_or(0, |e| e.shared_intermediate as usize);
    ensure!(shared_inter == inter, "the F9 layout holds the shared expert in a slot of {inter}, but it is {shared_inter} wide");
    let routed: Vec<[Nvfp4; 3]> = gpu_ids.iter().map(|&i| -> Result<[Nvfp4; 3]> {
        let ex = format!("{mlp}.experts.{i}");
        Ok([t.nvfp4(&format!("{ex}.gate_proj"))?, t.nvfp4(&format!("{ex}.up_proj"))?, t.nvfp4(&format!("{ex}.down_proj"))?])
    }).collect::<Result<_>>()?;
    let shared = "mlp.shared_expert";
    let (sg_w, su_w, sd_w) = (t.bf16(&format!("mtp.layers.0.{shared}.gate_proj.weight"))?, t.bf16(&format!("mtp.layers.0.{shared}.up_proj.weight"))?,
        t.bf16(&format!("mtp.layers.0.{shared}.down_proj.weight"))?);
    let dot = |w: &[u16], v: &[f64]| -> f64 { w.iter().zip(v).map(|(&a, &b)| bf2f(a) * b).sum() };
    let act_ref = par_map((topk + 1) * inter, |i| {
        let (slot, r) = (i / inter, i % inter);
        if slot < topk {
            let [gate, up, _] = &routed[slot];
            silu(gate.row(hidden, r, &x), up.row(hidden, r, &x))
        } else {
            silu(dot(&sg_w[r * hidden..(r + 1) * hidden], &x), dot(&su_w[r * hidden..(r + 1) * hidden], &x))
        }
    });
    let split = topk * inter;
    let act_gpu = gpu(&activations[..(topk + 1) * inter]);
    let act_err = max_err_scaled(&act_gpu[..split], &act_ref[..split]).max(max_err_scaled(&act_gpu[split..], &act_ref[split..]));
    let gate_ref = crate::moe::sigmoid(dot(&t.bf16(&format!("{mlp}.shared_expert_gate.weight"))?, &x));
    let gate_err = (f64::from(shared_gate) - gate_ref).abs() / gate_ref.abs().max(1e-30);
    // The down projections and the combine from the GPU's activations, weights and shared gate.
    let act = f64s(&activations);
    let block_ref = par_map(hidden, |o| {
        let routed_sum: f64 = (0..topk).map(|s| f64::from(expert_weights[s]) * routed[s][2].row(inter, o, &act[s * inter..(s + 1) * inter])).sum();
        routed_sum + f64::from(shared_gate) * dot(&sd_w[o * inter..(o + 1) * inter], &act[topk * inter..(topk + 1) * inter])
    });
    let block_err = max_err_scaled(&gpu(&moe_block), &block_ref);
    let moe_err = [w_err, act_err, gate_err, block_err].into_iter().fold(0f64, f64::max);
    push(format!("MoE: {routing} (top {topk} of {experts}); weights {w_err:.1e}; gate/up activations {act_err:.1e}; shared gate {gate_err:.1e}; combined down {block_err:.1e}"),
        if routed_ok { moe_err } else { f64::INFINITY }, covers_of(MtpPart::Moe));

    // The final mixer, from the MoE mixer's streams, the MoE block and its injection.
    let mut final_ops = t.mixer(modules[2], streams, hidden, lowrank, false)?;
    final_ops.state = moe_wide.clone();
    final_ops.block = moe_block.clone();
    final_ops.injection = moe_down[lowrank..lowrank + streams].to_vec();
    let (fw, fd, fm) = mixer_errors(&final_ops, true, eps, &final_wide, &final_down[..lowrank], &final_mixed);
    push(format!("final mixer: streams {fw:.1e}, down {fd:.1e}, mixed {fm:.1e}"), fw.max(fd).max(fm), covers_of(MtpPart::MixFinal));

    // The head on the final mixer's output, then the draft against the GPU's own logits.
    let head = if m.tie_embeddings { "embed_tokens.weight" } else { "lm_head.weight" };
    let vocab = m.vocab as usize;
    let mut logits_ref = Vec::with_capacity(vocab);
    let copy = p.draft_head().and_then(|g| g.fp4.as_ref());
    if let Some(fp4) = copy {
        let c = crate::load_plan::quantize_nvfp4(ck, &t.names.by_name[head].name, vocab, hidden)?;
        let ops = crate::fp4::Operands { n: vocab, k: hidden, experts: 1, codes: c.codes, scales: c.scales, gscale: vec![c.gscale] };
        logits_ref = ops.reference(fp4, &[], &f64s(&final_mixed))?;
    } else {
        for first in (0..vocab).step_by(HEAD_CHUNK) {
            let rows_n = HEAD_CHUNK.min(vocab - first);
            logits_ref.extend(matvec(&t.bf16_rows(head, hidden, first, rows_n)?, &final_mixed, rows_n, hidden));
        }
    }
    let logit_err = max_err_scaled(&gpu(&logits[..vocab]), &logits_ref);
    let draft = *drafts.last().context("no draft")? as usize;
    ensure!(draft < vocab, "the draft token {draft} is past the vocabulary");
    let gpu_max = logits[..vocab].iter().map(|&v| bf2f(v)).fold(f64::NEG_INFINITY, f64::max);
    let argmax_ok = bf2f(logits[draft]) == gpu_max;
    let (ref_arg, ref_max) = logits_ref.iter().enumerate().fold((0, f64::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
    let draft_ok = draft == ref_arg || ref_max - logits_ref[draft] <= HEAD_TIE * ref_max.abs();
    let agree = drafts.iter().zip(&targets).filter(|(d, t)| d == t).count();
    // Replay r's draft guesses the token at r + 1: the prompt's, then the target's first token.
    let text_agree = (1..n).filter(|&r| drafts[r - 1] == prompt.get(r + 1).copied().unwrap_or(y)).count();
    push(format!("head{}: logits {logit_err:.1e}; draft {draft} {} reference argmax {ref_arg}, {} of the GPU's logits; \
        the draft is the target's token at {agree} of {} replays and the prompt's next token at {text_agree} of {}",
        if copy.is_some() { " (4-bit copy)" } else { "" },
        if draft == ref_arg { "=" } else if draft_ok { "near-ties" } else { "DIFFERS FROM" }, if argmax_ok { "the max" } else { "NOT THE MAX" }, drafts.len(), n - 1),
        if argmax_ok && draft_ok { logit_err } else { f64::INFINITY }, covers_of(MtpPart::Head));
    Ok(rows)
}

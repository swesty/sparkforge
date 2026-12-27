//! The MTP input fusion check (OpenSpec change `add-mtp-speculative-decoding`, task 3.1): the
//! input norms, `fc_embedding`, the per-stream `fc_hidden` and the add, run as the MTP program runs
//! them over the catch-up's k + 1 rows, against the vLLM formula
//! (`models/qwen4_exp/nvidia/mtp.py`, `_prepare_feedback` without b12x):
//! `fc_hidden(GroupedGemmaRMSNorm(h)) + fc_embedding(GroupedGemmaRMSNorm(embed(token)))`, the
//! embedding projection added to every stream. Each stage is held to an f64 reference computed from
//! the GPU's previous stage, the norms must round once (vLLM's `(x * r * (1 + w)).to(bf16)`, not
//! HF's rounding of `x * r` first), and the add must have the bits of an f32 sum rounded to BF16, as
//! torch's BF16 add has.
use super::{bf2f, cfg, f2bf, kernel, max_err, max_err_scaled, time_us, Ctx};
use anyhow::Result;
use cudarc::driver::PushKernelArg;

/// Embedding rows of the synthetic table: the check reads a token's row, not the whole vocabulary.
const TABLE_ROWS: usize = 64;

/// Per-row scale of the target's streams, so rows of very different magnitude share a launch.
const ROW_SCALES: [f32; 5] = [1.0, 300.0, 0.01, 1.0, 8.0];

/// The f64 Gemma RMSNorm of `x` with zero-centred weights `w` (`x * rsqrt(mean(x^2) + eps) * (1 + w)`),
/// and whether rounding `x * r` to BF16 before the weight would give another BF16 value than
/// rounding once (`Some(once)` where the two differ).
pub(super) fn gemma_ref(x: &[u16], w: &[u16], eps: f64) -> (Vec<f64>, Vec<Option<u16>>) {
    let ss: f64 = x.iter().map(|&v| (bf2f(v) as f64).powi(2)).sum();
    let inv = 1.0 / (ss / x.len() as f64 + eps).sqrt();
    x.iter().zip(w).map(|(&xv, &wv)| {
        let (u, g) = (bf2f(xv) as f64 * inv, 1.0 + bf2f(wv) as f64);
        let once = crate::reference::f64_to_bf16(u * g);
        let twice = crate::reference::f64_to_bf16(bf2f(crate::reference::f64_to_bf16(u)) as f64 * g);
        (u * g, (once != twice).then_some(once))
    }).unzip()
}

/// `W x` in f64 for the BF16 `[n, k]` matrix `w` and each of the `x.len() / k` vectors of `x`.
pub(super) fn matvec(w: &[u16], x: &[u16], n: usize, k: usize) -> Vec<f64> {
    let rows = x.len() / k;
    super::par_map(rows * n, |i| {
        let (v, o) = (i / n, i % n);
        (0..k).map(|c| bf2f(w[o * k + c]) as f64 * bf2f(x[v * k + c]) as f64).sum()
    })
}

impl Ctx<'_> {
    pub(super) fn mtp_input(&mut self) -> Result<()> {
        let Some(mt) = self.p.mtp.clone() else { return Ok(()) };
        let Some((kn, fnorm)) = kernel(self.g, self.e, "mtp_input_norm") else { return Ok(()) };
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let (h, st) = (m.hidden as usize, m.hybrid.as_ref().map_or(1, |hy| hy.hc.streams) as usize);
        let eps = m.rms_eps;
        let rows = (mt.drafts + 1) as usize;
        let table = self.rng.bf16(TABLE_ROWS * h);
        let tokens: Vec<i32> = (0..rows).map(|_| (self.rng.next_u64() % TABLE_ROWS as u64) as i32).collect();
        let mut hidden = Vec::with_capacity(rows * st * h);
        for r in 0..rows {
            hidden.extend(self.rng.bf16_scaled(st * h, ROW_SCALES[r % ROW_SCALES.len()]));
        }
        let (w_emb, w_hid) = (self.rng.bf16_scaled(h, 0.5), self.rng.bf16_scaled(st * h, 0.5));
        let (dt, dtok, dh) = (s.memcpy_stod(&table)?, s.memcpy_stod(&tokens)?, s.memcpy_stod(&hidden)?);
        let (dwe, dwh) = (s.memcpy_stod(&w_emb)?, s.memcpy_stod(&w_hid)?);
        let mut demb = s.alloc_zeros::<u16>(rows * h)?;
        let mut dhid = s.alloc_zeros::<u16>(rows * st * h)?;
        let norm_cfg = |r: usize| cfg([2, r as u32, 1], kn.block, 0);
        unsafe {
            s.launch_builder(fnorm).arg(&dt).arg(&dtok).arg(&dh).arg(&dwe).arg(&dwh).arg(&mut demb).arg(&mut dhid).launch(norm_cfg(rows))?
        };
        let (emb_gpu, hid_gpu) = (s.memcpy_dtov(&demb)?, s.memcpy_dtov(&dhid)?);

        // The norms, each row against its own f64 reference.
        let (mut norm_ref, mut differ, mut agree) = (Vec::with_capacity(rows * (1 + st) * h), 0usize, 0usize);
        let mut norm_gpu = Vec::with_capacity(rows * (1 + st) * h);
        for r in 0..rows {
            let t = tokens[r] as usize;
            for (x, w, got) in [(&table[t * h..(t + 1) * h], &w_emb[..], &emb_gpu[r * h..(r + 1) * h]),
                (&hidden[r * st * h..(r + 1) * st * h], &w_hid[..], &hid_gpu[r * st * h..(r + 1) * st * h])] {
                let (want, split) = gemma_ref(x, w, eps);
                for (once, &g) in split.iter().zip(got) {
                    if let Some(once) = once {
                        differ += 1;
                        agree += (g == *once) as usize;
                    }
                }
                norm_ref.extend(want);
                norm_gpu.extend(got.iter().map(|&v| bf2f(v)));
            }
        }
        let rounds_once = differ >= 16 && agree * 10 >= differ * 9;
        let norm_err = if rounds_once { max_err(&norm_gpu, &norm_ref) } else { f64::INFINITY };
        let norm_us = if self.o.bench {
            Some(time_us(&s, 200, |_| {
                unsafe { s.launch_builder(fnorm).arg(&dt).arg(&dtok).arg(&dh).arg(&dwe).arg(&dwh).arg(&mut demb).arg(&mut dhid).launch(norm_cfg(1))? };
                Ok(())
            })?)
        } else { None };
        // Read and written once each: the token's row, the streams and both weight vectors in, both
        // normalized vectors out.
        let norm_bytes = ((h + st * h) * 3 * 2) as f64;
        self.push("mtp_input_norm", format!("{rows} rows: embedding {h}, streams {st}x{h} as one vector; rounded once {agree}/{differ}"),
            norm_err, norm_us, norm_bytes);

        // fc_embedding at M = 1 on each row, fc_hidden at the streams' width on each row's streams,
        // then the add: the launches the MTP program makes for one round's catch-up.
        let fe_name = "gemv_mtp_fc_embedding".to_string();
        let fh_name = format!("gemv_mtp_fc_hidden_m{st}");
        let (Some((ka, fadd)), Some((kfe, ffe)), Some((kfh, ffh))) =
            (kernel(self.g, self.e, "mtp_input_add"), kernel(self.g, self.e, &fe_name), kernel(self.g, self.e, &fh_name)) else { return Ok(()) };
        let w_fe = self.rng.bf16(h * h);
        let w_fh = self.rng.bf16(h * h);
        let (dfe, dfh) = (s.memcpy_stod(&w_fe)?, s.memcpy_stod(&w_fh)?);
        let mut de = s.alloc_zeros::<u16>(rows * h)?;
        let mut dy = s.alloc_zeros::<u16>(rows * st * h)?;
        let mut dout = s.alloc_zeros::<u16>(rows * st * h)?;
        for r in 0..rows {
            let x = demb.slice(r * h..(r + 1) * h);
            let mut y = de.slice_mut(r * h..(r + 1) * h);
            unsafe { s.launch_builder(ffe).arg(&dfe).arg(&x).arg(&mut y).launch(cfg(kfe.grid, kfe.block, kfe.dyn_smem))? };
            let x = dhid.slice(r * st * h..(r + 1) * st * h);
            let mut y = dy.slice_mut(r * st * h..(r + 1) * st * h);
            unsafe { s.launch_builder(ffh).arg(&dfh).arg(&x).arg(&mut y).launch(cfg(kfh.grid, kfh.block, kfh.dyn_smem))? };
        }
        let add_cfg = |r: usize| cfg([ka.grid[0], r as u32, 1], ka.block, 0);
        unsafe { s.launch_builder(fadd).arg(&dy).arg(&de).arg(&mut dout).launch(add_cfg(rows))? };
        let (e_gpu, y_gpu, out_gpu) = (s.memcpy_dtov(&de)?, s.memcpy_dtov(&dy)?, s.memcpy_dtov(&dout)?);
        // Each projection from the GPU's normalized input, and the add bit for bit from the GPU's
        // projections.
        let e_err = max_err(&e_gpu.iter().map(|&v| bf2f(v)).collect::<Vec<_>>(), &matvec(&w_fe, &emb_gpu, h, h));
        let y_err = max_err(&y_gpu.iter().map(|&v| bf2f(v)).collect::<Vec<_>>(), &matvec(&w_fh, &hid_gpu, h, h));
        let mut add_diff = 0usize;
        for r in 0..rows {
            for i in 0..st * h {
                let want = f2bf(bf2f(y_gpu[r * st * h + i]) + bf2f(e_gpu[r * h + i % h]));
                add_diff += (out_gpu[r * st * h + i] != want) as usize;
            }
        }
        // End to end: the formula from the inputs, each stage rounded to BF16 where vLLM's is.
        let rnd = |v: f64| bf2f(crate::reference::f64_to_bf16(v));
        let mut emb_ref = vec![0u16; rows * h];
        let mut hid_ref = vec![0u16; rows * st * h];
        for r in 0..rows {
            let t = tokens[r] as usize;
            for (i, v) in gemma_ref(&table[t * h..(t + 1) * h], &w_emb, eps).0.into_iter().enumerate() { emb_ref[r * h + i] = crate::reference::f64_to_bf16(v); }
            for (i, v) in gemma_ref(&hidden[r * st * h..(r + 1) * st * h], &w_hid, eps).0.into_iter().enumerate() {
                hid_ref[r * st * h + i] = crate::reference::f64_to_bf16(v);
            }
        }
        let (e_ref, y_ref) = (matvec(&w_fe, &emb_ref, h, h), matvec(&w_fh, &hid_ref, h, h));
        let out_ref: Vec<f64> = (0..rows * st * h).map(|i| (rnd(y_ref[i]) + rnd(e_ref[(i / (st * h)) * h + i % h])) as f64).collect();
        // Against the tensor's scale: a stream where y and e cancel turns a one-ulp difference in
        // either projection into a large relative error (`max_err_scaled`).
        let e2e_err = max_err_scaled(&out_gpu.iter().map(|&v| bf2f(v)).collect::<Vec<_>>(), &out_ref);
        let err = if add_diff == 0 { e_err.max(y_err).max(e2e_err) } else { f64::INFINITY };
        let add_us = if self.o.bench {
            Some(time_us(&s, 200, |_| {
                unsafe { s.launch_builder(fadd).arg(&dy).arg(&de).arg(&mut dout).launch(add_cfg(1))? };
                Ok(())
            })?)
        } else { None };
        self.push_covering("mtp_input_add", &["mtp_input_add", "mtp_input_norm", &fe_name, &fh_name],
            format!("{rows} rows x {st} streams: fc_embedding {e_err:.1e}, fc_hidden {y_err:.1e}, end to end {e2e_err:.1e}; add bits differ in {add_diff}"),
            err, add_us, ((2 * st * h + h) * 2) as f64);
        Ok(())
    }
}

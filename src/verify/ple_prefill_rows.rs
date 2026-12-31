//! The chunk PLE row copy check (SHA-1458): `ple_prefill_rows` copies a prompt chunk's PLE rows from
//! the resident table, and its bytes must be the host's, byte for byte: the host `PleHash` picks each
//! token's rows and the host gather's layout packs them (every token's weight bytes, then every
//! token's scale bytes). As the `ple_ngram_rows` check, the table is synthetic and small (the
//! config's head count, EOS, padding multiple and shard count, head sizes of a few hundred rows),
//! and each row's bytes are a function of its global row, so a wrong row shows as wrong bytes.
//! Launches: the recorded history from position 0, a chunk that starts after earlier chunks and
//! crosses an EOS, one token, and a whole planned chunk from a nonzero position.
use super::{cfg, kernel, time_us, Ctx};
use crate::engine::ple::PleHash;
use crate::load_plan::PleTable;
use anyhow::{Context, Result};
use cudarc::driver::{DevicePtr, PushKernelArg};

/// Positions of the recorded history at its start.
const RECORDED: usize = 48;
/// Where the recorded history holds EOS: two in a row, one two tokens before position 22, and the last token.
const EOS_AT: [usize; 4] = [9, 10, 20, 47];
/// Past the recorded part, one id in this many is EOS.
const EOS_EVERY: u64 = 997;
/// (start, tokens) of the small launches; the whole planned chunk runs from `LONG_START`.
const LAUNCHES: [(usize, usize); 3] = [(0, RECORDED), (17, 9), (30, 1)];
const LONG_START: usize = 7;

/// Byte `b` of global row `g`'s tensor `t`: distinct rows hold different bytes.
fn row_byte(g: u64, t: u64, b: usize) -> u8 {
    let mut x = g.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (t << 56) ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 31;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    (x >> 29) as u8
}

impl Ctx<'_> {
    pub(super) fn ple_prefill_rows(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "ple_prefill_rows") else { return Ok(()) };
        let chunk = self.p.input_prefill.as_ref().context("ple_prefill_rows needs an input prefill plan")?.tokens as usize;
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let ple = &m.hybrid.as_ref().context("ple_prefill_rows needs a hybrid model")?.ple;
        let (heads, hd) = (ple.heads() as usize, ple.head_dim() as usize);
        let (rbw, rbs) = (hd / 2, hd / 16);
        let eos = ple.eos_token.context("ple_prefill_rows needs an EOS")?;
        let (mult, parts) = (u64::from(ple.vocab_multiple.unwrap_or(1)), u64::from(ple.split_parts.context("ple_prefill_rows needs split_ngram_parts")?));

        let sizes = crate::engine::ple::synthetic_head_sizes(heads, mult, parts)?;
        let offsets: Vec<u64> = sizes.iter().scan(0, |acc, &n| { let o = *acc; *acc += n; Some(o) }).collect();
        let padded = sizes.iter().sum::<u64>().div_ceil(mult) * mult;
        anyhow::ensure!(padded % parts == 0, "the synthetic PLE table's {padded} rows do not split into {parts} shards");
        let per_shard = padded / parts;
        let weights: Vec<u8> = (0..padded).flat_map(|g| (0..rbw).map(move |b| row_byte(g, 0, b))).collect();
        let scales: Vec<u8> = (0..padded).flat_map(|g| (0..rbs).map(move |b| row_byte(g, 1, b))).collect();
        let (dw, ds) = (s.memcpy_stod(&weights)?, s.memcpy_stod(&scales)?);
        let (bw, bs) = (dw.device_ptr(&s).0, ds.device_ptr(&s).0);
        let shard_w: Vec<u64> = (0..parts).map(|i| bw + i * per_shard * rbw as u64).collect();
        let shard_s: Vec<u64> = (0..parts).map(|i| bs + i * per_shard * rbs as u64).collect();
        let (dpw, dps) = (s.memcpy_stod(&shard_w)?, s.memcpy_stod(&shard_s)?);
        // Multipliers with the top bit set and clear, so the hash wraps and goes negative.
        let multipliers: Vec<i64> = (0..ple.ngram_size).map(|i| (self.rng.next_u64() | (u64::from(i % 2 == 0) << 63)) as i64).collect();
        let (dm, dsz, doff) = (s.memcpy_stod(&multipliers)?, s.memcpy_stod(&sizes.iter().map(|&v| v as i64).collect::<Vec<_>>())?,
            s.memcpy_stod(&offsets.iter().map(|&v| v as i64).collect::<Vec<_>>())?);

        // The history every launch reads: the recorded part (the vocabulary's ends at 0, 1, 30 and 31,
        // EOS at `EOS_AT`), then random ids with an EOS now and then, through the whole chunk's last position.
        let vocab = m.vocab;
        let len = RECORDED.max(LONG_START + chunk);
        let mut history: Vec<u32> = (0..len).map(|i| {
            let r = self.rng.next_u64();
            if i >= RECORDED && r % EOS_EVERY == 0 { eos } else { (r % u64::from(vocab)) as u32 }
        }).collect();
        for (i, id) in [(0, vocab - 1), (1, 0), (30, vocab - 1), (31, 0)] {
            history[i] = id;
        }
        for &i in &EOS_AT {
            history[i] = eos;
        }
        let dh = s.memcpy_stod(&history.iter().map(|&t| t as i32).collect::<Vec<_>>())?;

        let table = PleTable { rows_per_shard: per_shard as usize, shards: vec![], row_bytes: vec![rbw, rbs], heads: offsets.iter().copied().zip(sizes.iter().copied()).collect() };
        let hash = PleHash::from_parts(ple, vocab, &table, multipliers.clone())?;
        // The host's packed rows of `tokens` tokens from `start`: every token's weights, then every token's scales.
        let expected = |start: usize, tokens: usize| -> Result<Vec<u8>> {
            let mut ids = vec![];
            let mut out = vec![0u8; tokens * heads * (rbw + rbs)];
            let (values, scale_bytes) = out.split_at_mut(tokens * heads * rbw);
            for t in 0..tokens {
                hash.rows(&history[..=start + t], &mut ids)?;
                for (h, &g) in ids.iter().enumerate() {
                    let (g, at) = (g as usize, t * heads + h);
                    values[at * rbw..(at + 1) * rbw].copy_from_slice(&weights[g * rbw..(g + 1) * rbw]);
                    scale_bytes[at * rbs..(at + 1) * rbs].copy_from_slice(&scales[g * rbs..(g + 1) * rbs]);
                }
            }
            Ok(out)
        };
        // Room for the longest launch: the planned chunk, or the recorded history when the plan's chunk is shorter.
        let most = LAUNCHES.iter().map(|&(_, t)| t).chain([chunk]).max().expect("launches");
        let mut dout = s.alloc_zeros::<u8>(most * heads * (rbw + rbs))?;
        let launch = |dout: &mut cudarc::driver::CudaSlice<u8>, start: usize, tokens: usize| -> Result<()> {
            let (start, tokens) = (i32::try_from(start)?, i32::try_from(tokens)?);
            unsafe {
                s.launch_builder(f).arg(&dh).arg(&start).arg(&dm).arg(&dsz).arg(&doff).arg(&dpw).arg(&dps).arg(dout).arg(&tokens)
                    .launch(cfg(k.grid, k.block, 0))?
            };
            Ok(())
        };
        // The tokens of each launch whose copied bytes differ from the host's.
        let mut differ = vec![];
        for (start, tokens) in LAUNCHES.into_iter().chain([(LONG_START, chunk)]) {
            launch(&mut dout, start, tokens)?;
            let got = s.memcpy_dtov(&dout)?;
            let want = expected(start, tokens)?;
            let (gv, gs) = got[..want.len()].split_at(tokens * heads * rbw);
            let (wv, ws) = want.split_at(tokens * heads * rbw);
            let wrong: Vec<usize> = (0..tokens).filter(|&t| {
                gv[t * heads * rbw..(t + 1) * heads * rbw] != wv[t * heads * rbw..(t + 1) * heads * rbw]
                    || gs[t * heads * rbs..(t + 1) * heads * rbs] != ws[t * heads * rbs..(t + 1) * heads * rbs]
            }).map(|t| start + t).collect();
            if !wrong.is_empty() {
                differ.push((start, tokens, wrong.len(), wrong[0]));
            }
        }
        let us = if self.o.bench { Some(time_us(&s, 50, |_| launch(&mut dout, LONG_START, chunk))?) } else { None };
        let err = if differ.is_empty() { 0.0 } else { f64::INFINITY };
        let bytes = (chunk * heads * (rbw + rbs) * 2) as f64;
        self.push("ple_prefill_rows", format!("{len} positions (EOS at {EOS_AT:?} and 1 in {EOS_EVERY} after {RECORDED}), {heads} heads, {parts} shards of {per_shard} rows \
            (synthetic, {:.1} MB: the rows stay in L2, which the real 28.8 GB table's do not); launches (start, tokens) {LAUNCHES:?} and ({LONG_START}, {chunk}); \
            (start, tokens, positions differing from the host, first) {differ:?}", (weights.len() + scales.len()) as f64 / 1e6), err, us, bytes);
        Ok(())
    }
}

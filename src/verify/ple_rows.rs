//! The device PLE hash check (OpenSpec change `add-mtp-speculative-decoding`, task 3.2,
//! gpu-verification "The device PLE hash is checked against the host"): `ple_ngram_rows` over a
//! recorded history holding EOS tokens, histories shorter than the n-gram order and the vocabulary's
//! end ids, against the host `PleHash` and `PleTable::gather` layout, byte for byte. The table is
//! synthetic and small (the config's head count, EOS, padding multiple and shard count, prime-like
//! head sizes of a few hundred rows), and each row's bytes are a function of its global row, so a
//! wrong row shows as wrong bytes.
use super::{cfg, kernel, time_us, Ctx};
use crate::engine::ple::PleHash;
use crate::load_plan::PleTable;
use anyhow::{Context, Result};
use cudarc::driver::{DevicePtr, PushKernelArg};

/// Positions of the recorded history.
const HISTORY: usize = 48;
/// Where the history holds EOS: two in a row, one two tokens before position 22, and the last token.
const EOS_AT: [usize; 4] = [9, 10, 20, 47];
/// The rows of the second launch, from this position: the verify pass's k + 1 rows at a nonzero position.
const OFFSET_LAUNCH: (u32, usize) = (7, 5);

/// Byte `b` of global row `g`'s tensor `t`: distinct rows hold different bytes.
fn row_byte(g: u64, t: u64, b: usize) -> u8 {
    let mut x = g.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (t << 56) ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 31;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    (x >> 29) as u8
}

impl Ctx<'_> {
    pub(super) fn ple_rows(&mut self) -> Result<()> {
        let Some((k, f)) = kernel(self.g, self.e, "ple_ngram_rows") else { return Ok(()) };
        let s = self.e.stream().clone();
        let m = &self.p.model;
        let ple = &m.hybrid.as_ref().context("ple_ngram_rows needs a hybrid model")?.ple;
        let (heads, hd) = (ple.heads() as usize, ple.head_dim() as usize);
        let (rbw, rbs) = (hd / 2, hd / 16);
        let block = heads * (rbw + rbs);
        let eos = ple.eos_token.context("ple_ngram_rows needs an EOS")?;
        let (mult, parts) = (u64::from(ple.vocab_multiple.unwrap_or(1)), u64::from(ple.split_parts.context("ple_ngram_rows needs split_ngram_parts")?));

        // A small table with the config's head count: head sizes of a few hundred rows, each distinct.
        let sizes: Vec<u64> = (0..heads as u64).map(|i| 211 + 37 * i).collect();
        let offsets: Vec<u64> = sizes.iter().scan(0, |acc, &n| { let o = *acc; *acc += n; Some(o) }).collect();
        let total: u64 = sizes.iter().sum();
        let padded = total.div_ceil(mult) * mult;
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

        // The recorded history: the vocabulary's ends at the start (histories of one and two
        // tokens) and in the middle, EOS where `EOS_AT` says, random ids elsewhere.
        let vocab = m.vocab;
        let mut history: Vec<u32> = (0..HISTORY).map(|_| (self.rng.next_u64() % u64::from(vocab)) as u32).collect();
        history[0] = vocab - 1;
        history[1] = 0;
        history[30] = vocab - 1;
        history[31] = 0;
        for &i in &EOS_AT {
            history[i] = eos;
        }
        let dh = s.memcpy_stod(&history.iter().map(|&t| t as i32).collect::<Vec<_>>())?;

        let table = PleTable { rows_per_shard: per_shard as usize, shards: vec![], row_bytes: vec![rbw, rbs], heads: offsets.iter().copied().zip(sizes.iter().copied()).collect() };
        let hash = PleHash::from_parts(ple, vocab, &table, multipliers.clone())?;
        let mut ids = vec![];
        let mut expected = |p: usize| -> Result<Vec<u8>> {
            hash.rows(&history[..=p], &mut ids)?;
            let mut out = vec![0u8; block];
            for (h, &g) in ids.iter().enumerate() {
                out[h * rbw..(h + 1) * rbw].copy_from_slice(&weights[(g * rbw as u64) as usize..((g + 1) * rbw as u64) as usize]);
                out[heads * rbw + h * rbs..heads * rbw + (h + 1) * rbs].copy_from_slice(&scales[(g * rbs as u64) as usize..((g + 1) * rbs as u64) as usize]);
            }
            Ok(out)
        };

        let run = |start: u32, rows: usize| -> Result<Vec<u8>> {
            let dpos = s.memcpy_stod(&[start])?;
            let mut dout = s.alloc_zeros::<u8>(rows * block)?;
            unsafe {
                s.launch_builder(f).arg(&dh).arg(&dpos).arg(&dm).arg(&dsz).arg(&doff).arg(&dpw).arg(&dps).arg(&mut dout)
                    .launch(cfg([1, rows as u32, 1], k.block, 0))?
            };
            Ok(s.memcpy_dtov(&dout)?)
        };
        let every = run(0, HISTORY)?;
        let (start, rows) = OFFSET_LAUNCH;
        let offset = run(start, rows)?;
        let mut differ = vec![];
        for p in 0..HISTORY {
            if every[p * block..(p + 1) * block] != expected(p)?[..] {
                differ.push(p);
            }
        }
        let mut offset_differ = vec![];
        for j in 0..rows {
            if offset[j * block..(j + 1) * block] != expected(start as usize + j)?[..] {
                offset_differ.push(start as usize + j);
            }
        }
        let us = if self.o.bench {
            let dpos = s.memcpy_stod(&[start])?;
            let mut dout = s.alloc_zeros::<u8>(rows * block)?;
            Some(time_us(&s, 200, |_| {
                unsafe {
                    s.launch_builder(f).arg(&dh).arg(&dpos).arg(&dm).arg(&dsz).arg(&doff).arg(&dpw).arg(&dps).arg(&mut dout)
                        .launch(cfg([1, rows as u32, 1], k.block, 0))?
                };
                Ok(())
            })?)
        } else { None };
        let err = if differ.is_empty() && offset_differ.is_empty() { 0.0 } else { f64::INFINITY };
        self.push("ple_ngram_rows", format!("{HISTORY} positions (EOS at {EOS_AT:?}, ids 0 and {} at 0, 1, 30, 31), {heads} heads, {parts} shards of {per_shard} rows; \
            {rows} rows from position {start}: positions differing from the host {differ:?} and {offset_differ:?}", vocab - 1),
            err, us, (rows * block * 2) as f64);
        Ok(())
    }
}

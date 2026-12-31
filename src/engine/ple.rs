//! Flash Next's text-only causal PLE row selection.
use crate::{config::ModelSpec, load_plan::PleTable, weights::Checkpoint};
use anyhow::{ensure, Context, Result};

pub struct PleHash<'a> {
    table: &'a PleTable,
    multipliers: Vec<i64>,
    per_order: usize,
    eos: u32,
}

impl<'a> PleHash<'a> {
    pub fn new(model: &ModelSpec, ck: &Checkpoint, table: &'a PleTable) -> Result<Self> {
        let h = model.hybrid.as_ref().context("PLE needs a hybrid model")?;
        let resolved = model
            .resolved
            .as_ref()
            .context("PLE needs checkpoint module identities")?;
        let paths = crate::inventory::ple_paths(&resolved.table, h)?;
        let name = format!("{}.layer_multipliers", paths.embedding);
        let tensors = crate::weights::text_tensors(ck)?;
        let tensor = tensors
            .by_name
            .get(name.as_str())
            .with_context(|| format!("missing {name}"))?;
        let mut bytes = Vec::new();
        ck.read_into(tensor, &mut bytes)?;
        Self::from_parts(
            &h.ple,
            model.vocab,
            table,
            bytes
                .chunks_exact(8)
                .map(|word| i64::from_le_bytes(word.try_into().unwrap()))
                .collect(),
        )
    }

    /// The checkpoint's `layer_multipliers`, one per n-gram position (the device PLE rows' table).
    pub fn multipliers(&self) -> &[i64] {
        &self.multipliers
    }

    /// The hash of `table`'s heads with the checkpoint's `layer_multipliers` (one per n-gram
    /// position, the current token's first) given directly; `verify` builds one over a synthetic
    /// table to check the device hash.
    pub fn from_parts(
        ple: &crate::config::Ple,
        vocab: u32,
        table: &'a PleTable,
        multipliers: Vec<i64>,
    ) -> Result<Self> {
        let eos = ple
            .eos_token
            .filter(|&id| id < vocab)
            .context("Flash Next PLE needs a valid eos_token_id")?;
        let per_order = ple.heads_per_ngram as usize;
        ensure!(
            multipliers.len() == ple.ngram_size as usize
                && table.heads.len() == ple.heads() as usize,
            "PLE checkpoint n-gram metadata disagrees with the model"
        );
        ensure!(
            table
                .heads
                .iter()
                .all(|&(_, size)| (1..=i64::MAX as u64).contains(&size)),
            "invalid PLE n-gram table size"
        );
        Ok(Self {
            table,
            multipliers,
            per_order,
            eos,
        })
    }

    /// Input includes the current token. History before BOS or after the previous EOS is padded
    /// with EOS. The signed hash wraps at 64 bits and uses a nonnegative remainder.
    pub fn rows(&self, history: &[u32], out: &mut Vec<u64>) -> Result<()> {
        out.clear();
        self.push_rows(history, out)
    }

    /// The rows of the prompt tokens in `chunk`, token-major: what [`Self::rows`] gives for each
    /// token with all of the prompt before it, including tokens of earlier chunks.
    pub fn chunk_rows(&self, prompt: &[u32], chunk: std::ops::Range<usize>, out: &mut Vec<u64>) -> Result<()> {
        ensure!(
            chunk.start < chunk.end && chunk.end <= prompt.len(),
            "chunk {chunk:?} is outside a prompt of {} tokens",
            prompt.len()
        );
        out.clear();
        out.reserve(chunk.len() * self.table.heads.len());
        chunk.into_iter().try_for_each(|i| self.push_rows(&prompt[..=i], out))
    }

    fn push_rows(&self, history: &[u32], out: &mut Vec<u64>) -> Result<()> {
        let (&token, prefix) = history
            .split_last()
            .context("PLE needs the current token")?;
        let mut past = prefix.iter().rev().take_while(|&&id| id != self.eos);
        let mut hash = i64::from(token).wrapping_mul(self.multipliers[0]);
        for (scale, heads) in self.multipliers[1..]
            .iter()
            .zip(self.table.heads.chunks_exact(self.per_order))
        {
            hash ^= i64::from(past.next().copied().unwrap_or(self.eos)).wrapping_mul(*scale);
            out.extend(
                heads
                    .iter()
                    .map(|&(offset, size)| offset + hash.rem_euclid(size as i64) as u64),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_hash_wraps_and_pads_at_the_previous_eos() {
        let table = PleTable {
            rows_per_shard: 60,
            shards: vec![],
            row_bytes: vec![],
            heads: vec![(0, 11), (11, 13), (24, 17), (41, 19)],
        };
        let hash = PleHash {
            table: &table,
            multipliers: vec![i64::MAX, 2, 3],
            per_order: 2,
            eos: 7,
        };
        let mut rows = Vec::new();
        for (history, expected) in [
            (&[2][..], [6, 21, 31, 52]),
            (&[4, 3, 2][..], [3, 16, 29, 48]),
            (&[4, 7, 3, 2][..], [3, 16, 39, 41]),
        ] {
            hash.rows(history, &mut rows).unwrap();
            assert_eq!(rows, expected, "{history:?}");
        }

        // Chunks see the history before them, across a chunk edge and an EOS.
        let prompt = [4, 3, 2, 7, 5, 6, 1, 2];
        let single: Vec<Vec<u64>> = (0..prompt.len()).map(|i| {
            hash.rows(&prompt[..=i], &mut rows).unwrap();
            rows.clone()
        }).collect();
        for chunk in [0..8, 0..1, 0..5, 5..8, 7..8] {
            hash.chunk_rows(&prompt, chunk.clone(), &mut rows).unwrap();
            assert_eq!(rows, single[chunk.clone()].concat(), "{chunk:?}");
        }
        assert_ne!(single[7], { hash.rows(&prompt[7..], &mut rows).unwrap(); rows.clone() });
        for chunk in [3..3, 7..9] {
            assert!(hash.chunk_rows(&prompt, chunk, &mut rows).is_err());
        }
    }
}

/// Head sizes for a synthetic PLE table of `heads` heads, as `verify` builds one: a few hundred rows
/// each and all different, with the last head grown until the table padded to `mult` rows splits
/// into `parts` shards, as a checkpoint's does. Fails when `mult` or `parts` is zero.
pub fn synthetic_head_sizes(heads: usize, mult: u64, parts: u64) -> Result<Vec<u64>> {
    ensure!(heads > 0 && mult > 0 && parts > 0, "a synthetic PLE table needs heads ({heads}), a padding multiple ({mult}) and shards ({parts})");
    let mut sizes: Vec<u64> = (0..heads as u64).map(|i| 211 + 37 * i).collect();
    let padded = |sizes: &[u64]| sizes.iter().sum::<u64>().div_ceil(mult) * mult;
    // The padded total steps by `mult`, so a multiple of `parts` comes within `parts` steps.
    for _ in 0..parts {
        if padded(&sizes).is_multiple_of(parts) {
            return Ok(sizes);
        }
        *sizes.last_mut().expect("heads > 0") += mult;
    }
    anyhow::bail!("no synthetic PLE table of {heads} heads padded to {mult} rows splits into {parts} shards")
}

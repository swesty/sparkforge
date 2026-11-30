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

    fn from_parts(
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
        let (&token, prefix) = history
            .split_last()
            .context("PLE needs the current token")?;
        let mut past = prefix.iter().rev().take_while(|&&id| id != self.eos);
        let mut hash = i64::from(token).wrapping_mul(self.multipliers[0]);
        out.clear();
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
    }
}

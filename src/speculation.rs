//! Whether `generate` speculates (design D5, D6; spec speculative-decoding): `--mtp <k>` drafts k
//! tokens a round with the checkpoint's MTP layer, which needs the PLE table resident. Decided
//! before any weight is read, so a refusal costs nothing.
use crate::config::ModelSpec;
use crate::load_plan::PleMode;
use crate::plan::MAX_MTP_DRAFTS;
use anyhow::{bail, Result};

/// How `generate` decodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decode {
    /// One token per step. `reason` says why speculation was asked for and is off.
    Plain { reason: Option<String> },
    /// `drafts` tokens a round from the MTP layer; `index_share` reuses the first draft's
    /// indexer selection for the rest.
    Mtp { drafts: u32, index_share: bool },
}

/// The PLE mode `generate` runs in: `--ple` when given, else resident with `--mtp` and on disk
/// without. Refuses `--ple resident` without `--mtp`: plain decode gathers its PLE rows from disk.
pub fn ple_mode(mtp: Option<u32>, ple: Option<PleMode>) -> Result<PleMode> {
    Ok(match ple {
        Some(PleMode::Resident) if mtp.is_none() => bail!("--ple resident applies with --mtp: plain decode reads the PLE table from disk"),
        Some(mode) => mode,
        None if mtp.is_some() => PleMode::Resident,
        None => PleMode::Disk,
    })
}

/// The decode `generate` runs for model `m` given `--mtp`, `--mtp-index-share on|off` and the PLE
/// mode. Index sharing is the flag when given, else the checkpoint's
/// `index_share_for_mtp_iteration`, else on: the default vLLM's `Qwen4ExpTextConfig` gives a
/// config that does not set it (design D6). Refuses `--mtp` outside 1..=[`MAX_MTP_DRAFTS`] and on
/// a model with no MTP layer, and `--mtp-index-share` without `--mtp`. With the PLE table on disk,
/// speculation is off and `reason` names it.
pub fn choose(m: &ModelSpec, mtp: Option<u32>, index_share: Option<bool>, ple: PleMode) -> Result<Decode> {
    let Some(k) = mtp else {
        if index_share.is_some() {
            bail!("--mtp-index-share applies with --mtp");
        }
        return Ok(Decode::Plain { reason: None });
    };
    if !(1..=MAX_MTP_DRAFTS).contains(&k) {
        bail!("--mtp {k} is outside 1..{MAX_MTP_DRAFTS}: the drafts per speculative round");
    }
    let Some(h) = m.hybrid.as_ref().filter(|h| h.mtp_layers > 0) else {
        bail!("{} has no MTP layer, so it cannot draft with --mtp", m.arch);
    };
    if ple == PleMode::Disk {
        return Ok(Decode::Plain { reason: Some("speculation is off because the PLE table is on disk (--ple disk): the verify rows' PLE rows are found on the GPU only when it is resident; decoding one token per step".into()) });
    }
    Ok(Decode::Mtp { drafts: k, index_share: index_share.or(h.mtp_index_share).unwrap_or(true) })
}

//! `generate --mtp`'s decision before any weight is read (spec speculative-decoding): each refusal
//! names its reason, disk PLE turns speculation off with a message, and index sharing follows the
//! flag, then the checkpoint, then on (design D6).
use sparkforge::config::ModelSpec;
use sparkforge::load_plan::PleMode::{Disk, Resident};
use sparkforge::speculation::{choose, ple_mode, Decode};

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn spec_of(text: &str) -> ModelSpec {
    ModelSpec::from_json(text, None).unwrap()
}

fn spec(config: &str) -> ModelSpec {
    spec_of(&std::fs::read_to_string(config).unwrap())
}

fn with_share(value: bool) -> ModelSpec {
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(FLASH_NEXT).unwrap()).unwrap();
    v["text_config"]["index_share_for_mtp_iteration"] = value.into();
    spec_of(&v.to_string())
}

#[test]
fn flash_next_shares_indices_by_default_as_vllm_does() {
    // Its config does not set `index_share_for_mtp_iteration`; vLLM's `Qwen4ExpTextConfig`
    // defaults it to true (design D6).
    let m = spec(FLASH_NEXT);
    assert_eq!(m.hybrid.as_ref().unwrap().mtp_index_share, None);
    assert_eq!(choose(&m, Some(4), None, Resident).unwrap(), Decode::Mtp { drafts: 4, index_share: true });
    // The checkpoint's silence is kept as written, so plan.json does not name the key.
    assert!(!serde_json::to_string(&m).unwrap().contains("mtp_index_share"));
}

#[test]
fn the_flag_turns_index_sharing_off_and_on() {
    assert_eq!(choose(&spec(FLASH_NEXT), Some(4), Some(false), Resident).unwrap(), Decode::Mtp { drafts: 4, index_share: false });
    assert_eq!(choose(&spec(FLASH_NEXT), Some(4), Some(true), Resident).unwrap(), Decode::Mtp { drafts: 4, index_share: true });
}

#[test]
fn a_checkpoint_that_sets_index_sharing_decides_unless_the_flag_is_given() {
    let off = with_share(false);
    assert_eq!(off.hybrid.as_ref().unwrap().mtp_index_share, Some(false));
    assert_eq!(choose(&off, Some(2), None, Resident).unwrap(), Decode::Mtp { drafts: 2, index_share: false });
    assert_eq!(choose(&off, Some(2), Some(true), Resident).unwrap(), Decode::Mtp { drafts: 2, index_share: true });
    let on = with_share(true);
    assert_eq!(on.hybrid.as_ref().unwrap().mtp_index_share, Some(true));
    assert_eq!(choose(&on, Some(2), None, Resident).unwrap(), Decode::Mtp { drafts: 2, index_share: true });
    assert_eq!(choose(&on, Some(2), Some(false), Resident).unwrap(), Decode::Mtp { drafts: 2, index_share: false });
}

#[test]
fn drafts_outside_1_to_4_are_refused_naming_the_range() {
    for k in [0, 5] {
        let e = choose(&spec(FLASH_NEXT), Some(k), None, Resident).unwrap_err().to_string();
        assert_eq!(e, format!("--mtp {k} is outside 1..4: the drafts per speculative round"));
    }
}

#[test]
fn a_model_without_an_mtp_layer_is_refused() {
    let e = choose(&spec("configs/llama-3.1-8b.json"), Some(4), None, Resident).unwrap_err().to_string();
    assert!(e.ends_with("has no MTP layer, so it cannot draft with --mtp"), "{e}");
}

#[test]
fn disk_ple_turns_speculation_off_and_says_why() {
    let Decode::Plain { reason: Some(r) } = choose(&spec(FLASH_NEXT), Some(4), None, Disk).unwrap() else { panic!("expected plain decode") };
    assert!(r.starts_with("speculation is off because the PLE table is on disk"), "{r}");
}

#[test]
fn without_mtp_decode_is_plain_and_index_sharing_is_refused() {
    assert_eq!(choose(&spec(FLASH_NEXT), None, None, Disk).unwrap(), Decode::Plain { reason: None });
    assert_eq!(choose(&spec(FLASH_NEXT), None, Some(false), Disk).unwrap_err().to_string(), "--mtp-index-share applies with --mtp");
}

#[test]
fn the_ple_mode_defaults_to_resident_with_mtp_and_disk_without() {
    assert_eq!(ple_mode(Some(4), None).unwrap(), Resident);
    assert_eq!(ple_mode(None, None).unwrap(), Disk);
    assert_eq!(ple_mode(Some(4), Some(Disk)).unwrap(), Disk);
    assert_eq!(ple_mode(None, Some(Resident)).unwrap_err().to_string(), "--ple resident applies with --mtp: plain decode reads the PLE table from disk");
}

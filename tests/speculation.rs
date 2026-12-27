//! `generate --mtp`'s decision before any weight is read (spec speculative-decoding): each refusal
//! names its reason, disk PLE turns speculation off with a message, and index sharing follows the
//! checkpoint or the flag.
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

#[test]
fn flash_next_with_four_drafts_speculates_without_index_sharing() {
    assert_eq!(choose(&spec(FLASH_NEXT), Some(4), false, Resident).unwrap(), Decode::Mtp { drafts: 4, index_share: false });
}

#[test]
fn the_flag_turns_index_sharing_on() {
    assert_eq!(choose(&spec(FLASH_NEXT), Some(4), true, Resident).unwrap(), Decode::Mtp { drafts: 4, index_share: true });
}

#[test]
fn a_checkpoint_that_sets_index_sharing_turns_it_on() {
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(FLASH_NEXT).unwrap()).unwrap();
    v["text_config"]["index_share_for_mtp_iteration"] = true.into();
    let m = spec_of(&v.to_string());
    assert!(m.hybrid.as_ref().unwrap().mtp_index_share);
    assert_eq!(choose(&m, Some(2), false, Resident).unwrap(), Decode::Mtp { drafts: 2, index_share: true });
    // Without it the field is false and plan.json does not name it.
    let plain = spec(FLASH_NEXT);
    assert!(!plain.hybrid.as_ref().unwrap().mtp_index_share);
    assert!(!serde_json::to_string(&plain).unwrap().contains("mtp_index_share"));
}

#[test]
fn drafts_outside_1_to_4_are_refused_naming_the_range() {
    for k in [0, 5] {
        let e = choose(&spec(FLASH_NEXT), Some(k), false, Resident).unwrap_err().to_string();
        assert_eq!(e, format!("--mtp {k} is outside 1..4: the drafts per speculative round"));
    }
}

#[test]
fn a_model_without_an_mtp_layer_is_refused() {
    let e = choose(&spec("configs/llama-3.1-8b.json"), Some(4), false, Resident).unwrap_err().to_string();
    assert!(e.ends_with("has no MTP layer, so it cannot draft with --mtp"), "{e}");
}

#[test]
fn disk_ple_turns_speculation_off_and_says_why() {
    let Decode::Plain { reason: Some(r) } = choose(&spec(FLASH_NEXT), Some(4), false, Disk).unwrap() else { panic!("expected plain decode") };
    assert!(r.starts_with("speculation is off because the PLE table is on disk"), "{r}");
}

#[test]
fn without_mtp_decode_is_plain_and_index_sharing_is_refused() {
    assert_eq!(choose(&spec(FLASH_NEXT), None, false, Disk).unwrap(), Decode::Plain { reason: None });
    assert_eq!(choose(&spec(FLASH_NEXT), None, true, Disk).unwrap_err().to_string(), "--mtp-index-share applies with --mtp");
}

#[test]
fn the_ple_mode_defaults_to_resident_with_mtp_and_disk_without() {
    assert_eq!(ple_mode(Some(4), None).unwrap(), Resident);
    assert_eq!(ple_mode(None, None).unwrap(), Disk);
    assert_eq!(ple_mode(Some(4), Some(Disk)).unwrap(), Disk);
    assert_eq!(ple_mode(None, Some(Resident)).unwrap_err().to_string(), "--ple resident applies with --mtp: plain decode reads the PLE table from disk");
}

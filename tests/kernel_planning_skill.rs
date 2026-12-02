//! The GB10 kernel-planning skill (`.agents/skills/gb10-kernel-planning/SKILL.md`) sends sessions to pages of the
//! knowledge pack by path. These checks keep the two in step: the `.claude/skills` link resolves to the skill's own
//! directory, every `knowledge/...` path the skill names exists, and every playbook in `knowledge/playbooks/` is in
//! the skill's kernel-class table, so a new playbook can't be missed by sessions that plan kernel work.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const SKILL_DIR: &str = ".agents/skills/gb10-kernel-planning";
const SKILL_LINK: &str = ".claude/skills/gb10-kernel-planning";
const PLAYBOOKS: &str = "knowledge/playbooks";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn skill_text() -> String {
    let path = root().join(SKILL_DIR).join("SKILL.md");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Every `knowledge/<...>.md` path written in backticks in `text`.
fn pack_paths(text: &str) -> BTreeSet<String> {
    text.split('`')
        .skip(1)
        .step_by(2)
        .filter(|s| s.starts_with("knowledge/") && s.ends_with(".md"))
        .map(str::to_owned)
        .collect()
}

/// Playbook paths (`knowledge/playbooks/<name>.md`) that exist on disk but `named` does not contain.
fn missing_playbooks(dir: &Path, named: &BTreeSet<String>) -> Vec<String> {
    let mut missing: Vec<String> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.expect("read_dir entry").file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".md"))
        .map(|n| format!("{PLAYBOOKS}/{n}"))
        .filter(|p| !named.contains(p))
        .collect();
    missing.sort();
    missing
}

#[test]
fn the_claude_link_resolves_to_the_skill_directory() {
    let link = root().join(SKILL_LINK);
    let meta = std::fs::symlink_metadata(&link).unwrap_or_else(|e| panic!("{SKILL_LINK}: {e}"));
    assert!(meta.file_type().is_symlink(), "{SKILL_LINK} must be a link into .agents/skills, like the OpenSpec skills");
    let got = link.canonicalize().unwrap_or_else(|e| panic!("{SKILL_LINK} is dangling: {e}"));
    let want = root().join(SKILL_DIR).canonicalize().unwrap_or_else(|e| panic!("{SKILL_DIR}: {e}"));
    assert_eq!(got, want, "{SKILL_LINK} resolves to the wrong directory");
}

#[test]
fn the_skill_names_itself_in_its_front_matter() {
    let text = skill_text();
    let front = text.strip_prefix("---\n").and_then(|t| t.split_once("\n---\n")).map(|(f, _)| f);
    let front = front.expect("SKILL.md must open with a --- front-matter block");
    assert!(front.lines().any(|l| l == "name: gb10-kernel-planning"), "front matter must say name: gb10-kernel-planning");
    assert!(front.lines().any(|l| l.starts_with("description: ")), "front matter needs a description");
}

#[test]
fn every_pack_page_the_skill_names_exists() {
    let missing: Vec<String> = pack_paths(&skill_text()).into_iter().filter(|p| !root().join(p).is_file()).collect();
    assert!(missing.is_empty(), "SKILL.md names pack pages that don't exist:\n{}", missing.join("\n"));
}

#[test]
fn every_playbook_is_in_the_skill() {
    let missing = missing_playbooks(&root().join(PLAYBOOKS), &pack_paths(&skill_text()));
    assert!(missing.is_empty(), "playbooks missing from SKILL.md's kernel-class table:\n{}", missing.join("\n"));
}

#[test]
fn pack_paths_reads_only_backticked_markdown_paths_under_knowledge() {
    let text = "see `knowledge/gb10.md` and `knowledge/playbooks/x.md`, not knowledge/bare.md, `docs/kernels.md` \
                or `knowledge/dir/`";
    let got: Vec<String> = pack_paths(text).into_iter().collect();
    assert_eq!(got, ["knowledge/gb10.md", "knowledge/playbooks/x.md"]);
}

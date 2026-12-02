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

/// The pack paths in the playbook column (the last cell) of the "## Step 0" table's body rows: the routing from kernel
/// names to playbooks. Mentions elsewhere in the skill don't count, so moving a path out of the table into prose fails.
fn step0_playbooks(text: &str) -> BTreeSet<String> {
    let section = text
        .split_once("\n## Step 0")
        .map(|(_, rest)| rest.split_once("\n## ").map_or(rest, |(s, _)| s))
        .expect("SKILL.md must have a \"## Step 0\" section");
    section
        .lines()
        .filter(|l| l.starts_with('|'))
        .skip(2) // header and separator
        .filter_map(|row| row.trim().trim_end_matches('|').rsplit('|').next())
        .flat_map(pack_paths)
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
fn every_playbook_is_in_the_step0_table() {
    let missing = missing_playbooks(&root().join(PLAYBOOKS), &step0_playbooks(&skill_text()));
    assert!(missing.is_empty(), "playbooks missing from SKILL.md's Step 0 kernel-class table:\n{}", missing.join("\n"));
}

#[test]
fn a_playbook_mentioned_only_in_prose_is_not_routed() {
    let text = "# Skill\n\n## Step 0: find the kernel class\n\n| kernels | playbook |\n|---|---|\n\
                | `gemv_*` | `knowledge/playbooks/gemv-m1.md` |\n\
                | `moe_*` (see `knowledge/playbooks/sampler.md`) | `knowledge/playbooks/moe-grouped-gemv.md` |\n\n\
                Also read `knowledge/playbooks/sampler.md`.\n\n## Step 1\n\n| a | `knowledge/playbooks/sampler.md` |\n";
    let got: Vec<String> = step0_playbooks(text).into_iter().collect();
    assert_eq!(got, ["knowledge/playbooks/gemv-m1.md", "knowledge/playbooks/moe-grouped-gemv.md"]);
}

#[test]
fn pack_paths_reads_only_backticked_markdown_paths_under_knowledge() {
    let text = "see `knowledge/gb10.md` and `knowledge/playbooks/x.md`, not knowledge/bare.md, `docs/kernels.md` \
                or `knowledge/dir/`";
    let got: Vec<String> = pack_paths(text).into_iter().collect();
    assert_eq!(got, ["knowledge/gb10.md", "knowledge/playbooks/x.md"]);
}

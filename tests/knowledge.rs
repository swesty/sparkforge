//! Knowledge pack checks (spec `model-onboarding`, "Agents get a read-only knowledge pack"): every file in
//! `knowledge/` carries its author and the repository's license, and the GB10 page's planner-values table agrees
//! with `src/target.rs`.

use std::path::{Path, PathBuf};

use serde_json::Value;
use sparkforge::target::{Target, GB10};

const PACK: &str = "knowledge";
const GB10_PAGE: &str = "knowledge/gb10.md";
/// The header must sit in a file's first lines.
const HEADER_LINES: usize = 10;
const LICENSE_LINE: &str = "SPDX-License-Identifier: Apache-2.0";
/// The section of the GB10 page that is checked, row by row, against `target.rs`.
const PLANNER_SECTION: &str = "## Planner values";
/// `target.rs` fields the spec requires the page to state: SM count, shared memory per block, L2 and bandwidth.
const REQUIRED: [&str; 5] = ["sm_count", "smem_per_block_optin", "l2_bytes", "dram_bw_nominal_gbs", "dram_bw_effective_gbs"];

/// Every regular file under `dir`, sorted, so failures list in a stable order.
fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display())) {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// What is wrong with `text`'s author and license header, if anything.
fn header_problem(text: &str) -> Option<&'static str> {
    let head: Vec<&str> = text.lines().take(HEADER_LINES).map(str::trim).collect();
    let license = head.iter().any(|l| *l == LICENSE_LINE);
    let author = head.iter().any(|l| l.strip_prefix("Author:").is_some_and(|a| !a.trim().is_empty()));
    match (author, license) {
        (true, true) => None,
        (true, false) => Some("no `SPDX-License-Identifier: Apache-2.0` line in its first 10 lines"),
        (false, true) => Some("no non-empty `Author:` line in its first 10 lines"),
        (false, false) => Some("no author and license header in its first 10 lines"),
    }
}

/// One message per file (path, contents) without a valid header; `None` contents is a file that isn't UTF-8.
fn header_failures(files: &[(PathBuf, Option<String>)]) -> Vec<String> {
    files
        .iter()
        .filter_map(|(p, text)| match text {
            None => Some(format!("{}: not UTF-8 text, so it can't carry the header", p.display())),
            Some(t) => header_problem(t).map(|why| format!("{}: {why}", p.display())),
        })
        .collect()
}

/// The first number in `cell`, with thousands separators removed: "25,165,824 B (24 MiB)" is 25165824.
fn first_number(cell: &str) -> Option<f64> {
    let start = cell.find(|c: char| c.is_ascii_digit())?;
    let num: String = cell[start..].chars().take_while(|c| c.is_ascii_digit() || *c == ',' || *c == '.').filter(|c| *c != ',').collect();
    num.trim_end_matches('.').parse().ok()
}

/// The (field, value cell) rows of the page's planner-values table: rows under `PLANNER_SECTION`, up to the next
/// `## ` heading, whose first cell is one backticked identifier.
fn planner_rows(page: &str) -> Vec<(String, String)> {
    let mut rows = Vec::new();
    let mut inside = false;
    for line in page.lines() {
        if line.starts_with("## ") {
            inside = line.trim() == PLANNER_SECTION;
            continue;
        }
        if !inside || !line.trim_start().starts_with('|') {
            continue;
        }
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        let (Some(first), Some(value)) = (cells.get(1), cells.get(2)) else { continue };
        let field = first.strip_prefix('`').and_then(|f| f.strip_suffix('`'));
        if let Some(f) = field.filter(|f| !f.is_empty() && f.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')) {
            rows.push((f.to_string(), value.to_string()));
        }
    }
    rows
}

/// One message per disagreement between the GB10 page's planner-values table and `target`.
fn gb10_failures(page: &str, target: &Target) -> Vec<String> {
    let fields = serde_json::to_value(target).unwrap();
    let rows = planner_rows(page);
    let mut out = Vec::new();
    if rows.is_empty() {
        out.push(format!("{GB10_PAGE}: no `{PLANNER_SECTION}` table with backticked target.rs fields"));
    }
    for (field, cell) in &rows {
        let Some(expected) = fields.get(field) else {
            out.push(format!("{GB10_PAGE}: `{field}` is not a field of target.rs's Target"));
            continue;
        };
        let Value::Number(n) = expected else {
            out.push(format!("{GB10_PAGE}: `{field}` is not a numeric field of target.rs's Target"));
            continue;
        };
        let expected = n.as_f64().unwrap();
        match first_number(cell) {
            None => out.push(format!("{GB10_PAGE}: `{field}` has no number in \"{cell}\"; target.rs has {expected}")),
            Some(v) if v != expected => out.push(format!("{GB10_PAGE}: `{field}` is {v} on the page but {expected} in src/target.rs")),
            Some(_) => {}
        }
    }
    for f in REQUIRED {
        if !rows.iter().any(|(r, _)| r == f) {
            out.push(format!("{GB10_PAGE}: no row for `{f}`, which the spec requires the page to state"));
        }
    }
    out
}

#[test]
fn every_pack_file_has_an_author_and_license_header() {
    let files: Vec<(PathBuf, Option<String>)> =
        files_under(Path::new(PACK)).into_iter().map(|p| { let t = std::fs::read_to_string(&p).ok(); (p, t) }).collect();
    assert!(files.iter().any(|(p, _)| p == Path::new(GB10_PAGE)), "{GB10_PAGE} is missing from the pack");
    let failures = header_failures(&files);
    assert!(failures.is_empty(), "knowledge pack files without a valid header:\n{}", failures.join("\n"));
}

#[test]
fn the_gb10_page_agrees_with_target_rs() {
    let page = std::fs::read_to_string(GB10_PAGE).unwrap();
    let failures = gb10_failures(&page, &GB10);
    assert!(failures.is_empty(), "the GB10 page disagrees with src/target.rs:\n{}", failures.join("\n"));
}

const GOOD_HEADER: &str = "<!--\nSPDX-License-Identifier: Apache-2.0\nAuthor: someone\n-->\n\n# Page\n";

#[test]
fn a_file_without_a_header_fails_naming_the_file() {
    let files = vec![
        (PathBuf::from("knowledge/ok.md"), Some(GOOD_HEADER.to_string())),
        (PathBuf::from("knowledge/playbooks/bare.md"), Some("# Page\n\nNo header.\n".to_string())),
        (PathBuf::from("knowledge/no-author.md"), Some("<!--\nSPDX-License-Identifier: Apache-2.0\nAuthor:\n-->\n".to_string())),
        (PathBuf::from("knowledge/no-license.md"), Some("<!--\nAuthor: someone\n-->\n".to_string())),
        (PathBuf::from("knowledge/late.md"), Some(format!("{}{GOOD_HEADER}", "\n".repeat(HEADER_LINES)))),
        (PathBuf::from("knowledge/blob.bin"), None),
    ];
    let f = header_failures(&files);
    assert_eq!(f.len(), 5, "{f:#?}");
    assert!(f[0].starts_with("knowledge/playbooks/bare.md: no author and license header"), "{f:#?}");
    assert!(f[1].starts_with("knowledge/no-author.md: no non-empty `Author:`"), "{f:#?}");
    assert!(f[2].starts_with("knowledge/no-license.md: no `SPDX-License-Identifier"), "{f:#?}");
    assert!(f[3].starts_with("knowledge/late.md: no author and license header"), "{f:#?}");
    assert!(f[4].starts_with("knowledge/blob.bin: not UTF-8"), "{f:#?}");
}

/// The real GB10 page with one table row's value replaced.
fn page_with(field: &str, new_value: &str) -> String {
    let page = std::fs::read_to_string(GB10_PAGE).unwrap();
    let mut done = false;
    let out: Vec<String> = page
        .lines()
        .map(|l| {
            let cells: Vec<&str> = l.split('|').collect();
            if !done && cells.len() > 3 && cells[1].trim() == format!("`{field}`") {
                done = true;
                let mut c: Vec<String> = cells.iter().map(|s| s.to_string()).collect();
                c[2] = format!(" {new_value} ");
                c.join("|")
            } else {
                l.to_string()
            }
        })
        .collect();
    assert!(done, "no `{field}` row in {GB10_PAGE}");
    out.join("\n")
}

#[test]
fn an_edited_sm_count_fails_naming_the_value() {
    let f = gb10_failures(&page_with("sm_count", "47"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `sm_count` is 47 on the page but 48 in src/target.rs")]);
}

#[test]
fn edited_shared_memory_l2_and_bandwidth_fail_naming_each_value() {
    let f = gb10_failures(&page_with("smem_per_block_optin", "131,072 B"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `smem_per_block_optin` is 131072 on the page but 101376 in src/target.rs")]);
    let f = gb10_failures(&page_with("l2_bytes", "16,777,216 B (16 MiB)"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `l2_bytes` is 16777216 on the page but 25165824 in src/target.rs")]);
    let f = gb10_failures(&page_with("dram_bw_effective_gbs", "245 GB/s"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `dram_bw_effective_gbs` is 245 on the page but 235 in src/target.rs")]);
    // The target side too: a target.rs edit the page doesn't follow fails the same way.
    let changed = Target { dram_bw_nominal_gbs: 300.0, ..GB10 };
    let f = gb10_failures(&std::fs::read_to_string(GB10_PAGE).unwrap(), &changed);
    assert_eq!(f, [format!("{GB10_PAGE}: `dram_bw_nominal_gbs` is 273 on the page but 300 in src/target.rs")]);
}

#[test]
fn a_missing_required_row_or_an_unknown_field_fails() {
    let page = "## Planner values\n\n| field | value |\n|---|---|\n| `sm_count` | 48 |\n| `sm_cout` | 48 |\n\n## Other\n\n| `l2_bytes` | 1 |\n";
    let f = gb10_failures(page, &GB10);
    assert_eq!(f[0], format!("{GB10_PAGE}: `sm_cout` is not a field of target.rs's Target"));
    // The `l2_bytes` row under another heading is not part of the checked table, so it is reported missing.
    for r in ["smem_per_block_optin", "l2_bytes", "dram_bw_nominal_gbs", "dram_bw_effective_gbs"] {
        assert!(f.iter().any(|m| m.contains(&format!("no row for `{r}`"))), "{r}: {f:#?}");
    }
    assert_eq!(f.len(), 5, "{f:#?}");
}

#[test]
fn numbers_are_read_with_thousands_separators() {
    assert_eq!(first_number("25,165,824 B (24 MiB)"), Some(25_165_824.0));
    assert_eq!(first_number("273 GB/s"), Some(273.0));
    assert_eq!(first_number("1,536."), Some(1536.0));
    assert_eq!(first_number("2.53 GHz"), Some(2.53));
    assert_eq!(first_number("none"), None);
}

//! Knowledge pack checks (spec `model-onboarding`, "Agents get a read-only knowledge pack"): every file in
//! `knowledge/` is a Markdown page that opens with its author and the repository's license, and the GB10 page's
//! planner-values table agrees with `src/target.rs`, value and unit.

use std::path::{Path, PathBuf};

use serde_json::Value;
use sparkforge::target::{Target, GB10};

const PACK: &str = "knowledge";
const GB10_PAGE: &str = "knowledge/gb10.md";
const LICENSE_LINE: &str = "SPDX-License-Identifier: Apache-2.0";
/// The section of the GB10 page that is checked, row by row, against `target.rs`.
const PLANNER_SECTION: &str = "## Planner values";
/// `target.rs` fields the spec requires the page to state: SM count, shared memory per block, L2 and bandwidth.
const REQUIRED: [&str; 5] = ["sm_count", "smem_per_block_optin", "l2_bytes", "dram_bw_nominal_gbs", "dram_bw_effective_gbs"];

/// The unit each numeric `target.rs` field must carry on the page ("" is a bare count).
fn expected_unit(field: &str) -> Option<&'static str> {
    Some(match field {
        "sm_count" | "warp_size" | "max_threads_per_block" | "max_threads_per_sm" | "regs_per_sm" => "",
        "smem_per_block_optin" | "smem_per_sm" | "l2_bytes" => "B",
        "dram_bw_nominal_gbs" | "dram_bw_effective_gbs" => "GB/s",
        "usable_mem_gib" => "GiB",
        _ => return None,
    })
}

/// A pack entry: its path, and its contents if it is a regular UTF-8 file (`Err` names what else it is).
type Entry = (PathBuf, Result<String, &'static str>);

/// Every entry under `dir`, sorted, without following symbolic links: a link or other non-regular entry is reported,
/// not read, so nothing outside the pack can satisfy a check. `Err` when `dir` itself is not a real directory (a
/// symbolic link to a pack elsewhere, say).
fn entries_under(dir: &Path) -> Result<Vec<Entry>, String> {
    match std::fs::symlink_metadata(dir).map(|m| m.file_type()) {
        Err(e) => return Err(format!("{}: {e}", dir.display())),
        Ok(k) if k.is_symlink() => {
            return Err(format!("{}: a symbolic link; the pack must be a real directory in the checkout", dir.display()))
        }
        Ok(k) if !k.is_dir() => return Err(format!("{}: not a directory", dir.display())),
        Ok(_) => {}
    }
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display())) {
            let p = e.unwrap().path();
            let kind = std::fs::symlink_metadata(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).file_type();
            if kind.is_dir() {
                stack.push(p);
            } else if kind.is_symlink() {
                out.push((p, Err("a symbolic link; pack files must be regular files inside knowledge/")));
            } else if !kind.is_file() {
                out.push((p, Err("not a regular file")));
            } else {
                let text = std::fs::read_to_string(&p).map_err(|_| "not UTF-8 text, so it can't carry the header");
                out.push((p, text));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// What is wrong with `text`'s header, if anything. The page must open, on its first line, with an HTML comment
/// holding both the license line and a non-empty `Author:` line. The comment ends at the first `-->`, wherever it
/// sits on its line, so lines after it (or anywhere else, such as a fenced example) don't count.
fn header_problem(text: &str) -> Option<&'static str> {
    let (first, rest) = text.split_once('\n').unwrap_or((text, ""));
    if first.trim() != "<!--" {
        return Some("does not open with a `<!--` author and license header on its first line");
    }
    let Some(end) = rest.find("-->") else {
        return Some("its opening header comment is never closed with `-->`");
    };
    let block: Vec<&str> = rest[..end].lines().map(str::trim).collect();
    let license = block.contains(&LICENSE_LINE);
    let author = block.iter().any(|l| l.strip_prefix("Author:").is_some_and(|a| !a.trim().is_empty()));
    match (author, license) {
        (true, true) => None,
        (true, false) => Some("no `SPDX-License-Identifier: Apache-2.0` line in its opening header"),
        (false, true) => Some("no non-empty `Author:` line in its opening header"),
        (false, false) => Some("no author and license lines in its opening header"),
    }
}

/// One message per pack entry that isn't a Markdown page with a valid header.
fn header_failures(entries: &[Entry]) -> Vec<String> {
    entries
        .iter()
        .filter_map(|(p, text)| {
            let why = match text {
                Err(why) => Some(*why),
                Ok(_) if p.extension().and_then(|e| e.to_str()) != Some("md") => Some("not a Markdown (.md) page"),
                Ok(t) => header_problem(t),
            };
            why.map(|w| format!("{}: {w}", p.display()))
        })
        .collect()
}

/// A value cell split into its leading number (thousands separators allowed), the unit right after it, and the rest
/// of the cell: "25,165,824 B (24 MiB)" is (25165824, "B", "(24 MiB)"), "48" is (48, "", ""). `None` when the cell
/// doesn't start with a digit.
fn cell_parts(cell: &str) -> Option<(f64, String, String)> {
    let cell = cell.trim();
    if !cell.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let end = cell.find(|c: char| !(c.is_ascii_digit() || c == ',' || c == '.')).unwrap_or(cell.len());
    let num: String = cell[..end].chars().filter(|c| *c != ',').collect();
    let value = num.trim_end_matches('.').parse().ok()?;
    let after = cell[end..].trim_start();
    let unit = if after.starts_with('(') { "" } else { after.split_whitespace().next().unwrap_or("") };
    Some((value, unit.to_string(), after[unit.len()..].trim().to_string()))
}

/// Bytes per unit, for the units a byte count may be restated in.
fn bytes_per(unit: &str) -> Option<f64> {
    Some(match unit {
        "B" => 1.0,
        "KiB" => 1024.0,
        "MiB" => 1024.0 * 1024.0,
        "GiB" => 1024.0 * 1024.0 * 1024.0,
        "KB" => 1e3,
        "MB" => 1e6,
        "GB" => 1e9,
        _ => return None,
    })
}

/// What is wrong with the text after a cell's value and unit, if anything. Only parenthesized notes may follow; a note
/// that starts with a number must restate the same quantity ("(24 MiB)" after 25,165,824 B), so a cell can't carry two
/// different values.
fn trailing_problem(value: f64, unit: &str, rest: &str) -> Option<String> {
    let mut s = rest.trim();
    while !s.is_empty() {
        let Some(close) = s.strip_prefix('(').and_then(|t| t.find(')')) else {
            return Some(format!("has text after its value and unit that is not a parenthesized note: \"{s}\""));
        };
        let inner = &s[1..=close];
        s = s[close + 2..].trim_start();
        if let Some((n, u, _)) = cell_parts(inner) {
            let same = if u == unit {
                n == value
            } else {
                matches!((bytes_per(unit), bytes_per(&u)), (Some(a), Some(b)) if n * b == value * a)
            };
            if !same {
                let stated = if unit.is_empty() { value.to_string() } else { format!("{value} {unit}") };
                return Some(format!("restates {stated} as \"{inner}\" in the same cell; the two disagree"));
            }
        }
    }
    None
}

/// The data rows of the page's planner-values table (under `PLANNER_SECTION`, up to the next `## ` heading, after
/// the header and separator rows), as (row text, first cell, value cell). Every data row is returned, so a row whose
/// field lost its backticks is reported rather than skipped.
fn planner_rows(page: &str) -> Vec<(String, String, String)> {
    let mut rows = Vec::new();
    let (mut inside, mut table_lines) = (false, 0);
    for line in page.lines() {
        if line.starts_with("## ") {
            inside = line.trim() == PLANNER_SECTION;
            table_lines = 0;
            continue;
        }
        let t = line.trim();
        if !inside || !t.starts_with('|') {
            if inside && table_lines > 0 && !t.is_empty() {
                inside = false; // the table ended; later tables in the section are not the checked one
            }
            continue;
        }
        table_lines += 1;
        if table_lines <= 2 {
            continue; // header row and separator
        }
        let cells: Vec<&str> = t.split('|').map(str::trim).collect();
        let first = cells.get(1).copied().unwrap_or("").to_string();
        let value = cells.get(2).copied().unwrap_or("").to_string();
        rows.push((t.to_string(), first, value));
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
    let mut seen = Vec::new();
    for (row, first, cell) in &rows {
        let field = first.strip_prefix('`').and_then(|f| f.strip_suffix('`')).filter(|f| !f.is_empty() && !f.contains('`'));
        let Some(field) = field else {
            out.push(format!("{GB10_PAGE}: planner row `{row}` does not name a backticked target.rs field"));
            continue;
        };
        seen.push(field.to_string());
        let (Some(Value::Number(n)), Some(unit)) = (fields.get(field), expected_unit(field)) else {
            out.push(format!("{GB10_PAGE}: `{field}` is not a numeric field of target.rs's Target"));
            continue;
        };
        let expected = n.as_f64().unwrap();
        match cell_parts(cell) {
            None => out.push(format!("{GB10_PAGE}: `{field}` has no leading number in \"{cell}\"; target.rs has {expected}")),
            Some((v, _, _)) if v != expected => out.push(format!("{GB10_PAGE}: `{field}` is {v} on the page but {expected} in src/target.rs")),
            Some((_, u, _)) if u != unit => out.push(format!(
                "{GB10_PAGE}: `{field}` has unit \"{u}\" on the page; target.rs's value is in \"{}\"",
                if unit.is_empty() { "no unit (a count)" } else { unit }
            )),
            Some((v, u, rest)) => {
                if let Some(why) = trailing_problem(v, &u, &rest) {
                    out.push(format!("{GB10_PAGE}: `{field}` {why}"));
                }
            }
        }
    }
    for f in REQUIRED {
        if !seen.iter().any(|r| r == f) {
            out.push(format!("{GB10_PAGE}: no row for `{f}`, which the spec requires the page to state"));
        }
    }
    out
}

#[test]
fn every_pack_file_is_a_markdown_page_with_an_author_and_license_header() {
    let entries = entries_under(Path::new(PACK)).unwrap_or_else(|e| panic!("{e}"));
    assert!(entries.iter().any(|(p, _)| p == Path::new(GB10_PAGE)), "{GB10_PAGE} is missing from the pack");
    let failures = header_failures(&entries);
    assert!(failures.is_empty(), "knowledge pack files without a valid header:\n{}", failures.join("\n"));
}

#[test]
fn the_gb10_page_agrees_with_target_rs() {
    let kind = std::fs::symlink_metadata(GB10_PAGE).unwrap_or_else(|e| panic!("{GB10_PAGE}: {e}")).file_type();
    assert!(kind.is_file(), "{GB10_PAGE}: not a regular file inside the pack");
    let page = std::fs::read_to_string(GB10_PAGE).unwrap();
    let failures = gb10_failures(&page, &GB10);
    assert!(failures.is_empty(), "the GB10 page disagrees with src/target.rs:\n{}", failures.join("\n"));
}

const GOOD_HEADER: &str = "<!--\nSPDX-License-Identifier: Apache-2.0\nAuthor: someone\n-->\n\n# Page\n";

#[test]
fn a_file_without_a_header_fails_naming_the_file() {
    let ok = |s: &str| Ok(s.to_string());
    let entries: Vec<Entry> = vec![
        (PathBuf::from("knowledge/ok.md"), ok(GOOD_HEADER)),
        (PathBuf::from("knowledge/playbooks/bare.md"), ok("# Page\n\nNo header.\n")),
        (PathBuf::from("knowledge/no-author.md"), ok("<!--\nSPDX-License-Identifier: Apache-2.0\nAuthor:\n-->\n")),
        (PathBuf::from("knowledge/no-license.md"), ok("<!--\nAuthor: someone\n-->\n")),
        (PathBuf::from("knowledge/late.md"), ok(&format!("\n{GOOD_HEADER}"))),
        (
            PathBuf::from("knowledge/fenced.md"),
            ok("# Header example\n\n```\n<!--\nSPDX-License-Identifier: Apache-2.0\nAuthor: someone\n-->\n```\n"),
        ),
        (PathBuf::from("knowledge/unclosed.md"), ok("<!--\nSPDX-License-Identifier: Apache-2.0\nAuthor: someone\n")),
        (
            PathBuf::from("knowledge/closed-early.md"),
            ok("<!--\n--> end of header\nSPDX-License-Identifier: Apache-2.0\nAuthor: someone\n-->\n"),
        ),
        (PathBuf::from("knowledge/notes.txt"), ok(GOOD_HEADER)),
        (PathBuf::from("knowledge/blob.md"), Err("not UTF-8 text, so it can't carry the header")),
    ];
    let f = header_failures(&entries);
    let expect = [
        "knowledge/playbooks/bare.md: does not open with",
        "knowledge/no-author.md: no non-empty `Author:`",
        "knowledge/no-license.md: no `SPDX-License-Identifier",
        "knowledge/late.md: does not open with",
        "knowledge/fenced.md: does not open with",
        "knowledge/unclosed.md: its opening header comment is never closed",
        "knowledge/closed-early.md: no author and license lines in its opening header",
        "knowledge/notes.txt: not a Markdown (.md) page",
        "knowledge/blob.md: not UTF-8",
    ];
    assert_eq!(f.len(), expect.len(), "{f:#?}");
    for (msg, start) in f.iter().zip(expect) {
        assert!(msg.starts_with(start), "{msg:?} should start with {start:?}");
    }
}

#[cfg(unix)]
#[test]
fn a_symlink_in_the_pack_fails_even_when_its_target_has_a_header() {
    let dir = std::env::temp_dir().join(format!("sparkforge-knowledge-link-{}", std::process::id()));
    let pack = dir.join("knowledge/playbooks");
    std::fs::create_dir_all(&pack).unwrap();
    let outside = dir.join("notes.md");
    std::fs::write(&outside, GOOD_HEADER).unwrap();
    std::fs::write(pack.join("ok.md"), GOOD_HEADER).unwrap();
    std::os::unix::fs::symlink(&outside, pack.join("notes.md")).unwrap();
    let f = header_failures(&entries_under(&dir.join("knowledge")).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(f.len(), 1, "{f:#?}");
    assert!(f[0].ends_with("knowledge/playbooks/notes.md: a symbolic link; pack files must be regular files inside knowledge/"), "{f:#?}");
}

#[cfg(unix)]
#[test]
fn a_pack_root_that_is_a_symlink_fails_naming_the_root() {
    let dir = std::env::temp_dir().join(format!("sparkforge-knowledge-root-{}", std::process::id()));
    let elsewhere = dir.join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::write(elsewhere.join("gb10.md"), GOOD_HEADER).unwrap();
    let root = dir.join("knowledge");
    std::os::unix::fs::symlink(&elsewhere, &root).unwrap();
    let r = entries_under(&root);
    std::fs::remove_dir_all(&dir).unwrap();
    let e = r.expect_err("a symlinked root must fail");
    assert!(e.ends_with("knowledge: a symbolic link; the pack must be a real directory in the checkout"), "{e}");
}

/// The real GB10 page with one table row's first two cells replaced.
fn page_with_row(field: &str, new_first: &str, new_value: &str) -> String {
    let page = std::fs::read_to_string(GB10_PAGE).unwrap();
    let mut done = false;
    let out: Vec<String> = page
        .lines()
        .map(|l| {
            let cells: Vec<&str> = l.split('|').collect();
            if !done && cells.len() > 3 && cells[1].trim() == format!("`{field}`") {
                done = true;
                let mut c: Vec<String> = cells.iter().map(|s| s.to_string()).collect();
                c[1] = format!(" {new_first} ");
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

fn page_with(field: &str, new_value: &str) -> String {
    page_with_row(field, &format!("`{field}`"), new_value)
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
fn the_right_digits_with_the_wrong_unit_fail_naming_the_field() {
    let f = gb10_failures(&page_with("smem_per_block_optin", "101,376 KiB"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `smem_per_block_optin` has unit \"KiB\" on the page; target.rs's value is in \"B\"")]);
    let f = gb10_failures(&page_with("dram_bw_nominal_gbs", "273 MB/s"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `dram_bw_nominal_gbs` has unit \"MB/s\" on the page; target.rs's value is in \"GB/s\"")]);
    let f = gb10_failures(&page_with("sm_count", "48 K"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `sm_count` has unit \"K\" on the page; target.rs's value is in \"no unit (a count)\"")]);
    let f = gb10_failures(&page_with("sm_count", "about 48"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `sm_count` has no leading number in \"about 48\"; target.rs has 48")]);
}

#[test]
fn a_cell_that_restates_its_value_differently_fails_naming_the_field() {
    let f = gb10_failures(&page_with("l2_bytes", "25,165,824 B (16 MiB)"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `l2_bytes` restates 25165824 B as \"16 MiB\" in the same cell; the two disagree")]);
    let f = gb10_failures(&page_with("sm_count", "48 (46 usable)"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `sm_count` restates 48 as \"46 usable\" in the same cell; the two disagree")]);
    let f = gb10_failures(&page_with("l2_bytes", "25,165,824 B or 16 MiB"), &GB10);
    assert_eq!(f, [format!("{GB10_PAGE}: `l2_bytes` has text after its value and unit that is not a parenthesized note: \"or 16 MiB\"")]);
    // Consistent restatements and plain notes pass.
    assert!(gb10_failures(&page_with("l2_bytes", "25,165,824 B (24 MiB) (25.165824 MB)"), &GB10).is_empty());
    assert!(gb10_failures(&page_with("sm_count", "48 (device query)"), &GB10).is_empty());
}

#[test]
fn a_planner_row_without_backticks_fails_instead_of_dropping_out() {
    let page = page_with_row("max_threads_per_sm", "max_threads_per_sm", "2,048");
    let f = gb10_failures(&page, &GB10);
    assert_eq!(f.len(), 1, "{f:#?}");
    assert!(f[0].starts_with(&format!("{GB10_PAGE}: planner row `| max_threads_per_sm | 2,048 |")), "{f:#?}");
    assert!(f[0].ends_with("does not name a backticked target.rs field"), "{f:#?}");
}

#[test]
fn a_missing_required_row_or_an_unknown_field_fails() {
    let page = "## Planner values\n\n| field | value |\n|---|---|\n| `sm_count` | 48 |\n| `sm_cout` | 48 |\n\n## Other\n\n| x | y |\n|---|---|\n| `l2_bytes` | 1 B |\n";
    let f = gb10_failures(page, &GB10);
    assert_eq!(f[0], format!("{GB10_PAGE}: `sm_cout` is not a numeric field of target.rs's Target"));
    // The `l2_bytes` row under another heading is not part of the checked table, so it is reported missing.
    for r in ["smem_per_block_optin", "l2_bytes", "dram_bw_nominal_gbs", "dram_bw_effective_gbs"] {
        assert!(f.iter().any(|m| m.contains(&format!("no row for `{r}`"))), "{r}: {f:#?}");
    }
    assert_eq!(f.len(), 5, "{f:#?}");
}

#[test]
fn values_are_read_with_thousands_separators_and_their_unit() {
    let parts = |v: f64, u: &str, r: &str| Some((v, u.to_string(), r.to_string()));
    assert_eq!(cell_parts("25,165,824 B (24 MiB)"), parts(25_165_824.0, "B", "(24 MiB)"));
    assert_eq!(cell_parts("273 GB/s"), parts(273.0, "GB/s", ""));
    assert_eq!(cell_parts("1,536"), parts(1536.0, "", ""));
    assert_eq!(cell_parts("114 GiB"), parts(114.0, "GiB", ""));
    assert_eq!(cell_parts("48 (device query)"), parts(48.0, "", "(device query)"));
    assert_eq!(cell_parts("none"), None);
}

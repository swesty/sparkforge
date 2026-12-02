<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# sparkforge knowledge pack

This directory holds what an agent or a session should know about GB10 and sparkforge's kernels before it plans
kernel work. sparkforge has one target, NVIDIA DGX Spark (GB10, compute capability 12.1, `sm_121a`), so every page is
about GB10 only.

Two kinds of reader use it:

- **The onboarding harness's agents** (`openspec/changes/explore-model-onboarding-harness`, decision 11). The sandbox
  mounts this directory read-only, and a patch that touches it is rejected.
- **Interactive sessions** that size a kernel ticket or choose a kernel design (the GB10 kernel-planning skill,
  SHA-982). They read the GB10 page and the playbook for the kernel class first, and write what they learn back.

Every file is written for the pack, under the repository's Apache-2.0 license. No course, book or guide text is copied
in. `cargo test` (`tests/knowledge.rs`) fails if a file lacks its author and license header, or if the GB10 page
disagrees with `src/target.rs`.

## Pages

| page | what it holds | status |
|---|---|---|
| [gb10.md](gb10.md) | Hardware facts, bandwidth by access pattern, compute peaks, occupancy by register count, profiling limits | written |
| [playbooks/gemv-m1.md](playbooks/gemv-m1.md) | Batch-1 decode GEMV (BF16, MXFP8, NVFP4): current best, what was tried, open questions | written |
| [playbooks/moe-grouped-gemv.md](playbooks/moe-grouped-gemv.md) | Router and grouped routed-expert GEMVs, the fused MoE layer | written |
| [moe-routing-flash-next.md](moe-routing-flash-next.md) | Measured routing on Flash Next: distinct experts per window, expert skew | written |
| `playbooks/gemv-m2-5.md` | GEMVs for 2 to 5 rows (MTP verify, SHA-979) | planned |
| `playbooks/gdn-recurrence.md`, `qsa-attention.md`, `hyperconnection.md`, `sampler.md` | The other decode kernel classes | planned |
| `op-catalog.md` | Op classes the planner supports and how one is added | planned |
| `architecture-patterns.md` | Sliding-window and global attention, looped layers, softcaps, hybrid linear attention, MoE routing variants | planned |
| `model-history.md` | How Llama 3.1 8B, Qwen3-30B-A3B and Flash Next were brought in | planned |

Until a planned page exists, `docs/kernels.md` (per-kernel scoreboard and history) and `docs/performance.md` (byte
budget, comparison with vLLM) are the nearest sources.

## How every claim says how it is known

Each claim carries one of four labels. A table has a "How known" column instead.

- **measured** — measured on a GB10, with a link to the run: a sparkforge-probes `runs/` directory or probe README,
  or gb10-kernel-lab data.
- **published** — from a published source, with the source and its date, and the words "not yet tried on GB10" until
  a probe has tried it here.
- **code** — what sparkforge's own source does, with the file. It says how the code works, not how fast it runs.
- **unverified** — anything else, including inferences drawn from measurements and model memory. A ticket that relies
  on an unverified claim names a decision experiment for it, as the SHA-756 comment does: what to run, and what result
  would change the plan.

An inference keeps the **unverified** label even when the measurements it rests on are labelled **measured**. Say
which measurements it rests on.

## Sources, in order of trust

1. **sparkforge-probes** runs and probe READMEs (private repository; Gitea `swesty/sparkforge-probes`, mirrored on
   GitHub). Written `probes:<path>` in these pages, for example `probes:SHA-916-decode-byte-budget/README.md`.
2. **gb10-kernel-lab** ([github.com/swesty/gb10-kernel-lab](https://github.com/swesty/gb10-kernel-lab), Apache-2.0),
   `REPORT.md` and `data/`, cited at commit `3db2591`. Written `lab:REPORT.md §n`.
3. **Published work for sm_120 and sm_121**: vLLM, FlashInfer, CUTLASS, NVIDIA developer forums, papers. Each entry
   carries its date. Kernels tuned for the RTX PRO 6000 (188 SMs, 1,792 GB/s) or for datacenter Blackwell (`tcgen05`,
   TMEM, 228 KB of shared memory per SM) are ideas to re-derive for GB10, not settings to copy.
4. **consumer-gpu-kernel-guide** `GB10/references/gb10-optimization-guide.md`, only claim by claim after a check. Some
   of its rows are wrong for GB10; [gb10.md](gb10.md#claims-elsewhere-that-are-wrong-for-gb10) lists the known ones.

`PR #n` is a merged pull request in `swesty/sparkforge`, and `SHA-n` a Linear issue.

## Reading the numbers

- **Bandwidth percentages use the measured peak, 262.6 GB/s**, unless a row says "of spec" (273 GB/s). The planner
  itself plans at 235 GB/s (`target.rs`). Each page says which reference a number uses.
- **"In the graph"** means a node-level Nsight Systems trace of the whole decode step, where kernels overlap their
  neighbours. **"Isolated"** means `sparkforge verify --bench`: back-to-back launches of one kernel, weights rotated so
  they come from DRAM. The two differ, sometimes by 15% or more, and either can be the higher one.
- **Session bandwidth varies a few percent from day to day.** The Llama `gemv_lm_head` reference read 235–251 GB/s on
  different days. Compare a change against a measurement from the same session.

## Updating a page

- A kernel PR that measures something updates the playbook's "Current best" or "Tried" rows, with the run directory.
- A lookup of published work adds rows to "Published, not yet tried on GB10" with the source's date, and moves the
  page's "Last checked" date forward.
- A probe that settles an unverified claim relabels it **measured** and links the run.
- Keep every page GB10-only. A fact about another GPU belongs here only as the source of an idea, labelled
  **published**.

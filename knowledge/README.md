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
- **Interactive sessions** that size a kernel ticket or choose a kernel design, through the GB10 kernel-planning
  skill (`.agents/skills/gb10-kernel-planning/SKILL.md`, invoked as `/gb10-kernel-planning`). They read the GB10 page
  and the playbook for the kernel class first, list how each claim behind the plan is known, look up newer published
  work, and write what they learn back. `tests/kernel_planning_skill.rs` fails if a playbook is missing from the
  skill's kernel-class table or the skill names a page that does not exist.

Every file is written for the pack, under the repository's Apache-2.0 license. No course, book or guide text is copied
in. `cargo test` (`tests/knowledge.rs`) fails if a file lacks its author and license header, or if the GB10 page
disagrees with `src/target.rs`.

## Pages

| page | what it holds |
|---|---|
| [gb10.md](gb10.md) | Hardware facts, bandwidth by access pattern, compute peaks, occupancy by register count, profiling limits, what Triton and TLX can build for GB10 |
| [bench-timing.md](bench-timing.md) | How `verify --bench` times each row, and which isolated times from before 2026-12-25 are stale and by how much |
| [op-catalog.md](op-catalog.md) | The op classes the planner supports, their config keys, formats, kernels and verify rows, and how one is added |
| [architecture-patterns.md](architecture-patterns.md) | Current architecture patterns (sliding-window and global attention, looped layers, softcaps, hybrid linear attention, MoE routing variants and more), their decode cost on GB10, and sparkforge's status for each; `gaps` on Inkling 2 Mini |
| [model-history.md](model-history.md) | How Llama 3.1 8B, Qwen3-30B-A3B and Flash Next were brought in, what went wrong, and lessons for the next model |
| [moe-routing-flash-next.md](moe-routing-flash-next.md) | Measured routing on Flash Next: distinct experts per window, expert skew |
| [playbooks/gemv-m1.md](playbooks/gemv-m1.md) | Batch-1 decode GEMV (BF16, MXFP8, NVFP4) |
| [playbooks/gemv-m2-5.md](playbooks/gemv-m2-5.md) | GEMVs for 2 to 5 rows (MTP verify) |
| [playbooks/prefill-gemm.md](playbooks/prefill-gemm.md) | NVFP4 W4A4 and MXFP8 prefill GEMMs (M of 1,024 and up), with FlashInfer 0.7.7's measured bars |
| [playbooks/moe-grouped-gemv.md](playbooks/moe-grouped-gemv.md) | Router and grouped routed-expert GEMVs, the fused MoE layer |
| [playbooks/gdn-recurrence.md](playbooks/gdn-recurrence.md) | Gated DeltaNet at decode and over a prompt chunk, and what MTP rollback needs |
| [playbooks/qsa-attention.md](playbooks/qsa-attention.md) | QSA indexer and sparse attention, dense decode attention, decode by context |
| [playbooks/hyperconnection.md](playbooks/hyperconnection.md) | The HyperConnection mixer GEMVs |
| [playbooks/ple.md](playbooks/ple.md) | Token embedding and the PLE n-gram stage, at one token and over a prompt chunk |
| [playbooks/sampler.md](playbooks/sampler.md) | Greedy and temperature sampling, and what MTP verify needs from it |
| [playbooks/dflash2-drafter.md](playbooks/dflash2-drafter.md) | The DFlash2 block drafter: draft pass by rows, rounding against vLLM, windowed attention |

Each playbook has the same sections: the limit, current best on GB10 (isolated and in the decode graph), what the
measurements say, what was tried (failures included), published work not yet tried on GB10, open questions with
decision experiments, and how to measure. `docs/kernels.md` (per-kernel history) and `docs/performance.md` (byte budget,
comparison with vLLM) stay the long-form record.

## How every claim says how it is known

Each claim carries one of four labels. A table has a "How known" column instead.

- **measured** — measured on a GB10, with a link to the run: a sparkforge-probes `runs/` directory or probe README,
  or gb10-kernel-lab data.
- **published** — from a published source, with the source and its date, and the words "not yet tried on GB10" until
  a probe has tried it here. A claim added from 2026-12-24 on also gives a URL (or `owner/repo` and a pull request
  number) and the date it was read, because posts and READMEs change after they are cited.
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
  they come from DRAM. **Isolated times of short rotated rows from before 2026-12-25 (SHA-1341) are up to about 13% too
  low;** [bench-timing.md](bench-timing.md) has each row's error and new time. The two differ, sometimes by 15% or more, and either can be the higher one.
- **An isolated gain does not predict a step gain.** In a third-party study on a DGX Spark (Qwen3-1.7B, PyTorch), a
  fused attention-prelude kernel that was 3.91× faster alone made the prefill-heavy workload 1.010× faster. Its author
  warns that the 3.91× baseline was a Python loop of 8 launches. A SwiGLU candidate in the same study "won" by
  replacing the sigmoid with a clamped line, which passed a cosine-similarity check of 0.95 and failed a stricter one
  (published, run on sm_121 by its author, not reproduced here:
  [kernelbench-agents-vs-compile](https://github.com/ianbarber/kernelbench-agents-vs-compile), last pushed 2026-05-22,
  read 2026-12-24; no license, ideas only). Before sizing a ticket, work out what the step can gain: a
  kernel that takes a share f of the step and gets s times faster saves f × (1 − 1/s) of the step's time, if it runs
  alone and nothing else changes. At f = 10% and s = 3.91 that is 7.4%. Where kernels overlap, as they do in our step
  traces, this is an upper bound: the step gets shorter only as far as its critical path, through this kernel and the
  work that depends on it, does.
- **Session bandwidth varies a few percent from day to day.** The Llama `gemv_lm_head` reference read 235–251 GB/s on
  different days. Compare a change against a measurement from the same session.
- **Judging a change against a base.** One run of each build is one sample, and timing can drift within a session
  or depend on a run's position, so running all the base runs before all the change runs, or any fixed order, can
  turn either into an apparent gain. To claim a change is faster:
  - run the two builds in six pairs in one session, each pair's order (base first or change first) a coin flip
    from a random seed. probes:SHA-1057-randomization-test/paired.py draws the seed, prints the order and saves
    both. Use the first draw: previewing orders and keeping a preferred one voids the p-value. The extension and
    any new series draw their own seeds the same way;
  - take each pair's difference d as base minus change, whichever ran first. `paired.py judge` gives the exact
    randomization p-value of the mean d: the share of the 2^n orders the coins could have drawn for n pairs whose
    mean d is at least the one observed. Count a gain if p ≤ 1/64, which at six pairs means every pair favours the
    change (`judge` reports a slowdown the same way);
  - if that fails but the mean d is above zero, run the one extension declared here: four more pairs from a new
    drawn seed, then judge all ten at p ≤ 1/64. Don't extend twice, and don't extend after a mean at or below zero;
  - if a run fails, the series is inconclusive: a failure that depends on the order would select which orders
    survive. Never rerun one member of a pair. Find and fix the cause, then run a new series with a new drawn seed.
    Report every series that ran, including those that showed no gain; each extra series adds up to 1/32 to the
    chance of a false gain, since it can pass at either stage;
  - report the mean d and the sign-test bounds `judge` prints on the median paired difference (at six pairs the
    smallest and largest d, each a 98.4% one-sided bound). They bound the gain only if it is the same in every
    run; a gain confined to a few runs can leave them at zero. A test that does not show a gain is inconclusive
    about the mean, not evidence that the change is neutral.

  The random order is what makes the error rate exact. If the two builds were the same and a run's time depended
  only on its slot in the session (drift, a cycle, noise), each pair's d would be plus or minus the same amount by
  its coin, so every sign pattern would be equally likely. A false gain then has probability at most 1/64 at six
  pairs, and at most 1/32 with the extension (1/64 for each stage): unlikely, not impossible. What the test rejects
  is "the change makes no difference to any run". Reading a gain as a faster step on average also assumes the
  change's effect is about the same in every slot: a change 0.10 ms faster in most runs but much slower in a few
  can pass while slower on average. Every fixed order has a timing pattern that fools it every time: base-first
  pairs credit one name with 0.20 ms when odd runs take 9.80 ms and even runs 10.00 ms, and base, change, change,
  base fails the same way against a 4-run cycle.
  Simulated over 20,000 series, 2-, 4- and 8-run cycles and a steady drift passed within sampling error of 1/64 at
  six pairs and at most 0.023 of the time with the extension. With a drift, a 0.05 ms alternation and noise with a
  0.085 ms standard deviation (the best estimate so far, from two same-build repeat pairs), a real 0.15 ms gain
  passed 40% of the time at six pairs and 80% with the extension, and a 0.25 ms gain 81% and over 99%
  respectively (probes:SHA-1057-randomization-test, `simulate.txt`).

  Carryover is an assumption the order cannot remove. If a run's time depends on which build ran just before it,
  the second run of every pair carries the same shift, and identical builds can pass every time. Each timed window
  follows a token-by-token 4096-token prefill of the same build lasting over two minutes (`src/main.rs` times only
  the decode replays after it; since SHA-1361 that prefill needs `--token-by-token`, because `generate` runs
  prompts in chunks by default), which should wash out short-lived state such as clocks and temperature, but not
  state a build sets up when it allocates. For a headline claim, or a change that alters allocations, repeat the
  series with each measured run right after its own build's smoke run (`POINTS="smoke 4096"` in the A/B wrapper,
  about 62 minutes for six pairs instead of 45); if the mean d collapses toward zero, make that the default. `judge`
  also prints a carryover diagnostic and the prefill time per token; neither decides anything.

  An A/A series (two names for one build) sizes the noise after a change to the rig, such as the driver, the
  wrapper or its settle time. `judge --aa` prints the standard deviation of d; the series does not pass or fail.
  A base run on each side of one change run (A-B-A) detects drift, but it gives only one pair. Whether a change
  speeds the decode step is decided by the step time; an isolated target such as a `verify --bench` bandwidth is a
  separate question. Per-kernel and window times from a trace explain a step result but do not decide it, because
  under overlap a kernel's gain can stay hidden or be credited to a neighbour.

  **Two kernels with identical output bits can be compared inside one run.** Capture four decode graphs over the same memory,
  two with the base kernel (A1, A2) and two with the change (B1, B2). In each block of four tokens, replay each graph once, in a
  random order, and time each replay with CUDA events. A block's difference is mean(A1, A2) minus mean(B1, B2); A1 minus A2
  and B1 minus B2 are the same-kernel controls that show the noise. On SHA-974 one four-minute run (703 blocks) gave the step
  difference to about ±0.018 ms (95%), where separate runs scatter by about 0.085 ms (one standard deviation)
  (measured: probes:SHA-974-gdn-in-proj-shape/README.md, `step/interleave.patch`, `step/judge.py`). It cannot see an effect
  that needs many steps in a row of one kernel, and it does not apply when the outputs differ.

- **Comparing two builds of one prefill kernel** (SHA-1353). The pairs above compare whole runs. For a single MXFP8 prefill
  GEMM use `compare.py` in probes:SHA-1353-prefill-bench-noise, and don't compare two `verify --bench` readings:
  - time both builds' kernels in one process on the same buffers, each launch after an L2 eviction, with coin flips for
    which build's module loads first and which launch of a pair goes first: 40 launches each, 12 processes, a new seed;
  - take the 25th percentile of each build's launches, not the median. These kernels run slower for a few ms in every 20
    on spark-5 ([bench-timing.md](bench-timing.md)), and more than half of the longest ones' launches can meet that;
  - `judge` gives an exact interval for the difference, 1/64 on each side, and the first of these verdicts that fits:
    faster or slower if the whole interval is beyond 0.25% on that side; the same if it stays within 2% either way, its far
    end being the largest difference left; otherwise open. An interval of 0.5% to 1.5% less time is faster, not the same.
    Don't extend a series, and report every series that ran.

  On same-build data (24 processes) a simulated series called a false gain at most 0.5% of the time for any of the six
  GEMMs at 4,096 and 16,384 tokens, and found a 2% gain about 94% of the time or more (measured data, resampled:
  `aa-power.txt`). A series makes 12 comparisons, so one false verdict among them is likelier than that.

## Parked knobs

Ideas nobody is working on, kept here so they are not lost. Each names the cheap measurement that would justify a
ticket. When one is measured, record the result here; when it gets a ticket, replace the entry with the issue number.

- **Precompile the kernels instead of compiling at every start.** `Engine::load` compiles all of `model.cu` with NVRTC
  each time it opens the GPU, and nothing in it caches the result (code: `src/runtime.rs`). How long that takes is not
  recorded anywhere we found. Black Forest Labs cut a server's warmup from 40.3 s (cold compile cache) and 17.1 s (warm)
  to 2.2 s by shipping precompiled kernels (published, one B200 run each, against torch.compile, so not our case:
  [Narrow Kernels](https://bfl.ai/research/narrow-kernels), 2026-12-23, read 2026-12-24). It would shorten start-up and
  each `verify` run, not a decode step. **Measure first:** time `compile` and `load_module` inside `Engine::load` for
  the Flash Next config on spark-5. If they are a small part of start-up next to loading weights, drop the idea;
  otherwise try a cubin cache keyed by the source digest, compiler version and options.
- **Verify kernels on real activations.** `verify` draws most inputs uniformly from [-1, 1), and `verify-weights` uses
  real weights for five dense projections but still random activations (code: `src/verify.rs`). Real activations have
  outliers, which matter most where a kernel quantises them to FP8 or FP4 with a shared scale (unverified inference).
  **Measure first:** capture activations from an early, a middle and a late layer of a Flash Next run, plus the layer
  whose shared-scale groups have the largest outliers. Feed them to the grouped NVFP4 prefill kernels, and compare the
  error against the f64 reference with the error on random inputs. If any layer is clearly worse, add captured inputs
  to `verify`. If none is, that covers only the layers and prompt sampled: record which ones, and leave this entry here.

## Updating a page

- A kernel PR that measures something updates the playbook's "Current best" or "Tried" rows, with the run directory.
- A lookup of published work adds rows to "Published, not yet tried on GB10" with the source's date, and moves the
  page's "Last checked" date forward.
- A probe that settles an unverified claim relabels it **measured** and links the run.
- Keep every page GB10-only. A fact about another GPU belongs here only as the source of an idea, labelled
  **published**.

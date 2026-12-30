---
name: gb10-kernel-planning
description: Check a sparkforge kernel plan against the GB10 knowledge pack before the ticket is sized or the design is chosen. Read the GB10 page and the kernel class's playbook, list every claim the plan rests on with how it is known (measured, published, code, unverified), name a decision experiment for each unverified or untried claim, look up published sm_120/sm_121 work newer than the playbook, and write the findings back. Use when sizing, writing or starting a kernel ticket, choosing or changing a kernel design, estimating a kernel's gain, or asking why a kernel is slow or what to try next on GB10.
license: Apache-2.0
metadata:
  author: swesty
  version: "1.0"
---

# GB10 kernel planning

sparkforge has one target, GB10 (`sm_121a`). A kernel plan is only as good as the facts it rests on, and those facts
come from three places of very different quality: measurements on spark-5, text copied from older tickets, and model
memory, which is thinnest on `sm_121a`. This skill makes each fact say where it came from before anyone sizes the work,
and keeps the knowledge pack (`knowledge/`) current so the next session starts from what this one learned.

Run it **before** a kernel ticket is sized, before a kernel design is chosen, and when a ticket that was sized earlier
is about to start. It plans; it does not run GPU work. Experiments it names are run under the kernel's own ticket.

Out of scope: the onboarding harness's agents, which read `knowledge/` read-only and never write to it.

## Step 0: find the kernel class

Identify the kernel (from the ticket, a kernel name, or the user's question) and its playbook:

| kernel names (prefix or example) | playbook |
|---|---|
| `gemv_lm_head`, `gemv_gdn_in_proj`, `gemv_gdn_out_proj`, `gemv_qsa_in_proj`, `gemv_qsa_o_proj`, `gemv_shared_*`, any dense `GEMV`, `GEMV_MX8`, `GEMV_FP4` at one token | `knowledge/playbooks/gemv-m1.md` |
| any GEMV with 2 to 5 rows (MTP verify), swap-AB or `mma.sync` small-M designs | `knowledge/playbooks/gemv-m2-5.md` |
| NVFP4 W4A4 or MXFP8 GEMM for prefill (M of 1,024 and up; SHA-759, SHA-776), dense BF16 prefill GEMM siblings | `knowledge/playbooks/prefill-gemm.md` |
| `moe_router`, `moe_route_topk`, `moe_mixed_gate_up`, `moe_mixed_down`, `moe_gate_up`, `moe_down`, `moe_combine` | `knowledge/playbooks/moe-grouped-gemv.md` |
| `gdn_recurrence`, `gdn_prefill`, `gdn_conv1d`, `gdn_norm_and_gates`, `gdn_gated_norm`, MTP rollback of GDN state | `knowledge/playbooks/gdn-recurrence.md` |
| `qsa_*` (indexer, score/top-k, select, attention), `attn_decode_split`, `attn_decode_combine` | `knowledge/playbooks/qsa-attention.md` |
| `gemv_hc_up`, `gemv_hc_down_inject`, `gemv_hc_down_final`, `hc_*` mixer kernels | `knowledge/playbooks/hyperconnection.md` |
| `embed_gather`, `embed_prefill`, `ple_*`, `gemv_ple_*`, `gemm_ple_*` | `knowledge/playbooks/ple.md` |
| `argmax_advance`, temperature sampling, MTP verify's accept/reject | `knowledge/playbooks/sampler.md` |
| `dflash_*`, `gemm_dflash_*`: the DFlash2 drafter's context, block, attention and selector | `knowledge/playbooks/dflash2-drafter.md` |

Also read, when they apply:

- `knowledge/moe-routing-flash-next.md` for anything that depends on which experts a token picks (MoE kernels, M = 2..5
  verify of MoE layers).
- `knowledge/op-catalog.md` when the plan adds an op class or changes a kernel's shape preconditions.
- `knowledge/architecture-patterns.md` when the plan is driven by a model feature sparkforge does not support yet.

If no playbook covers the kernel (for example an RMSNorm), say so in the output, work from
`knowledge/gb10.md` and `docs/kernels.md`, and propose a new playbook with the same sections as the others in the
write-back step.

## Step 1: read the pack

1. Read `knowledge/README.md` once per session: it defines the four labels, the source names (`probes:`, `lab:`) and
   the order in which sources are trusted.
2. Read `knowledge/gb10.md` in full. Every limit you use later (48 SMs, 1,536 threads and 100 KB of shared memory per
   SM, 101,376 B per block, at most 24 blocks per SM, 65,536 registers, `mma.sync` only, 24 MiB L2, bandwidth by
   access pattern) comes from there, not from memory.
3. Read the playbook in full. Note its **Last checked** date and the sparkforge commit it names.
4. If there is a ticket, read it and all its comments (`list_comments`; `get_issue` leaves comments out). A question
   with no ticket ("why is `gemv_lm_head` slow?") skips this; step 4 says where its result goes.
5. Check whether the kernel changed since the playbook was written, in the source the plan targets: the checkout you
   are planning in (a ticket branch that already changed the kernel, or `main`). From that checkout run
   `git fetch -q origin`, then `git log --oneline <playbook commit>..HEAD -- src/codegen.rs src/plan.rs src/engine/`
   for commits and `git status --short -- src/` for uncommitted edits. When planning for `main` from another branch,
   use `origin/main` in place of `HEAD`. If anything touches this kernel, the playbook's "Current best" and "What the
   measurements say" rows describe older code: mark them stale in step 2 instead of relying on them.

## Step 2: list the claims the plan rests on

Write a table of every claim that the plan's size, order or "done when" depends on. A claim is any statement of fact:
a number (bytes, GB/s, µs, registers, occupancy), a cause ("the loss is latency"), a comparison ("A beats B at M ≥ 2"),
or an expected gain.

| # | claim | label | source | decision experiment (unverified or untried claims) | cost |
|---|---|---|---|---|---|

Use exactly the pack's four labels:

- **measured**: measured on a GB10, with the run (a sparkforge-probes `runs/` directory or probe README, or
  gb10-kernel-lab data). Copy the playbook's label and source when the number comes from there.
- **published**: a source and its date. Add "not yet tried on GB10" unless a probe here reproduced it.
- **code**: what sparkforge's source does, with the file and function. It says how the code works, not how fast.
- **unverified**: everything else. That includes text copied from an older ticket that cites no run, anything from
  model memory, and every inference, even one drawn from measured numbers. For an inference, say which measurements it
  rests on.

Rules for the table:

- **Trace copied ticket text.** If a ticket says something is true and cites no run, look for the run in
  sparkforge-probes and the playbook. If there is none, it is unverified, however often it has been repeated.
- **Bound the gain with arithmetic, and label it.** The DRAM floor for a bandwidth-bound kernel is
  `DRAM bytes / 262.6 GB/s` (the measured peak, `knowledge/gb10.md`), where DRAM bytes are the bytes that actually
  come from DRAM, not every byte the kernel touches. The most a change can save is the kernel's current time minus
  that floor. Use the "in graph" time for step-level gains and say which reference (262.6 GB/s measured peak, 273 GB/s
  spec, 235 GB/s planner) each percentage uses.
  - **Weights in the decode step come from DRAM.** Each weight is read once per step, and a Flash Next step reads
    about 7.3 GB, far more than the 24 MiB L2, so a weight cannot stay in L2 until the next token (unverified
    inference from the byte budget and the L2 size).
  - **Data that may stay in L2 needs a separate bound.** Examples are a small matrix read again within a few MB of
    traffic, activations, and recently written KV. Count only the bytes expected to miss L2 toward the DRAM floor. If
    residency is uncertain, label the floor unverified and add a decision experiment: time the same shape cold (L2
    flushed, or enough rotated copies; `knowledge/gb10.md` warns that 2 copies of a 43.5 MB matrix were not enough)
    and warm. In Nsight Compute, `lts__d_sectors_fill_sysmem.sum` × 32 B gives the bytes actually read from DRAM.
- **Check the plan against GB10's limits** from `knowledge/gb10.md`: shared memory per CTA (two CTAs per SM need each
  under about 49 KB), registers and resident CTAs (the occupancy table), waves on 48 SMs, no `wgmma`/`tcgen05`/TMEM/TMA
  multicast, and what bandwidth the plan's access pattern can reach (a persistent grid-stride loop tops out near
  234–240 GB/s; a one-pass grid with 1,024-thread CTAs over 16 KB chunks reached 262.7 GB/s).
- **Check "Tried, and what happened" first.** If the plan repeats something that already failed, say so and say what
  is different this time.
- **Every unverified or "not yet tried" claim the plan depends on gets a decision experiment**: what to run, on which
  shape, and what result would change the plan. Prefer the cheapest one that settles it (a `bwprobe` variant or
  `verify --bench` before a full decode trace).
- **Cost** means GPU time and whether the experiment needs the spark-5 Flash Next vLLM lane (`vllm_qwen38_next`,
  `:8112`) stopped. Full-model runs (`generate`, an nsys trace of the decode step) stop it. If you are not sure whether
  a run fits beside the lane, count it as a stop. **Ask the user before every stop**, even when the lane is idle and a
  restore script exists; this skill never stops it on its own.

If the plan's main claim is unverified and its decision experiment is cheap, recommend running the experiment before
the ticket is sized, and say what each outcome would mean for the plan.

## Step 3: look up newer published work

Search for published approaches to this kernel class on sm_120 and sm_121 **since the playbook's Last checked date**.
Do it even when the date is recent; a search that finds nothing is still a result.

**First check (no playbook, or a playbook without a Last checked date):** search from 2025-01-01, when sm_120
support first shipped (CUDA 12.8, January 2025). Nothing older targets these GPUs. Write the window you searched
("2025-01-01 to <today>") in the result. It becomes the new playbook's Last checked line.

Where to look, in this order:

1. vLLM, FlashInfer, CUTLASS, TensorRT-LLM, SGLang and llama.cpp pull requests and release notes that name sm_120,
   sm_121, SM12x, GB10 or DGX Spark, for this kernel class.
2. Projects already in the playbooks (for example TensorFold) for new commits since their cited revision.
3. NVIDIA developer forums (DGX Spark / GB10), and papers.

Use WebSearch (`standard` first; `extended` when results are thin, very recent, or niche). Read each source itself
(the PR, the code, the paper), not a summary of it. For each candidate record: the technique in one sentence, the
source, its license, its date, the authors' reported numbers and the GPU they were measured on.

Then check each candidate against GB10 before it goes in the playbook:

- Does it need `wgmma`, `tcgen05`, TMEM, TMA multicast, or more than 101,376 B of shared memory per CTA? Then it does
  not port as written; keep it only as an idea and say why.
- Was it tuned for the RTX PRO 6000 (188 SMs, 1,792 GB/s) or datacenter Blackwell (228 KB shared memory per SM)? Then
  grid sizes, wave counts and tile shapes must be re-derived for 48 SMs and 262.6 GB/s.
- Does it launch with cluster dimensions? On SM12x a cluster launch can cap co-residency (see the M = 1 playbook).
- Does it report more bandwidth than 262.6 GB/s? Check its byte count and whether its weights stay in L2 before
  believing it.
- License: Apache-2.0, MIT and BSD code may be ported with attribution. Anything else (Elastic License, non-commercial,
  no license) is ideas only; copy no code.

## Step 4: write back

1. **On the ticket, if there is one:** post the claims table, the lookup (queries, sources read, the window searched,
   and "nothing newer found" when that is the result) and the recommendation as one Linear comment headed
   `Planning check (gb10-kernel-planning, <date>)`. If the check changes what the ticket should do or its "done when",
   say so to the user and update the ticket's description only with their agreement.
   **With no ticket**, the reply to the user carries all of that instead, and nothing is posted to Linear. If the
   check finds work worth doing, offer to file a ticket for it, and file one only if the user agrees. Playbook
   findings still go to the playbook (item 2).
2. **In the playbook:** add new published work as rows of "Published, not yet tried on GB10" (technique; source,
   license, date; reported result; what it would test here), add open questions with their decision experiments, mark
   stale rows, and move the **Last checked** line forward with the date and the sparkforge commit. Keep every page
   GB10-only, keep the author and license header (`cargo test --test knowledge` checks it), and follow
   `knowledge/README.md` "Updating a page".
3. **Where the playbook edit goes:** in the kernel ticket's own branch and PR when that work is starting; otherwise in
   a small PR for the ticket the check was run on, through Code Factory (`wt switch`, `wt step commit`, `wt ready`).
   Never commit to `main` directly. Code Factory needs a Linear issue for every PR. **With no ticket**, show the
   proposed playbook rows in the reply and ask whether to file a ticket for them (or for the work they point to) and
   open the PR under it.
4. **After measurement (later, under the kernel ticket):** a kernel PR that measures something updates the playbook's
   "Current best" or "Tried, and what happened" rows with the run directory; a probe that settles an unverified claim
   relabels it **measured** and links the run.

## Output

Reply to the user with, in this order:

1. One sentence: whether the plan holds as written, and the one claim it most depends on.
2. The claims table.
3. The lookup: the window searched, queries, what was read, what was kept or rejected and why.
4. Recommended next step, including any decision experiment worth running before sizing, its cost, and whether it
   needs the spark-5 lane stopped (which needs the user's go-ahead).
5. What was written back: the Linear comment link when there is a ticket, and the playbook rows changed and where
   they will land. With no ticket, the proposed playbook rows and the offer to file a ticket.

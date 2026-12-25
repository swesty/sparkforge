# Design

## Context

See proposal.md for why. What the code does today:

- **The decode GEMV sources** in `src/codegen.rs` (`GEMV`, `mx8_source`, `fp4_source`, `hc_source`, and the F9 layer
  in `moe_layer_kernels`) each compute one activation row.
- **The BF16 GEMV:**
  - It stages x in shared memory (2K bytes).
  - Each lane walks 16-byte K chunks `c = lane, lane + 32, ...`.
  - It keeps `acc[RPW]` and finishes with `warp_sum`.
  - The MXFP8 GEMV has the same shape with one row per warp.
- **The NVFP4 GEMV:**
  - It splits K across CTAs (`splits`, computed from the 20-warps-per-SM knee).
  - It merges the partials deterministically in one launch, using arrival counters.
- **The F9 MoE layer:**
  - It runs `moe_router` (top-k per token).
  - Then `moe_mixed_gate_up` and `moe_mixed_down`, which hold one slot per chosen expert (10 for Flash Next) plus the
    shared expert.
  - The combine is `sum_{s<TOPK} w[s] * y_s` in slot (rank) order.
- **The GDN input projection** (`gemv_gdn_in_proj`, MXFP8) fuses the depthwise causal conv1d (kernel 4) and SiLU for
  its q, k and v channels. Each channel's state is its last three projected inputs (`conv_in[row*3..]`), and the
  kernel writes the shifted state to `conv_out`. The z, a and b rows are stored as projected.
- **The 12-bit `lm_head`** (SHA-916, `--bf16-storage bf12`, opt-in) stores BF16 `lm_head` losslessly in 12 bits a
  weight and runs `GEMV_BF12`: 3.89 ms against 5.14 ms for the BF16 GEMV at M = 1 on spark-5.
- **Shape invariance.** Decision 8 of `add-inference-engine/design.md` requires every kernel that runs at M = 1 and at
  M = k + 1 to compute each row with the same reduction partition and order, so greedy output is bitwise the same with
  speculation on and off.
- **Planning context.** `knowledge/playbooks/gemv-m2-5.md` holds the numbers this design leans on:
  - the M = 1 rates in the decode graph (72–91% of 262.6 GB/s);
  - U at M = 5 is 33 (measured);
  - published GB10 evidence that CUDA-core GEMVs hold their bandwidth to about M = 8: vLLM #62956 and llama.cpp #32610,
    neither reproduced here.

## Goals / Non-Goals

**Goals:**

- A width template per kernel class beside an unchanged M = 1 kernel (D2a). The default source, its cache key and
  every M = 1 kernel stay as they are.
- Rows bitwise invariant in M by construction: a row's lane slicing, K-split and reduction order are functions of the
  row and K only. `verify` checks it on every run.
- The GDN conv run token by token inside the projection, with the state after each token kept for rollback (D7).
- A width variant for every BF16 storage form the plan offers, including the 12-bit `lm_head` (D8).
- A grouped verify MoE layer whose bytes follow U, launched with a fixed grid, so one captured graph covers every U.

**Non-Goals:**

- A tensor-core GEMV path, unless the first experiment (D1) demands one for a class.
- Varying M at run time inside one kernel. Each width is its own entry.

## Decisions

### D1. CUDA-core first, gated by a measured experiment

Today's M = 1 GEMVs are latency-bound. They issue on 10–18% of cycles; the measured figure is in the playbook. At
M = 8 the multiply-adds per weight byte rise 8×, and the estimate keeps them under the issue limit (unverified
arithmetic in the playbook). The published GB10 crossover to tensor cores is at 8–9 rows (llama.cpp #32610).

**The experiment:** time `gemv_gdn_in_proj` (MXFP8, 16,480 × 2,560) and `gemv_lm_head` (BF16, 248,320 × 2,560) at
M = 1..8. Build each two ways: as the CUDA-core variant this change builds anyway, and as a throwaway `mma.sync`
version (swap-AB, weights as the 16-row A operand, token rows as B). The `mma.sync` prototype lives in
sparkforge-probes `SHA-979-*`, not in `src/`.

**The rule:** keep CUDA cores for a class unless its variant falls more than 5% below its own M = 1 GB/s at a width in
use (4, 5 or 8) and the `mma.sync` version does not.

**Result (measured 2026-12-20, spark-5, probes:SHA-979-gemv-mma/results/run1):** CUDA cores for both classes.
Weight GB/s as a percentage of the CUDA-core M = 1 kernel in the same run:

| width | `lm_head` CUDA-core | `lm_head` `mma.sync` | `gdn_in_proj` CUDA-core | `gdn_in_proj` `mma.sync` |
|---|---|---|---|---|
| 1 | 100.0 (243 GB/s) | 87.1 | 100.0 (265 GB/s) | 52.9 |
| 4 | 102.9 | 88.0 | 98.4 | 56.4 |
| 5 | 106.2 | 89.2 | 98.9 | 53.8 |
| 8 | 107.2 | 91.3 | 66.9 | 55.3 |

- BF16: the CUDA-core variant holds at 4, 5 and 8, so the rule keeps it.
- MXFP8: the CUDA-core variant falls more than 5% below M = 1 at width 8, but the `mma.sync` prototype is lower still,
  so the rule keeps CUDA cores. The prototype is untuned, and its MXFP8 path is at 53% even at M = 1.
- The MXFP8 width-8 shortfall is not a reason to switch, but it misses the 90% target of 5.2. At M = 7 and 8, 2 CTAs
  fit per SM because of the staged activations. Reading them through L1 recovers M = 8 to 79.1%. This goes to the
  staging question (task 3.2), which is now an occupancy question for every MXFP8 GEMV at M ≥ 6, not only K = 6,144.

**Alternative considered:** `mma.sync` for every width, as in TensorFold, where one kernel serves 1–16 rows. It is
rejected as the default for two reasons:

- To stay bitwise invariant, M = 1 would have to move onto tensor cores too.
- That M = 1 path would then have to match today's 87–91% in-graph rates, which nothing has shown on GB10.

### D2. M extends the accumulator, never the reduction

**Shape of the change.** Each lane keeps `acc[RPW][M]` and loads each 16-byte weight chunk once, then runs the M
multiply-add chains against `xs[m][c]`.

**Why rows stay invariant.** Every `(r, m)` chain sees the same `c` sequence and the same `warp_sum`, so row m of an
M launch performs exactly the operations an M = 1 launch performs on that row.

**Where this applies to each class:**

- **NVFP4:** keeps its plan's `splits`, which are computed from the M = 1 tile count and the knee. They do not depend
  on M, which meets "one K-split per linear" trivially. Partials gain an M dimension.
- **HC down kernel** (one CTA per output row, reading all streams): gains M token rows per CTA. This is the BF16
  kernel only. Since `--bf16-storage auto` became the default (merged from main on 2026-12-23), Flash Next's two HC
  down linears are stored in 12 bits, and their width variants stay `planned` with a note until a 12-bit HC down
  width kernel exists (SHA-1322). `--bf16-storage checkpoint` generates the BF16 width kernels.
- **HC up kernel:** gains M rows per warp output.

**Checking it.** NVRTC contracts `a * b + c` the same way in every instance, but this is checked rather than trusted:
gpu-verification compares each row bit for bit against the M = 1 kernel.

**Alternative considered:** regroup K across rows for wider loads. It is rejected because it breaks decision 8.

### D2a. Separate width templates, not one source (revised 2026-12-21)

The first version of this change asked for one source per class, with today's kernel as its M = 1 instance. That
conflicts with D6: a parametric rewrite of the M = 1 templates changes the default source text and cache key, and puts
M = 1 speed at risk.

**The decision.**

- Each class gets a width template, such as `GEMV_ROWS` for BF16 and `GEMV_MX8_ROWS` with `mx8_dot_rows` for MXFP8.
- The width template repeats the M = 1 kernel's per-row chain: the same chunk order, the same f32 or f64 path choice,
  the same `warp_sum`.
- The M = 1 templates are not edited.

**How equality is enforced.** Bitwise equality is a checked property, not a structural one. `verify` compares every
row of every variant with the M = 1 kernel twice: once with distinct rows, once with all rows equal. A deliberately
leaky copy of one kernel per class must fail on exactly the leaked row.

**Cost.** Two texts per class can drift apart. A drift shows up as a `verify` failure, not as a silent change.

**Alternative considered:** one parametric source per class. It is rejected because it changes the default source.

**Effect on testing.** It also makes an M = 1 timing comparison unnecessary: no M = 1 kernel changes, and a unit test
checks that.

### D3. Rows per warp at a width

Rows per warp can vary with M without changing any row's bits, because a row's reduction does not depend on its
neighbours. The planner picks the first of 4, 2, 1 that:

- satisfies today's M = 1 rule (it divides N and gives at least 4 blocks per SM), and
- keeps `RPW × M ≤ 16` accumulators per lane.

The second condition keeps the kernel near its M = 1 register count. Each step past 64 registers costs a CTA per SM,
as measured in `knowledge/gb10.md`.

The MXFP8 GEMV stays at one row per warp.

### D4. Activations staged per width, with a fit rule and a direct-read rule (revised 2026-12-22)

Staged x grows to M × 2K bytes. Every Flash Next shape fits the 101,376 B per-block limit at M = 8: the largest is
K = 6,144 at 98,304 B. But that leaves one CTA per SM.

**The fit rule.** The planner stages all M rows when M × 2K fits. A variant that does not fit stays `planned` with a
note, which is today's rule extended.

**The direct-read rule (task 3.2).** An MXFP8 variant reads x from global memory through L1 and L2 (no dynamic shared
memory, no staging barrier) when staging would fit fewer than 3 CTAs per SM by shared memory alone:
102,400 / (M × 2K + 1,024) < 3. On Flash Next that is K = 6,144 (`gdn_out_proj`, `qsa_o_proj`) at widths 3–8 and
K = 2,560 (`gdn_in_proj`, `qsa_in_proj`, `shared_gate_up`) at widths 7–8. BF16 variants keep whole staging. The plan
records `staging: direct` on the variant (`GemvPlan::staging`), absent for whole staging so plans without widths keep
their bytes. The direct source is the staged template with its staging block replaced by a pointer to x, so the dot
product, its order and its bits are unchanged.

**Measured (spark-5, four runs of `verify --width-staging`, sparkforge-probes `runs/2026-12-21-SHA-979-widths-staging`
and `-r2`, `runs/2026-12-23-SHA-979-widths-direct-r2`, the generated plan with direct reads, commit `afd5e85`, and
`runs/2026-12-24-SHA-979-widths-merged-auto`, the same plan after merging main, commit `850c42e`),
% of M = 1 GB/s, whole → K-chunked → direct:**

| variant | CTAs/SM staged | run 1 | run 2 | run 3 (generated plan) | run 4 (merged) |
|---|---|---|---|---|---|
| `qsa_o_proj` m5 (K 6,144) | 1 | 73.6 → 82.9 → 92.2 | 67.1 → 82.5 → 91.5 | 71.1 → 82.6 → 79.3 | 74.5 → 82.1 → 87.9 |
| `gdn_out_proj` m5 | 1 | 73.4 → 82.6 → 80.6 | 74.1 → 82.1 → 82.8 | 73.7 → 82.3 → 91.3 | 74.3 → 82.4 → 91.7 |
| `gdn_out_proj` / `qsa_o_proj` m8 | 1 | 56.0 / 56.2 → ~71 → ~69 | 52.9–56.7 → ~70 → ~69 | 55.6 / 56.1 → 69.3 / 70.1 → 68.4 / 68.7 | 55.9 / 56.0 → 69.9 / 69.9 → 68.6 / 68.6 |
| `gdn_in_proj` m8 (K 2,560) | 2 | 63.7 → 88.9 → 86.9 | 67.5 → 90.5 → 86.6 | 67.0 → 90.2 → 84.6 | 68.8 → 90.3 → 85.1 |
| `qsa_in_proj` m8 | 2 | 72.0 → 89.3 → 89.3 | 81.0 → 99.8 → 99.7 | 71.1 → 87.9 → 84.8 | 70.8 → 88.0 → 80.2 |
| `shared_gate_up` m8 | 2 | 56.4 → 54.6 → 53.1 | 56.1 → 55.1 → 53.4 | 55.7 → 53.9 → 53.2 | 55.8 → 53.5 → 52.5 |
| `gdn_in_proj` m6 | 3 | 90.3 → 92.5 → 89.2 | 98.0 → 85.7 → 95.1 | 95.3 → 91.2 → 90.1 | 91.0 → 92.9 → 93.9 |

Every variant and staging kept the M = 1 bits in all four runs. In run 3, all 135 kernel rows of the plan pass, and the
18 direct-planned variants beat whole staging at 16 of 18 widths (by 2.9 to 19.3 points).

**Why direct reads and not K-chunked staging.** Both beat whole staging below 3 CTAs. Between the two, the three runs
are noisy and do not pick one cleanly. At K = 6,144 width 5, direct minus chunked is +9.3, +9.0, −3.3 and +5.8 points
for `qsa_o_proj`, and −2.0, +0.7, +9.0 and +9.3 for `gdn_out_proj` (mean +4.7). At K = 6,144 width 8 the two are within
2 points. At K = 2,560 width 8, chunked is ahead in every run: by 2.0, 3.9, 5.6 and 5.2 points for `gdn_in_proj`, and by
0.0, 0.1, 3.1 and 7.8 for `qsa_in_proj`. Direct reads are kept everywhere because they need no barriers and no new template: chunked staging needed a tile that divides K to avoid 216–255 registers and spills at
K = 2,560 (nvcc 13.0). Inference (unverified): x is at most 96 KB, so it stays in the 24 MiB L2 and the warps' repeat
reads are L2 hits, while the freed shared memory lets 4 CTAs overlap weight reads.

**Counterexamples.** `shared_gate_up` is slower with direct reads than whole staging: at width 8 by about 3 points in
all four runs, and at width 7 by 6.7 and 2.6 points in runs 3 and 4. It is kept under the rule because the shared
expert is about 1% of the step's bytes. At width 8, `gdn_in_proj` would gain 2–6 points from K-chunked staging and
`qsa_in_proj` 0–8 (above). A per-shape choice of chunked staging at K = 2,560 widths 7–8 is left as a follow-up: it
needs a tile that divides K (above). Its gain, estimated from run 3's launch times, is about 0.55 ms of the 73.5 ms
width-8 verify step (0.7%): 13.1 µs × 36 GDN layers plus 6.2 µs × 12 QSA layers (inference from one run).

**What remains below target after D4.** (a) K = 6,144 at width 8 still reaches only about 69% of M = 1 with any
staging. (b) `shared_down` (K 640), `shared_gate_up` and `ple_value_proj` gain nothing from any staging. These have
small grids (N 1,280–2,560), so the suspected cause is too few warps to hide latency once each carries M
accumulators (unverified). Both go to SHA-1313, the tensor-core path, and are recorded in the PR with their numbers.

### D5. The grouped verify MoE layer

**Router.** `moe_router` at width M computes the M × 512 router logits with the D2 BF16 extension, then a top-k per
row identical to M = 1's. It also writes:

- `ids[M][TOPK]` and `w[M][TOPK]`, as M = 1 does per row;
- a distinct-expert list, `uniq[U]` in ascending expert id;
- for each distinct expert, a row mask (M ≤ 8 bits) and each row's slot in that expert's output.

**Gate/up and down.** These run a fixed grid sized for U_max = min(M × TOPK, experts), which is 50 at M = 5 and 80 at
M = 8.

- A CTA group with index ≥ U exits after reading U.
- Each live group reads its expert's tiles once and computes the rows in its mask. It uses that expert's K-split from
  the M = 1 plan, so each (row, expert) product is bitwise the M = 1 product.
- The shared expert is read once and serves all M rows.

**Combine.** Each row combines as `sum_{s<TOPK} w[row][s] * y[row][s]` in that row's slot order, which matches M = 1.

**As built (code; not yet run on a GB10).**

- The router publishes `groups`: groups[0] = U, then for each of U_max groups its expert (ascending, −1 past U)
  and each row's slot in it (−1 for a row that did not select it). This replaces the row mask.
- Gate/up and down take `groups` in place of `ids`. Unit u maps to (tile, group, split) as M = 1 maps it to
  (tile, slot, split), with U_max in place of TOPK.
- Split partials are per (row, slot), M × the M = 1 workspace. A gate/up counter is per (group, tile pair).
  The down counter's target is U × splits plus the 8 shared arrivals, read from groups[0], so an idle warp neither
  reads weights nor arrives.
- Registers (nvcc 13.0, sm_121a, no spills): gate/up uses 107 at M = 2, 172 at M = 5 and 250 at M = 8, against
  78 at M = 1; down uses 77, 106 and 128, against 62. At 250 registers a 256-thread CTA fits once per SM.
  Task 4.3's bench decides whether that occupancy costs bandwidth.

**Byte accounting.** Expert bytes are U × per-expert bytes. Verification reports them with the U of the recorded
routes (`SHA-979-expert-overlap/expert-ids.tsv.gz`), not with uniform draws.

**Alternatives considered:**

- One slot per (row, expert) pair, with no grouping. It reads M × TOPK experts per layer: 50 × 132.7 MB = 6.6 GB
  at M = 5 against 4.4 GB grouped at U = 33, and 10.6 GB at M = 8.
- Persistent CTAs dealing experts. This is deferred to an open question; the fixed grid is simpler to capture.

### D6. Widths are a plan option, default empty

`PlanOpts` gains `verify_rows: Vec<u32>`, each in 2..=8, sorted and de-duplicated. The CLI flag is
`--verify-rows 4,5,8`.

With no widths, the plan JSON omits the field, and the generated source and cache key are byte-identical to today's.
This is the same guarantee the hybrid change gave dense plans. Entries are named `gemv_<linear>_m<M>`,
`moe_router_m<M>`, `moe_mixed_gate_up_m<M>` and so on.

### D7. The GDN conv runs token by token inside the width-M projection

**Why the conv can stay fused.** Across the M tokens of a verify step the conv is a sequence: token m reads the
projections of tokens m − 1, m − 2 and m − 3, or the incoming state for the first ones. The MXFP8 GEMV runs one row
per warp, so after its M `warp_sum`s lane 0 holds all M projections of its channel.

**What lane 0 does.** Lane 0 runs the M = 1 epilogue M times in order, in registers:

- the same f32 sum, oldest first, then SiLU;
- the state shifts by one per token;
- token m's output goes to `y[m*N + row]`;
- the state after token m goes to block m of `conv_out`, which is M blocks in the M = 1 state layout.

**What the runtime does.** A runtime that accepts j tokens passes block j − 1 as the next step's `conv_in`. Rollback
is a pointer choice, with no recompute and no extra kernel.

**Cost.** M × 3 BF16 values per conv channel written, small beside the weight stream.

**Row invariance.** Each conv row's output equals the output of M chained M = 1 launches (gpu-verification). Row m
does depend on rows below m, so the "whatever the neighbours" clause excludes these channels.

**Coordination.** The block layout is the contract SHA-775's rollback consumes, so it is posted on SHA-775 before
task 3.5 lands.

**Alternatives considered:**

- Store the projection and run a separate M-token conv kernel. It adds a launch and a round trip through memory per
  GDN layer.
- Write only the final state. Rollback would then need the rejected tokens' projections to undo the shifts.

### D8. A 12-bit width variant of `lm_head`

`lm_head` is the largest GEMV in the step: 1.27 GB in BF16, 0.95 GB in the 12-bit form. Without a 12-bit width
variant, a verify step with `--bf16-storage bf12` would fall back to reading the BF16 bytes.

**Shape of the kernel.** `GEMV_BF12` gains the D2 shape:

- `decode8` rebuilds each weight's BF16 bits once per chunk;
- then M multiply-add chains run against `xs[m]`, with `acc[RPW][M]`;
- rows per warp come from D3.

**Register risk (unverified).** The M = 1 kernel runs at 80 registers, which allows 3 CTAs per SM. 90 registers would
cost one CTA (SHA-916). If a width's registers drop a CTA per SM, the planner takes the next smaller rows per warp, and
the run records it.

**As built (compile and measured, spark-5).** The compile was nvcc 13.0 (`-arch=sm_121a --use_fast_math -cubin -Xptxas
-v`) on the `--bf16-storage bf12 --verify-rows 2..8` emit of commit `66d0bb4`; `verify` compiles with NVRTC, so the
counts are a proxy.
- Rows per warp 4 (M = 2..4): 108, 112 and 116 registers, no spills.
- Rows per warp 2 (M = 5..8): 76, 80, 80 and 80 registers; M = 7 and M = 8 spill 8 and 16 bytes.
- The M = 1 kernel, unchanged here: 80 registers, 40 bytes of spill stores.
- Measured in `runs/2026-12-21-SHA-979-widths-bf12-fix`, with M = 1 at 230 GB/s: M = 2..4 ran at 217, 218 and
  209 GB/s; M = 5..8 ran at 229–232 GB/s.
- The fallback above is built. The planner reads a register table for the 12-bit width kernel, measured with nvcc
  13.0 ptxas on spark-5 for `lm_head` (K = 2,560) by sparkforge-probes `SHA-979-widths/bf12-rpw-regs.sh`:

  | rows per warp | M = 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|
  | 4 | 108 | 112 | 116 | — | — | — | — |
  | 2 | 64 | 64 | 72 | 76 | 80 | 80 | 80 |
  | 1 | 48 | 48 | 48 | 55 | 58 | 57 | 64 |

  CTAs per SM for a 256-thread block are the smallest of three limits: registers (rounded up to a multiple of 8 a
  thread, out of 65,536), shared memory (M × K × 2 bytes plus the 1 KB reserved per block, out of 102,400 B) and
  1,536 threads per SM. The planner keeps the M = 1 kernel's 3 CTAs per SM, or the most any allowed choice reaches
  when shared memory caps them all, and takes the largest allowed rows per warp that does. Every 12-bit width then
  takes 2 rows per warp: widths 2..4 move from 2 CTAs per SM to 4, 4 and 3, with a plan note each.
- Counterexample (measured): shared memory holds widths 7 and 8 to 2 CTAs per SM at either rows per warp, and they
  ran at 229 GB/s, 99.6% of M = 1. So a lost CTA does not explain the 5–9% loss at widths 2..4 on its own
  (unverified), and the fallback's gain is a prediction until spark-5 measures it (task 3.7).
- `verify` records each width row's registers and CTAs per SM as NVRTC compiled it, and for a 12-bit row whether they
  match the plan's.
- Measured with the fallback (spark-5, sparkforge `66899f7`, sparkforge-probes `runs/2026-12-21-SHA-979-widths-bf12-fallback`):
  at 2 rows per warp every width ran at 99.2–102.5% of the 12-bit M = 1 kernel (228–236 GB/s against 230), and widths
  2..4 rose from 91.0–95.1%. NVRTC compiled every width at 64 registers (nvcc: 64–80), so at M = 4 its build fits 4
  CTAs per SM where the plan assumed 3; the choice is the same. The run does not separate the two things the move
  changed (CTAs per SM and rows per warp).

**Checks.** `verify` compares each row with the 12-bit M = 1 kernel bitwise. It times the variant over packed bytes
against that kernel.

## Risks / Trade-offs

- **[Risk] A width template drifts from its M = 1 kernel's arithmetic.** → Mitigation: the bitwise row check on every
  `verify` run, with distinct rows, equal rows and a leak control that must fail.
- **[Risk] Register growth at M = 8 drops a CTA per SM.** → Mitigation: the D3 cap on accumulators. The bench records
  registers per thread and CTAs per SM for each variant from the loaded function's attributes (the occupancy API).
- **[Risk, measured] MXFP8 variants fall below the targets at M ≥ 6, and the K = 6,144 projections already at
  M = 5.** For example, `gdn_in_proj` is at 66.9% of M = 1 at width 8 (D1). → Mitigation: D4's direct-read rule
  (task 3.2) lifts the variants that staging held below 3 CTAs per SM. The shortfalls that remain are listed in D4
  with their suspected causes and go to SHA-1313.
- **[Risk] The per-token conv-state layout does not fit SHA-775's rollback.** → Mitigation: the layout is agreed on
  SHA-775 before task 3.5 lands.
- **[Risk] U varies 25–46 per layer and step to step**, so a fixed U_max grid idles CTAs. → Mitigation: idle groups
  exit after one read of U. Their cost is measured as the gap between GB/s at the recorded U and GB/s at U_max.
- **[Trade-off] Separate entries per width multiply NVRTC compile time and module size.** Only the widths asked for are
  generated.

## Migration Plan

Nothing migrates. The default plan is unchanged, and no engine path launches a variant until SHA-775 or SHA-884 wires
one in. Rollback is a revert.

## Open Questions

- **Whole staging, K-chunked staging, or reading x through L1 or L2: resolved, see D4.** MXFP8 variants read x
  directly below 3 CTAs per SM; everything else stages whole.
- **Fixed grid against persistent CTAs: resolved, the fixed grid stays.** The idle cost was measured as the gap between
  the layer's GB/s at recorded U and at U_max on the same grid, in three spark-5 runs (sparkforge-probes
  `runs/2026-12-21-SHA-979-widths-all-fix`, `-widths-bf12-fix`, `-widths-all`). At M = 5 the gap was −0.5%, 0.0% and
  +0.9%. At M = 8 it was +0.5%, +1.0% and +14.6%. The 14.6% came from the bf12 run, where storage does not touch the
  MoE weights, and the other two runs do not reproduce it, so it reads as timing noise (unverified). At M = 2..7 the
  gaps were between −3.4% and +6.9%; only M = 2 and M = 3 went past 5%, each in one or two of the three runs. The
  proxy cannot separate idle warps from lower occupancy at small U. The design's 5% threshold is not crossed at the
  target widths (5 and 8), so persistent CTAs are not built. The falsifying test is an exact-U grid (a plan with
  `u_max = U`) timed against the U_max grid at M = 8, U = 53.
- **U at M = 8 on real routes: measured.** U = 53 at M = 8 and U = 33 at M = 5 (layer 20, replays 2280..2287 of
  `SHA-979-expert-overlap/expert-ids.tsv.gz`). The layer at recorded U ran at 197–201 GB/s at M = 8 and 222–223 GB/s
  at M = 5, against 235 GB/s for the M = 1 layer. It took 1.38–1.46× less time than 8 back-to-back M = 1 layers and
  1.52–1.56× less than 5. The GB/s drop with M is per-row work and register pressure (gate/up 250 registers at
  M = 8), not idle cost.

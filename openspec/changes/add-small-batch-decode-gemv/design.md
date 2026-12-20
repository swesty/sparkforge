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

- One source per kernel class, with M as a `constexpr`. The M = 1 instance replaces today's kernel and runs at least as
  fast, within 2%.
- Rows bitwise invariant in M by construction: a row's lane slicing, K-split and reduction order are functions of the
  row and K only.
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
- **HC down kernel** (one CTA per output row, reading all streams): gains M token rows per CTA.
- **HC up kernel:** gains M rows per warp output.

**Checking it.** NVRTC contracts `a * b + c` the same way in every instance, but this is checked rather than trusted:
gpu-verification compares each row bit for bit against the M = 1 kernel.

**Alternative considered:** regroup K across rows for wider loads. It is rejected because it breaks decision 8.

### D3. Rows per warp at a width

Rows per warp can vary with M without changing any row's bits, because a row's reduction does not depend on its
neighbours. The planner picks the first of 4, 2, 1 that:

- satisfies today's M = 1 rule (it divides N and gives at least 4 blocks per SM), and
- keeps `RPW × M ≤ 16` accumulators per lane.

The second condition keeps the kernel near its M = 1 register count. Each step past 64 registers costs a CTA per SM,
as measured in `knowledge/gb10.md`.

The MXFP8 GEMV stays at one row per warp.

### D4. Activations staged per width, with a fit rule

Staged x grows to M × 2K bytes. Every Flash Next shape fits the 101,376 B per-block limit at M = 8: the largest is
K = 6,144 at 98,304 B. But that leaves one CTA per SM.

**The rule.** The planner stages all M rows when M × 2K fits. A variant that does not fit stays `planned` with a note,
which is today's rule extended.

**Deferred.** Whether K-chunked staging or L2 reads beat whole staging at large M × K is an open question below. It is
deferred because it does not change the specs: the requirement fixes the fit rule and the speed targets, not the
staging scheme.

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

## Risks / Trade-offs

- **[Risk] The M = 1 instance of the new source is slower than today's kernel** because the loop structure changes.
  → Mitigation: the task times the parent commit's build and the new build back to back on spark-5 with
  `tools/save-run.sh`, and an M = 1 regression above 2% fails the task.
- **[Risk] Register growth at M = 8 drops a CTA per SM.** → Mitigation: the D3 cap on accumulators. The bench records
  registers per thread for each variant from the NVRTC compile log.
- **[Risk] The CUDA-core variant falls off at M = 8 for BF16 `lm_head`.** → Mitigation: the D1 experiment decides
  before broad implementation. The fallback is `mma.sync` for that class at all widths, with M = 1 moving with it.
- **[Risk] U varies 25–46 per layer and step to step**, so a fixed U_max grid idles CTAs. → Mitigation: idle groups
  exit after one read of U. Their cost is measured as the gap between GB/s at the recorded U and GB/s at U_max.
- **[Trade-off] Separate entries per width multiply NVRTC compile time and module size.** Only the widths asked for are
  generated.

## Migration Plan

Nothing migrates. The default plan is unchanged, and no engine path launches a variant until SHA-775 or SHA-884 wires
one in. Rollback is a revert.

## Open Questions

- **Whole staging, K-chunked staging or L2 reads** for `gemv_gdn_out_proj` and `gemv_qsa_o_proj` (K = 6,144) at
  M ≥ 5. This is measured during the MXFP8 task and decided by the 95%/90% targets. It does not change the specs.
- **Fixed grid against persistent CTAs** for the grouped MoE layer if the idle cost at recorded U exceeds 5%. It is
  measured during the MoE task.
- **U at M = 8 on real routes.** It is computed from the existing route dump when the MoE bench runs, and reported, not
  assumed.

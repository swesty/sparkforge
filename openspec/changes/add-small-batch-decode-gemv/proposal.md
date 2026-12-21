# Proposal

## Why

Speculative decoding on the batch-1 engine verifies several tokens in one target pass:

- MTP with k = 4 drafts verifies M = 5 rows (SHA-775).
- DFlash2 with a block of 4 or 8 verifies M = 4 or 8 rows (SHA-884).

Every decode GEMV in sparkforge takes exactly one activation row today (`plan_gemv`, `plan_gemv_mx8`, `plan_gemv_fp4`,
`plan_gemv_hc` and `plan_moe_mixed` in `src/plan.rs` have no row count). A verify pass would therefore cost about M
decode steps. With weights read once for all rows it costs about one.

Speculation is capstone target 3, ordered 2026-12-18, and both drafters are being built. Neither drafter can be
measured in sparkforge until these variants exist.

## What Changes

- **Planning:**
  - A plan option takes the verify widths to build: any set of M in 2..8.
  - Every decode GEMV class the Flash Next step uses gets a plan per width.
  - The default is no widths, so every existing plan, plan JSON and cache key stays byte-identical.
- **Codegen:** each kernel class gets a width template beside its M = 1 template.
  - Each `gemv_<linear>_m<M>` variant computes every row with the M = 1 kernel's per-row arithmetic (lane slicing,
    K-split, multiply-add order, shuffle order), so a row's output is bitwise the same at every M. This is decision 8
    of `add-inference-engine`: greedy output must not change when speculation is on.
  - The M = 1 kernels are not touched: their source text is the same with or without widths, and `verify` checks
    every row of every variant bit for bit against them.
- **Kernel classes covered:**
  - BF16 GEMVs: `lm_head`, the PLE key and value projections, `moe_router`. `lm_head` also in the lossless 12-bit form
    from SHA-916 (`--bf16-storage bf12`).
  - MXFP8 GEMVs: the GDN and QSA input and output projections. The GDN input projection keeps its fused causal conv1d,
    run token by token, and writes the conv state after each token so a rejected draft can be rolled back.
  - The three HyperConnection mixer kernels.
  - The F9 mixed MoE layer: router top-k per row, a grouped gate/up and down that reads each distinct expert once for
    the rows that picked it, and the per-row combine in the same slot order as M = 1.
- **Verification:**
  - Each variant is checked against the f64 reference.
  - Each row of an M launch is checked bit for bit against the M = 1 kernel on that row.
  - `--bench` reports each variant's GB/s next to the same kernel's M = 1 GB/s from the same session. Experts are
    reported as U × per-expert bytes, with U taken from recorded routes.
- **Decision experiment first:**
  - The CUDA-core path is the default design.
  - Before the variants are built broadly, `gemv_gdn_in_proj` (MXFP8) and `gemv_lm_head` (BF16) are timed at
    M = 1..8 as CUDA-core and as `mma.sync` versions.
  - Tensor cores are adopted only for a class where the CUDA-core version falls more than 5% below its M = 1 GB/s at
    the widths in use (design.md).

**Expected GB10 effect.**

- **Dense weights:** read once per verify step, about 6.0 GB, the same as at M = 1.
- **Target for each dense variant:** at least 95% of its own M = 1 GB/s at M = 5, and at least 90% at M = 8. Measured
  with `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --bench --verify-rows 4,5,8` on spark-5, weights rotated
  out of L2.
- **Routed experts:** bytes follow U, the number of distinct experts per layer, at about 2.76 MB per expert per layer.
  - At M = 5, U is 33 (measured, SHA-979 expert-overlap), so about 4.4 GB.
  - A whole M = 5 verify step then reads about 10.4 GB, a floor of about 39.6 ms at 262.6 GB/s. A plain step reads
    7.34 GB, a floor of 27.9 ms.
  - U at M = 8 has not been measured. An estimate of about 50 gives about 12.6 GB and about 48 ms (unverified).
- **Break-even:** a verify step at its floor beats plain decode once each step emits about 1.4 tokens at M = 5. vLLM's
  MTP k = 4 on this checkpoint emits 3.04 per step across code, math, prose and chat (measured 2026-12-18,
  sparkforge-probes `SHA-884-dflash2-acceptance`).
- **End-to-end tok/s** is measured in SHA-775 and SHA-884, which use these kernels.

## Non-goals

- The speculative runtime: drafting, acceptance, rejection sampling, GDN snapshot and rollback, and graph capture of a
  draft and verify step (SHA-775, SHA-884).
- M > 1 for the non-GEMV kernels: the GDN recurrence, QSA attention and indexer, the PLE gather, RMSNorm and the
  residual add. Their verify work belongs to SHA-775.
- The DFlash2 drafter's own forward pass (SHA-884).
- Request batching (B > 1, paged KV), which stays in SHA-753.
- Widths above 8, and the prefill GEMM.
- Changing any M = 1 kernel. Its source text is the same with or without widths.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`:
  - verify widths as a plan option;
  - per-width plans for the BF16, MXFP8, HyperConnection and mixed-MoE decode kernels;
  - shared-memory and register limits applied at each width;
  - a K-split that does not depend on M;
  - a grouped expert plan sized for the largest possible U.
- `kernel-codegen`:
  - per-width entries from width templates beside unchanged M = 1 kernels;
  - row-invariant reductions;
  - the GDN input projection's conv run token by token, with a state block per token;
  - 12-bit width variants for linears stored in the 12-bit form;
  - the verify MoE layer reads each distinct expert once and combines per row in slot order.
- `gpu-verification`:
  - per-width checks against f64;
  - bitwise row equality against M = 1;
  - per-width timing against M = 1 in the same session;
  - expert bytes reported with U from recorded routes.

## Impact

- **Code:** `src/plan.rs` (`PlanOpts`, the GEMV and MoE planners), `src/codegen.rs` (the GEMV, MXFP8, HC and F9 MoE
  sources and their entries), `src/verify.rs` (checks and bench), `src/main.rs` (the `--verify-rows` flag on `plan`,
  `generate` and `verify`), and new tests under `tests/`.
- **Knowledge:** `knowledge/playbooks/gemv-m2-5.md` records the experiment and the variants' numbers.
- **Unchanged:** existing plans, generated sources and cache keys when no widths are given. The engine's decode step
  (`src/engine/`) does not launch a variant until SHA-775 or SHA-884 does.
- **Dependencies:** none new.

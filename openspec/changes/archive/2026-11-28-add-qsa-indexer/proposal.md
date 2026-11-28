# Proposal

## Why

Each QSA (Qwen Sparse Attention) query in Qwen3.8 Flash Next attends to at most 2,051 positions: 512 groups of 4 tokens chosen by a learned indexer, plus up to 3 trailing tokens. Sparse attention can't run without that selection, and sparkforge had no indexer kernel (SHA-771). The issue left four unknowns: the compression operator, the scoring function, the indexer cache dtype, and whether RoPE applies to indexer keys.

b12x 1.5.0 (Apache-2.0), the serving library on the fleet, answers all four in its `attention/qsa/reference.py` oracles and its kernel contract:
- **Compression:** the f32 mean of each group's 4 raw keys, rounded to bf16, then Gemma RMSNorm.
- **RoPE:** partial NeoX RoPE (64 of 128 dims) at the group's first position. The index query gets the same RMSNorm, with one weight shared by its heads, and RoPE.
- **Score:** `Σ_h relu(q_h·k_g)/√128`.
- **Selection:** stable descending, so an exact tie goes to the lower group id.
- **Cache dtype:** bf16, since the contract requires it. The planner had assumed FP8.

## What Changes

- **Planner:**
  - A `QsaIndexerPlan` for hybrid plans: heads, head dim, compress ratio, group budget, selection width, rotary dim, maximum groups, and score CTAs (2 per SM).
  - It is None for shapes the kernels don't cover: a head other than 128, more than one key head, an odd or too-large rotary dim, or a group budget over 1,024.
  - Indexer keys are counted as bf16 (2 bytes per element) in the KV bytes per token and the context scan: about 7.388 GB per token at 32K for Flash Next, up from 7.375.
- **Codegen:** for a hybrid plan with an indexer plan, two kernels replace the planned `qsa_indexer_score_topk` entry.
  - `qsa_index_prep` (one block of 128):
    - index-query RMSNorm and RoPE;
    - the raw key ring (4 slots);
    - when a group completes, its compressed representative.
  - `qsa_index_select` (96 CTAs × 256):
    - every warp scores eligible groups;
    - the last CTA selects the best 512 exactly by a 64-bit key, score order then inverted group id;
    - it threshold-searches 256 sorted samples, counting and compacting candidates in one pass;
    - it radix-selects the best 512 candidates in shared memory, then sorts them;
    - an 8-bit radix select over all scores is the fallback if the search misses;
    - it writes 2,051 positions (4 per group in score order, the trailing tokens, then -1), and resets its counter.
  - NaN scores rank above every number and -0 equals +0, as torch's sort treats them.
- **CPU reference:** `qsa` (host-only), a port of the b12x oracles, with tests for ties, NaN and signed zeros, the trailing tokens, short contexts, scoring, RMSNorm and RoPE.
- **`verify`:**
  - Prep is checked against the CPU reference over two groups from position 0 and two ending at the last position.
  - Select is checked at contexts 1, 5, 2,051, 32,768 and 262,144:
    - scores against f64 (scaled error);
    - the selection exactly equal to the reference selection of the GPU's scores;
    - exact ties planted at the threshold and at the top;
    - a second launch giving the same result.
  - With `--bench`, timings rotate through key copies that don't fit in L2.

## Impact

- Code: `src/plan.rs`, `src/codegen.rs`, `src/qsa.rs` (new), `src/verify.rs`, `src/lib.rs`.
- Tests: `tests/qsa.rs` (new), and `tests/flash_next.rs` updated for the generated indexer kernels and bf16 key bytes.
- The plan JSON of hybrid models gains `qsa_indexer`; dense plan JSON is unchanged.

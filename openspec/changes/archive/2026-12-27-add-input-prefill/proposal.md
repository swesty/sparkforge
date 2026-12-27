# Proposal: prefill kernels for Flash Next's token embedding and PLE stage

## Why

sparkforge can embed a token and apply Flash Next's n-gram table (PLE, layer 1) for one token at a time only.
`engine::prefill::ChunkPlan` lists both stages as missing, so nothing after them can run on a prompt chunk. Running the
decode kernels per token is not an option: the key and value projections alone take about 215 and 56 µs a token
(measured, `verify --bench`), about 4.4 s for 16,384 tokens (arithmetic).

## What Changes

- **Plan.** A hybrid model with a BF16 embedding, a packed NVFP4 n-gram table and BF16 key and value projections gets an
  `input_prefill` plan: two BF16 GEMM tiles, block counts, and the convolution's shape. Any other model gets a note or,
  without a PLE, nothing.
- **Kernels.** `embed_prefill`, `ple_prefill_gather`, `gemm_ple_key_proj`, `gemm_ple_value_proj`, `ple_prefill_apply`
  and `ple_prefill_commit`, for 1 to T tokens, with decode's BF16 rounding points.
- **Host call.** `input_prefill::InputPrefill` checks every buffer's size, alignment and overlap before launching.
- **Chunk plan.** The stage's scratch joins the chunk arena, and `embedding` and `PLE` leave the missing list.
- **Verification.** Each kernel against f64, a split chunk against a whole one, and both against the decode kernels.

## Non-goals

Reading table rows from disk, hashing tokens into rows, the resident-table mode, wiring the kernels into `generate`
(SHA-1361's work), and speculative-decoding widths.

## Impact

`src/plan.rs`, `src/codegen.rs`, `src/input_prefill.rs`, `src/engine/prefill.rs`, `src/verify/input_prefill.rs`. Flash
Next's plan.json and generated source change; the other shipped configs' stay byte-identical.

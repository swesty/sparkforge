## 1. Guard

- [x] 1.1 `codegen::unchecked_kernels` returns the generated kernels missing from a checked set, in manifest order; planned kernels never count.
- [x] 1.2 `verify` records every row's kernel name, marks the entries behind `attn_decode (split+combine)` and each `moe layer` path, and after the last check adds a failing row for each unchecked kernel, saying whether it was loaded.
- [x] 1.3 `codegen::unchecked_rows` builds the rows `verify::run` appends (infinite error, loaded or not), so the row text and failure are host-tested.
- [x] 1.4 Host test over the four shipped plans (Llama 3.1 8B, Qwen3-30B-A3B BF16 and NVFP4, Flash Next): no kernel unchecked with a row for each, any removed kernel named, a two-kernel row name covering neither, planned GEMMs never named, and a synthetic run missing one check's row and one loaded function getting a failing row for each.

## 2. Verification

- [x] 2.1 GB10: `verify` passes for Flash Next, Llama 3.1 8B, Qwen3-30B-A3B BF16 and Qwen3-30B-A3B NVFP4 with the guard on, and no row says "generated, but" (21, 51, 35 and 30 rows).
- [x] 2.2 GB10: with one generated kernel's check made to return without a row, `verify` fails with a row naming that kernel (`silu_mul` on Llama 3.1 8B; main without the guard passes the same run with no `silu_mul` row).

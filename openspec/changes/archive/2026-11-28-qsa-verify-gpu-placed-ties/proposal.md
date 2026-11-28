## Why

codex-review approved the QSA indexer hardening (PR #36) with four follow-ups (SHA-848). The cutoff tie was placed by f64 scores but checked on the GPU's f32 scores, so a group rounding across the cutoff could fail a correct kernel. The timed select launches were never checked, so a dirty counter during `--bench` could go unseen. The select kernel's shared-memory size was summed in u32 and could wrap below the limit. The subnormal pooling test built its fixture with `f32::powi`, which a toolchain could turn into zeros.

## What Changes

- `verify` places the top and cutoff ties by the GPU's own scores of the keys (one launch before planting); a copied key takes its source's score exactly.
- With `--bench`, the output starts as a sentinel, and after timing the counter must be 0 and the output the selection.
- `qsa_select_smem_bytes` sums in u64.
- The subnormal pooling test uses exact bf16 bits (0x0008 in, 0x0002 out).

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/verify.rs`, `src/plan.rs`, `tests/flash_next.rs`, `tests/qsa.rs`. No kernel changes.

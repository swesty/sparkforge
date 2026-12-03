# Proposal

## Why

The HyperConnection down kernel (`gemv_hc_down_inject`, 96 launches per Flash Next decode token, plus `gemv_hc_down_final`) was the slowest large GEMV in the step relative to its bytes: 198 GB/s in the decode graph, 0.89 ms per token over the bandwidth floor.

A spark-5 prototype of the same 6.64 MB GEMV split that cost three ways:
- 3.2 µs per launch for redoing each stream's combine and norm in 41 CTAs, plus the last-CTA merge of stream partials;
- 1.4 µs for reading scattered 5 KB row slices instead of whole rows;
- about 1.3 µs to pure streaming.

## What Changes

- The down kernels run one CTA per output row, with `hidden / 8` threads (320 for Flash Next). Each CTA:
  - loads its whole contiguous row (all streams) into registers before the programmatic dependent launch wait;
  - combines and normalizes every stream itself;
  - writes its output row directly.
- **BREAKING (kernel ABI):** the down kernels drop their `partial` and `count` arguments. No stream partials, arrival counters or last-CTA merge remain, so the decode runtime no longer allocates or binds HyperConnection partials and counters.
- The planner's down-kernel preconditions change:
  - `hidden` a multiple of 256, and `hidden / 8` at most 1024 threads, so `hidden` is at most 8192;
  - at most `streams` injection rows.

  This replaces the earlier 48 KB static-shared-memory stream limit.
- The up kernel (`gemv_hc_up`) is unchanged.

Measured effect on GB10 (spark-5):
- **In isolation** (`sparkforge verify --bench`): `gemv_hc_down_inject` 31.1 → 29.1 µs per launch (213 → 228 GB/s), and `gemv_hc_down_final` 31.5 → 28.7 µs, at an unchanged error. One mixer (down + up) 62.6 → 58.2 µs, inside its 61.9 µs budget.
- **In the decode graph** (`generate` at position 4096, against the same build without this change): the step is unchanged.
  - Decode measured 29.95 tok/s, against 29.75–29.94 for the base build across two sessions.
  - In the node-level trace, `gemv_hc_down_inject` starts about 1 ms per step later relative to its predecessor's end, so its critical-path time rises by 1.08 ms per step. The kernels before it (`moe_mixed_down`, `gemv_gdn_out_proj`, `gemv_qsa_o_proj`) run faster by about as much.
  - The isolated gain is absorbed by the overlap between kernels, not lost.
- **Greedy tokens change.** The new reduction order moves an rrms or a down output by an ulp, and greedy decode follows the flip. At position 4096 the answer is identical through `<|endoftext|>`; the 32-token smoke prompt differs from token 11. Each build reproduces its own tokens.

Why land it with no step gain:
- The kernel is simpler: no stream partials, arrival counters or last-CTA merge, and the decode arena loses that scratch.
- Removing the counter also removes one of the hazards programmatic dependent launch has to order: a counter that the next launch's CTAs must not touch before their wait.
- The isolated speedup becomes a step gain once the window it shares with its predecessor gets shorter.

## Non-goals

- Changing `gemv_hc_up`: its wave tail and barrier stalls are separate work on the same ticket.
- Changing the mixer's math or rounding: combine, grouped RMSNorm and the down projection keep their definitions, and the reference is unchanged.
- A separate normalization kernel: the prototype measured a 4-CTA pre-pass plus a PDL-launched GEMV at 28.15 µs, against 28.81 µs for the fused kernel chained with PDL. That is within noise, and the pre-pass would cost a new launch per mixer.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: the down kernels' grid, block and workspace, and their shape preconditions.
- `kernel-codegen`: the down kernel's arguments and the removal of the stream-partial merge requirement.

## Impact

- **Code:**
  - `src/codegen.rs`: the `HC_DOWN` template and `HC_DOWN_ARGS`.
  - `src/plan.rs`: `plan_gemv_hc`, `HcGemv` loses its workspace fields.
  - `src/engine/binding.rs` and `src/engine/arena.rs`: no `hc_partials` or `hc_counters` scratch.
  - `src/verify.rs`: the down launches.
  - Tests: `tests/hc.rs` and `tests/flash_next.rs`.
- **Runtime:** the decode arena shrinks by the partials and counters (5,184 + 164 bytes for Flash Next).
- **Verification:** the `gpu-verification` HyperConnection checks are unchanged. Both down kernels still report a bitwise identical replay, and `hc_mixer` is still timed against its budget.

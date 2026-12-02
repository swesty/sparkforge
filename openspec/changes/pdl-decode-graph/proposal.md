# Proposal

## Why

At batch 1 each Flash Next decode token runs 525 kernels, 474 of them memory-bound. The gaps between kernels total only 0.055 ms per step. The cost that remains sits inside each kernel's busy time: its CTAs ramp up while the previous kernel's last, partly empty wave drains. Many decode GEMVs run 1.1–1.4 waves on 48 SMs, so those tails are long.

Programmatic dependent launch (PDL) lets a kernel's CTAs be scheduled before the previous kernel finishes. They wait with `griddepcontrol.wait` before reading anything the previous kernel writes. Decode weights never depend on an earlier kernel, so a kernel can stream its weights while its predecessor drains.

## What Changes

- **Codegen:** every Flash Next decode kernel calls `pdl_entry()`, which is `griddepcontrol.launch_dependents` then `griddepcontrol.wait`.
  - The HyperConnection down and up kernels load their weight slices into registers before it.
  - The MXFP8 and BF16 GEMVs prefetch each CTA's contiguous weight rows into L2 before it.
  - Every other kernel waits first. That includes the MoE kernels, whose expert addresses come from the router's output.
  - `Generated.pdl` lists the kernels whose body waits.
- **Runtime:** `DecodeGraph::capture` gives each listed launch a programmatic edge from the previous kernel node, and checks that the captured graph has one programmatic edge per listed launch after the first, which has no predecessor.
  - `generate --no-pdl` captures plain edges, for A/B runs.
  - Without a programmatic edge the wait returns at once, so `verify` and the dense path behave as before.

Measured on spark-5 (GB10, CUDA 13.0), decode at position 4096, against the same build with `--no-pdl`:
- Untraced: 29.88 tok/s against 29.35 and 29.42, which is −0.56 ms per token (−1.7%).
- Node-level trace: mean step span 33.33 ms against 34.21.
- Greedy output tokens are identical in every run.

## Non-goals

- Moving the MoE kernels' expert loads ahead of the wait. Their addresses depend on the router's output, so that needs a different ordering (separate work).
- PDL on the dense (Llama, Qwen3-30B-A3B) decode graphs.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-codegen`: decode kernels wait for their predecessor, and only weights may be read before the wait.
- `gpu-runtime`: the Flash Next decode graph captures programmatic edges, and `--no-pdl` turns them off.

## Impact

- **Code:**
  - `src/codegen.rs`: the PDL helpers, each template's entry, and `Generated.pdl`.
  - `src/engine/binding.rs`: `Launch.pdl`.
  - `src/engine/graph.rs`: programmatic edges at capture and their count.
  - `src/main.rs`: `generate --no-pdl`.
  - Tests: `tests/flash_next.rs` and `tests/load_plan.rs`.
- **Hazards:** a write before the wait could race the previous kernel's reads. The codegen rule forbids it, and a test checks every decode kernel's source.

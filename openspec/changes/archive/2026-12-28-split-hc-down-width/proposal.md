# Proposal

## Why

Speculative decoding checks several drafted tokens in one pass, so it runs the HyperConnection (HC) down kernels at
width M = 2..8. Those width kernels grow by about 8 µs per token (12-bit 8.3, BF16 7.6 µs, measured on spark-5,
`knowledge/playbooks/hyperconnection.md`). Each of the 324 row CTAs combines and normalizes every token's streams for
itself, and a verify step launches 96 of these kernels.

A prototype does that work once per token in a small kernel first, then runs only the dot products in the row CTAs.
Measured on spark-5 (GB10, CUDA 13.0.88, driver 580.178.04), 12-bit weights, PDL-chained, synthetic data, three runs of
15 rounds, whole mixer (down then up):

| M | today | split | saved | rounds faster |
|---|---|---|---|---|
| 2 | 51.9–54.5 µs | 48.7–49.7 µs | 3.7–5.3 µs | 45 of 45 |
| 5 | 88.1–88.9 µs | 53.7–54.0 µs | 34.3–35.5 µs | 45 of 45 |
| 8 | 125.2–126.5 µs | 60.7–61.1 µs | 64.3–65.4 µs | 45 of 45 |

Every output had the current kernel's bits (sparkforge-probes, `SHA-1336-hc-width-prepass/`). At M = 5 that is about
3.3 ms per verify step over 96 mixers (an estimate: no verify step was timed).

## What Changes

- **Codegen:** the width-M down becomes two kernels.
  - `hc_down_pre_m<M>`, new and shared by the inject and final downs: 4 M CTAs of 320 threads. Each combines and
    normalizes one stream of one token, and writes the combined state and the normalized streams.
  - `gemv_hc_down_inject_m<M>` and `gemv_hc_down_final_m<M>` keep their names, grids and weight arguments. They now
    read the normalized streams and write only `y`.
  - Buffers an earlier kernel of the step writes are not declared `__restrict__` in either kernel. In the prototype
    `ptxas` 13.0.88 moved loads of such a parameter above the PDL wait.
- **Verify:** each width down row checks and times both launches together. The check also runs the pair PDL-chained, as
  the decode graph does.
- **Unchanged:** the M = 1 down, the up kernels, and any plan without `--verify-rows`.

## Non-goals

- Binding the verify pass. That is the MTP ticket's work; its down launch becomes two launches.
- A pre-pass for the M = 1 down: 10 paired 4K runs detected no step gain from one.
- A check of the compiled code for loads above the wait, which has its own ticket.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-codegen`: the width down is two kernels; its 12-bit row kernel's arguments change; the requirement that the
  BF16 width kernel's source stays unchanged goes away.
- `gpu-verification`: a width down row covers both kernels, plain and PDL-chained.

## Impact

- `src/codegen.rs`: `HC_DOWN_PRE`, `HC_DOWN_ROWS`, `width_kernels`, new argument lists.
- `src/verify.rs`: `hc_widths`.
- `tests/verify_rows.rs`, `knowledge/playbooks/hyperconnection.md`, `knowledge/playbooks/gemv-m2-5.md`, `docs/kernels.md`.
- A caller that launches `gemv_hc_down_*_m<M>` must launch `hc_down_pre_m<M>` first. Nothing on `main` does.

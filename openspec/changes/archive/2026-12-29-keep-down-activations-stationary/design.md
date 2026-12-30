# Design

## Context

See proposal.md for the motivation. Two blocks share an SM only within 50,176 B of shared memory, 128 registers a thread
and 256 threads each (kernel-planning "The grouped plan fits two blocks on an SM"). All numbers below are measured on
spark-5 with `verify --bench --moe-routes`, one run per variant per round (7 rounds), `gpu_shared: no` and `cpu_shared: no`, the vLLM
lane resident and idle. Runs are probes:runs/2026-12-29-SHA-1455-r*; inputs are probes:SHA-1455-down-tiles.

## Goals / Non-Goals

**Goals:** read `down`'s activations fewer times, at two blocks per SM and with no local memory.

**Non-Goals:** a new form for `gate_up`, or one that fits Inkling's wider experts.

## Decisions

### D1. Keep the activations, stream the weights

A block copies its rows' codes and scales once, then steps through KT x G k-blocks, KT = K / 128, loading only weights.
Alternative, chaining N tiles while gathering the rows again for each (`cN`), `down` in ms:

| variant | 4,096 tokens | 16,384 tokens |
|---|---|---|
| now, rounds 1 / 2 | 3.40 / 3.36 | 8.84 / 8.56 |
| chain 2, same group | 3.24 | 9.09 |
| stationary, same group, 2 tiles a block, rounds 1 / 2 | 3.20 / 3.04 | 8.07 / 7.76 |
| now, rounds 3 to 5, median [range] | 3.31 [3.26-3.36] | 8.67 [8.48-8.71] |
| stationary, as above, rounds 3 to 5 | 3.14 [3.07-3.17] | 8.08 [8.07-8.08] |

Chaining alone did not help at 16K. That the repeated row reads are what the stationary form saves is an inference from
these timings; no counter was read.

The idea is from Legion PR #330 (Apache-2.0). No code is taken from it.

### D2. 64 rows a block

A row takes K/2 code bytes, 16 of padding, K/16 scale bytes and a 4 B routing weight. The padding makes 8 consecutive rows
start in distinct banks. At K = 640, 64 rows take 24,320 B and two weight stages 19,456 B: 43,776 B. 128 rows would take
68,096 B and leave no second block. M-tiles keep BM = 128 at 16K, for `gate_up` and the route table, so `down` runs two
blocks per M-tile and `blockIdx.x` picks the half. The grid height, bounded by CUDA's 65,535, does not change.

### D3. Keep the streaming form as the fallback

Inkling 2 mini needs 62,208 B at 64 rows. Replacing the streaming kernel would take away its grouped plan. The planner
picks the form from the byte count, not the model, and both forms share the pipeline, tensor-core and output code.
Alternative: 32 rows a block, which needs another warp layout and has not been tried.

### D4. A third of the L2 for the N group, and at most 5 tiles

One block walks the whole group, so G sets both how many tiles share one copy of the rows and how large the accumulator
slice is. `down` in ms, stationary, one block walking the whole group. 2,048 and 8,192: medians of rounds 6 and 7. 4,096
and 16,384: round 2, one run each.

| G | 2,048 tokens | 4,096 | 8,192 | 16,384 |
|---|---|---|---|---|
| now (G 20, 10, 5, 2) | 2.45 | 3.36 | 4.99 | 8.56 |
| 1 | - | 3.87 | - | 9.63 |
| 2 | 2.29 | 2.96 | 4.38 | 7.87 |
| 4 | 2.13 | 2.58 | **4.30** | 9.35 |
| 5 | **2.04** | 2.58 | 4.46 | 9.95 |
| 10 | 2.21 | 3.12 | 5.62 | 11.81 |
| 20 | 2.52 | - | 6.62 | - |

Rounds 3 to 5 repeat G = 4 and 5 at 4,096: 2.62 [2.62-2.75] and 2.66 [2.64-2.70], level.

A third of the L2 gives 10, 5, 4 and 2. That is the best measured G at 8,192 and 16,384 and level with it at 4,096, but at
2,048 tokens G = 5 beats 10 in both rounds. No one share of the L2 fits all four sizes: the best slice is 2.5 MiB at 2,048
tokens and 8 MiB at 8,192. So a walk is also at most 5 tiles, which gives 5, 5, 4 and 2. Why a longer walk costs more in a
small chunk is not known. Uneven block lengths at the end of a launch is one candidate, unverified. The cap comes from one
model's shape, the only one that is stationary today; another needs the 2,048-token sweep again.

The streaming form keeps half of the L2: nothing here measured Inkling.

### D5. The committed change against main

Three alternating pairs of `verify --bench --moe-routes` in one session, `main` at `353645b` and the change at `4f6fdc9`, every
run passing with `gpu_shared: no` and `cpu_shared: no` (probes:runs/2026-12-*-SHA-1455-pair*), ms, median [range]:

| | main | change |
|---|---|---|
| `down`, 4,096 tokens | 3.33 [3.26-3.35] | 2.67 [2.66-2.67] |
| layer's routed experts, 4,096 | 7.77 [7.72-7.85] | 7.21 [7.14-7.24] |
| `down`, 16,384 | 8.73 [8.72-8.76] | 8.18 [8.16-8.21] |
| layer's routed experts, 16,384 | 17.18 [17.14-17.26] | 16.55 [16.52-16.86] |
| routed experts, 48 layers at 16,384 | 830.6 [829.8-834.9] | 806.4 [804.6-806.5] |
| whole MoE layers, 48 at 16,384 | 971.8 [969.3-974.8] | 945.3 [943.2-948.8] |

## Risks / Trade-offs

- [Prototype numbers, 2 or 3 runs a cell] → the final commit is timed against `main` in one session.
- [Registers near the 128 limit could spill] → the GPU test checks 0 B of local memory and two blocks per SM.
- [Another order of atomic adds changes the atomic path's rounding] → the existing bound per add still applies, and the
  ordered mode is checked too.
- [Inkling's source is rearranged, though its algorithm is not] → compile its grouped kernels on spark-5 and check for spills.

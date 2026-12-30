## 1. Kernels

- [ ] 1.1 `dflash_embed` and `dflash_select` read no table row for an anchor outside the vocabulary
- [ ] 1.2 Both attention kernels return before their first read when the position is outside the model's
- [ ] 1.3 Both attention kernels add a value only to the rows that see it

## 2. Inputs refused

- [ ] 2.1 A `sliding_window` under 8 is refused, and the plan's allowance for one is gone
- [ ] 2.2 A recorded block whose context leaves visible positions empty is refused, naming the block

## 3. Checks

- [ ] 3.1 `verify --drafter` takes its context lengths and positions from the plan and never uses the mask as its anchor
- [ ] 3.2 Whole passes with bad anchors and positions; NaN values at the edge of the window
- [ ] 3.3 The selector check scores each token the kernel chose
- [ ] 3.4 The recorded comparison bounds shared candidates' logits; the CPU comparison reuses a context only for the same seed, positions and length
- [ ] 3.5 Host tests for each of these; `cargo test` passes

## 4. GB10

- [ ] 4.1 `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --draft-head --drafter <config> --bench` passes on spark-5 with the supplied config, and without `--bench` with `sliding_window` 8 and with `mask_token_id` 248319
- [ ] 4.2 `verify` fails with `main`'s kernels in place of these
- [ ] 4.3 `verify-weights --drafter --recording` passes, and its largest logit difference supports the tolerance
- [ ] 4.4 The whole pass is timed against `main`'s kernels, alternating in one process
- [ ] 4.5 The playbook and `docs/kernels.md` record the result

## 5. Close out

- [ ] 5.1 `openspec archive guard-drafter-inputs`, then `openspec validate --all --strict` passes

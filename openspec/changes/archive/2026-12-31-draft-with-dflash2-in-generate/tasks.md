# Tasks

## 1. Plan and kernels

- [x] 1.1 Add `Plan::with_block_drafter` and emit the round's kernels for it; verify with `cargo test --test block_round`: they are generated without an MTP layer, and an `--mtp` plan's source is unchanged

## 2. Engine

- [x] 2.1 Bind the verify, accept and select part of a round without the MTP layer; verify with `cargo test --test block_round`
- [x] 2.2 Place the drafter on the target's buffers and capture the round with both modules; refuse a tap with no stored sum
- [x] 2.3 Fill the drafter's cache from prompt chunks and token by token
- [x] 2.4 Admit the drafter with the target; verify with `cargo test --test block_round`
- [x] 2.5 Add `generate --drafter`, `--drafts`, `--drafter-block` and the report's fields; verify with `cargo test --test speculation`

## 3. Verification

- [x] 3.1 Check the round against plain decode with forced and real drafts on the small checkpoint on a GB10, and show that the check catches a wrong tap, a wrong context position and a missing context
- [x] 3.2 Refuse mismatched lengths in the recorded-draft check; verify with `cargo test --test drafter`

## 4. Measurement

- [x] 4.1 Greedy output equal to plain decode's on the fleet prompts, `--token-by-token`
- [x] 4.2 Accepted tokens per round against vLLM's on the same prompts
- [x] 4.3 Compare 8-row blocks with k + 1 rows, pick the best count, and compare plain, MTP and DFlash2 on code, arithmetic and prose at short and long contexts

## 5. Documents

- [x] 5.1 Update README, `docs/performance.md`, `docs/kernels.md` and the playbooks; verify `cargo test --test knowledge`

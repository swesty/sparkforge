# Tasks

## 1. Recording

- [x] 1.1 Return each draft position's ranked candidates with their scores from the reference selector, with the drafts judged against them; verify with `cargo test --test drafter`
- [x] 1.2 Count the drafts that agree with the output after a position, and whether the output's end cut the count off; verify with `cargo test --test speculation` on made-up outputs, one that ends among the drafts included
- [x] 1.3 Add the recording run: prompt, then a block and its context at every output position of plain decode; verify that `cargo check --features cuda --tests` passes
- [x] 1.4 Add the ignored test on the real checkpoints, one JSON line a prompt, and note its variables in its comment; verify with `cargo check --features cuda --tests`

## 2. Verification on a GB10

- [x] 2.1 On the small checkpoint, compare the records with the drafts of real rounds at the same positions, and show that the check catches scores from another position's hidden states and a missing context; verify with `cargo test --release --features cuda --test block_round a_round_matches_plain_decode_on_gb10 -- --ignored` on spark-5

## 3. Measurement on spark-5, in one lane stop

- [x] 3.1 Record the 14 fleet prompts (8 short, 6 of 4K and 16K tokens) at 7 drafts from a block of 8; verify that every output equals plain decode's and that the accepted counts equal those of task 3.2's 7-draft rounds at shared positions
- [ ] 3.2 Run rounds of 1, 2 and 7 drafts from a block of 8 on the 8 short prompts with the existing comparison; verify that the log says `gpu_shared: no` and `cpu_shared: no`
  - Not met for 1 and 7 drafts: all three ran and every output is plain decode's, but those two logs say `cpu_shared: yes` (1 of 61 and 2 of 56 readings). Their
    times are not cited, and moving both by 5% either way leaves the decision as it is. The change that builds the rule times them again.

## 4. Decision

- [x] 4.1 Replay a score rule and the recent-acceptance rule on the records, each fitted without the prompt it runs on, with the cost of drafting 7 and of a host read a round; verify that the replay reproduces the measured fixed counts within 1%, and post the result on the issue
- [x] 4.2 Write what was learned to `knowledge/playbooks/dflash2-drafter.md`; verify with `cargo test --test knowledge`

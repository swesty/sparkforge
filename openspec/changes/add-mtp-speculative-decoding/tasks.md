# Tasks

## 1. Decision experiment: does resident mode fit with MTP

- [x] 1.1 Ask the user for a stop of the spark-5 lane `vllm_qwen38_next`, then run the existing `load-weights --ple resident` for Flash Next with `tools/save-run.sh`, recording admission, MemAvailable before and after, and the resident bytes; add the MTP layer (about 1.60 GB) and (k + 2) GDN slots (0.68 GB) to the result, and post on SHA-775 whether D5 (resident) holds or the host-round-trip fallback is taken. Verified by the saved run directory and the Linear comment.

## 2. Plan and load the MTP layer

- [x] 2.1 Plan the MTP layer's linears as decode ops (BF16 `fc_embedding`, `fc_hidden`, q/k/v/o projections, router, shared expert; F9 MoE with a BF16 shared expert for the `Nvfp4WeightOnly` experts, D10) and the widths `[k + 1, 8]` behind a plan option that is off by default (D9); `cargo test` proves plain Flash Next plans and plan JSON are byte-identical with the option off, and a test lists the planned MTP ops with it on. (Cache keys: unchanged for every other model; Flash Next's changes once on purpose, because of the shared kernel-source changes in design Non-Goals, and `tests/verify_rows.rs` pins the new key.)
- [x] 2.2 Check that the decode load already holds every `mtp.*` tensor the MTP programs bind (shape, dtype, experts packed), and with `--mtp` admit the MTP KV and indexer caches, the MTP mixer norms widened to F32 (D11), (k + 1) state slots beyond today's one, k + 1 provisional positions and the resident PLE table before CUDA starts; tests on the tiny checkpoint cover equal weight bytes with and without `--mtp`, the extra state admitted only with it, and the refusal message when admission fails (spec: weight-loading).
- [x] 2.3 Add `generate --mtp <k>` and `--mtp-index-share` argument parsing with the refusals for a model without MTP, k outside 1..4 and disk PLE mode (plain decode with the "PLE table is on disk" message); `cargo test` covers each refusal message.
- [x] 2.4 Make index sharing the default (D6, revised 2026-12-28): `--mtp-index-share on|off` replaces 2.3's boolean flag; the model spec keeps the checkpoint's `index_share_for_mtp_iteration` as written (absent, true or false) and `speculation::choose` takes the flag, then the checkpoint, then on; `cargo test` covers Flash Next on by default, off by flag, a checkpoint set to false, the flag overriding it, and Flash Next's plan.json unchanged.

## 3. New kernels and their checks

- [x] 3.1 Generate the MTP input fusion (Gemma RMSNorm of the embedding and over all streams, `fc_embedding`, per-stream `fc_hidden`, the add) and check it in `verify` against an f64 reference from the mlx-vlm / vLLM formula; `verify` passes on the tiny config.
- [x] 3.2 Generate `ple_ngram_rows` (device `PleHash` and copy from the resident shards into the gather's input) and its `verify` check against host `PleHash` over EOS, short histories and vocabulary-edge ids (spec: gpu-verification); `verify` passes on the tiny config.
- [x] 3.3 Generate the per-row header kernel (positions P + i) and the per-row result kernels: the argmax reduction without advance, and the sampling partials (max, log-sum-exp of z/T, the draft's logit, Gumbel-max candidates with and without the draft); check them against host models in `verify`.
- [x] 3.4 Generate the accept kernel (greedy prefix; one-hot rejection sampling with Philox uniforms; position, history, budget, stop token, finished flag, RNG offset, result ring, per-position acceptance counters) and its `verify` checks: exact at temperature 0 over accepted counts 0..k, ties, stop token and budget inside a round; chi-squared at the 0.001 level over 10^6 offsets above temperature 0.
- [x] 3.5 Generate `state_select` (copy GDN slot j + 1, conv block j and PLE history block j into slot 0, j read from device memory) and check it bitwise in `verify` for every j.
- [x] 3.6 Make F9's shared-expert format a template fill (D10): MXFP8 emits today's source byte for byte (a test compares the generated source); BF16 adds `bf16_dot` and `bf16_dot_rows` and reads `2·H`-byte rows; `plan_moe_layer` accepts a BF16 shared expert and records its format; the binding drops `Ss` for BF16; `verify` checks the BF16 form at M = 1 against the host and each width bitwise per row against M = 1 on the tiny config.
- [x] 3.7 Run `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --mtp 4 --bench` on spark-5 (without `--mtp` the plan has no MTP kernels and their checks have nothing to run; the saved report must hold a row for `mtp_input_norm`, `mtp_input_add`, `ple_ngram_rows`, `argmax_rows`, `sample_rows_partials`, `accept_greedy`, `accept_sampled` and `state_select`) (lane stop approved by the user) for every kernel added in 3.1 to 3.6 and the MTP layer's planned GEMVs, saved with `tools/save-run.sh`; record host, CUDA version and timings in the PR and the sampler and GDN playbooks.

## 4. The MTP and verify programs

- [x] 4.1 Build the MTP program (input fusion, QSA decoder layer with its own caches, MoE, the two mixers, final mixer, `lm_head`) at M = 1 and at a width, with per-row attention; `verify` checks the MTP layer on real weights against the CPU reference at its boundaries and the draft against the reference argmax (spec: gpu-verification).
- [x] 4.2 Build the verify program (D2): width GEMVs once, per-row kernels in row order through `View`s and per-row headers, all K/V appends before attention in each QSA layer, GDN slots chained per row, PLE history saved per row; `verify` runs a five-row pass from a prefilled state and checks every row's logits bitwise against plain steps and the selected state for accepted counts 0..4 against plain decode.
- [x] 4.3 Build the index-sharing variant of the MTP draft program (D6) and check that drafts 2..k read row j's saved selection and launch no indexer kernels.
- [x] 4.4 Run `verify configs/qwen3.8-flash-next-nvfp4.json --mtp 4 --bench` on spark-5 for 4.1 to 4.3 (lane stop approved by the user), saved with `tools/save-run.sh`.

## 5. The round in the runtime

- [x] 5.1 Capture the round graph (catch-up at width k + 1, row-j select, drafts 2..k, verify, accept, `state_select`) once per (k, index sharing); a test replays one round captured and as plain launches from the same state and compares the result ring and state bitwise.
- [x] 5.2 Wire MTP prefill (D7: positions 0..P − 2 in groups of 8 after the target prefill) and the first-round setup (B = P − 1, j = 0); a test on the tiny checkpoint checks the MTP cache against per-token MTP passes.
- [x] 5.3 Run rounds in batches of R and read the result ring once per batch; print tok/s, rounds, mean emitted per round and per-position acceptance, and carry them in `--json` (spec: speculative-decoding); `cargo test` covers the budget ending inside a round and a stop token inside the accepted tokens.
- [x] 5.5 Feed the MTP prefill from prompt chunks (D7, after main's SHA-1361 put Flash Next prompts in chunks): after each chunk, `hc_down_pre_m8` writes every row's final streams into one prompt-long buffer (the chunk's injections restrided to YS by one 2D copy; rows of a chunk shorter than 8 through decode's final mixer), then the 8-row and one-row MTP lists run from that buffer; `--token-by-token` keeps the per-step prefill. A GB10 test checks the buffer bitwise against decode's final mixer per row, and greedy output after the chunked prompt against plain decode from the same arena snapshot.
- [x] 5.4 Document `generate --mtp`, `--mtp-index-share on|off` (on by default), the resident-PLE requirement and the reported fields in `docs/` and the CLI help; the documented command runs as written on spark-5.

## 6. Integration measurements on GB10

- [x] 6.1 With a lane stop the user approves, run the fleet A/B prompts (SHA-884 `bench.py`: 8 prompts, two each of code, math, prose and chat; 384 tokens, its baseline's max; temperature 0, thinking off) with `--mtp 4` and without, with `--token-by-token` prompt ingest, and confirm identical token ids for every prompt; saved with `tools/save-run.sh`. Runs with the default chunked ingest report tok/s and acceptance only: chunked ingest adds the MoE down outputs with atomics, so at a near-tie its tokens can differ from run to run (plain decode's first token on prompt 4 was 36, 760, 36, 760 over four runs).
- [x] 6.2 In the same or another approved stop, record tok/s, mean emitted per round and per-position acceptance at k = 4, with index sharing on (the default) and with `--mtp-index-share off`, beside the plain step and the fleet engine's 51.6 tok/s and 0.778 / 0.567 / 0.398 / 0.287; run `--temperature 0.7 --seed 7` twice with `--token-by-token` and confirm identical output.
- [x] 6.3 Measure the time MTP prefill adds to time to first token on 4K and 16K prompts; if it exceeds 10% of the prefill, file the W4A16 grouped prefill GEMM follow-up (D7).
- [x] 6.4 Trace one round with nsys (`PROFILE=nsys`): verify GEMVs, per-row kernels, catch-up, drafts, accept and `state_select`; apply the D2 (15%) and D3 (2%) thresholds and file the follow-ups they call for.
- [ ] 6.5 Update `knowledge/playbooks/sampler.md`, `gdn-recurrence.md` and `gemv-m2-5.md` with the measured rows from 6.1 to 6.4 (relabel the round model's terms as measured), post the results on SHA-775, and add the headline numbers to `runs/progression.md` after merge; `cargo test --test knowledge` passes.

## Workflow follow-up

- Open the PR with `wt ready`, handle codex-review, merge with `gh pr merge --merge --match-head-commit`.
- Archive with `openspec archive add-mtp-speculative-decoding` and check the merged specs.
- Reap the spark-5 ticket directory with `tools/spark-reap.sh SHA-775 --pr <n>` and remove the worktree with `wt remove`.

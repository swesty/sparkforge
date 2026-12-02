# sparkforge model-onboarding harness

The Python half of `sparkforge onboard` (OpenSpec change `explore-model-onboarding-harness`). The Rust
binary starts it: `sparkforge onboard <command> ...` runs `uv run --project harness python -m
sparkforge_harness <command> ...`, or `$SPARKFORGE_PYTHON -m sparkforge_harness ...` when that variable
names an interpreter (for a host whose CUDA build of torch lives in its own environment).

Built so far:

- `oracle <checkpoint> --out <dir> --judge-out <judge-dir>`: loads the checkpoint in HF transformers
  (4.56 or later; safetensors only; a checkpoint with `auto_map` is refused), records the hidden state
  at every layer boundary and the final logits, teacher forced on a fixed and a held-out prompt set,
  measures the reference's noise floor from a second run with a different attention implementation,
  and writes a SHA-256 manifest in each directory. The fixed set, floor and manifest go to `--out`,
  which agents may read; the held-out token ids, references and their manifest go to `--judge-out`,
  which must lie outside `--out` and must never be mounted where agents or candidates run. Both are
  built in temporary directories and swapped in only when the whole run succeeds, so a failed run
  leaves the previous bundle untouched. A non-finite reference or floor stops the oracle.
- `speedbar --prompts <dir>/prompts.json --out speedbar.json [--url URL --model NAME]`: vLLM's
  single-stream greedy decode at each context when a vLLM server serves the model. A context where
  vLLM gives no valid measurement (no server, a failed request, a completion shorter than `--steps`,
  or no decode window) has no comparable bar, and the result says why; the planner's ceiling is never
  used as the bar, since it leaves out launch gaps and other overhead.

The agent loop, sandbox, budget proxy and ledger come later.

Tests: `uv run --group dev pytest` in this directory. They build a tiny random Llama locally, so no
model download is needed.

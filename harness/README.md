# sparkforge model-onboarding harness

The Python half of `sparkforge onboard` (OpenSpec change `explore-model-onboarding-harness`). The Rust
binary starts it: `sparkforge onboard <command> ...` runs `uv run --project harness python -m
sparkforge_harness <command> ...`, or `$SPARKFORGE_PYTHON -m sparkforge_harness ...` when that variable
names an interpreter (for a host whose CUDA build of torch lives in its own environment).

Built so far:

- `oracle <checkpoint> --out <dir>`: loads the checkpoint in HF transformers (safetensors only; a
  checkpoint with `auto_map` is refused), records the hidden state at every layer boundary and the final
  logits, teacher forced on a fixed and a held-out prompt set, measures the reference's noise floor from
  a second run with a different attention implementation, and writes a SHA-256 manifest of everything.
- `speedbar <config.json> --prompts <dir>/prompts.json --out speedbar.json [--url URL --model NAME]`:
  vLLM's single-stream greedy decode at each context when a vLLM server serves the model, otherwise the
  planner's ceiling, and the result says which.

The agent loop, sandbox, budget proxy and ledger come later.

Tests: `uv run --group dev pytest` in this directory. They build a tiny random Llama locally, so no
model download is needed.

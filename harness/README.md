# sparkforge model-onboarding harness

The Python half of `sparkforge onboard` (OpenSpec change `explore-model-onboarding-harness`). The Rust
binary starts it: `sparkforge onboard <command> ...` runs `uv run --project <harness> python -m
sparkforge_harness <command> ...`, or `$SPARKFORGE_PYTHON -m sparkforge_harness ...` when that variable
names an interpreter (for a host whose CUDA build of torch lives in its own environment).

The binary finds this directory from its own location, resolved through symlinks: the first of
`<exe dir>/harness`, `<exe dir>/../harness` and `<exe dir>/../../harness` (the last covers a cargo build
in `target/<profile>/`) that holds `pyproject.toml`. `$SPARKFORGE_HARNESS` overrides the lookup. No
build-machine path is compiled in, so to install elsewhere, copy the binary and this directory side by
side (for example `bin/sparkforge` and `harness/`).

Built so far:

- `oracle <checkpoint> --out <dir> --judge-out <judge-dir> --held-out-prompts <file>`: loads the
  checkpoint in HF transformers (4.56 or later; safetensors only; a checkpoint with `auto_map` is
  refused), records the hidden state at every layer boundary and the final logits, teacher forced on
  the fixed prompts (in `prompts.py`, meant to be visible) and the judge's held-out prompts, measures
  the reference's noise floor from a second run with a different attention implementation, and writes a
  SHA-256 manifest in each directory.
  - The held-out prompts are never in this package. `--held-out-prompts` is a JSON array of strings in
    judge-controlled storage; the oracle refuses a file inside a sparkforge checkout, the installed
    package, `--out` or `--judge-out`.
  - `--out` (agent-readable) gets the fixed set, the floor and a manifest that also records the
    checkpoint's identity (`provenance.py`). `--judge-out` (judge-only) gets the held-out token ids,
    references and their manifest; it must lie outside `--out` and must never be mounted where agents
    or candidates run.
  - Both are built in temporary directories and swapped in together only when the whole run succeeds;
    if either swap fails, both previous bundles are restored. A directory is replaced only if it is
    empty or an oracle bundle of the same kind whose files are all in its manifest, so a file the oracle
    didn't write (a saved `speedbar.json`, say) stops the run instead of being deleted.
  - Modes are explicit: `--out` directories 0755 and files 0644, `--judge-out` 0700 and 0600.
  - A non-finite reference or floor stops the oracle.
- `speedbar --oracle <out-dir> --out speedbar.json [--url URL --model NAME]`: vLLM's single-stream
  greedy decode at each context. A measurement is comparable only when the server is on loopback
  (127.0.0.1, ::1 or localhost, so it is this host's GPU) and the `root` its `/v1/models` entry gives for
  the model is a local checkpoint with the identity the oracle recorded. Otherwise, and at any context
  where vLLM gives no valid measurement (a failed or interrupted request, a completion shorter than
  `--steps`, or no decode window), there is no comparable bar, and the result says why. The local GPU's
  name (from `nvidia-smi`) is recorded. The planner's ceiling is never used as the bar, since it leaves
  out launch gaps and other overhead.

The agent loop, sandbox, budget proxy and ledger come later.

Python 3.12 or later. `uv.lock` covers only the hosts the harness runs on, the DGX Spark (Linux
aarch64) and Apple silicon Macs (`[tool.uv] environments` in `pyproject.toml`), so `uv run` refuses any
other platform. Add it there and run `uv lock` to support one.

Tests: `uv run --group dev pytest` in this directory. They build a tiny random Llama locally, so no
model download is needed.

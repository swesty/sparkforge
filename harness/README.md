# sparkforge model-onboarding harness

The Python half of `sparkforge onboard` (OpenSpec change `explore-model-onboarding-harness`). The Rust
binary starts it: `sparkforge onboard <command> ...` runs `uv run --project <harness> python -P -m
sparkforge_harness <command> ...`, or `$SPARKFORGE_PYTHON -P -m sparkforge_harness ...` when that
variable names an interpreter (Python 3.11 or later, for a host whose CUDA build of torch lives in its
own environment). `-P` keeps the working directory off the import path, so running from a downloaded
checkpoint directory can't import a `sparkforge_harness` package shipped in it; relative paths on the
command line still resolve against the working directory.

`uv run` keeps the environment in `<harness>/.venv`. When the harness is installed read-only (no
`.venv` holding `pyvenv.cfg` and an interpreter that resolves, so an empty or broken one left by
setup doesn't count, and the directory not
writable by the caller, as under a root-owned `/opt/sparkforge`), the
binary points `UV_PROJECT_ENVIRONMENT` at `$XDG_CACHE_HOME/sparkforge/harness-env-<hash>` (or
`~/.cache/...`) and passes `--locked`, so the first launch builds a per-user environment from the
shipped `uv.lock`. A `UV_PROJECT_ENVIRONMENT` already set is left alone.

The binary finds this directory from its own location, resolved through symlinks: the first of
`<exe dir>/harness`, `<exe dir>/../harness` and `<exe dir>/../../harness` (the last covers a cargo build
in `target/<profile>/`) that holds `pyproject.toml`. `$SPARKFORGE_HARNESS` overrides the lookup. No
build-machine path is compiled in, so to install elsewhere, copy the binary and this directory side by
side (for example `bin/sparkforge` and `harness/`).

Built so far:

- `oracle <checkpoint> --out <dir> --judge-out <judge-dir> --held-out-prompts <file>`: loads the
  checkpoint in HF transformers (4.56 or later; safetensors only; a checkpoint with `auto_map` is
  refused; local files only, and with Hugging Face Hub kernels turned off, which transformers 5
  otherwise downloads and swaps into the model on CUDA), records the residual stream at every layer
  boundary (`hidden.0` is the embeddings,
  `hidden.<i>` the output of decoder block i, the last one captured before the final norm, which is
  kept separately as `final_norm`) and the final logits, teacher forced on
  the fixed prompts (in `prompts.py`, meant to be visible) and the judge's held-out prompts, measures
  the reference's noise floor from a second run with a different attention implementation, and writes a
  SHA-256 manifest in each directory.
  - `--timed <dir>` takes a speed bar run's judge directory and records, for each of its timed
    sequences, the reference at positions ctx-1 to ctx+steps-1 (the prefill's last position, then
    each timed step's) into `--judge-out` (`timed/<ctx>-<rep>.safetensors`: positions, the token the
    judge forces there, top-1, its logprob and the top-1 logprob, float32, from one sdpa pass that keeps
    only those rows' logits). `timed.json` is copied beside them, and the fixed manifest records its
    sha256 and the speed bar run. `--timed` inside `--out` is refused, since agents read `--out`.
  - A speed bar judge directory is written once: each run creates a new one (an existing path is
    refused), and its last write is `manifest.json`, with the sha256 of every other file in it and of
    the agent-readable summary the run wrote. The oracle refuses a directory without a manifest (a run
    that didn't finish), a file or summary that no longer matches its sha256, a manifest that lists
    a path outside the directory, a run that decided no timed tokens, tokens for another checkpoint, and
    a timed prefix that shares more than its first token with a fixed prompt or a held-out
    correctness prompt. All of this is checked before the model loads. There are no locks: nothing in
    a sealed directory is ever replaced.
  - A timed prefix may share only its first token (the BOS) with a fixed prompt, a held-out
    correctness prompt or another timed sequence taken whole (prefix, consumed tokens, last token),
    so the timed texts must differ from their first word on. Two identical prefixes are refused
    however short. A prefix may not start with the second token of a fixed prompt either: the
    judge's warm-up is a fixed prompt after its first token. Every context has the same repeats, 1 to n with none missing. The judge checks
    the same when it reads the bundle.
  - A Hugging Face cache snapshot (`snapshots/<rev>/`, with every file a symlink into `../../blobs/`)
    has an identity: an index's shard names are checked as written, and only a name that itself leaves
    the directory (`..`, an absolute path) is refused.
  - Nothing is downloaded while the oracle loads or runs the model: the Hugging Face Hub is kept
    offline and the kernel cache empty, so a quantizer that asks for a Hub kernel fails, with no
    reference, instead of fetching one. Those settings are process-wide, so the oracle runs as its
    own process (as this CLI does), and overlapping runs in one process take turns. A quantized
    checkpoint loads into plain BF16 modules, `fp8` and `mxfp4` through transformers' `dequantize`
    option. Every other `quant_method`, resolved as transformers resolves it (a `load_in_4bit` or
    `load_in_8bit` flag means bitsandbytes), is refused before loading, including one transformers
    has no quantizer for, such as ModelOpt's `modelopt` (Inkling 2 Mini), and so is a checkpoint that
    declares no quantization but stores tensors in a quantized dtype. The manifest's `quantization`
    records the `quant_method` and how the weights loaded. A load that leaves a weight missing or
    misshapen, or a checkpoint tensor unread, is refused. The reference doesn't apply a checkpoint's
    declared activation quantization.
  - The held-out prompts are never in this package. `--held-out-prompts` is a JSON array of strings in
    judge-controlled storage; the oracle refuses a file inside a sparkforge checkout, the installed
    package, `--out` or `--judge-out`. It also refuses a held-out prompt whose token ids, after special
    tokens and the `--max-tokens` cut, equal a fixed prompt's or are a prefix of one either way, since
    agents can read the fixed references. Positions a held-out prompt shares with the start of a fixed
    one are exposed all the same, so the judge's held-out prompts must diverge from every fixed prompt
    within their first few tokens, and must never reuse a prompt that was public before (such as the
    held-out set an earlier revision of this repository shipped); that policy is the prompt author's,
    not checked here.
    It also refuses a held-out prompt longer than the longest fixed prompt after the cut: the gate's
    limits come from the fixed set's noise floor, an engine's error grows with position, and the floor
    covers only the positions the fixed set reaches.
  - `--out` (agent-readable) gets the fixed set, the floor and a manifest that also records the
    checkpoint's identity (`provenance.py`), taken before the model loads and checked again before
    publishing: if the checkpoint changed during the run, nothing is published. `--judge-out`
    (judge-only) gets the held-out token ids, references and their manifest; it must lie outside
    `--out` and must never be mounted where agents or candidates run. On a volume that ignores case
    (macOS, usually), `results/Oracle` and `results/oracle` count as the same directory.
  - Both are built in temporary directories and swapped in together only when the whole run succeeds;
    if either swap fails, both previous bundles are restored. If the process is killed between the two
    swaps, the directories can hold different runs; `oracle.check_pair` refuses that pair, and the next
    oracle run restores one run's pair from the `.<name>.old-*` backups before it starts (a backup
    holding anything its manifest doesn't list is kept, not deleted, and so is a previous bundle that
    gains such a file while it is being replaced). A run holds an exclusive lock on each destination's
    parent directory, so a second run publishing there stops at once, and it removes the
    `.<name>.tmp-*` staging a killed run left behind (only directories holding the oracle's staging
    marker; anything else with that name is left and reported). A previous bundle that can't be
    deleted after publication is reported, not treated as a failed publication. A directory is replaced only if it
    is empty or an oracle bundle of the same kind holding only directories and the regular files its
    manifest lists, so anything the oracle didn't write (a saved `speedbar.json`, a
    symlink, a FIFO) stops the run instead of being deleted.
  - Modes are explicit: `--out` directories 0755 and files 0644, `--judge-out` 0700 and 0600.
  - A non-finite reference or floor stops the oracle.
  - The references are computed with the GPU otherwise idle. Before loading the model on CUDA, the
    oracle waits (up to 600 s) for every other process `nvidia-smi --query-compute-apps` lists to
    leave, and stops naming them if they don't; it never stops or signals one. While the references
    run, the same listing is sampled every 5 s and once at the end; if another process appeared, the
    references are discarded and computed again (up to 3 more times), and nothing is published if
    every pass was overlapped. A process that starts and exits between two samples isn't seen, so
    this is sampled idleness. Without a working `nvidia-smi` a CUDA run stops, since idleness can't
    be shown; a reference computed on the CPU skips the check.
- `speedbar <checkpoint> --out <new-dir> --judge-out <new-dir> --timed-prompts <file> [--vllm-recipe
  <file>] [--speed-bar none|<tok/s>]`: decides the speed bar and the tokens the timed steps consume. It
  runs before the oracle, whose `--timed` takes its judge directory.
  - Support comes from vLLM's model registry for the config's `architectures`, read through the
    recipe's Python before anything loads. When vLLM implements the model, the harness starts vLLM
    from the recipe once the GPU is idle, warms it up at each context on the fixed prompts, and
    decodes each timed sequence once: single stream, greedy, `logprobs` 1, steps+1 tokens. The time is
    taken at the client, from the request to the last timed token, so work vLLM moves into prefill
    counts. The decode rate beside it is for information only: a stream that gives no decode window
    (every token in one event, as from a server that batches its stream) is still a measurement, with
    the rate recorded as null. Each measurement runs under the same GPU watch as the oracle; an overlapped one is
    discarded and retried (even when its request failed, while the server is still up), and the other
    process is never touched.
  - The bar is vLLM's times when vLLM measured and no bar was set, the set bar otherwise, and none
    when vLLM doesn't implement the model or the bar is `none`. The planner's ceiling is never the bar.
    The timed tokens are vLLM's when vLLM supplies the bar, and the held-out text's own otherwise.
    When vLLM should supply the bar and every attempt fails (`--vllm-retries`), the run exits 3 so
    nothing starts after it.
  - A measurement counts only if the stream ends with `data: [DONE]`, every chunk carries token ids
    (non-negative integers) and a finite logprob for each, and the token ids add up to the usage
    record's total, which must equal steps+1.
  - The recipe (a JSON file, format in `recipe.py`) says where vLLM runs (`host` or `docker`, with
    the image), its program and Python, extra `vllm serve` arguments, environment, and for docker extra
    mounts and `docker run` options. The harness owns the rest, and a recipe that sets any of it is
    refused: vLLM listens on 127.0.0.1 at a new free port for each launch, serves a model name made for
    that launch (which `/v1/models` must list, with this checkpoint as its root, before any prompt is
    sent), decodes one sequence at a time with prefix caching off, fits the longest context, and loads
    no generation config (`--generation-config vllm`, so a repetition penalty in the checkpoint's
    `generation_config.json` can't change the greedy tokens; each request also sets the penalties to
    neutral). A refused option is named without its value. Every other `vllm serve` argument and
    environment entry is the operator's choice: it is attributed, not judged, through `recipe_sha256`
    in `speedbar.json`, so a recipe that changes what is measured is visible but not refused.
    `VLLM_API_KEY` is the one exception: the harness owns it, refuses it in the recipe and drops it
    from the environment vLLM inherits. Secrets belong in `env`, never in `args`:
    `speedbar-diagnostics.json` keeps the recipe's arguments but only the names of its environment
    entries. A docker launch is
    `docker run --rm --name <launch name> --network host --gpus all` with the checkpoint mounted
    read-only at the same path (with the directory its symlinks point into, so a Hugging Face cache
    snapshot resolves; an incidental symlink can widen that read-only mount to an ancestor, which is
    accepted), the recipe's environment passed by name, and `docker stop` when the run ends or gets
    SIGTERM, SIGHUP or Ctrl-C. The docker client is the one on the harness's own `PATH`, so a recipe
    `PATH` meant for the image reaches the container without changing which `docker` runs; a docker
    recipe that sets a `DOCKER_*` variable is refused, since the client runs with the recipe's
    environment and those would point it at another daemon. The recipe's `docker run` options are an allow-list (`--ipc`,
    `--ulimit`, `--shm-size`, `--privileged`), so volumes come only from `mounts` and environment
    values only from `env`. Each mount is `/host/path:/container/path[:ro|rw]`, both paths absolute
    and written plainly (no `//`, `.` or `..`), and a mount onto, inside or above the checkpoint
    mount is refused before anything starts. Every container (the server and the registry read, which gets a name too) is
    removed with `docker rm -f` and checked gone afterwards (a signal that lands during that cleanup
    is held until the removal and the check have run); one that survives is named on stderr and
    in `speedbar.json` (`vllm.leftover_containers`), and the next measurement waits for its GPU
    process.
  - A profile of vLLM's decode is kept when the recipe names the host's Nsight Systems installation
    (`"nsys": "/opt/nvidia/nsight-systems/2025.3.2"`, the directory holding `bin/nsys`) and vLLM
    measured. After the timed sequences, the harness starts vLLM once more under
    `<nsys>/bin/nsys profile` (CUDA and NVTX traces, CUDA-graph nodes, no CPU sampling), with
    `--profiler-config {"profiler":"cuda"}` added to the same `vllm serve` command, so nsys records
    only between vLLM's `/start_profile` and `/stop_profile` (`--capture-range=cudaProfilerApi`) and
    ends the server when the capture stops. That launch gets one warm-up at the first context and then
    the first timed sequence again, inside the capture, so the report holds that sequence's prefill
    followed by its timed steps. The launch has the same idle check, process attribution and GPU watch
    as the timed ones; a report another GPU process overlapped is discarded. A profiled launch that
    fails (to start, to decode, or to exit 0 leaving a non-empty report within 30 minutes of the
    capture's end) is tried again, `--vllm-retries` more times. Nothing is timed under the profiler, and a
    recipe can't turn the profiler on for the timed launches (`--profiler-config` is the harness's).
    The report is copied to `--out` as `vllm-decode.nsys-rep` (0644, owned by the caller) and
    `speedbar.json` names it under `profile` with its sha256, size, context and repeat. When no
    profile is kept (no `nsys` in the recipe, no `bin/nsys` there, a GPU that didn't stay idle, every
    profiled launch failing), `profile` holds the reason instead and the run still exits 0: the bar
    was measured without the profiler and doesn't depend on it. With docker, the installation is
    mounted read-only at `/opt/sparkforge-nsys` and nsys writes into a working directory under `--out`
    (`.vllm-profile-<n>`, mounted read-write at its own path, the only writable path the harness
    gives the container; any user may write there, since an image may run as another user than the
    caller) that is removed afterwards; a recipe mount overlapping either is refused.
    Measured on spark-5 on 2026-12-03 with Nsight Systems 2025.3.2 and the lane image's vLLM; a vLLM
    without `--profiler-config` fails the profiled launch, which costs the profile and not the bar.
  - Output: two new directories (an existing path is refused, so nothing is ever replaced).
    `--out` holds `speedbar.json`, which agents may read and which holds no token, and the profile
    when one was kept. `--judge-out`
    (owner-only) holds `timed.json`, vLLM's logs and `speedbar-diagnostics.json`, and its last write is
    `manifest.json` with the sha256 of each of them, of `speedbar.json` and of the profile (which
    `oracle --timed` checks like the summary). `speedbar.json` is
    written under a temporary name in `--out`, the judge directory is sealed over those bytes, and
    only then is the file renamed into place, so a public `speedbar.json` always has a sealed judge
    directory behind it; a failed write or seal leaves no `speedbar.json`, and if the final rename
    fails the manifest names a `speedbar.json` that doesn't exist, which the oracle refuses. A run that stops (the GPU
    stayed busy, the checkpoint changed under it, a signal) leaves no manifest, and the oracle refuses
    a judge directory without one. If `--judge-out` can't be created, the CLI removes the `--out` it
    just made, so the same command works on a retry. The checkpoint's identity is taken before the
    tokenizer loads and again after the measurements, so a checkpoint replaced at any point in
    between stops the run.
  - Before anything starts, every context plus steps+1 must fit the checkpoint's
    `max_position_embeddings` (or `text_config.max_position_embeddings`); otherwise the CLI names the
    limit and the contexts that fit. A config that scales RoPE (`rope_scaling` or `rope_parameters`
    of any type but `default`) is left to vLLM, which derives the longer limit itself; its refusal is
    a failed attempt.
  - Threat model, for the speed bar and the oracle alike: one account runs everything on the host
    (every Spark runs as `spark`), the recipe is trusted operator configuration, and there is no
    local adversary. The checks above catch mistakes (a busy GPU, a stale server on the port, a
    recipe that would change what is measured), not attacks. Accepted under that model, and not
    checked: an incidental symlink that widens the read-only checkpoint mount, or a symlink chain
    through a directory outside the mount, which fails the load inside the container; a
    `VLLM_API_KEY` baked into the docker image's environment, which fails every attempt at the
    `/v1/models` check; recipe arguments that
    change the measurement (for example `--load-format dummy`), which `recipe_sha256` attributes; a
    credential written literally into `args`, which reaches the owner-only diagnostics; and, for a
    `host` recipe, a SIGTERM that lands while vLLM is being spawned, which can leave that vLLM
    running; a recipe `HOME`, which changes where the docker client reads its
    configuration; a container whose name collides with the random one a launch makes (48 bits for a
    server, 32 for the registry read), which the cleanup would remove; and a power loss right after a
    run, since the files aren't synced to disk (the oracle refuses a bundle that didn't survive).
  - The checkpoint identity (scheme `sha256-full/2`) is a sha256 over every byte of every file at
    the top of the checkpoint and every file the index names, subdirectories included, symlinks
    followed. Each one must be a regular file or the identity fails naming it (a broken link, a FIFO,
    or a directory where config.json, the index or a `*.safetensors` shard should be). Only dotfiles
    other than `.safetensors` ones, and other directories (listable or not), are left out. So it covers the weights,
    config.json, the index and the tokenizer files whatever a model calls them (`tokenizer.json`,
    `tiktoken.model`, `chat_template.jinja`, ...),
    and also `generation_config.json` and any incidental file such as a README, which change it too. It
    costs one read of the checkpoint and is taken before and after the measurements. An identity from
    `sha256-full/1`, which left out everything but config.json, the index and the shards, never
    matches a `/2` one, so an oracle run recorded before the change must be rerun to be compared.

- `sandbox.py`, the agent sandbox (a library; the agent loop will use it): a Docker container an
  agent works in, with no GPU, no credentials and no network but the budget proxy.
  - **Isolation.** It runs under `runc` with no GPU device, `--network none`, every capability
    dropped, no privilege escalation, a read-only root, and the harness user's uid. Memory is
    limited (16 GiB by default, no swap beyond it) and Docker keeps no log of the output.
  - **Reaching the proxy.** The proxy's Unix socket is mounted in, and a small forwarder inside
    listens on `127.0.0.1:8080`. So an agent uses `OPENAI_BASE_URL=http://127.0.0.1:8080/<role>/v1`.
    The agent starts only after the forwarder has reached the proxy once and is listening. The
    forwarder runs isolated from the workspace's Python modules, with its startup files in the
    container's own `/dev/shm`.
  - **Environment.** It is a fixed list. The API key in it is a placeholder, and the container is
    removed unstarted if Docker added anything to it.
  - **Mounts.** The agent's workspace is the only writable one. The fixed-set oracle directory and
    the knowledge pack are read-only. No mount may overlap another or a judge-only directory, and
    none carries host submounts. A mount with a host mount point inside it, a socket, pipe or
    device, a directory that can't be listed, or a file with another hard link is refused. These
    checks catch mistakes; the caller is what keeps held-out files and credentials out, by
    materialising each source itself (the workspace from the incumbent commit, not a copy of a
    working tree). The Docker daemon must be this host's, since the checks read the launcher's view
    of each source and the daemon binds its own.
  - **Output and cleanup.** `timeout_s` bounds the whole launch, setup included. `run` keeps the
    last 8 MiB of each of the agent's output streams and counts the rest. It checks and starts the container by the ID `docker create` returned, labels
    it with a fresh nonce, and afterwards removes it by that ID first and then by name and nonce,
    never another launch's container.
  - Boundary tests run on Linux with Docker (spark-5) and are skipped elsewhere.
- `proxy.py`, the budget proxy (a library; the agent loop will start it): the only route from an
  agent to a coding model. It holds the endpoint's key, and an agent's base URL is
  `<proxy>/<role>/v1`, served on loopback TCP or a Unix socket (whose file `server_close()`
  removes, so the next run can listen at the same path).
  - **What it forwards.** It sends `POST <role>/v1/chat/completions` to the endpoint as that role's
    configured model. It refuses unsent every other route, any `n` or `best_of` above 1, a
    request whose `max_tokens` and `max_completion_tokens` differ, and any content part other than
    text (an image, audio or file is billed by what it refers to, which no estimate bounds).
  - **Reservations.** Each request reserves its input and output cap together against the token
    limit, and against the dollar limit at the configured prices, before it is forwarded.
    - The input is counted with the model's tokenizer and chat template when one is configured.
      Otherwise it is estimated as the forwarded body's byte length plus the model's prompt overhead
      allowance.
    - A request whose input and the minimum output don't fit is refused. Otherwise its cap is
      lowered to fit and sent only in the field the model takes. A byte-counted request that
      doesn't fit at its own cap is tried at shorter caps, since the cap's digits are part of it.
  - **Settling.** Each reservation is settled from the reported usage, and recorded, before the
    reply that ends the request is relayed: for a stream, before its `[DONE]` event. So an agent's
    next request sees the charge. A stream is asked to include usage and is read as whole
    server-sent events, and the last usage it carried counts even if it fails afterwards. A reply
    without usage stays charged at its reservation and is marked unreconciled. A stream is relayed
    chunked, and ended with its last chunk only after the endpoint's `[DONE]`, so a stream the
    endpoint broke off reaches the agent as an incomplete response. The proxy uses no proxy from
    the environment and follows no redirect, so the key goes only to the endpoint, which must be
    HTTPS unless it is on loopback. The key may hold only letters, digits, `.`, `_`, `~` and `-`
    (characters no serializer escapes) and has at least 16 of them (so taking it out can't touch a
    stream's framing), and the errors and `Content-Type` the proxy relays or records never contain it. Dollar amounts are exact fractions throughout.
    Each run needs a ledger path that doesn't exist yet; the proxy holds it open and stops the run
    if the path stops naming that file. The roles are copied read-only at startup, and tokenizers load before the ledger is claimed. A
    model name has one configuration across roles, and only a
    stream's final usage (not interim progress counts) settles it.
  - **Stopping.** The run stops (`stop_reason`) when one of the conditions below holds. A request
    admitted earlier but not yet sent is then released unsent; one already sent completes.
    - what has been spent leaves no role's smallest request room within both limits at once
      (checked from the start, so a limit no request fits stops the run before the first). The
      smallest request is one empty user message with the minimum cap, counted the way that role's
      model counts input. Open reservations don't count as spent, since they may settle for less.
      A request too large for what is left is refused without stopping the run: the orchestrator
      sees it in `usage()`'s per-role `refused` count;
    - a reply bills more prompt tokens than the estimate, or more completion tokens than the cap
      sent;
    - the ledger can't be written. The reply is still relayed.
  - **Ledger.** Each request is one JSON line in the ledger file, and `usage()` totals them per role
    and model.

The agent loop and ledger come later.

Python 3.12 or later. `uv.lock` covers only the hosts the harness runs on, the DGX Spark (Linux
aarch64) and Apple silicon Macs (`[tool.uv] environments` in `pyproject.toml`), so `uv run` refuses any
other platform. Add it there and run `uv lock` to support one.

Tests: `uv run --group dev pytest` in this directory. They build a tiny random Llama locally, so no
model download is needed.

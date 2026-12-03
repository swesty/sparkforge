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

- `oracle <checkpoint> --out <dir> --judge-out <judge-dir> --held-out-prompts <file> --timed
  <speedbar-judge-dir>/timed.json`: loads the
  checkpoint in HF transformers (4.56 or later; safetensors only; a checkpoint with `auto_map` is
  refused; local files only, and with Hugging Face Hub kernels turned off, which transformers 5
  otherwise downloads and swaps into the model on CUDA), records the residual stream at every layer
  boundary (`hidden.0` is the embeddings,
  `hidden.<i>` the output of decoder block i, the last one captured before the final norm, which is
  kept separately as `final_norm`) and the final logits, teacher forced on
  the fixed prompts (in `prompts.py`, meant to be visible) and the judge's held-out prompts, measures
  the reference's noise floor from a second run with a different attention implementation, and writes a
  SHA-256 manifest in each directory.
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
  - The timed sequences from `speedbar` (`--timed`, which must be for this checkpoint) get a reference
    at every timed position: one teacher-forced sdpa pass over prefix + consumed tokens, keeping
    float32 top-1, log P of the token the sequence has next (the one the judge forces) and the top-1
    log P for positions ctx-1 to ctx+steps-1. They go into `--judge-out` (`timed.json`, as given, and
    `timed/<ctx>-<rep>.safetensors`), never `--out`.
  - GPU otherwise idle: the oracle waits (up to 600 s) for any other process using the GPU to leave
    before it loads the model, and if one appears while the references are computed, they are discarded
    and computed again (up to 3 more times). It never stops the other process.
  - Modes are explicit: `--out` directories 0755 and files 0644, `--judge-out` 0700 and 0600.
  - A non-finite reference or floor stops the oracle.
- `speedbar <checkpoint> --out speedbar.json --judge-out <judge-dir> --timed-prompts <file>`: runs
  before the oracle and decides the timed sequences and the speed bar (`speedbar.py` has the details).
  - Timed sequences: one per bench context (`--contexts`, default 4096,32768) and repeat (`--reps`,
    default 3), each prefix cut from its own text in `--timed-prompts` (a JSON array of strings in
    judge-controlled storage, refused inside a sparkforge checkout, the package or `--judge-out`; each
    text at least context + `--steps` + 1 tokens). Two prefixes, or a prefix and a fixed prompt, may
    not share their first 16 tokens (one vLLM prefix-cache block), and no two prefixes may be the same
    tokens however short (texts that begin with the same BOS give one-token prefixes at context 1).
  - Support is decided from vLLM's model registry before anything loads: `--vllm-python` (a JSON argv,
    default `["python3"]`, such as `["docker", "exec", "<container>", "python3"]`) must import the vLLM
    the server runs; its `ModelRegistry.get_supported_archs()` is checked against the config's
    `architectures`.
  - When vLLM implements the model, the speed bar waits for the GPU to be idle, starts vLLM itself
    (`--vllm-command`, a JSON argv template; default `vllm serve {checkpoint}` on 127.0.0.1, one
    sequence, prefix caching off, max model length the longest context + steps + 1), checks that the
    server reports this checkpoint's path (or `--vllm-root`), warms it up on the fixed prompts at each
    context and decodes each timed sequence once: greedy, `logprobs` 1, steps + 1 tokens. The checkpoint
    path is resolved once, launched by that path, and hashed again before anything is published. Each
    launch also hashes the checkpoint at the root the server reports (its own path, or `--vllm-root`)
    through `--vllm-python`, which must therefore see the server's filesystem, in its container when it
    has one. It must match before any prompt is sent, so a container mounting another revision, even at
    the host's path, can't stand in for it. `--vllm-root` must be an absolute path (a snapshot
    directory): a Hub id names no revision, so the cache's default ref may not be what vLLM loaded.
  - No command (`--vllm-command`, `--vllm-profile-command`, `--vllm-python`) may carry a credential:
    an option named for one (`--api-key`, `--private-key`, `--hf-token`) or a `NAME=value` whose name
    says token, key, secret or password (`PRIVATE_KEY=...`), alone, as an option's value
    (`--env=HF_TOKEN=...`, docker's attached `-eAPI_KEY=...`) or as a word of a shell body passed as one argument (`sh -c "export
    HF_TOKEN=...; ..."`, quoted or not: `export "HF_TOKEN"=...`), is refused before anything runs, since other processes can read command
    lines; so is a URL carrying user information (`https://user:pw@proxy`, `https://<token>@host`).
    So is an HTTP authorization header or scheme (`-H "Authorization: Bearer ..."`, `X-Api-Key: ...`,
    `--oauth2-bearer`). Credentials go through the environment, which the server inherits (`docker run -e NAME`
    without a value). Each of the three also takes `@<file>` holding its JSON, which keeps the template
    off the harness's own command line.
  - `{checkpoint}` and `{profile}` are paths, so neither may sit inside text a shell or interpreter
    reads as code (`sh -c "vllm serve {checkpoint}"`, a `python -c` body), where a path holding `$`, a
    quote or a space would be expanded, split or run; such a template is refused before anything runs.
    Each must be an argument of its own or a plain `--option=`, `NAME=` or `-v <path>:...` argument, and
    a wrapper takes it positionally (`sh -c 'exec vllm serve "$1" ...' sh {checkpoint}`). Placeholders
    are replaced in one pass, so a path that itself holds `{port}` stays as it is.
  - The harness never sends an API key. It can't tell what answers on the port until that answer is
    checked, and a key sent first would go to whatever took the port. The server listens on loopback
    only and needs none, so a `VLLM_API_KEY` in the environment the server inherits is refused before
    anything runs, and a server that answers `/v1/models` with 401 stops the run. For the same reason
    the server must take requests from this host only. A template that says otherwise (`--host` with
    anything but `127.0.0.1` or `localhost`, `::1` included, since the harness connects to 127.0.0.1; `docker`, `podman` or `nerdctl` without `--network host`, since a
    peer container on a bridge reaches the server at its container address; a published port without
    an IPv4 loopback address, or `-P`) is refused before anything runs. Once the server answers, every
    process of the launch must also share the harness's network namespace (compared by the
    namespace's inode, or, for a root process in a container, by its interfaces and local addresses
    from `/proc/<pid>/net`, which any user can read), or the run stops. What a template can't show (a wrapper
    script) is checked once the server answers `/health`, before anything else: every launch (the
    profiled one too) connects to the port at each of the host's own non-loopback addresses (`ip -o
    addr show`, or `ifconfig`), and the run stops if anything answers there. That leaves an exposed
    wrapper reachable for at most one health poll after it starts listening, with no prompt sent.
  - Each launch takes a new free port (chosen by the kernel on 127.0.0.1), so a forwarding route set
    up before it (a reverse proxy whose upstream is a fixed local port, left pointing at a port an
    earlier server used) doesn't lead to the server. `--vllm-port` fixes the port instead, and then
    nothing may forward to it: the harness can't see a forward on the host's own loopback. Before any
    prompt goes to the port, the server answering there must be shown to be the one just started: the port must be free before the launch, and `{served_name}` is
    `--vllm-served-name` plus a suffix made for that launch, which `/v1/models` must list. So every
    command must pass `{served_name}` to vLLM. The GPU processes counted as the server's are the
    command's process tree and the tree under the process with an argument that is that name or ends in
    `=<name>` (`vllm serve`,
    whose child is the engine, in a container too); any other GPU process that appears while vLLM
    starts, even in the same container, is waited for, not allowed. A process on the same host that can
    read the command line, take the port after the check and answer as vLLM would still get prompts: the
    fleet runs everything under one account, which can read the judge directory anyway.
  - The bar's measure is the client time from the request to the last token (`e2e_s`, median over
    repeats); decode tok/s is recorded for information. Every measurement, the first included, needs
    evidence that it paid for its whole prefill: the command passes `--no-enable-prefix-caching`,
    vLLM's prefix-cache hit counter is unchanged across it, or a `/reset_prefix_cache` just before it
    answered 200. Otherwise the attempt fails, since a custom server may cache blocks smaller than the
    16 tokens the distinct-prefix rule assumes. Every streamed token must carry a finite
    logprob, or the measurement fails like any other. A measurement another GPU process overlapped is
    discarded and retried (`--overlap-retries`, default 3); the retry counts only if vLLM's prefix-cache
    hit counter shows it paid for its prefill again, or `/reset_prefix_cache` (a `VLLM_SERVER_DEV_MODE`
    endpoint) answered 200. One the prefix cache served part of is refused. vLLM is then started once
    more under Nsight Systems for one warm-up and one timed sequence (`--vllm-profile-command`; the
    default is `nsys profile` around the default command, so a custom `--vllm-command` needs its own, or
    `--no-profile`). Each report gets a path of its own, `<--profile-out>.<UTC time>-<random>.nsys-rep`
    (`--profile-out` defaults to beside `--out`), so no run replaces a report an earlier
    `speedbar.json` names with its sha256. The profiled request gets the same ownership check and GPU
    watch as the timed ones, and an overlapped report is discarded. A failed start or measurement is
    retried `--vllm-retries` times (default 2). Only stream events that carry a token mark a time, so a
    text-only flush after the last token doesn't lengthen the bar.
  - The bar: vLLM's times when it measured and no `--speed-bar` is given; the given tok/s otherwise,
    whatever vLLM supports; none when vLLM doesn't implement the model or `--speed-bar none`. The
    planner's ceiling is never the bar. The timed steps consume vLLM's tokens when vLLM supplies the bar,
    and the held-out text's own next tokens otherwise.
  - Exit status: 0 with a bar decided; 3 when vLLM implements the model, no bar is set and every attempt
    failed (`kind` "failed"; the run must stop before any agent starts, and no `timed.json` is written);
    2 when the inputs are unusable, another process kept the GPU busy, every measurement was overlapped,
    or no profile was kept.
  - `--judge-out` (made 0700 before anything is written, files 0600) gets `timed.json`, vLLM's logs
    (`vllm-attempt<n>.<UTC time>-<random>.log` and `vllm-profile.<UTC time>-<random>.log`, each created
    as a new 0600 file before vLLM starts, so a run never appends to or changes the mode of a file it
    didn't create; earlier runs' logs stay) and `speedbar-diagnostics.json`: the commands as run, which
    may carry credentials, and every failure's detail (log tails, what a server answered). It must be a
    different directory from the oracle's `--judge-out`, which the oracle replaces as a whole.
    `speedbar.json` holds no token, no command and no log text, only summaries the harness wrote, and
    may not be the `--timed-prompts` file (directly or through a link) or inside `--judge-out`. A link or
    anything but a regular file at a judge output path is refused, never followed.
  - `speedbar.json` and `timed.json` are published as one generation, under locks beside the summary
    and in the judge directory so concurrent runs can't interleave them: the summary first (if it can't
    be written, neither file changes), then the tokens (if they can't be, the previous summary is put
    back). The summary's `timed_sha256` names the tokens it goes with. While the two are being replaced,
    `.speedbar-publishing` sits in the judge directory; a run killed in between leaves it, and the oracle
    refuses the `timed.json` beside it until a publication completes; a later publication that fails
    leaves it there too. A failed publication, including one whose locks can't be taken, removes this
    run's profile report, and so does any failure before publication (a diagnostics write, the final
    checkpoint check). A FIFO or anything else not a regular file at a lock or `--out` path is
    refused at once, without blocking on it. `--judge-out` must be a directory of the invoking user's own, not a link to one. If
    only the final removal of `.speedbar-publishing` fails, both files are published and the report
    the summary names stays; the error says to remove the marker by hand. Any interruption before the
    summary names the report (SIGTERM while waiting for a lock, say) removes it; whether it does is
    read from the summary on disk, under the publication locks, so a signal just after the summary is
    replaced keeps the report it names.
  - `timed.json` names the summary it belongs to (`summary`, an absolute path), and the oracle refuses a
    `timed.json` whose summary is missing or records another `timed_sha256`, at the start and again
    just before it publishes, so a publication during the oracle's run leaves nothing published. A judge directory whose
    `timed.json` belongs to another summary that still exists is refused, by the CLI before the run
    and by `publish`, so two summaries never share one set of tokens. The oracle holds speedbar's
    publication lock (shared) from its last check of the generation until both of its bundles are
    committed. `--out` may not lie inside the checkpoint directory, and an existing file there is
    replaced only if it is an earlier speedbar summary, of this format or the previous release's
    (otherwise the run is refused and the file kept byte for byte). `--judge-out` must be new, empty or
    one speedbar marked as its own (`.sparkforge-speedbar-judge`), and a `timed.json` there must be
    speedbar's, so another tool's files are never replaced or deleted. The oracle holds both of
    speedbar's publication locks, the summary's and the judge directory's, in that order. Publication locks are taken once per file, however each is reached (a hard link).
  - SIGTERM or SIGHUP (a timeout, a closed terminal) stops the run like Ctrl-C: the server it started
    and every process under it are stopped and reaped, the port is released, and the exit status is
    128 + the signal. A "failed" result removes the earlier `timed.json`.
  - "Using the GPU" means appearing in `nvidia-smi --query-compute-apps`, which on the DGX Spark lists
    container processes by host PID: a serving lane holding the GPU counts even while idle. Without a
    working nvidia-smi nothing is measured (an idle GPU can't be shown); the oracle on the CPU doesn't
    check the GPU. The listing is sampled: at the start and end of each measurement and every
    `watch_poll_s` (5 s) between, so a job that starts and exits between two samples isn't seen.
    `speedbar.json` says so in `gpu_idle` (`"evidence": "sampled"`, the source, the poll interval,
    `"interval_level": false`). The harness never stops another process; on spark-5 the `vllm_qwen38_next` lane has to be stopped by the operator
    first.
  - The checkpoint identity is a SHA-256 over every byte of every shard (the top-level
    `.safetensors` files and every file the index names, subdirectories included) plus config.json and
    the index, so it costs one read of the weights per run.

The agent loop, sandbox, budget proxy and ledger come later.

Python 3.12 or later. `uv.lock` covers only the hosts the harness runs on, the DGX Spark (Linux
aarch64) and Apple silicon Macs (`[tool.uv] environments` in `pyproject.toml`), so `uv run` refuses any
other platform. Add it there and run `uv lock` to support one.

Tests: `uv run --group dev pytest` in this directory. They build a tiny random Llama locally, so no
model download is needed.

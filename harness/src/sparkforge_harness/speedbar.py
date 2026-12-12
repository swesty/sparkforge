"""The speed bar and the timed sequences (spec `model-onboarding`): "vLLM support is decided from its
model registry", "The speed bar is vLLM on the same GPU when vLLM runs the model", "An explicit
speed bar holds whatever vLLM supports", "Without vLLM support there is no comparable speed bar",
"The bar and the candidate are timed on matching boundaries", "The bar and the candidates decode
the same tokens" and "The oracle measures with the GPU otherwise idle".

This runs before the oracle, whose timed references (`oracle --timed`) are computed over the tokens
decided here. In order:

1. Each timed sequence's prefix is cut from the judge's timed texts (`timed.plan`): one per bench
   context and repeat, each from its own text.
2. vLLM's model registry is asked whether it implements the config's `architectures`, before
   anything loads, through the recipe's Python (`recipe`, `vllm_server.registry`).
3. If it does, vLLM is started from the recipe once the GPU is idle, warmed up at each context on
   the fixed prompts (never on a timed prefix), and each timed sequence is decoded once: single
   stream, greedy, `logprobs` 1, steps+1 tokens (the prefill's output, then one per timed step). The
   time is taken here, from sending the request to the last timed token, so work vLLM does in
   prefill counts. The harness starts every server with prefix caching off, so each prefill is paid
   in full. A measurement another GPU process overlapped is discarded and retried; the other process
   is never touched.
   With an Nsight Systems installation in the recipe (`nsys`), vLLM is then started once more under
   the profiler (spec "vLLM profile kept"): one warm-up, then the first timed sequence again, with
   the capture running from just before its request to just after its last token (so its prefill is in
   the report, ahead of the decode steps), under the same idle check, attribution and watch. An
   overlapped report is discarded. A failed profiled launch is retried `--vllm-retries` times; after
   that the bar stands and the summary says why there is no profile. Nothing is timed under the
   profiler.
4. The bar: vLLM's times when vLLM measured and no bar was set; the set bar otherwise (`--speed-bar
   <tok/s>`); none when vLLM doesn't implement the model or the bar is "none". The planner's byte
   ceiling is never the bar.
5. The tokens the timed steps consume are vLLM's when vLLM supplies the bar, and the held-out text's
   own next tokens otherwise.

When vLLM implements the model, no bar is set and every attempt fails (the configured retries
included), the kind is "failed" and the caller stops the run before any agent starts. With a bar
set, or "none", the failure is only recorded.

Each run writes two new directories (an existing path is refused) and never changes them afterwards:
`--out` (agents may read it) holds speedbar.json and the profile, vllm-decode.nsys-rep; `--judge-out`
(owner-only) holds timed.json, vLLM's logs and speedbar-diagnostics.json, and last manifest.json
(`timed.seal`), which also records the sha256 of speedbar.json and of the profile. A judge directory without a manifest is from a run that didn't finish.

speedbar.json (holds no token):
    format         "sparkforge-speedbar/2"
    run            this run's id (the judge manifest's too)
    kind           "vllm", "explicit", "none" or "failed"
    why            (none, failed) the reason
    tok_s          (explicit) the set bar
    tokens_source  "vllm" or "held_out_text"
    contexts       vLLM's measurements when it ran: per context e2e_s (median seconds from request to
                   last timed token, the bar's measure), runs_e2e_s, decode_tok_s and runs_decode_tok_s
                   (for information: null for a run whose stream gave no decode window, and the median
                   of the runs that have one), ttft_s and the discarded count
    registry       {"version", "supported"} or {"error"}; also architectures, gpu, steps, reps,
                   checkpoint_identity, timed_sha256, gpu_idle and vllm (recipe_sha256, runner,
                   attempts, failure)
    profile        null when vLLM didn't measure; {"file", "sha256", "bytes", "ctx", "rep", "steps",
                   "attempts"} for the kept report (a file beside speedbar.json; the capture is that
                   context's prefill and timed steps); or {"error", "attempts"} saying why none was kept
Every reason in it is a summary this code wrote; logs and what a server answered go only to the
judge directory.
"""
from __future__ import annotations

import dataclasses
import hashlib
import http.client
import json
import math
import os
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from . import gpu as gpu_mod
from . import recipe as recipe_mod
from . import timed as timed_mod
from .files import copy_regular
from .provenance import checkpoint_identity
from .vllm_server import Failure, RegistryError, Server, ServerFailed, free_port, launch_processes, registry

FORMAT = "sparkforge-speedbar/2"

# Errors a request or its stream can raise that mean "no valid measurement", not "stop the run".
REQUEST_ERRORS = (OSError, http.client.HTTPException, ValueError)

MIN_STEPS = 2  # fewer leaves no decode window to time
WARMUP_STEPS = 32
PROFILE_FILE = "vllm-decode.nsys-rep"  # in --out, beside speedbar.json


def context_prompt(base: list[int], ctx: int) -> list[int]:
    """A prompt of exactly `ctx` tokens: the base prompt repeated and cut."""
    if not base:
        raise ValueError("empty base prompt")
    return (base * -(-ctx // len(base)))[:ctx]


def decode_rate(chunk_times: list[float], chunk_tokens: list[int], completion_tokens: int) -> float | None:
    """Decode tok/s from a streamed completion, leaving out the first chunk's tokens (they come out
    of prefill). None when there is nothing after the first chunk or no time between the first and the
    last, as when a server sends the whole completion in one event."""
    if len(chunk_times) < 2:
        return None
    window = chunk_times[-1] - chunk_times[0]
    return (completion_tokens - chunk_tokens[0]) / window if window > 0 else None


def _token_id(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def event_problem(obj) -> str | None:
    """What's wrong with the shape of one parsed stream event, or None when `complete` can read it."""
    if not isinstance(obj, dict):
        return f"a JSON {type(obj).__name__}, not an object"
    if obj.get("usage") is not None and not isinstance(obj["usage"], dict):
        return "usage isn't an object"
    choices = obj.get("choices")
    if choices is not None and not isinstance(choices, list):
        return "choices isn't a list"
    for ch in choices or []:
        if not isinstance(ch, dict):
            return "a choice isn't an object"
        ids = ch.get("token_ids")
        if ids is not None and (not isinstance(ids, list) or not all(_token_id(t) for t in ids)):
            return "token_ids isn't a list of token ids"
        if ch.get("logprobs") is not None and not isinstance(ch["logprobs"], dict):
            return "logprobs isn't an object"
    return None


def complete(port: int, model: str, prompt: list[int], produce: int, *, timeout: float = 7200) -> dict:
    """One streamed greedy completion of exactly `produce` tokens with `logprobs` 1. Returns the
    tokens, each token-bearing chunk's time since the request was sent and its token count, the
    tokens' logprobs, ttft_s, e2e_s (to the last token) and decode_tok_s; or {"error", "detail"} when
    it isn't a valid measurement. "error" is written here; "detail" may quote the server (judge-only).
    decode_tok_s is information only (the bar is e2e_s), so a stream with no decode window, such as one
    event carrying every token, is still a measurement, with decode_tok_s None."""
    body = {"model": model, "prompt": prompt, "max_tokens": produce, "min_tokens": produce, "ignore_eos": True,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True,
            "logprobs": 1,  # vLLM then computes a log-softmax every step, as the judge's engines do
            # greedy over the model's own logits: no penalty, whatever a generation_config.json says
            # (the launch also passes --generation-config vllm)
            "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    times, counts, ids_all, lps, usage, done = [], [], [], [], None, False
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return {"error": f"HTTP {resp.status}", "detail": resp.read().decode("utf-8", "replace")[:300]}
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            try:
                obj = json.loads(line[5:])
            except ValueError as e:
                return {"error": "the stream has a chunk that isn't JSON", "detail": str(e)}
            problem = event_problem(obj)
            if problem:
                return {"error": f"the stream has a malformed event ({problem})", "detail": repr(line[5:120])}
            usage = obj.get("usage") or usage
            for ch in obj.get("choices") or []:
                ids = ch.get("token_ids")
                if ids is None and ch.get("text"):
                    return {"error": "a streamed chunk has text but no token_ids, so the timed tokens can't be counted"}
                if not ids:  # only an event that carries a token marks a time
                    continue
                times.append(time.perf_counter() - t0)
                counts.append(len(ids))
                ids_all.extend(ids)
                tl = (ch.get("logprobs") or {}).get("token_logprobs")
                if not isinstance(tl, list) or len(tl) != len(ids):
                    return {"error": "a streamed chunk has no token_logprobs for its tokens, so the server didn't "
                                     "run with logprobs 1"}
                if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in tl):
                    return {"error": "a streamed chunk has a token logprob that isn't a finite number",
                            "detail": repr(tl)[:120]}
                lps.extend(tl)
    finally:
        conn.close()
    if not done:
        return {"error": "the stream ended without its data: [DONE] marker, so it may have been cut short"}
    n = (usage or {}).get("completion_tokens")
    if not isinstance(n, int):
        return {"error": "the stream ended without a usage record of completion tokens"}
    if n != produce:
        return {"error": f"the completion has {n} tokens, not the {produce} requested"}
    if sum(counts) != n:
        return {"error": f"the stream carried {sum(counts)} token ids but its usage record says {n}"}
    return {"tokens": ids_all, "chunk_times_s": times, "chunk_tokens": counts, "token_logprobs": lps,
            "ttft_s": times[0], "e2e_s": times[-1], "decode_tok_s": decode_rate(times, counts, n)}


def served_root(port: int, model: str, timeout: float = 30) -> str:
    """The `root` /v1/models gives for `model`: the path the server loaded."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise ValueError(f"/v1/models answered HTTP {resp.status}")
    finally:
        conn.close()
    doc = json.loads(body)
    if not isinstance(doc, dict) or not isinstance(doc.get("data"), list):
        raise ValueError("/v1/models didn't answer with a model list")
    entries = doc["data"]
    entry = next((e for e in entries if isinstance(e, dict) and e.get("id") == model), None)
    if entry is None:
        raise ValueError(f"/v1/models doesn't list {model!r}")
    root = entry.get("root")
    if not isinstance(root, str) or not root:
        raise ValueError(f"/v1/models gives no root path for {model!r}")
    return root


def local_gpu() -> str | None:
    """The local GPU's name, or None when nvidia-smi isn't there or fails."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=30)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    names = [line.strip() for line in r.stdout.splitlines() if line.strip()]
    return ", ".join(names) if r.returncode == 0 and names else None


def parse_bar(text: str | None):
    """`--speed-bar`: None (vLLM supplies the bar), "none", or a positive tok/s."""
    if text is None or text == "none":
        return text
    try:
        v = float(text)
    except ValueError:
        v = math.nan
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"--speed-bar must be \"none\" or a positive tok/s, not {text!r}")
    return v


@dataclass
class Settings:
    contexts: list[int]
    reps: int = 3
    steps: int = 256
    speed_bar: object = None  # None, "none" or tok/s
    retries: int = 2  # further attempts after a failed start or measurement
    recipe: recipe_mod.Recipe = field(default_factory=recipe_mod.Recipe)
    startup_timeout_s: float = 3600
    startup_poll_s: float = 2
    idle_timeout_s: float = 600
    idle_poll_s: float = 5
    overlap_retries: int = 3
    watch_poll_s: float = 5  # see `gpu`: each poll costs the measured engine a little
    gpu_query: object = None  # tests replace nvidia-smi
    env: dict | None = None  # the base environment for the recipe's commands (default: this process's)
    profile_finish_timeout_s: float = 1800  # for the profiler to write its report once the capture ended


class Stop(Exception):
    """The speed bar can't continue (the GPU stayed busy, the inputs are unusable)."""


class _Attempt(Failure):
    """One attempt at vLLM failed; another may be tried."""


def _say(msg: str) -> None:
    print(f"speedbar: {msg}", file=sys.stderr, flush=True)


def _complete(port: int, model: str, prompt: list[int], produce: int) -> dict:
    try:
        return complete(port, model, prompt, produce)
    except REQUEST_ERRORS as e:
        return {"error": f"the request failed ({type(e).__name__})", "detail": str(e)}


def _prepare(ckpt: Path, s: Settings, log: Path, diag: dict, leftovers: list,
             profile: Path | None = None) -> tuple[Server, str]:
    """The server for one launch, not started yet: a new free port and a served name made for this
    launch alone. Nothing runs until `_launch`, so the caller owns the server before it exists. With
    `profile`, the launch runs under the recipe's profiler, which writes `<profile>.nsys-rep`."""
    r = s.recipe
    port = free_port()
    name = f"sparkforge-speedbar-{secrets.token_hex(6)}"
    argv = recipe_mod.host_argv(r, recipe_mod.serve_argv(r, ckpt, port=port, name=name,
                                                         max_model_len=max(s.contexts) + s.steps + 1,
                                                         profile=profile), s.env)
    diag.update(argv=argv, port=port, log=log.name)
    server = Server(argv, port, log, env=recipe_mod.environment(r, s.env),
                    container=name if r.runner == "docker" else None, leftovers=leftovers)
    return server, name


def _launch(server: Server, name: str, ckpt: Path, s: Settings) -> None:
    """Starts vLLM and shows that what answers on the port is that server: /v1/models lists the name
    made for this launch alone, with this checkpoint as its root. Raises _Attempt; the caller stops the
    server whatever happens."""
    try:
        server.start(s.startup_timeout_s, s.startup_poll_s)
    except ServerFailed as e:
        raise _Attempt(e.summary, e.detail) from e
    try:
        root = served_root(server.port, name)
    except REQUEST_ERRORS as e:
        raise _Attempt(f"what answers on 127.0.0.1:{server.port} doesn't list this launch's served name, so it "
                       "isn't shown to be the server this run started", str(e)) from e
    if root != str(ckpt):
        raise _Attempt("the server reports another checkpoint path than the one it was started on",
                       f"it reports {root!r}, not {str(ckpt)!r}")


def _attribute(server: Server, name: str, s: Settings) -> set[int]:
    """The GPU processes that belong to the server just started (`launch_processes`). Any other GPU
    process is left out, so the measurements wait for it to leave."""
    procs = (s.gpu_query or gpu_mod.compute_processes)()
    mine = launch_processes(server.proc.pid, name)
    allowed = {p.pid for p in procs if p.pid in mine}
    if not allowed and not server.alive():
        raise _Attempt("the vLLM server exited before it showed up on the GPU",
                       f"serving {name}; exit status {server.proc.poll()}")
    if not allowed:
        raise Stop(f"no GPU process belongs to the vLLM server this run started (serving {name}); the listing has "
                   + (", ".join(p.describe() for p in procs) or "none"))
    others = [p for p in procs if p.pid not in allowed]
    if others:
        _say("another GPU process started while vLLM did: " + ", ".join(p.describe() for p in others) +
             "; the measurements wait for it to leave")
    return allowed


def _measure_one(server: Server, name: str, s: Settings, prefix: list[int], allowed: set[int]) -> dict:
    """One timed sequence on an otherwise idle GPU; an overlapped run is discarded and retried, even when
    its request failed (the other process may be why), as long as the server is still up."""
    discarded = []
    for _ in range(s.overlap_retries + 1):
        gpu_mod.wait_idle(allowed, timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
        with gpu_mod.Watch(allowed, poll_s=s.watch_poll_s, query=s.gpu_query) as w:
            r = _complete(server.port, name, prefix, s.steps + 1) if w.clean else None
        if not server.alive():
            raise _Attempt("the vLLM server exited during the measurement")
        if w.clean:
            if "error" in r:
                raise _Attempt(f"vLLM gave no valid measurement: {r['error']}", r.get("detail", ""))
            r["discarded"] = discarded
            return r
        discarded.append(w.why())
        _say(f"discarded a measurement: {w.why()}; retrying")
    raise Stop(f"every one of {s.overlap_retries + 1} measurements was overlapped by another GPU process "
               f"({discarded[-1]}); the harness never stops another process, so free the GPU and rerun")


def _vllm_attempt(ckpt: Path, s: Settings, seqs: list[dict], warm: list[int], log: Path, diag: dict,
                  leftovers: list) -> list[dict]:
    """Starts vLLM, warms it up, measures every timed sequence once, stops it. Raises _Attempt. One
    try owns the server from before it starts to after the last measurement, so a signal at any point
    in between still stops it."""
    gpu_mod.wait_idle(set(), timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
    server, name = _prepare(ckpt, s, log, diag, leftovers)
    try:
        _launch(server, name, ckpt, s)
        allowed = _attribute(server, name, s)
        for ctx in s.contexts:
            r = _complete(server.port, name, context_prompt(warm, ctx), min(WARMUP_STEPS, s.steps + 1))
            if "error" in r:
                raise _Attempt(f"the warm-up at context {ctx} failed: {r['error']}", r.get("detail", ""))
        out = []
        for q in seqs:
            _say(f"measuring context {q['ctx']} repeat {q['rep']}")
            out.append(_measure_one(server, name, s, q["prefix"], allowed))
        return out
    finally:
        server.stop()


def _profile_call(port: int, path: str) -> int | str:
    """POSTs vLLM's profiler start or stop; the HTTP status, or the error's name."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        conn.request("POST", path)
        resp = conn.getresponse()
        resp.read()
        return resp.status
    except (OSError, http.client.HTTPException) as e:
        return type(e).__name__
    finally:
        conn.close()


def _profile_attempt(ckpt: Path, s: Settings, seq: dict, warm: list[int], work: Path, dest: Path, log: Path,
                     diag: dict, leftovers: list) -> dict:
    """Starts vLLM under the profiler, warms it up at the sequence's context, decodes the sequence
    with the capture on, lets the profiler write its report into `work` (a new directory, removed
    afterwards), and copies the report to the new file `dest`. Returns the copy's sha256 and size.
    Raises _Attempt; an overlapped capture is one, and its report is never copied."""
    gpu_mod.wait_idle(set(), timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
    # A docker image may run as another user than the caller, who owns `work`; it holds only the
    # profiler's output for the length of this launch, and the kept report is a copy the caller owns.
    timed_mod.create_dir(work, 0o777 if s.recipe.runner == "docker" else 0o755)
    try:
        server, name = _prepare(ckpt, s, log, diag, leftovers, profile=work / "vllm-decode")
        try:
            _launch(server, name, ckpt, s)
            allowed = _attribute(server, name, s)
            r = _complete(server.port, name, context_prompt(warm, seq["ctx"]), min(WARMUP_STEPS, s.steps + 1))
            if "error" in r:
                raise _Attempt(f"the profiled launch's warm-up failed: {r['error']}", r.get("detail", ""))
            gpu_mod.wait_idle(allowed, timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
            start = r = None
            with gpu_mod.Watch(allowed, poll_s=s.watch_poll_s, query=s.gpu_query) as w:
                if w.clean:
                    start = _profile_call(server.port, "/start_profile")
                    if start == 200:
                        r = _complete(server.port, name, seq["prefix"], s.steps + 1)
                        # The profiler ends the server when the capture stops, so this call may see the
                        # connection drop instead of an answer.
                        diag["capture_calls"] = [start, _profile_call(server.port, "/stop_profile")]
            if not w.clean:
                raise _Attempt(f"the profiled run was overlapped, so its report is discarded: {w.why()}")
            if start != 200:
                raise _Attempt(f"vLLM's /start_profile answered {start}, so nothing was captured (the profiled "
                               f"launch passes {' '.join(recipe_mod.PROFILER_ARGS)}, which this vLLM may not take)")
            if "error" in r:
                raise _Attempt(f"the profiled decode failed: {r['error']}", r.get("detail", ""))
            status = server.wait(s.profile_finish_timeout_s)
            diag["profiler_exit"] = status
            if status is None:
                raise _Attempt(f"the profiler hadn't finished its report {s.profile_finish_timeout_s:.0f} s after "
                               "the capture ended", server.log_tail())
            if status != 0:  # nsys exits 0 once the report is written, though it ended the server itself
                raise _Attempt(f"the profiler exited with status {status} after the capture, so its report may "
                               "not be whole", server.log_tail())
        finally:
            server.stop()
        try:
            sha, size = copy_regular(work / PROFILE_FILE, dest)
        except FileNotFoundError as e:
            raise _Attempt("the profiler left no report", server.log_tail()) from e
        except OSError as e:
            raise _Attempt("the profiler's report can't be copied", str(e)) from e
        if size == 0:
            dest.unlink()
            raise _Attempt("the profiler's report is empty", server.log_tail())
        return {"sha256": sha, "bytes": size}
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if work.exists():
            diag["work_left"] = str(work)
            _say(f"warning: couldn't remove the profiler's working directory {work}")


def _profile(ckpt: Path, s: Settings, seq: dict, warm: list[int], out: Path, logs: Path, diag: list,
             leftovers: list) -> dict:
    """Keeps a profile of vLLM decoding `seq` as `out`/vllm-decode.nsys-rep and returns speedbar.json's
    "profile" entry: the kept file, or why there is none. Never raises for a failed profile: the bar
    was measured without the profiler and stands either way."""
    r = s.recipe
    summary: dict = {"attempts": []}

    def none(why: str) -> dict:
        _say(f"no profile of vLLM's decode was kept: {why}")
        return {"error": why, **summary}
    if not r.nsys:
        return none("the recipe names no Nsight Systems installation (its \"nsys\" key)")
    try:
        found = Path(r.nsys, "bin", "nsys").is_file()
    except OSError as e:  # an installation this user can't look into, for one
        return none(f"the recipe's nsys installation can't be read on this host ({r.nsys}: {type(e).__name__})")
    if not found:
        return none(f"the recipe's nsys installation has no bin/nsys on this host ({r.nsys})")
    try:
        recipe_mod.check_mounts(r, ckpt, out)
    except recipe_mod.RecipeError as e:
        return none(str(e))
    for n in range(s.retries + 1):
        attempt = {"attempt": n + 1}
        diag.append(attempt)
        try:
            _say(f"profiling vLLM's decode at context {seq['ctx']} (attempt {n + 1} of {s.retries + 1})")
            kept = _profile_attempt(ckpt, s, seq, warm, out / f".vllm-profile-{n + 1}", out / PROFILE_FILE,
                                    logs / f"vllm-profile{n + 1}.log", attempt, leftovers)
            return {"file": PROFILE_FILE, **kept, "ctx": seq["ctx"], "rep": seq["rep"], "steps": s.steps, **summary}
        except _Attempt as e:
            attempt.update(summary=e.summary, detail=e.detail)
            summary["attempts"].append(e.summary)
            _say(f"profile attempt {n + 1} of {s.retries + 1} failed: {e.summary} (details in the judge directory)")
        except (gpu_mod.GpuBusy, gpu_mod.GpuQueryError, Stop, timed_mod.TimedError, recipe_mod.RecipeError) as e:
            attempt.update(summary=str(e))
            return none(str(e))
    return none(f"all {s.retries + 1} profiled launches failed; the last: {summary['attempts'][-1]}")


def run(ckpt: Path, s: Settings, *, tokenizer, timed_texts: list[str], fixed: list[list[int]], logs: Path,
        diag: dict, run_id: str, identity: str | None = None, profile_dir: Path | None = None
        ) -> tuple[dict, str | None]:
    """Decides the bar and the timed sequences. Returns speedbar.json's content and timed.json's text
    (None when the kind is "failed"). vLLM's logs go to `logs` (the judge directory); `diag` collects
    what may quote a log or a server (judge-only). `identity` is the checkpoint's sha256 taken before
    the tokenizer was loaded (the CLI does this); without it the identity is taken here, first.
    `profile_dir` is where a profile of vLLM's decode is kept when vLLM measured (the CLI passes
    --out); without it none is attempted."""
    ckpt = Path(ckpt).resolve(strict=True)
    if s.steps < MIN_STEPS:
        raise Stop(f"--steps must be at least {MIN_STEPS}")
    try:
        recipe_mod.check_mounts(s.recipe, ckpt)
    except recipe_mod.RecipeError as e:
        raise Stop(str(e)) from e
    identity = identity or checkpoint_identity(ckpt)["sha256"]
    # The warm-up sends the fixed prompts repeated out to each context, so a timed prefix mustn't share
    # a cache block with those either.
    warm = [t for f in fixed for t in f]
    warmups = [context_prompt(warm, ctx) for ctx in s.contexts] if warm else []
    try:
        seqs = timed_mod.plan(tokenizer, timed_texts, s.contexts, s.reps, s.steps, fixed + warmups)
    except timed_mod.TimedError as e:
        raise Stop(str(e)) from e
    r = s.recipe
    # env by name only: its values may be secrets, and the recipe's sha256 in the bar attributes them
    diag.update(recipe={**dataclasses.asdict(r), "env": sorted(r.env)}, registry=None, attempts=[], profile=[])
    leftovers: list[str] = []
    archs = json.loads((ckpt / "config.json").read_text()).get("architectures") or []
    bar = {"format": FORMAT, "run": run_id, "gpu": local_gpu(), "checkpoint_identity": identity,
           "architectures": archs, "steps": s.steps, "reps": s.reps, "contexts": [], "profile": None,
           # nvidia-smi's process listing sampled at the start, every poll_s and at the end of each
           # measurement: a job that starts and exits between two samples isn't seen.
           "gpu_idle": {"evidence": "sampled", "source": "nvidia-smi --query-compute-apps",
                        "poll_s": s.watch_poll_s, "interval_level": False},
           "vllm": {"runner": r.runner, "attempts": [], "failure": None,
                    "recipe_sha256": hashlib.sha256(json.dumps(dataclasses.asdict(r), sort_keys=True).encode())
                    .hexdigest()}}

    supported = False
    try:
        reg = registry(r, env=s.env, leftovers=leftovers)
        hits = [a for a in archs if a in set(reg["archs"])]
        bar["registry"] = {"version": reg.get("version"), "supported": hits}
        supported = bool(hits)
    except RegistryError as e:
        bar["registry"] = {"error": e.summary}
        diag["registry"] = str(e)
        if s.speed_bar is None:
            raise Stop(f"{e.summary} (details in the judge directory's speedbar-diagnostics.json); with no bar set, "
                       f"vLLM's registry must say whether it implements {archs}") from e
        bar["vllm"]["failure"] = e.summary

    measured = None
    if supported:
        for n in range(s.retries + 1):
            attempt = {"attempt": n + 1}
            diag["attempts"].append(attempt)
            try:
                measured = _vllm_attempt(ckpt, s, seqs, warm, logs / f"vllm-attempt{n + 1}.log", attempt, leftovers)
                break
            except _Attempt as e:
                attempt.update(summary=e.summary, detail=e.detail)
                bar["vllm"]["attempts"].append(e.summary)
                _say(f"vLLM attempt {n + 1} of {s.retries + 1} failed: {e.summary} (details in the judge directory)")
            except gpu_mod.GpuBusy as e:
                raise Stop(str(e)) from e
        if measured is None:
            bar["vllm"]["failure"] = (f"vLLM implements {hits[0]} but all {s.retries + 1} attempts failed; the "
                                      f"last: {bar['vllm']['attempts'][-1]}")
    if measured is not None:
        for ctx in s.contexts:
            runs = [m for q, m in zip(seqs, measured) if q["ctx"] == ctx]
            e2e, dec = [m["e2e_s"] for m in runs], [m["decode_tok_s"] for m in runs]
            rates = [r for r in dec if r is not None]
            bar["contexts"].append({"ctx": ctx, "e2e_s": statistics.median(e2e), "runs_e2e_s": e2e,
                                    "decode_tok_s": statistics.median(rates) if rates else None,
                                    "runs_decode_tok_s": dec,
                                    "ttft_s": [m["ttft_s"] for m in runs],
                                    "discarded": sum(len(m["discarded"]) for m in runs)})
        if profile_dir is not None:
            bar["profile"] = _profile(ckpt, s, seqs[0], warm, Path(profile_dir), logs, diag["profile"], leftovers)

    if leftovers:  # containers that outlived their removal (the next measurement waits for their GPU use)
        bar["vllm"]["leftover_containers"] = leftovers
    if checkpoint_identity(ckpt)["sha256"] != identity:
        raise Stop(f"the checkpoint at {ckpt} changed while the speed bar ran (its identity is no longer "
                   f"{identity[:16]}), so its measurements can't be attributed to either version; rerun")

    if s.speed_bar is None and supported and measured is None:
        bar.update(kind="failed", why=bar["vllm"]["failure"])
        return bar, None
    if isinstance(s.speed_bar, float):
        bar.update(kind="explicit", tok_s=s.speed_bar)
    elif s.speed_bar == "none":
        bar.update(kind="none", why="the configuration sets the speed bar to \"none\"")
    elif measured is not None:
        bar["kind"] = "vllm"
    elif "error" in bar["registry"]:
        bar.update(kind="none", why=bar["registry"]["error"])
    else:
        bar.update(kind="none", why=f"vLLM's model registry ({bar['registry']['version']}) has no implementation of "
                                    f"{archs or 'the config (it names no architectures)'}, so there is no comparable bar")

    if bar["kind"] == "vllm":
        out = [timed_mod.sequence(q["ctx"], q["rep"], q["prefix"], m["tokens"],
                                  {k: m[k] for k in ("chunk_times_s", "chunk_tokens", "token_logprobs")})
               for q, m in zip(seqs, measured)]
        doc = {"source": "vllm"}
    else:
        out = [timed_mod.sequence(q["ctx"], q["rep"], q["prefix"], q["own"]) for q in seqs]
        doc = {"source": "held_out_text", "why_source": "vLLM doesn't supply the bar: " + (
            f"the bar is set to {s.speed_bar}" if s.speed_bar is not None else bar.get("why", ""))}
    doc = {"format": timed_mod.FORMAT, "checkpoint_identity": identity, "steps": s.steps, **doc, "sequences": out}
    timed_mod.validate(doc, identity)
    text = json.dumps(doc, allow_nan=False) + "\n"
    bar["tokens_source"] = doc["source"]
    bar["timed_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return bar, text


def run_id() -> str:
    """This run's id: its UTC start time and a random suffix."""
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{secrets.token_hex(3)}"


def _new_file(path: Path, text: str, mode: int) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with open(fd, "w") as f:
        f.write(text)


def write_diagnostics(judge: Path, diag: dict) -> None:
    _new_file(judge / "speedbar-diagnostics.json", json.dumps(diag, indent=2, default=str) + "\n", 0o600)


def finish(out: Path, judge: Path, bar: dict, timed_text: str | None, diag: dict) -> dict:
    """Writes a finished run: timed.json (unless the run failed), the diagnostics, the judge manifest
    (which records the sha256 of speedbar.json and of the kept profile, a file `run` left in `out`),
    and last publishes speedbar.json by renaming it into place.
    So speedbar.json exists only complete and with a sealed judge directory; on any failure its
    temporary file is removed."""
    if timed_text is not None:
        _new_file(judge / "timed.json", timed_text, 0o600)
    write_diagnostics(judge, diag)
    summary, tmp = out / "speedbar.json", out / ".speedbar.json.tmp"
    try:
        _new_file(tmp, json.dumps(bar, indent=2, allow_nan=False) + "\n", 0o644)
        kept = (bar.get("profile") or {}).get("file")
        manifest = timed_mod.seal(judge, run=bar["run"], kind=bar["kind"], summary=summary, summary_from=tmp,
                                  profile=out / kept if kept else None)
        if kept and manifest["profile"]["sha256"] != bar["profile"]["sha256"]:
            raise Stop(f"{out / kept} changed after the profiler's report was copied there")
        os.rename(tmp, summary)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return manifest


class Terminated(BaseException):
    """SIGTERM or SIGHUP arrived; raised in the main thread so every `finally` (stopping the server)
    runs, as for Ctrl-C."""

    def __init__(self, signum: int):
        super().__init__(f"signal {signum}")
        self.signum = signum


@contextmanager
def stop_on_signals(signals=(signal.SIGTERM, signal.SIGHUP)):
    def handler(signum, frame):
        raise Terminated(signum)
    old = {sig: signal.signal(sig, handler) for sig in signals}
    try:
        yield
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)

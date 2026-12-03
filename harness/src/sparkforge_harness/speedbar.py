"""The speed bar and the timed sequences (spec `model-onboarding`): "vLLM support is decided from its
model registry", "The speed bar is vLLM on the same GPU when vLLM runs the model", "An explicit
speed bar holds whatever vLLM supports", "Without vLLM support there is no comparable speed bar",
"The bar and the candidate are timed on matching boundaries", "The bar and the candidates decode
the same tokens" and "The oracle measures with the GPU otherwise idle".

This runs before the oracle's HF reference, because that reference is computed over the tokens
decided here. In order:

1. Each timed sequence's prefix is cut from the judge's timed texts (`timed`): one per bench context
   and configured repeat, each from its own text.
2. vLLM's model registry is asked whether it implements the config's `architectures`, before
   anything loads.
3. If it does, vLLM is started on this host (`vllm_server`) once the GPU is idle, warmed up at each
   context on the fixed prompts (never on a timed prefix), and each timed sequence is decoded once:
   single stream, greedy, `logprobs` 1, steps+1 tokens (the prefill's output, then one per timed
   step). The time is taken at this client from sending the request to the last timed token, so
   work vLLM does in prefill counts. A measurement another GPU process overlapped is discarded and
   retried; the other process is never touched. vLLM is then stopped, and started once more under
   Nsight Systems to keep a profile of its decode.
4. The bar: vLLM's times when vLLM measured and no bar was set; the set bar otherwise (`--speed-bar
   <tok/s>`); none when vLLM doesn't implement the model or the bar is set to "none". The planner's
   byte ceiling is never the bar.
5. The tokens the timed steps consume are vLLM's when vLLM supplies the bar, and the held-out
   text's own next tokens otherwise.

When vLLM implements the model, no bar is set and every attempt to start or measure it fails (the
configured retries included), the result's kind is "failed" and the caller stops the run before any
agent starts. With a bar set, or "none", the failure is only recorded.

speedbar.json (agents may read it; it holds no token):
    format         "sparkforge-speedbar/2"
    kind           "vllm" (vLLM's times are the bar), "explicit" (the set tok/s is), "none" (no
                   comparable bar) or "failed" (vLLM should have supplied the bar and couldn't)
    why            (none, failed) the reason
    tok_s          (explicit) the set bar
    tokens_source  "vllm" or "held_out_text": whose tokens the timed steps consume
    contexts       vLLM's measurements when it ran, whatever the kind: one entry per context with
                   e2e_s (median seconds from request to last timed token, the bar's measure),
                   runs_e2e_s, decode_tok_s and runs_decode_tok_s (timed steps over the time from
                   the first token to the last, for information), ttft_s and the discarded count
    registry       {"version", "supported"} or {"error"}; architectures, gpu, steps, reps,
                   checkpoint_identity, timed_sha256, vllm (command_sha256, attempts and failure),
                   profile ({"path", "sha256", "capture_calls"}, {"error"} or null; each report has a
                   path of its own, so an earlier result's report is never replaced)
Every reason in it is a summary this code wrote. The commands as run (which may carry credentials),
the logs' tails and whatever a server answered go only to the judge directory.
timed.json (judge-only): see `timed`.
speedbar-diagnostics.json (judge-only): the command templates, each attempt's argv, log path,
                   summary and detail, the registry's error and the profile run's.

`publish` writes speedbar.json and timed.json as one generation (see there).
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import http.client
import json
import math
import os
import secrets
import shutil
import signal
import stat
import statistics
import subprocess
import sys
import time
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from . import gpu as gpu_mod
from . import timed as timed_mod
from .files import NotRegular, publish_text, read_regular
from .provenance import checkpoint_identity
from .vllm_server import (DEFAULT_COMMAND, DEFAULT_PROFILE_COMMAND, SERVED_NAME, Failure, RegistryError, Server,
                          ServerFailed, counter, exposing_args, free_port, local_addresses, reachable_on, same_network, fill, http_post, launch_processes, listening, registry,
                          placeholder_args, secret_args, served_identity)

FORMAT = "sparkforge-speedbar/2"

# Errors a request or its stream can raise that mean "no valid measurement", not "stop the run":
# connection and socket errors, HTTP protocol errors (IncompleteRead on a truncated chunked stream,
# RemoteDisconnected, BadStatusLine, LineTooLong), and bad chunk sizes or bytes.
REQUEST_ERRORS = (OSError, http.client.HTTPException, ValueError)

MIN_STEPS = 2  # fewer leaves too short a decode window to time
WARMUP_STEPS = 32


def context_prompt(base: list[int], ctx: int) -> list[int]:
    """A prompt of exactly `ctx` tokens: the base prompt repeated and cut."""
    if not base:
        raise ValueError("empty base prompt")
    reps = -(-ctx // len(base))
    return (base * reps)[:ctx]


def decode_rate(chunk_times: list[float], chunk_tokens: list[int | None], completion_tokens: int) -> float | None:
    """Decode tok/s from a streamed completion, excluding the first chunk's tokens (they come out of
    prefill). None when there is nothing after the first chunk."""
    if len(chunk_times) < 2:
        return None
    first = chunk_tokens[0] if chunk_tokens and chunk_tokens[0] is not None else 1
    window = chunk_times[-1] - chunk_times[0]
    return (completion_tokens - first) / window if window > 0 else None


def event_problem(obj) -> str | None:
    """What's wrong with the shape of one parsed stream event, or None when `complete` can read it:
    an object whose `usage`, if present, is an object or null, and whose `choices`, if present, is a
    list of objects, each with `token_ids` a list or null and `logprobs` an object or null."""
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
        if ch.get("token_ids") is not None and not isinstance(ch["token_ids"], list):
            return "token_ids isn't a list"
        if ch.get("logprobs") is not None and not isinstance(ch["logprobs"], dict):
            return "logprobs isn't an object"
    return None


def complete(url: str, model: str, prompt: list[int], produce: int, *, logprobs: bool = True,
             timeout: float = 7200, headers: dict | None = None) -> dict:
    """One streamed greedy completion of exactly `produce` tokens. Returns the tokens, each
    token-bearing chunk's time since the request was sent and its token count, the tokens' logprobs,
    ttft_s, e2e_s (to the last token) and decode_tok_s; or {"error", "detail"} when the run isn't a valid
    measurement: a failed request, a stream that can't be parsed or has no usage record, another
    token count, chunks without token ids or logprobs, or no decode window. "error" is written here;
    "detail", when present, quotes what the server sent and belongs only in the judge directory."""
    u = urlparse(url)
    body = {"model": model, "prompt": prompt, "max_tokens": produce, "min_tokens": produce, "ignore_eos": True,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
    if logprobs:
        body["logprobs"] = 1  # vLLM then computes a log-softmax every step, as the judge's engines do
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    times, counts, ids_all, lps, usage, done = [], [], [], [], None, False
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/completions", body=json.dumps(body),
                     headers={"Content-Type": "application/json", **(headers or {})})
        resp = conn.getresponse()
        if resp.status != 200:
            return {"error": f"HTTP {resp.status}", "detail": resp.read().decode('utf-8', 'replace')[:300]}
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
                return {"error": f"the stream has a malformed event ({problem})", "detail": repr(line[5:].strip()[:120])}
            usage = obj.get("usage") or usage
            for ch in obj.get("choices") or []:
                ids = ch.get("token_ids")
                if ids is None and ch.get("text"):
                    times.append(time.perf_counter() - t0)
                    counts.append(None)  # text without token ids: refused below, as uncountable
                elif ids:  # only an event that carries a token marks a time (a text-only flush doesn't)
                    times.append(time.perf_counter() - t0)
                    counts.append(len(ids))
                    ids_all.extend(ids)
                    if logprobs:
                        tl = (ch.get("logprobs") or {}).get("token_logprobs")
                        if not isinstance(tl, list) or len(tl) != len(ids):
                            return {"error": "a streamed chunk has no token_logprobs for its tokens, so the server "
                                             "didn't run with logprobs 1"}
                        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                                   for x in tl):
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
    if any(c is None for c in counts):
        return {"error": "a streamed chunk has text but no token_ids, so the timed tokens can't be counted"}
    if sum(counts) != n:
        return {"error": f"the stream carried {sum(counts)} token ids but its usage record says {n}"}
    rate = decode_rate(times, counts, n)
    if rate is None or not math.isfinite(rate) or rate <= 0:
        return {"error": f"no decode window: {len(times)} token-bearing chunk(s) for {n} tokens"}
    return {"tokens": ids_all, "chunk_times_s": times, "chunk_tokens": counts, "token_logprobs": lps if logprobs else None,
            "ttft_s": times[0], "e2e_s": times[-1], "decode_tok_s": rate}


def local_gpu() -> str | None:
    """The local GPU's name, or None when nvidia-smi isn't there or fails."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    names = [line.strip() for line in r.stdout.splitlines() if line.strip()]
    return ", ".join(names) if r.returncode == 0 and names else None


class Unauthorized(ValueError):
    """The server wants an API key: the harness never sends one (see `run`)."""


def served_root(url: str, model: str, timeout: float = 30, headers: dict | None = None) -> str:
    """The `root` vLLM's /v1/models gives for `model`: the path it loaded."""
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        conn.request("GET", "/v1/models", headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        if resp.status == 401:
            raise Unauthorized("/v1/models answered HTTP 401")
        if resp.status != 200:
            raise ValueError(f"/v1/models answered HTTP {resp.status}")
    finally:
        conn.close()
    entries = json.loads(body).get("data") or []
    entry = next((e for e in entries if isinstance(e, dict) and e.get("id") == model), None)
    if entry is None:
        raise ValueError(f"/v1/models doesn't list {model!r}")
    root = entry.get("root")
    if not isinstance(root, str) or not root:
        raise ValueError(f"/v1/models gives no root path for {model!r}")
    return root


def parse_bar(text: str | None):
    """`--speed-bar`: None (vLLM supplies the bar), "none", or a positive tok/s."""
    if text is None:
        return None
    if text == "none":
        return "none"
    try:
        v = float(text)
    except ValueError:
        raise ValueError(f"--speed-bar must be \"none\" or a positive tok/s, not {text!r}") from None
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
    python: list[str] = field(default_factory=lambda: ["python3"])
    command: list[str] = field(default_factory=lambda: list(DEFAULT_COMMAND))
    profile_command: list[str] | None = field(default_factory=lambda: list(DEFAULT_PROFILE_COMMAND))
    port: int = 0  # 0: a new free port for each launch (vllm_server.free_port)
    served_name: str = SERVED_NAME  # each launch serves this plus a suffix made for it alone
    served_root: str | None = None  # the path the server reports when it isn't the checkpoint's own
    startup_timeout_s: float = 3600
    startup_poll_s: float = 2
    port_free_timeout_s: float = 60  # a previous attempt's server may take a moment to let go of the port
    idle_timeout_s: float = 600
    idle_poll_s: float = 5
    overlap_retries: int = 3
    watch_poll_s: float = 5  # see `gpu`: each poll costs the measured engine a little
    gpu_query: object = None  # tests replace nvidia-smi
    host_addresses: object = None  # tests replace the host's address listing (local_addresses)
    same_network: object = None  # tests replace the network-namespace comparison (vllm_server.same_network)
    env: dict | None = None


class Stop(Exception):
    """The speed bar can't continue (the GPU stayed busy, the inputs are unusable)."""


def _say(msg: str) -> None:
    print(f"speedbar: {msg}", file=sys.stderr, flush=True)


class _Attempt(Failure):
    """One attempt at vLLM failed; another may be tried."""


def _request_error(e: Exception) -> dict:
    return {"error": f"the request failed ({type(e).__name__})", "detail": str(e)}


def _gpu_processes(s: Settings) -> list:
    return (s.gpu_query or gpu_mod.compute_processes)()


def _wait_port_free(s: Settings) -> None:
    deadline = time.monotonic() + s.port_free_timeout_s
    while listening(s.port):
        if time.monotonic() > deadline:
            raise Stop(f"something already listens on 127.0.0.1:{s.port}, so a server started there couldn't be told "
                       "from it; the harness never stops another process, so free the port or leave --vllm-port unset (each launch then takes a new free one)")
        time.sleep(min(1.0, max(s.port_free_timeout_s / 10, 0.01)))


def _launch(template: list[str], ckpt: Path, identity: str, s: Settings, log: Path, diag: dict,
            **extra) -> tuple[Server, str, str]:
    """Starts a server from `template` and shows that what answers on the port is that server: the
    port was free before the launch, and /v1/models lists the name made for this launch alone, with
    this checkpoint as its root. The identity of what the server sees at that root is then taken
    through --vllm-python (which must see the server's filesystem, in its container when it has one)
    and must be this checkpoint's, so a container mounting another revision, at the host's path or
    another, can't stand in for it. Nothing must answer on the port at any of the host's other
    addresses, since the harness sends no key. Returns the server, that name and its URL; raises
    _Attempt, or Stop when the server sees another checkpoint or is reachable beyond loopback."""
    _wait_port_free(s)
    name = f"{s.served_name}-{secrets.token_hex(6)}"
    url = f"http://127.0.0.1:{s.port}"
    argv = fill(template, checkpoint=ckpt, port=s.port, served_name=name,
                max_model_len=max(s.contexts) + s.steps + 1, **extra)
    diag.update(argv=argv, log=str(log))
    server = Server(argv, s.port, log, env=s.env)
    try:
        try:
            server.start(s.startup_timeout_s, s.startup_poll_s)
        except ServerFailed as e:
            raise _Attempt(e.summary, e.detail) from e
        # The harness sends no key, so the server must take requests from this host only: another host
        # reaching it could add work to a measurement under the server's own (allowed) GPU process.
        # Checked as soon as it answers, before anything slow (the identity takes a read of the weights).
        try:
            addresses = (s.host_addresses or local_addresses)()
        except Failure as e:
            raise Stop(f"{e.summary}, so the server can't be shown to listen on loopback only") from e
        exposed = reachable_on(s.port, addresses)
        if exposed:
            raise Stop(f"something answers on port {s.port} at {', '.join(exposed)}, not only on loopback, so other "
                       "hosts could send the server work during a measurement; bind it to 127.0.0.1 (vllm serve "
                       f"--host 127.0.0.1; docker: -p 127.0.0.1:{s.port}:{s.port}, or --network host)")
        # A server in a network namespace of its own (a container on a bridge) can be reached by its
        # peers at an address no check from here sees, so every process of the launch must share ours.
        apart = [pid for pid in sorted(launch_processes(server.proc.pid, name))
                 if (s.same_network or same_network)(pid) is False]
        if apart:
            raise Stop(f"the server runs in another network namespace (pid {apart[0]}), where peers (other containers "
                       "on its bridge) could reach it at an address the harness can't check; run it on the host's "
                       "network (docker: --network host) bound to 127.0.0.1")
        try:
            root = served_root(url, name)
        except Unauthorized as e:
            raise Stop("the server on the port wants an API key (VLLM_API_KEY or --api-key); the harness never sends "
                       "one, since it can't tell what answers on the port before sending it. The speed bar's server "
                       "listens on loopback only, so start it without a key") from e
        except REQUEST_ERRORS as e:
            raise _Attempt(f"what answers on 127.0.0.1:{s.port} doesn't serve this launch's model name, so it isn't "
                           "shown to be the server this harness started (the command must pass {served_name} to vLLM)",
                           str(e)) from e
        if root not in {str(ckpt), s.served_root}:
            raise _Attempt("the server reports another checkpoint than this one; when vLLM sees the checkpoint at "
                           "another path (in a container), pass that path as --vllm-root",
                           f"it reports {root!r}, not {str(ckpt)!r}")
        # Always taken from the server's own view: a container can mount another revision even at the
        # host's path, so equal path strings prove nothing.
        try:
            seen = served_identity(s.python, root)
        except Failure as e:
            diag.update(identity_error=str(e))
            raise Stop(f"{e.summary}, so it can't be shown to serve this checkpoint (details in the judge "
                       "directory's speedbar-diagnostics.json)") from e
        diag.update(served_identity=seen)
        if seen["sha256"] != identity:
            raise Stop(f"the server sees another checkpoint at {root} (identity {seen['sha256'][:16]}, through "
                       f"--vllm-python) than this one ({identity[:16]}); a container may mount another revision "
                       "there, so nothing was measured")
    except BaseException:
        server.stop()
        raise
    return server, name, url


def _attribute(server: Server, name: str, s: Settings) -> set[int]:
    """The GPU processes that belong to the server just started: the command's process tree, and the
    process whose arguments hold this launch's served name (`vllm serve`, in a container too) with
    everything under it, which is where vLLM's engine runs. Any other GPU process, even one in the
    same container, is left out, so the measurements wait for it to leave."""
    procs = _gpu_processes(s)
    mine = launch_processes(server.proc.pid, name)
    allowed = {p.pid for p in procs if p.pid in mine}
    if not allowed:
        raise Stop("no GPU process belongs to the vLLM server this harness started (its process tree, or the "
                   f"process serving {name} and those under it); the listing has "
                   + (", ".join(p.describe() for p in procs) or "none"))
    others = [p for p in procs if p.pid not in allowed]
    if others:
        _say("another GPU process started while vLLM did: " + ", ".join(p.describe() for p in others) +
             "; the measurements wait for it to leave")
    return allowed


def _measure_one(url: str, name: str, s: Settings, prefix: list[int], allowed: set[int], server: Server) -> dict:
    """One timed sequence, measured on an otherwise idle GPU. An overlapped run is discarded and
    retried. Every run, the first included, counts only with positive evidence that it paid for its
    whole prefill: the command passes --no-enable-prefix-caching, or vLLM's prefix-cache hit counter
    read before and after it is unchanged, or a reset of the prefix cache just before it answered
    200. The distinct-prefix rule alone isn't enough, since a custom server may cache smaller blocks."""
    discarded = []
    cache_off = _cache_disabled(s.command)
    for _ in range(s.overlap_retries + 1):
        gpu_mod.wait_idle(allowed, timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
        cleared = cache_off
        if not cache_off and (discarded or counter(s.port, "vllm:prefix_cache_hits_total") is None):
            # The discarded run cached this prefix, or no counter can show a hit: clear the cache first.
            try:
                cleared = http_post(s.port, "/reset_prefix_cache") == 200
            except (OSError, http.client.HTTPException):
                cleared = False
        hits0 = counter(s.port, "vllm:prefix_cache_hits_total")
        with gpu_mod.Watch(allowed, poll_s=s.watch_poll_s, query=s.gpu_query) as w:
            try:
                r = complete(url, name, prefix, s.steps + 1)
            except REQUEST_ERRORS as e:
                r = _request_error(e)
        if "error" in r:
            raise _Attempt(f"vLLM gave no valid measurement: {r['error']}", r.get("detail", ""))
        if not server.alive():
            raise _Attempt("the vLLM server exited during the measurement")
        hits1 = counter(s.port, "vllm:prefix_cache_hits_total")
        if w.clean:
            if hits0 is not None and hits1 is not None:
                if hits1 > hits0:
                    raise _Attempt(f"vLLM's prefix cache supplied {hits1 - hits0:.0f} prompt tokens, so the prefill "
                                   "wasn't timed in full; start vLLM with --no-enable-prefix-caching")
            elif not cleared:
                raise _Attempt("the measurement can't be shown to have paid for its whole prefill: the command doesn't "
                               "pass --no-enable-prefix-caching, /metrics has no vllm:prefix_cache_hits_total, and "
                               "/reset_prefix_cache didn't answer 200 (a cache block of any size could have been "
                               "reused)")
            r["discarded"] = discarded
            return r
        discarded.append(w.why())
        _say(f"discarded a measurement: {w.why()}; retrying")
    raise Stop(f"every one of {s.overlap_retries + 1} measurements was overlapped by another GPU process "
               f"({discarded[-1]}); the harness never stops another process, so free the GPU and rerun")


def _with_port(s: Settings, diag: dict) -> Settings:
    """`s` with the port this launch uses: --vllm-port when one was given, otherwise a new free port,
    so no forwarding route set up before the launch (a reverse proxy left pointing at a fixed local
    port) can reach the server."""
    port = s.port or free_port()
    diag.update(port=port)
    return dataclasses.replace(s, port=port)


def _vllm_attempt(ckpt: Path, identity: str, s: Settings, seqs: list[dict], warm: list[int], log: Path,
                  diag: dict) -> list[dict]:
    """Starts vLLM, warms it up, measures every timed sequence once, stops it. Raises _Attempt."""
    gpu_mod.wait_idle(set(), timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
    s = _with_port(s, diag)
    server, name, url = _launch(s.command, ckpt, identity, s, log, diag)
    try:
        allowed = _attribute(server, name, s)
        for ctx in s.contexts:
            try:
                r = complete(url, name, context_prompt(warm, ctx), min(WARMUP_STEPS, s.steps + 1))
            except REQUEST_ERRORS as e:
                r = _request_error(e)
            if "error" in r:
                raise _Attempt(f"the warm-up at context {ctx} failed: {r['error']}", r.get("detail", ""))
        out = []
        for q in seqs:
            _say(f"measuring context {q['ctx']} repeat {q['rep']}")
            out.append(_measure_one(url, name, s, q["prefix"], allowed, server))
        return out
    finally:
        server.stop()


def _profile(ckpt: Path, identity: str, s: Settings, seq: dict, warm: list[int], profile: Path, log: Path,
             diag: dict) -> dict:
    """Starts vLLM under the profile command for one warm-up and one timed sequence. The report goes to
    a path of its own, `<profile>.<UTC time>-<random>` (nsys adds .nsys-rep), so it never replaces an
    earlier report, which an earlier speedbar.json may name with its sha256; a failed run removes only
    what it wrote. Returns the report's path and sha256, or {"error": summary} (the detail goes to
    `diag`)."""
    base = profile.with_name(f"{profile.name}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{secrets.token_hex(3)}")
    reports = (base.with_name(base.name + ".nsys-rep"), base)
    diag["report_paths"] = [str(f) for f in reports]  # this run's own: removed if no summary names them

    def failed(summary: str, detail: str = "") -> dict:
        diag.update(summary=summary, detail=detail)
        for f in reports:
            f.unlink(missing_ok=True)
        return {"error": summary}

    gpu_mod.wait_idle(set(), timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
    s = _with_port(s, diag)
    try:
        server, name, url = _launch(s.profile_command, ckpt, identity, s, log, diag, profile=base)
    except _Attempt as e:
        return failed(f"the profiled run failed: {e.summary}", e.detail)
    capture = None
    overlap = None
    try:
        # The same ownership and overlap checks as the timed runs: a trace taken while another GPU job
        # ran would show its stalls.
        allowed = _attribute(server, name, s)
        r = complete(url, name, context_prompt(warm, seq["ctx"]), s.steps + 1)
        if "error" not in r:
            gpu_mod.wait_idle(allowed, timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
            # A profiler started with a capture range (nsys --capture-range=cudaProfilerApi and vLLM's
            # --profiler-config) records only between these two calls; one profiling the whole server
            # ignores them, and a server without the endpoints answers 404, which is fine too.
            with gpu_mod.Watch(allowed, poll_s=s.watch_poll_s, query=s.gpu_query) as w:
                capture = _profile_call(s.port, "/start_profile")
                r = complete(url, name, seq["prefix"], s.steps + 1)
                capture = [capture, _profile_call(s.port, "/stop_profile")]
            if not w.clean:
                overlap = w.why()
    except REQUEST_ERRORS as e:
        r = _request_error(e)
    finally:
        server.stop()
    if "error" in r:
        return failed(f"the profiled run failed: {r['error']}", r.get("detail", ""))
    if overlap:
        return failed(f"the profiled run was overlapped, so its report was discarded: {overlap}")
    for f in reports:
        if f.is_file():
            with f.open("rb") as fh:
                return {"path": str(f), "sha256": hashlib.file_digest(fh, "sha256").hexdigest(),
                        "capture_calls": capture}
    return failed("the profile command left no report", server.log_tail(3))


def _profile_call(port: int, path: str, headers: dict | None = None) -> int | str:
    """POSTs a profiler start or stop; returns the HTTP status, or the error."""
    try:
        return http_post(port, path, timeout=600, headers=headers)
    except (OSError, http.client.HTTPException) as e:
        return type(e).__name__


JUDGE_MARK = ".sparkforge-speedbar-judge"


def prepare_judge(judge_out: Path) -> Path:
    """The judge-only directory, owner-only (0700), made before anything writes into it. It must be a
    directory itself, not a link to one, and this user's: its mode is changed through a descriptor
    opened without following a link, so neither the chmod nor the writes reach a directory elsewhere."""
    judge_out = Path(judge_out)
    if judge_out.is_symlink():
        raise OSError(f"{judge_out} is a link; the judge directory must be a directory of its own")
    judge_out.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(judge_out, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise OSError(f"{judge_out} isn't a directory")
        if st.st_uid != os.getuid():
            raise OSError(f"{judge_out} belongs to uid {st.st_uid}, not this user; the judge directory must be your own")
        # Only speedbar's own directory: one it made (empty when first used) and marked, so a directory
        # holding another tool's files is never written into, nor its files replaced or deleted.
        marker = judge_out / JUDGE_MARK
        if not marker.exists():
            entries = os.listdir(judge_out)
            if entries:
                raise OSError(f"{judge_out} already holds files ({', '.join(sorted(entries)[:3])}) and isn't a speedbar "
                              "judge directory; use an empty or new --judge-out")
            publish_text(marker, "sparkforge speedbar judge directory\n", mode=0o600)
        elif not stat.S_ISREG(os.lstat(marker).st_mode):
            raise OSError(f"{marker} isn't a regular file")
        os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
    return judge_out


def _replaceable(path: Path) -> None:
    """Refuses a reserved output path that holds anything but a regular file (a symlink, which a
    chmod or write would follow to someone else's file, a directory, a FIFO)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(st.st_mode):
        raise OSError(f"{path} isn't a regular file (a link or something else is there); the harness won't replace "
                      "or change it, so remove it first")


def write_judge(judge_out: Path, name: str, text: str) -> Path:
    """A judge-only file: the directory owner-only (0700), the file a new 0600 file renamed into place
    (an existing link or other non-file there is refused, never followed)."""
    prepare_judge(judge_out)
    path = judge_out / name
    _replaceable(path)
    publish_text(path, text, mode=0o600)
    return path


def _cache_disabled(template: list[str] | None) -> bool:
    """Whether the template itself turns vLLM's prefix cache off (the last word on it wins)."""
    flags = [a for a in (template or []) if a in ("--no-enable-prefix-caching", "--enable-prefix-caching")]
    return bool(flags) and flags[-1] == "--no-enable-prefix-caching"


def _uses_served_name(template: list[str]) -> bool:
    return any("{served_name}" in a for a in template)


def run(ckpt: Path, s: Settings, *, tokenizer, timed_texts: list[str], fixed: list[list[int]], judge_out: Path,
        profile: Path | None) -> tuple[dict, str | None]:
    """Decides the bar and the timed sequences. Returns the speedbar.json content and the timed.json
    text (None when the kind is "failed"); `publish` writes them. Raw diagnostics (the commands as
    run, the logs' tails, the servers' answers) go only to the judge directory, in
    speedbar-diagnostics.json."""
    ckpt = Path(ckpt).resolve(strict=True)  # launched by this path, so a symlink switched later can't change it
    if s.steps < MIN_STEPS:
        raise Stop(f"--steps must be at least {MIN_STEPS}")
    for flag, argv in (("--vllm-command", s.command), ("--vllm-profile-command", s.profile_command),
                       ("--vllm-python", s.python)):
        bad = secret_args(argv or [])
        if bad:
            raise Stop(f"{flag} carries a credential on its command line ({len(bad)} argument(s), such as an option "
                       "named for a token or key), which other processes on the host can read; pass it through the "
                       "environment instead, which the server inherits (docker: -e NAME without a value)")
    if (os.environ if s.env is None else s.env).get("VLLM_API_KEY"):
        raise Stop("VLLM_API_KEY is set in the environment the server would inherit, so vLLM would want it on every "
                   "request; the harness never sends a key, because it can't tell what answers on the port before "
                   "sending it. The server listens on loopback only: unset VLLM_API_KEY")
    if s.served_root is not None and not os.path.isabs(s.served_root):
        raise Stop(f"--vllm-root must be the absolute path the server loads (a snapshot directory), not "
                   f"{s.served_root!r}: a Hub id names no revision, so what the server loaded can't be hashed")
    for flag, template in (("--vllm-command", s.command), ("--vllm-profile-command", s.profile_command)):
        bad = exposing_args(template or [])
        if bad:
            raise Stop(f"{flag} makes the server listen beyond loopback ({' '.join(bad)}); the harness sends no key, so "
                       "bind it to 127.0.0.1 (--host 127.0.0.1; docker: -p 127.0.0.1:PORT:PORT, or --network host)")
    for flag, template in (("--vllm-command", s.command), ("--vllm-profile-command", s.profile_command)):
        bad = placeholder_args(template or [])
        if bad:
            raise Stop(f"{flag} puts {{checkpoint}} or {{profile}} inside text a shell or interpreter reads as code "
                       f"({bad[0]!r}), where a path holding $, a quote or a space would be expanded or run; pass it as "
                       "an argument of its own and take it positionally (sh -c '... \"$1\" ...' sh {checkpoint})")
    for flag, template in (("--vllm-command", s.command), ("--vllm-profile-command", s.profile_command)):
        if template is not None and not _uses_served_name(template):
            raise Stop(f"{flag} must pass {{served_name}} to vLLM (--served-model-name {{served_name}}): it is how the "
                       "harness tells the server it started from anything else on the port")
    # The warm-up sends the fixed prompts repeated out to each context, so those are what a timed
    # prefix must not share a cache block with, as well as the fixed prompts themselves.
    warm = [t for f in fixed for t in f]
    warmups = [context_prompt(warm, ctx) for ctx in s.contexts] if warm else []
    try:
        seqs = timed_mod.plan(tokenizer, timed_texts, s.contexts, s.reps, s.steps, fixed + warmups)
    except timed_mod.TimedError as e:
        raise Stop(str(e)) from e
    prepare_judge(judge_out)
    diag = {"command": s.command, "profile_command": s.profile_command, "registry": None, "attempts": [],
            "profile": None}
    def diagnostics():
        write_judge(judge_out, "speedbar-diagnostics.json", json.dumps(diag, indent=2, default=str) + "\n")

    try:
        result = _run(ckpt, s, seqs, fixed, judge_out, profile, diag, _run_id())
    except BaseException:
        _drop_reports(diag)
        with contextlib.suppress(OSError):
            diagnostics()
        raise
    try:
        diagnostics()
    except BaseException:
        _drop_reports(diag)
        raise
    return result


def _drop_reports(diag: dict) -> None:
    """Removes this run's profile report, which no summary names until `publish` commits one."""
    for f in (diag.get("profile") or {}).get("report_paths") or []:
        Path(f).unlink(missing_ok=True)


def _run_id() -> str:
    """A name for this run's files in the judge directory: its UTC start time and a random suffix."""
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{secrets.token_hex(3)}"


def _run(ckpt: Path, s: Settings, seqs: list[dict], fixed: list[list[int]], judge_out: Path, profile: Path | None,
         diag: dict, run_id: str) -> tuple[dict, str | None]:
    identity = checkpoint_identity(ckpt)["sha256"]
    cfg = json.loads((ckpt / "config.json").read_text())
    archs = cfg.get("architectures") or []
    warm = [t for f in fixed for t in f]
    bar = {"format": FORMAT, "gpu": local_gpu(), "checkpoint_identity": identity, "architectures": archs,
           "steps": s.steps, "reps": s.reps, "contexts": [], "profile": None, "planner_ceiling": None,
           # What "the GPU was otherwise idle" rests on: nvidia-smi's process listing sampled at the start,
           # every poll_s and at the end of each measurement. A job that starts and exits between two
           # samples isn't seen, so this is sampled idleness, not interval-level evidence.
           "gpu_idle": {"evidence": "sampled", "source": "nvidia-smi --query-compute-apps",
                        "poll_s": s.watch_poll_s, "interval_level": False},
           "vllm": {"command_sha256": hashlib.sha256(json.dumps(s.command).encode()).hexdigest(),
                    "attempts": [], "failure": None}}

    # 2. Support, from the registry, before anything loads.
    supported = False
    try:
        reg = registry(s.python)
        hits = [a for a in archs if a in set(reg["archs"])]
        bar["registry"] = {"version": reg.get("version"), "supported": hits}
        supported = bool(hits)
    except RegistryError as e:
        bar["registry"] = {"error": e.summary}
        diag["registry"] = str(e)
        if s.speed_bar is None:
            raise Stop(f"{e.summary} (details in the judge directory's speedbar-diagnostics.json); with no bar set "
                       f"in the configuration, vLLM's registry must say whether it implements {archs}") from e
        bar["vllm"]["failure"] = e.summary

    # 3. vLLM, when it implements the model.
    measured = None
    if supported:
        for n in range(s.retries + 1):
            attempt = {"attempt": n + 1}
            diag["attempts"].append(attempt)
            try:
                measured = _vllm_attempt(ckpt, identity, s, seqs, warm, judge_out / f"vllm-attempt{n + 1}.{run_id}.log",
                                         attempt)
                break
            except _Attempt as e:
                attempt.update(summary=e.summary, detail=e.detail)
                bar["vllm"]["attempts"].append(e.summary)
                _say(f"vLLM attempt {n + 1} of {s.retries + 1} failed: {e.summary} (details in the judge directory's "
                     "speedbar-diagnostics.json)")
            except gpu_mod.GpuBusy as e:
                raise Stop(str(e)) from e
        if measured is None:
            bar["vllm"]["failure"] = (f"vLLM implements {bar['registry']['supported'][0]} but all {s.retries + 1} "
                                      f"attempts failed; the last: {bar['vllm']['attempts'][-1]}")
    if measured is not None:
        for ctx in s.contexts:
            runs = [m for q, m in zip(seqs, measured) if q["ctx"] == ctx]
            e2e = [m["e2e_s"] for m in runs]
            dec = [m["decode_tok_s"] for m in runs]
            bar["contexts"].append({"ctx": ctx, "e2e_s": statistics.median(e2e), "runs_e2e_s": e2e,
                                    "decode_tok_s": statistics.median(dec), "runs_decode_tok_s": dec,
                                    "ttft_s": [m["ttft_s"] for m in runs],
                                    "discarded": sum(len(m["discarded"]) for m in runs)})
        if s.profile_command is not None and profile is not None:
            diag["profile"] = {}
            try:
                bar["profile"] = _profile(ckpt, identity, s, seqs[0], warm, profile, judge_out / f"vllm-profile.{run_id}.log",
                                          diag["profile"])
            except gpu_mod.GpuBusy as e:
                raise Stop(str(e)) from e

    # The tokens and times are for the checkpoint the identity names only if it didn't change meanwhile.
    if checkpoint_identity(ckpt)["sha256"] != identity:
        raise Stop(f"the checkpoint at {ckpt} changed while the speed bar ran (its identity is no longer "
                   f"{identity[:16]}), so its measurements can't be attributed to either version; rerun")

    # 4. The bar.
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

    # 5. The timed tokens.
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


class Terminated(BaseException):
    """SIGTERM or SIGHUP arrived; raised in the main thread so every `finally` (stopping the server
    this run started) runs, as for Ctrl-C."""

    def __init__(self, signum: int):
        super().__init__(f"signal {signum}")
        self.signum = signum


@contextlib.contextmanager
def stop_on_signals(signals=(signal.SIGTERM, signal.SIGHUP)):
    """Turns the first of `signals` into `Terminated`; later ones are ignored while the cleanup that
    first one started (stopping and reaping the server) runs."""
    fired = []

    def handler(signum, frame):
        if not fired:
            fired.append(signum)
            raise Terminated(signum)
    old = {sig: signal.signal(sig, handler) for sig in signals}
    try:
        yield
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)


class Published(OSError):
    """Both files were published, but a step after that (removing the marker) failed."""


@contextlib.contextmanager
def _locked(*paths: Path):
    """Exclusive flock on each path, in the order given (every writer uses the same order)."""
    with contextlib.ExitStack() as stack:
        seen = set()
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Non-blocking, so a FIFO at the path can't hang the open; it is refused just below.
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0), 0o600)
            stack.callback(os.close, fd)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(f"{path} isn't a regular file; remove it first")
            # One flock per file, however it is reached (the same path twice, a hard link): a second
            # descriptor on a file this run already locks would wait for it forever.
            if (st.st_dev, st.st_ino) in seen:
                continue
            seen.add((st.st_dev, st.st_ino))
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield


def publish(out: Path, judge_out: Path, bar: dict, timed_text: str | None) -> None:
    """Publishes speedbar.json and timed.json as one generation. Writers are serialized by locks beside
    the summary and in the judge directory, so two runs publishing to the same paths can't interleave
    their files. The summary goes first: when it can't be written, neither file changes. When
    timed.json then can't be written, the previous summary is put back (or the new one removed), so a
    summary never names tokens that aren't there; its timed_sha256 lets a reader check the pair. A
    run killed between the two leaves `timed.PUBLISHING` in the judge directory, and the oracle refuses
    the timed.json beside it until a publication completes. A "failed" result removes any earlier
    timed.json, whose bar it replaces. When publication fails, this run's profile report (which no
    published summary names) is removed. Raises OSError."""
    out, judge_out = Path(out), Path(judge_out)
    timed_path = judge_out / "timed.json"
    if timed_text is not None:
        # timed.json names the one summary it belongs to, which the oracle checks it against.
        doc = json.loads(timed_text)
        doc["summary"] = str(out.resolve())
        timed_text = json.dumps(doc, allow_nan=False) + "\n"
        bar["timed_sha256"] = hashlib.sha256(timed_text.encode()).hexdigest()
    report = Path(bar["profile"]["path"]) if isinstance(bar.get("profile"), dict) and "path" in bar["profile"] else None

    def drop_unnamed_report():
        # This run's report has a path of its own; unless the summary on disk names it, nothing does,
        # whatever stopped the publication (a failed write, a lock, SIGTERM at any point). Decided from
        # the file on disk, not from how far this code got, so a signal just after the summary's rename
        # can't take the report it names.
        if report is not None and not _names_report(out, report):
            report.unlink(missing_ok=True)

    try:
        prepare_judge(judge_out)
        with _locked(out.with_name(f".{out.name}.lock"), judge_out / ".timed.json.lock"):
            try:
                _publish(out, judge_out, timed_path, bar, timed_text)
            except BaseException:
                drop_unnamed_report()  # while the locks still keep other publishers out
                raise
    except BaseException:
        drop_unnamed_report()
        raise


def _names_report(out: Path, report: Path) -> bool:
    """Whether the summary at `out` names `report`. Nothing names it when there is no summary, or what is
    there isn't a regular file or isn't JSON; any other read error counts as naming it, so a report is
    only removed when it is known that nothing names it."""
    try:
        doc = json.loads(read_regular(out))
    except (FileNotFoundError, NotRegular, ValueError):
        return False
    except OSError:
        return True
    prof = doc.get("profile") if isinstance(doc, dict) else None
    return isinstance(prof, dict) and prof.get("path") == str(report)


def check_judge_owner(out: Path, judge_out: Path) -> None:
    """Refuses a judge directory whose timed.json isn't speedbar's, or belongs to another summary that
    still exists: publishing there would destroy another tool's file, or leave that summary naming
    tokens that are gone. Raises OSError."""
    path = Path(judge_out) / "timed.json"
    try:
        doc = json.loads(read_regular(path))
    except FileNotFoundError:
        return
    except ValueError:
        doc = None
    if not isinstance(doc, dict) or doc.get("format") != timed_mod.FORMAT:
        raise OSError(f"{path} exists and isn't speedbar's ({timed_mod.FORMAT}); the harness won't replace or delete "
                      "it, so use another --judge-out")
    owner = doc.get("summary")
    if isinstance(owner, str) and Path(owner) != Path(out).resolve() and Path(owner).exists():
        raise OSError(f"{judge_out} holds the timed sequences of another summary, {owner}; publishing here would "
                      "leave that summary naming tokens that are gone. Use a fresh --judge-out, or remove that "
                      "summary first")


def _legacy_summary(doc: dict) -> bool:
    """A summary from the speed bar before this format (PR #74): no `format`, kind "vllm" or "none",
    and its steps, checkpoint identity and per-context list."""
    return ("format" not in doc and doc.get("kind") in ("vllm", "none") and isinstance(doc.get("contexts"), list)
            and isinstance(doc.get("steps"), int) and "checkpoint_identity" in doc)


def check_replaceable_summary(out: Path) -> bytes | None:
    """The bytes of the summary at `out`, or None when there is none. Anything there but an earlier
    speedbar summary (a checkpoint's config.json, an unreadable file, a FIFO, a link) is refused, since
    publishing would replace it. Read without following a link or blocking. Raises OSError."""
    try:
        old = read_regular(out)
    except FileNotFoundError:
        return None
    try:
        doc = json.loads(old)
    except ValueError:  # not JSON, or not UTF-8
        doc = None
    if not (isinstance(doc, dict) and (doc.get("format") == FORMAT or _legacy_summary(doc))):
        raise OSError(f"{out} exists and isn't a speedbar summary ({FORMAT}); the harness won't replace it, so "
                      "choose another --out or remove it first")
    return old


def _publish(out: Path, judge_out: Path, timed_path: Path, bar: dict, timed_text: str | None) -> None:
    check_judge_owner(out, judge_out)
    old = check_replaceable_summary(out)  # kept as bytes, to be put back exactly
    # Marks the pair as in transit until both are in place: a run killed in between leaves it, and
    # the oracle refuses a timed.json beside it (timed.PUBLISHING).
    marker = judge_out / timed_mod.PUBLISHING
    _replaceable(marker)
    # A marker already there means an earlier publication was stopped halfway, so the files on disk
    # may not match: it stays until this publication completes, whatever fails before then.
    interrupted = marker.exists()
    publish_text(marker, json.dumps({"timed_sha256": bar.get("timed_sha256")}) + "\n", mode=0o600)
    try:
        publish_text(out, json.dumps(bar, indent=2, allow_nan=False) + "\n")
    except OSError:
        if not interrupted:
            marker.unlink()  # nothing was replaced, and what was there matched
        raise
    try:
        if timed_text is None:
            timed_path.unlink(missing_ok=True)
        else:
            write_judge(judge_out, "timed.json", timed_text)
    except OSError as e:
        try:
            if old is None:
                out.unlink(missing_ok=True)
            else:
                publish_text(out, old)
        except OSError as e2:  # the marker stays: the pair isn't coherent
            raise OSError(f"couldn't write {timed_path} ({e}), and then couldn't restore {out} ({e2}); remove both "
                          "before using either") from e
        if not interrupted:
            marker.unlink()  # the previous pair, which matched, is back as it was
        raise OSError(f"couldn't write {timed_path} ({e}); {out} is as it was") from e
    try:
        marker.unlink()
    except OSError as e:
        # Both files are in place and match: the summary names this run's report, which stays.
        raise Published(f"published {out} and {timed_path}, but couldn't remove {marker} ({e}); the oracle refuses "
                        "the timed.json until it is gone, so remove it by hand") from e

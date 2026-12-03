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
                   checkpoint_identity, timed_sha256, vllm (command, attempts and failures),
                   profile ({"path", "sha256"}, {"error"} or null)
timed.json (judge-only): see `timed`.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from . import gpu as gpu_mod
from . import timed as timed_mod
from .files import publish_text
from .provenance import checkpoint_identity
from .vllm_server import (DEFAULT_COMMAND, DEFAULT_PROFILE_COMMAND, SERVED_NAME, RegistryError, Server, ServerFailed,
                          counter, fill, http_post, registry)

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
             timeout: float = 7200) -> dict:
    """One streamed greedy completion of exactly `produce` tokens. Returns the tokens, each
    token-bearing chunk's time since the request was sent and its token count, the tokens' logprobs,
    ttft_s, e2e_s (to the last token) and decode_tok_s; or {"error": ...} when the run isn't a valid
    measurement: a failed request, a stream that can't be parsed or has no usage record, another
    token count, chunks without token ids or logprobs, or no decode window."""
    u = urlparse(url)
    body = {"model": model, "prompt": prompt, "max_tokens": produce, "min_tokens": produce, "ignore_eos": True,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
    if logprobs:
        body["logprobs"] = 1  # vLLM then computes a log-softmax every step, as the judge's engines do
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    times, counts, ids_all, lps, usage, done = [], [], [], [], None, False
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return {"error": f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:300]}"}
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
                return {"error": f"the stream has a chunk that isn't JSON: {e}"}
            problem = event_problem(obj)
            if problem:
                return {"error": f"the stream has a malformed event ({problem}): {line[5:].strip()[:120]!r}"}
            usage = obj.get("usage") or usage
            for ch in obj.get("choices") or []:
                ids = ch.get("token_ids")
                if ch.get("text") or ids:
                    times.append(time.perf_counter() - t0)
                    counts.append(len(ids) if ids is not None else None)
                    ids_all.extend(ids or [])
                    if logprobs:
                        tl = (ch.get("logprobs") or {}).get("token_logprobs")
                        if not isinstance(tl, list) or len(tl) != len(ids or []):
                            return {"error": "a streamed chunk has no token_logprobs for its tokens, so the server "
                                             "didn't run with logprobs 1"}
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


def served_root(url: str, model: str, timeout: float = 30) -> str:
    """The `root` vLLM's /v1/models gives for `model`: the path it loaded."""
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read()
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
    port: int = 8000
    served_name: str = SERVED_NAME
    served_root: str | None = None  # the path the server reports when it isn't the checkpoint's own
    startup_timeout_s: float = 3600
    startup_poll_s: float = 2
    idle_timeout_s: float = 600
    idle_poll_s: float = 5
    overlap_retries: int = 3
    watch_poll_s: float = 5  # see `gpu`: each poll costs the measured engine a little
    gpu_query: object = None  # tests replace nvidia-smi
    env: dict | None = None


class Stop(Exception):
    """The speed bar can't continue (the GPU stayed busy, the inputs are unusable)."""


def _say(msg: str) -> None:
    print(f"speedbar: {msg}", file=sys.stderr, flush=True)


class _Attempt(Exception):
    """One attempt at vLLM failed; another may be tried."""


def _measure_one(url: str, s: Settings, prefix: list[int], allowed: set[int], server: Server, port: int) -> dict:
    """One timed sequence, measured on an otherwise idle GPU: an overlapped run is discarded and
    retried (after clearing vLLM's prefix cache, so the retry pays for its prefill again)."""
    discarded = []
    for _ in range(s.overlap_retries + 1):
        gpu_mod.wait_idle(allowed, timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
        hits0 = counter(port, "vllm:prefix_cache_hits_total")
        with gpu_mod.Watch(allowed, poll_s=s.watch_poll_s, query=s.gpu_query) as w:
            try:
                r = complete(url, s.served_name, prefix, s.steps + 1)
            except REQUEST_ERRORS as e:
                r = {"error": f"{type(e).__name__}: {e}"}
        if "error" in r:
            raise _Attempt(f"vLLM gave no valid measurement: {r['error']}")
        if not server.alive():
            raise _Attempt("the vLLM server exited during the measurement")
        hits1 = counter(port, "vllm:prefix_cache_hits_total")
        if w.clean:
            if hits0 is not None and hits1 is not None and hits1 > hits0:
                raise _Attempt(f"vLLM's prefix cache supplied {hits1 - hits0:.0f} prompt tokens, so the prefill wasn't "
                               "timed in full; start vLLM with --no-enable-prefix-caching")
            r["discarded"] = discarded
            return r
        discarded.append(w.why())
        _say(f"discarded a measurement: {w.why()}; retrying")
        try:
            http_post(port, "/reset_prefix_cache")
        except (OSError, http.client.HTTPException):
            pass
    raise Stop(f"every one of {s.overlap_retries + 1} measurements was overlapped by another GPU process "
               f"({discarded[-1]}); the harness never stops another process, so free the GPU and rerun")


def _vllm_attempt(ckpt: Path, s: Settings, seqs: list[dict], warm: list[int], log: Path) -> list[dict]:
    """Starts vLLM, warms it up, measures every timed sequence once, stops it. Raises _Attempt."""
    port = s.port
    url = f"http://127.0.0.1:{port}"
    max_len = max(s.contexts) + s.steps + 1
    argv = fill(s.command, checkpoint=ckpt, port=port, served_name=s.served_name, max_model_len=max_len)
    gpu_mod.wait_idle(set(), timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
    server = Server(argv, port, log, env=s.env)
    try:
        try:
            server.start(s.startup_timeout_s, s.startup_poll_s)
        except ServerFailed as e:
            raise _Attempt(str(e)) from e
        # The GPU was idle before the start, so every GPU process now is this server's.
        allowed = {p.pid for p in (s.gpu_query or gpu_mod.compute_processes)()}
        try:
            root = served_root(url, s.served_name)
        except REQUEST_ERRORS as e:
            raise _Attempt(f"couldn't read the served checkpoint from /v1/models: {e}") from e
        if root not in {str(ckpt), str(ckpt.resolve()), s.served_root}:
            raise _Attempt(f"the server reports checkpoint {root!r}, not {str(ckpt)!r}; when vLLM sees the checkpoint "
                           "at another path (in a container), pass that path as --vllm-root")
        for ctx in s.contexts:
            try:
                r = complete(url, s.served_name, context_prompt(warm, ctx), min(WARMUP_STEPS, s.steps + 1))
            except REQUEST_ERRORS as e:
                r = {"error": f"{type(e).__name__}: {e}"}
            if "error" in r:
                raise _Attempt(f"the warm-up at context {ctx} failed: {r['error']}")
        out = []
        for q in seqs:
            _say(f"measuring context {q['ctx']} repeat {q['rep']}")
            out.append(_measure_one(url, s, q["prefix"], allowed, server, port))
        return out
    finally:
        server.stop()


def _profile(ckpt: Path, s: Settings, seq: dict, warm: list[int], profile: Path, log: Path) -> dict:
    """Starts vLLM under the profile command for one warm-up and one timed sequence; returns the
    report's path and sha256, or the error."""
    port = s.port
    url = f"http://127.0.0.1:{port}"
    argv = fill(s.profile_command, checkpoint=ckpt, port=port, served_name=s.served_name,
                max_model_len=max(s.contexts) + s.steps + 1, profile=profile)
    for stale in (profile, profile.with_name(profile.name + ".nsys-rep")):
        if stale.exists():
            stale.unlink()
    gpu_mod.wait_idle(set(), timeout_s=s.idle_timeout_s, poll_s=s.idle_poll_s, query=s.gpu_query, say=_say)
    server = Server(argv, port, log, env=s.env)
    capture = None
    try:
        server.start(s.startup_timeout_s, s.startup_poll_s)
        r = complete(url, s.served_name, context_prompt(warm, seq["ctx"]), s.steps + 1)
        if "error" not in r:
            # A profiler started with a capture range (nsys --capture-range=cudaProfilerApi and vLLM's
            # --profiler-config) records only between these two calls; one profiling the whole server
            # ignores them, and a server without the endpoints answers 404, which is fine too.
            capture = _profile_call(port, "/start_profile")
            r = complete(url, s.served_name, seq["prefix"], s.steps + 1)
            capture = [capture, _profile_call(port, "/stop_profile")]
        if "error" in r:
            return {"error": f"the profiled run failed: {r['error']}"}
    except (ServerFailed, *REQUEST_ERRORS) as e:
        return {"error": f"the profiled run failed: {e}"}
    finally:
        server.stop()
    for p in (profile.with_name(profile.name + ".nsys-rep"), profile):
        if p.is_file():
            with p.open("rb") as f:
                return {"path": str(p), "sha256": hashlib.file_digest(f, "sha256").hexdigest(),
                        "capture_calls": capture}
    return {"error": f"the profile command left no report at {profile}(.nsys-rep): {server.log_tail(3)}"}


def _profile_call(port: int, path: str) -> int | str:
    """POSTs a profiler start or stop; returns the HTTP status, or the error."""
    try:
        return http_post(port, path, timeout=600)
    except (OSError, http.client.HTTPException) as e:
        return f"{type(e).__name__}: {e}"


def write_judge(judge_out: Path, name: str, text: str) -> Path:
    """A judge-only file: the directory owner-only (0700), the file 0600."""
    judge_out.mkdir(parents=True, exist_ok=True)
    os.chmod(judge_out, 0o700)
    path = judge_out / name
    if not path.exists():
        path.touch(mode=0o600)
    os.chmod(path, 0o600)
    publish_text(path, text)
    return path


def run(ckpt: Path, s: Settings, *, tokenizer, timed_texts: list[str], fixed: list[list[int]], judge_out: Path,
        profile: Path | None) -> dict:
    """Decides the bar and the timed sequences; writes timed.json into `judge_out` (except when the
    result's kind is "failed") and returns the speedbar.json content."""
    ckpt = Path(ckpt)
    if s.steps < MIN_STEPS:
        raise Stop(f"--steps must be at least {MIN_STEPS}")
    try:
        seqs = timed_mod.plan(tokenizer, timed_texts, s.contexts, s.reps, s.steps, fixed)
    except timed_mod.TimedError as e:
        raise Stop(str(e)) from e
    identity = checkpoint_identity(ckpt)["sha256"]
    cfg = json.loads((ckpt / "config.json").read_text())
    archs = cfg.get("architectures") or []
    warm = [t for f in fixed for t in f]
    bar = {"format": FORMAT, "gpu": local_gpu(), "checkpoint_identity": identity, "architectures": archs,
           "steps": s.steps, "reps": s.reps, "contexts": [], "profile": None, "planner_ceiling": None,
           "vllm": {"command": fill(s.command, checkpoint=ckpt, port=s.port, served_name=s.served_name,
                                    max_model_len=max(s.contexts) + s.steps + 1),
                    "attempts": [], "failure": None}}

    # 2. Support, from the registry, before anything loads.
    supported = False
    try:
        reg = registry(s.python)
        hits = [a for a in archs if a in set(reg["archs"])]
        bar["registry"] = {"version": reg.get("version"), "supported": hits}
        supported = bool(hits)
    except RegistryError as e:
        bar["registry"] = {"error": str(e)}
        if s.speed_bar is None:
            raise Stop(f"{e}; with no bar set in the configuration, vLLM's registry must say whether it implements "
                       f"{archs}") from e
        bar["vllm"]["failure"] = str(e)

    # 3. vLLM, when it implements the model.
    measured = None
    if supported:
        for n in range(s.retries + 1):
            try:
                measured = _vllm_attempt(ckpt, s, seqs, warm, judge_out / f"vllm-attempt{n + 1}.log")
                break
            except _Attempt as e:
                bar["vllm"]["attempts"].append(str(e))
                _say(f"vLLM attempt {n + 1} of {s.retries + 1} failed: {e}")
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
            try:
                bar["profile"] = _profile(ckpt, s, seqs[0], warm, profile, judge_out / "vllm-profile.log")
            except gpu_mod.GpuBusy as e:
                raise Stop(str(e)) from e

    # 4. The bar.
    if s.speed_bar is None and supported and measured is None:
        bar.update(kind="failed", why=bar["vllm"]["failure"])
        return bar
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
    text = json.dumps(doc) + "\n"
    write_judge(judge_out, "timed.json", text)
    bar["tokens_source"] = doc["source"]
    bar["timed_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return bar

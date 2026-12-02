"""The speed bar: vLLM's single-stream greedy decode on the same GPU, at each bench context, on the
same pre-tokenized prompt (spec `model-onboarding`, "The speed bar is vLLM on the same GPU when vLLM
runs the model").

A measurement is comparable only when it comes from this host's GPU running the oracle's
checkpoint: the server must be on loopback (127.0.0.1, ::1 or localhost), and the `root` path its
/v1/models entry gives for the model must be a local checkpoint whose identity (`provenance`) matches
the one the oracle recorded. Otherwise, and at any context where vLLM can't give a valid
measurement (a failed or interrupted request, or a stream that doesn't hold a full-length decode),
there is no comparable bar, and the result says why. The local GPU's name is recorded either way.

What these checks can't show, since they see only the server's answers and the files on this host:
- that the server still holds the weights now at its root path: a server started on checkpoint A
  keeps serving A after the path is switched to B, and the files then match B's oracle. Restart
  vLLM after changing what its path holds.
- that a loopback port is vLLM on this host and not a forward (ssh -L, a proxy) to another host that
  mounts the same checkpoint at the same path. Measure with vLLM started on this host.
- that the same server answered every request: provenance is checked once, before the runs, so a
  server restarted on the same port and model name with another checkpoint between repeats would
  have its runs recorded under the first one's identity. Don't restart vLLM during a measurement.
Telling either apart needs the serving process itself (its start time, its listening socket), which
a containerised vLLM behind a published port doesn't expose to the host, so both stay the
operator's responsibility.
The planner's byte ceiling is never used as the bar: it leaves out launch gaps and other overhead,
so a candidate could miss it even at full modelled bandwidth ("Without vLLM support there is no
comparable speed bar").

The measurement follows the Flash Next vLLM baseline that recorded 28.33 and 28.15 tok/s: the prompt
goes to /v1/completions as token ids, greedy, exactly `steps` tokens (min_tokens and ignore_eos),
streamed; decode tok/s = (completion tokens - tokens in the first chunk) / (time of the last chunk -
time of the first). Standard library only (plus `nvidia-smi` for the GPU name, when present).

speedbar.json:
    kind      "vllm" when at least one context has a measured bar, "none" when none has
    why       (kind "none") why there is no comparable bar
    gpu       the local GPU's name from nvidia-smi, or null when there is none
    checkpoint_identity  the oracle's checkpoint identity the server was checked against
    oracle_run      the run id of the oracle bundle whose prompt was measured
    prompts_sha256  the SHA-256 of that bundle's prompts.json, as its manifest recorded it, so a bar
                    kept beside a regenerated oracle can be told apart from one for its prompt
    contexts  one entry per context: {"ctx", "tok_s", "runs_tok_s"} when measured, or
              {"ctx", "tok_s": null, "why"} when that context has no comparable bar
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import math
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from .provenance import checkpoint_identity

# Errors a request or its stream can raise that mean "no valid measurement at this context", not
# "stop the run": connection and socket errors, HTTP protocol errors (IncompleteRead on a truncated
# chunked stream, RemoteDisconnected, BadStatusLine, LineTooLong), and bad chunk sizes or bytes.
REQUEST_ERRORS = (OSError, http.client.HTTPException, ValueError)

MIN_STEPS = 2  # one token gives no decode window: the rate needs a first and a last chunk


def context_prompt(base: list[int], ctx: int) -> list[int]:
    """A prompt of exactly `ctx` tokens: the base prompt repeated and cut, so every engine attends
    over the same span."""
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
    list of objects, each with `token_ids` a list or null. Anything else (a JSON null, a list, a
    string) is a malformed event, so that context has no measurement instead of the run stopping."""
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
    return None


def complete(url: str, model: str, prompt: list[int], steps: int, timeout: float = 7200) -> dict:
    """One streamed greedy completion. Returns its chunk times, token count and decode tok/s, or
    {"error": ...} when the run isn't a valid `steps`-token measurement: a failed request, a stream
    that can't be parsed or has no usage record, fewer or more tokens than requested, or no decode
    window."""
    u = urlparse(url)
    body = {"model": model, "prompt": prompt, "max_tokens": steps, "min_tokens": steps, "ignore_eos": True,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    times, tokens, usage, done = [], [], None, False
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
                    tokens.append(len(ids) if ids is not None else None)
    finally:
        conn.close()
    if not done:
        # A close-delimited stream that just stops looks the same as one that finished, unless the
        # server's end marker is required.
        return {"error": "the stream ended without its data: [DONE] marker, so it may have been cut short"}
    n = (usage or {}).get("completion_tokens")
    if not isinstance(n, int):
        return {"error": "the stream ended without a usage record of completion tokens"}
    if n != steps:
        return {"error": f"the completion has {n} tokens, not the {steps} requested, so it isn't a "
                         f"{steps}-step measurement"}
    # The rate divides the tokens after the first chunk by the time the chunks span, so the chunks
    # must account for every reported token: each one carries its token ids, and they add up to n.
    if any(t is None for t in tokens):
        return {"error": "a streamed chunk has text but no token_ids, so the timed tokens can't be counted"}
    if sum(tokens) != n:
        return {"error": f"the stream carried {sum(tokens)} token ids but its usage record says {n}, so the "
                         "decode window can't be timed"}
    rate = decode_rate(times, tokens, n)
    if rate is None or not math.isfinite(rate) or rate <= 0:
        return {"error": f"no decode window: {len(times)} token-bearing chunk(s) for {n} tokens"}
    return {"ttft_s": times[0], "completion_tokens": n, "decode_tok_s": rate}


def vllm_context(url: str, model: str, base: list[int], ctx: int, steps: int, reps: int) -> dict:
    """The median decode tok/s of `reps` runs at one context, or that context with no bar and the
    first reason a run wasn't valid. The first run is cold; later ones hit vLLM's prefix cache for
    the prompt, which doesn't change decode speed."""
    rates = []
    for _ in range(reps):
        try:
            r = complete(url, model, context_prompt(base, ctx), steps)
        except REQUEST_ERRORS as e:
            r = {"error": f"{type(e).__name__}: {e}"}
        if "error" in r:
            return {"ctx": ctx, "tok_s": None, "why": f"vLLM gave no valid measurement: {r['error']}"}
        rates.append(r["decode_tok_s"])
    return {"ctx": ctx, "tok_s": statistics.median(rates), "runs_tok_s": rates}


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


def url_problem(url: str) -> str | None:
    """Why `url` can't be the server address, or None. Only the scheme, host and port are used (the
    requests go to /v1/models and /v1/completions), and the URL is saved in speedbar.json, so
    anything else in it (a user name or password, a path, a query such as ?api_key=, a fragment) is
    refused rather than silently dropped and written out. The URL itself is never echoed."""
    u = urlparse(url)
    if u.scheme != "http" or not u.hostname:
        return "the server URL must be http://host:port"
    if u.username is not None or u.password is not None:
        return "the server URL must not carry a user name or password (user:pass@host); it is saved in the result"
    if u.path not in ("", "/") or u.params or u.query or u.fragment:
        return ("the server URL must be just http://host:port: a path, query (such as ?api_key=) or fragment "
                "isn't used, and the URL is saved in the result")
    return None


def is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def served_root(url: str, model: str, timeout: float = 30) -> str:
    """The `root` vLLM's /v1/models gives for `model`: the path or repo id it loaded."""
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


def provenance_problem(url: str, model: str, identity: dict) -> str | None:
    """Why a measurement from this server wouldn't be comparable, or None when it would."""
    host = urlparse(url).hostname
    if not is_loopback(host):
        return (f"the server {url} isn't on loopback, so it can't be shown to run on this host's GPU; "
                "run vLLM here and use 127.0.0.1, ::1 or localhost")
    try:
        root = served_root(url, model)
    except REQUEST_ERRORS as e:
        return f"couldn't read the served checkpoint from /v1/models: {type(e).__name__}: {e}"
    path = Path(root)
    if not (path / "config.json").is_file():
        return (f"the server's root for {model!r} is {root!r}, which isn't a local checkpoint directory, so its "
                "identity can't be checked against the oracle's")
    try:
        served = checkpoint_identity(path)
    except (OSError, ValueError) as e:
        return f"couldn't read the served checkpoint {root}: {e}"
    if served["sha256"] != identity.get("sha256"):
        return (f"the server's {model!r} is checkpoint {root} (identity {served['sha256'][:16]}), not the oracle's "
                f"(identity {str(identity.get('sha256'))[:16]})")
    return None


def measure(contexts: list[int], base: list[int], *, url: str | None, model: str | None, identity: dict,
            steps: int = 256, reps: int = 3, gpu: str | None = None, oracle_run: str | None = None,
            prompts_sha256: str | None = None) -> dict:
    """vLLM's bar at each context when a server and model are given and the server is this host's,
    serving the oracle's checkpoint (`identity`); a context vLLM can't measure, and every context
    otherwise, has no comparable bar."""
    if steps < MIN_STEPS:
        raise ValueError(f"steps must be at least {MIN_STEPS}, since one token gives no decode window")
    problem = url_problem(url) if url else None
    if problem:
        raise ValueError(problem)
    if reps < 1:
        raise ValueError("reps must be at least 1")
    common = {"gpu": gpu, "checkpoint_identity": identity.get("sha256"), "oracle_run": oracle_run,
              "prompts_sha256": prompts_sha256, "steps": steps}

    def none(why: str, **extra) -> dict:
        return {"kind": "none", "why": why, **extra, **common,
                "contexts": [{"ctx": c, "tok_s": None, "why": why} for c in contexts]}

    if not (url and model):
        return none("no vLLM server was given")
    problem = provenance_problem(url, model, identity)
    if problem:
        return none(problem, url=url, model=model)
    out = [vllm_context(url, model, base, c, steps, reps) for c in contexts]
    bar = {"kind": "vllm", "url": url, "model": model, "reps": reps, **common, "contexts": out}
    if all(c["tok_s"] is None for c in out):
        bar["kind"] = "none"
        bar["why"] = out[0]["why"] if out else "no bench contexts were given"
    return bar

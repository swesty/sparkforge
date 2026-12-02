"""The speed bar: vLLM's single-stream greedy decode on the same GPU, at each bench context, on the
same pre-tokenized prompt (spec `model-onboarding`, "The speed bar is vLLM on the same GPU when vLLM
runs the model").

When vLLM can't give a valid measurement at a context (no server, a failed request, or a stream
that doesn't hold a full-length decode), there is no comparable bar at that context, and the result
says why. The planner's byte ceiling is never used as the bar: it leaves out launch gaps and other
overhead, so a candidate could miss it even at full modelled bandwidth ("Without vLLM support there
is no comparable speed bar").

The measurement follows the Flash Next vLLM baseline that recorded 28.33 and 28.15 tok/s: the prompt
goes to /v1/completions as token ids, greedy, exactly `steps` tokens (min_tokens and ignore_eos),
streamed; decode tok/s = (completion tokens - tokens in the first chunk) / (time of the last chunk -
time of the first). Standard library only, so it runs wherever vLLM's server is.

speedbar.json:
    kind      "vllm" when at least one context has a measured bar, "none" when none has
    why       (kind "none") why there is no comparable bar
    contexts  one entry per context: {"ctx", "tok_s", "runs_tok_s"} when measured, or
              {"ctx", "tok_s": null, "why"} when that context has no comparable bar
"""
from __future__ import annotations

import http.client
import json
import math
import statistics
import time
from urllib.parse import urlparse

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


def complete(url: str, model: str, prompt: list[int], steps: int, timeout: float = 7200) -> dict:
    """One streamed greedy completion. Returns its chunk times, token count and decode tok/s, or
    {"error": ...} when the run isn't a valid `steps`-token measurement: a failed request, a stream
    that can't be parsed or has no usage record, fewer or more tokens than requested, or no decode
    window."""
    u = urlparse(url)
    body = {"model": model, "prompt": prompt, "max_tokens": steps, "min_tokens": steps, "ignore_eos": True,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    times, tokens, usage = [], [], None
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return {"error": f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:300]}"}
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            try:
                obj = json.loads(line[5:])
            except ValueError as e:
                return {"error": f"the stream has a chunk that isn't JSON: {e}"}
            usage = obj.get("usage") or usage
            for ch in obj.get("choices", []):
                ids = ch.get("token_ids")
                if ch.get("text") or ids:
                    times.append(time.perf_counter() - t0)
                    tokens.append(len(ids) if ids is not None else None)
    finally:
        conn.close()
    n = (usage or {}).get("completion_tokens")
    if not isinstance(n, int):
        return {"error": "the stream ended without a usage record of completion tokens"}
    if n != steps:
        return {"error": f"the completion has {n} tokens, not the {steps} requested, so it isn't a "
                         f"{steps}-step measurement"}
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
        except OSError as e:
            r = {"error": f"{type(e).__name__}: {e}"}
        if "error" in r:
            return {"ctx": ctx, "tok_s": None, "why": f"vLLM gave no valid measurement: {r['error']}"}
        rates.append(r["decode_tok_s"])
    return {"ctx": ctx, "tok_s": statistics.median(rates), "runs_tok_s": rates}


def measure(contexts: list[int], base: list[int], *, url: str | None, model: str | None,
            steps: int = 256, reps: int = 3) -> dict:
    """vLLM's bar at each context when a server and model are given; a context vLLM can't measure,
    and every context when no server is given, has no comparable bar."""
    if steps < MIN_STEPS:
        raise ValueError(f"steps must be at least {MIN_STEPS}, since one token gives no decode window")
    if reps < 1:
        raise ValueError("reps must be at least 1")
    if not (url and model):
        why = "no vLLM server was given"
        return {"kind": "none", "why": why, "steps": steps,
                "contexts": [{"ctx": c, "tok_s": None, "why": why} for c in contexts]}
    out = [vllm_context(url, model, base, c, steps, reps) for c in contexts]
    bar = {"kind": "vllm", "url": url, "model": model, "steps": steps, "reps": reps, "contexts": out}
    if all(c["tok_s"] is None for c in out):
        bar["kind"] = "none"
        bar["why"] = out[0]["why"] if out else "no bench contexts were given"
    return bar

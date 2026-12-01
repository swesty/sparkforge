"""The speed bar: vLLM's single-stream greedy decode on the same GPU, at each bench context, on the
same pre-tokenized prompt; or, when vLLM can't serve the model, the planner's byte ceiling, and the
result says which (spec `model-onboarding`, "The speed bar is vLLM on the same GPU when vLLM runs
the model").

The measurement follows the SHA-774 baseline that recorded Flash Next's 28.33 and 28.15 tok/s:
the prompt goes to /v1/completions as token ids, greedy, exactly `steps` tokens (min_tokens and
ignore_eos), streamed; decode tok/s = (completion tokens - tokens in the first chunk) / (time of the
last chunk - time of the first). Standard library only, so it runs wherever vLLM's server is.
"""
from __future__ import annotations

import http.client
import json
import statistics
import subprocess
import time
from urllib.parse import urlparse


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
    """One streamed greedy completion; returns its chunk times, token counts and decode tok/s."""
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
            obj = json.loads(line[5:])
            usage = obj.get("usage") or usage
            for ch in obj.get("choices", []):
                ids = ch.get("token_ids")
                if ch.get("text") or ids:
                    times.append(time.perf_counter() - t0)
                    tokens.append(len(ids) if ids is not None else None)
    finally:
        conn.close()
    if not usage:
        return {"error": "the stream ended without a usage record"}
    return {"ttft_s": times[0] if times else None, "completion_tokens": usage["completion_tokens"],
            "decode_tok_s": decode_rate(times, tokens, usage["completion_tokens"])}


def vllm_bar(url: str, model: str, base: list[int], contexts: list[int], steps: int = 256, reps: int = 3) -> dict:
    """The median decode tok/s of `reps` runs at each context. The first run at a context is cold;
    later ones hit vLLM's prefix cache for the prompt, which doesn't change decode speed."""
    out = []
    for ctx in contexts:
        runs = [complete(url, model, context_prompt(base, ctx), steps) for _ in range(reps)]
        bad = [r["error"] for r in runs if "error" in r or r.get("decode_tok_s") is None]
        if bad:
            raise RuntimeError(f"vLLM failed at ctx {ctx}: {bad[0] if bad[0] else 'no decode window'}")
        rates = [r["decode_tok_s"] for r in runs]
        out.append({"ctx": ctx, "tok_s": statistics.median(rates), "runs_tok_s": rates})
    return {"kind": "vllm", "url": url, "model": model, "steps": steps, "contexts": out}


def planner_bar(config: str, contexts: list[int], sparkforge: list[str], why: str) -> dict:
    """The planner's decode ceiling at each context, from `sparkforge plan <config> --ctx <c> --json`."""
    out = []
    for ctx in contexts:
        plan = json.loads(subprocess.run([*sparkforge, "plan", config, "--ctx", str(ctx), "--json"],
                                         check=True, capture_output=True, text=True).stdout)
        out.append({"ctx": ctx, "tok_s": plan["budget"]["decode_tok_s_ceiling"]})
    return {"kind": "planner", "why": why, "contexts": out}


def measure(config: str, contexts: list[int], base: list[int], *, url: str | None, model: str | None,
            sparkforge: list[str], steps: int = 256, reps: int = 3) -> dict:
    """vLLM when a server and model are given and it serves the model, else the planner's ceiling."""
    if url and model:
        try:
            return vllm_bar(url, model, base, contexts, steps, reps)
        except (OSError, RuntimeError) as e:
            return planner_bar(config, contexts, sparkforge, f"vLLM couldn't serve the model: {e}")
    return planner_bar(config, contexts, sparkforge, "no vLLM server was given")

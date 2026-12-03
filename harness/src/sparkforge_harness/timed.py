"""Timed sequences (spec `model-onboarding`: "The oracle records the reference before any agent
starts", "The bar and the candidates decode the same tokens", "No timed sequence is seen twice in an
attempt"). Standard library only; the tokenizer is passed in.

For each bench context and each configured repeat there is one timed sequence, cut from its own
held-out text: the first `ctx` tokens are the prefix every engine prefills, and timed step i (0 to
steps-1) consumes token `consumed[i]` at position ctx+i. `consumed[0]` is the token the prefill
produced, and `last` is the token the final step produced, so an engine that decodes the sequence
greedily emits consumed[1:] + [last]. When vLLM supplies the bar, those are the tokens vLLM decoded;
otherwise they are the held-out text's own next tokens.

The texts come from the judge's own file (`--timed-prompts`), outside the repository like the
held-out prompts. Each must be long enough for its context plus steps+1 tokens, so that the
held-out text's own tokens are there whatever vLLM does. Two prefixes that share their first
`BLOCK` tokens are refused, and so is a prefix sharing them with a fixed prompt (which agents can read,
and which the speed bar's warm-up uses): vLLM's prefix cache reuses whole 16-token blocks, so a
shared block would let one timed prefill skip work another one paid for.

timed.json (judge-only):
    format               "sparkforge-timed/1"
    checkpoint_identity  the sha256 identity (`provenance`) of the checkpoint the tokens are for
    steps                timed steps per sequence
    source               "vllm" (vLLM decoded the tokens) or "held_out_text" (the text's own tokens)
    why_source           (held_out_text) why vLLM didn't supply them
    sequences            [{"ctx", "rep", "prefix", "positions", "consumed", "last", "timing"}], where
                         timing is vLLM's chunk times for the sequence, or null
    summary              the absolute path of the speedbar.json this file belongs to, whose
                         timed_sha256 is this file's sha256 (added by `speedbar.publish`)
"""
from __future__ import annotations

import json
from pathlib import Path

FORMAT = "sparkforge-timed/1"
# Left in the judge directory while speedbar.json and timed.json are being replaced; a timed.json
# beside it may be from another run than the summary, so the oracle refuses it.
PUBLISHING = ".speedbar-publishing"
BLOCK = 16  # vLLM's default KV-cache block: the prefix cache shares whole blocks


class TimedError(Exception):
    """The timed prompts or a timed.json can't be used."""


def load_texts(path: Path) -> list[str]:
    try:
        texts = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise TimedError(f"can't read timed prompts from {path}: {e}") from e
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        raise TimedError(f"{path} must hold a JSON array of one or more non-empty strings")
    return texts


def shared_start(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def check_distinct(prefixes: list[tuple[str, list[int]]], fixed: list[list[int]]) -> None:
    """Refuses two prefixes, or a prefix and a fixed prompt or warm-up request, that share their first
    BLOCK tokens. vLLM's prefix cache chains blocks, so a prefix whose first block differs from every
    other request's can't reuse any of their blocks. Two identical prefixes, however short (two texts
    whose first token is the same BOS, at context 1), are refused too: they would time one input twice."""
    for i, (name, p) in enumerate(prefixes):
        for other, q in prefixes[i + 1:]:
            if p == q:
                raise TimedError(f"timed prefixes {name} and {other} are the same {len(p)} token(s), so both would time "
                                 "one input; use a longer context or texts that differ within it")
            if shared_start(p, q) >= BLOCK:
                raise TimedError(f"timed prefixes {name} and {other} share their first {BLOCK} or more tokens, so vLLM's "
                                 "prefix cache would reuse one's prefill for the other; give each its own text")
        for f, q in enumerate(fixed):
            if shared_start(p, q) >= BLOCK:
                raise TimedError(f"timed prefix {name} shares its first {BLOCK} or more tokens with fixed prompt or "
                                 f"warm-up request {f} (agents can read the fixed prompts, and the warm-up would "
                                 "leave that block cached); make it differ within its first tokens")


def plan(tokenizer, texts: list[str], contexts: list[int], reps: int, steps: int,
         fixed: list[list[int]]) -> list[dict]:
    """One {"ctx", "rep", "prefix", "own"} per context and repeat, in order: context by context,
    repeats 1 to `reps`, taking the texts in file order. `own` is the text's next steps+1 tokens."""
    need = len(contexts) * reps
    if len(texts) < need:
        raise TimedError(f"{len(contexts)} context(s) x {reps} repeat(s) need {need} timed texts, one per timed "
                         f"sequence; the file has {len(texts)}")
    out = []
    i = 0
    for ctx in contexts:
        for rep in range(1, reps + 1):
            ids = list(tokenizer(texts[i], add_special_tokens=True)["input_ids"])
            if len(ids) < ctx + steps + 1:
                raise TimedError(f"timed text {i} has {len(ids)} tokens; context {ctx} with {steps} timed steps needs "
                                 f"at least {ctx + steps + 1}")
            out.append({"ctx": ctx, "rep": rep, "prefix": ids[:ctx], "own": ids[ctx:ctx + steps + 1]})
            i += 1
    check_distinct([(f"{s['ctx']}/{s['rep']}", s["prefix"]) for s in out], fixed)
    return out


def sequence(ctx: int, rep: int, prefix: list[int], produced: list[int], timing: dict | None = None) -> dict:
    """A timed sequence from the steps+1 tokens an engine produced after the prefix (the prefill's
    output first)."""
    steps = len(produced) - 1
    return {"ctx": ctx, "rep": rep, "prefix": prefix, "positions": list(range(ctx, ctx + steps)),
            "consumed": produced[:steps], "last": produced[steps], "timing": timing}


def _ints(v) -> bool:
    return isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in v)


def validate(obj, identity: str | None = None) -> dict:
    """Checks a parsed timed.json and returns it; raises TimedError naming the first problem. With
    `identity`, the file must be for that checkpoint."""
    if not isinstance(obj, dict) or obj.get("format") != FORMAT:
        raise TimedError(f"not a {FORMAT} file")
    if identity is not None and obj.get("checkpoint_identity") != identity:
        raise TimedError(f"its tokens are for checkpoint identity {str(obj.get('checkpoint_identity'))[:16]}, not "
                         f"this checkpoint's ({identity[:16]})")
    steps = obj.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise TimedError("steps must be a positive integer")
    if obj.get("source") not in ("vllm", "held_out_text"):
        raise TimedError("source must be \"vllm\" or \"held_out_text\"")
    if "summary" in obj and not (isinstance(obj["summary"], str) and obj["summary"]):
        raise TimedError("summary must be the path of a speedbar.json")
    seqs = obj.get("sequences")
    if not isinstance(seqs, list) or not seqs:
        raise TimedError("it has no sequences")
    seen = set()
    for n, s in enumerate(seqs):
        if not isinstance(s, dict):
            raise TimedError(f"sequence {n} isn't an object")
        ctx, rep = s.get("ctx"), s.get("rep")
        if not isinstance(ctx, int) or not isinstance(rep, int) or ctx < 1 or rep < 1:
            raise TimedError(f"sequence {n} needs a positive ctx and rep")
        if (ctx, rep) in seen:
            raise TimedError(f"context {ctx} repeat {rep} appears twice")
        seen.add((ctx, rep))
        if not _ints(s.get("prefix")) or len(s["prefix"]) != ctx:
            raise TimedError(f"sequence {n}'s prefix must be {ctx} token ids")
        if s.get("positions") != list(range(ctx, ctx + steps)):
            raise TimedError(f"sequence {n}'s positions must run from {ctx} to {ctx + steps - 1}")
        if not _ints(s.get("consumed")) or len(s["consumed"]) != steps:
            raise TimedError(f"sequence {n} must consume {steps} token ids")
        if not _ints([s.get("last")]):
            raise TimedError(f"sequence {n} has no last produced token")
    check_distinct([(f"{s['ctx']}/{s['rep']}", s["prefix"]) for s in seqs], [])
    return obj

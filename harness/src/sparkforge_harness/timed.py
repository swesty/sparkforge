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
held-out text's own tokens are there whatever vLLM does.

A timed prefix may share at most `SHARED` leading token (the BOS a tokenizer puts first) with
anything an engine or an agent sees before it: a fixed prompt (which agents can read, and which the
speed bar's warm-up uses), a held-out correctness prompt, or another timed sequence taken whole
(prefix, consumed tokens, last token), so a prefix that runs on into another sequence's timed steps
is refused as well (`check_distinct`). An engine that kept its work on a shared opening, in memory
or on disk across the launches of one attempt, could skip that much of a timed prefill. The rule
covers vLLM's prefix cache, which reuses whole 16-token blocks. The judge applies the same rule
when it reads the bundle (`src/judge/timing.rs`, `SHARED_OPENING`), and so the texts must differ
from their first word on.

The judge's warm-up prefill goes to the same process as the timed prefill, so a timed prefix may
share no token with it. The warm-up is the start of a fixed prompt after its first token (the
judge refuses any other), so `check_bundle` refuses a timed prefix whose first token is the second
token of a fixed prompt.

Every context has the same repeats, 1 to n with none missing (`validate`).

timed.json (judge-only):
    format               "sparkforge-timed/1"
    checkpoint_identity  the sha256 identity (`provenance`) of the checkpoint the tokens are for
    steps                timed steps per sequence
    source               "vllm" (vLLM decoded the tokens) or "held_out_text" (the text's own tokens)
    why_source           (held_out_text) why vLLM didn't supply them
    sequences            [{"ctx", "rep", "prefix", "positions", "consumed", "last", "timing"}], where
                         timing is vLLM's chunk times for the sequence, or null

The speed bar writes timed.json into a judge directory of its own, which every run creates new
(`create_dir`: it must not exist yet) and never changes afterwards. The run's last write is
manifest.json (`seal`), so a directory without one is from a run that didn't finish:

manifest.json (judge-only):
    format    "sparkforge-speedbar-judge/1"
    run       the run's id
    kind      the bar's kind ("vllm", "explicit", "none" or "failed"; a failed run has no timed.json)
    files     {path relative to the directory: sha256} for every other file in it
    summary   {"path", "sha256"} of the agent-readable summary the run wrote, or null
    profile   {"path", "sha256"} of the profile of vLLM's decode the run kept beside the summary;
              absent when it kept none

`read` checks the manifest, every file it lists, the summary and the profile against their sha256
before returning timed.json, so a reader gets one run's files or an error, never a mix.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from .files import NotRegular, read_regular, sha256_regular

FORMAT = "sparkforge-timed/1"
JUDGE_FORMAT = "sparkforge-speedbar-judge/1"
MANIFEST = "manifest.json"
SHARED = 1  # leading tokens a timed prefix may share with earlier input: the BOS, and no more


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


def check_distinct(sequences: list[tuple[str, list[int], list[int]]], seen: list[tuple[str, list[int], int]]) -> None:
    """Refuses a timed prefix that opens like earlier input. `sequences` is (name, prefix, the tokens
    that follow the prefix in the sequence) per timed sequence; `seen` is (what it is, tokens, how
    many leading tokens a prefix may share with it) for everything else an engine or agent sees
    before a timed prefill.

    A prefix may share at most the stated leading tokens with an entry of `seen`, and at most SHARED
    with every other sequence's prefix and following tokens together. Two identical prefixes, however short (two texts
    whose first token is the same BOS, at context 1), are refused too: they would time one input
    twice. The errors name sequences and counts, never a token."""
    for i, (name, p, _) in enumerate(sequences):
        for what, q, allowed in seen:
            n = shared_start(p, q)
            if n > allowed:
                raise TimedError(f"timed prefix {name} shares its first {n} tokens with {what}, which is seen "
                                 f"before it; at most {allowed} may be shared, so work on them could be done before "
                                 "the clock starts. Make its text differ from the first word on")
        for j, (other, q, rest) in enumerate(sequences):
            if i == j:
                continue
            if p == q:
                raise TimedError(f"timed prefixes {name} and {other} are the same {len(p)} token(s), so both would time "
                                 "one input; use a longer context or texts that differ within it")
            n = shared_start(p, q + rest)
            if n > SHARED:
                raise TimedError(f"timed prefix {name} shares its first {n} tokens with timed sequence {other}; at "
                                 f"most {SHARED} may be shared, so an engine that keeps its work from one could reuse "
                                 "it in the other. Give each its own text, different from the first word on")


def _named(seqs: list[dict], rest) -> list[tuple[str, list[int], list[int]]]:
    return [(f"{s['ctx']}/{s['rep']}", s["prefix"], rest(s)) for s in seqs]


def check_bundle(seqs: list[dict], fixed: list[list[int]], held_out: list[list[int]]) -> None:
    """`check_distinct` for a timed.json's sequences against the fixed prompts and the held-out
    correctness prompts of the bundle they go into, and against every warm-up the judge may send: a
    fixed prompt after its first token, with which a prefix may share nothing."""
    check_distinct(_named(seqs, lambda s: s["consumed"] + [s["last"]]),
                   [(f"fixed prompt {n}", f, SHARED) for n, f in enumerate(fixed)]
                   + [(f"held-out correctness prompt {n}", h, SHARED) for n, h in enumerate(held_out)]
                   + [(f"fixed prompt {n} after its first token (the judge's warm-up)", f[1:], 0)
                      for n, f in enumerate(fixed)])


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
    # vLLM hasn't decoded yet, so the tokens after a prefix are the text's own: `validate` checks
    # again with the tokens the sequences end up with.
    check_distinct(_named(out, lambda s: s["own"]),
                   [(f"fixed prompt or warm-up request {n}", f, SHARED) for n, f in enumerate(fixed)])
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
    reps = {ctx: sorted(r for c, r in seen if c == ctx) for ctx, _ in seen}
    n = max(len(r) for r in reps.values())
    for ctx, got in sorted(reps.items()):
        if got != list(range(1, n + 1)):
            raise TimedError(f"context {ctx} has repeats {got}, not 1 to {n} like the others; every context is "
                             "timed on the same repeats, with none missing")
    check_distinct(_named(seqs, lambda s: s["consumed"] + [s["last"]]), [])
    return obj


def create_dir(path: Path, mode: int) -> Path:
    """Creates `path` as a new directory with `mode`. A path that already exists, of any kind, is
    refused and left alone: every run writes into a directory of its own."""
    path = Path(path)
    try:
        os.mkdir(path, mode)
    except FileExistsError as e:
        raise TimedError(f"{path} already exists; each run writes a new directory, so name one that doesn't") from e
    os.chmod(path, mode)  # whatever the umask
    return path


def seal(judge: Path, *, run: str, kind: str, summary: Path | None, summary_from: Path | None = None,
         profile: Path | None = None) -> dict:
    """Writes `judge`/manifest.json: the sha256 of every other file in the directory, of the summary
    and of `profile` (the kept profile of vLLM's decode, a file outside the directory), when there is
    one. `summary_from` is the summary's content before it is renamed to `summary` (the path recorded),
    so a caller can publish the summary after the seal. Returns the manifest."""
    judge = Path(judge)
    files = {}
    for p in sorted(judge.rglob("*")):
        rel = p.relative_to(judge).as_posix()
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise TimedError(f"{p} isn't a regular file or directory; the judge directory holds only those")
        if p.is_file() and rel != MANIFEST:
            files[rel] = hashlib.sha256(read_regular(p)).hexdigest()
    doc = {"format": JUDGE_FORMAT, "run": run, "kind": kind, "files": files,
           "summary": None if summary is None else {
               "path": str(Path(summary).resolve()),
               "sha256": hashlib.sha256(read_regular(summary_from or summary)).hexdigest()}}
    if profile is not None:
        doc["profile"] = {"path": str(Path(profile).resolve()), "sha256": sha256_regular(profile)}
    tmp = judge / f".{MANIFEST}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(doc, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, judge / MANIFEST)
    return doc


_SHA = re.compile(r"[0-9a-f]{64}")


def read(judge: Path, identity: str | None = None) -> tuple[bytes, dict, dict]:
    """(timed.json's bytes, its validated content, the manifest) from a sealed judge directory, after
    checking every file the manifest lists, and the summary it names, against their sha256. Raises
    TimedError naming the first problem."""
    judge = Path(judge)
    try:
        manifest = json.loads(read_regular(judge / MANIFEST))
    except FileNotFoundError as e:
        raise TimedError(f"{judge} has no {MANIFEST}: the speed bar run that wrote it didn't finish, so its files "
                         "can't be shown to be one run's; rerun the speed bar") from e
    except (OSError, ValueError) as e:
        raise TimedError(f"{judge / MANIFEST} can't be read: {e}") from e
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if (not isinstance(manifest, dict) or manifest.get("format") != JUDGE_FORMAT or not isinstance(files, dict)
            or not all(isinstance(k, str) and isinstance(v, str) and _SHA.fullmatch(v) for k, v in files.items())):
        raise TimedError(f"{judge / MANIFEST} isn't a {JUDGE_FORMAT} manifest")
    data = {}
    for rel, sha in files.items():
        parts = Path(rel).parts
        if Path(rel).is_absolute() or not parts or ".." in parts or rel == MANIFEST:
            raise TimedError(f"{judge / MANIFEST} lists {rel!r}, which isn't a file inside the directory")
        try:
            data[rel] = read_regular(judge / rel)
        except (OSError, NotRegular) as e:
            raise TimedError(f"{judge / rel}, which the manifest lists, can't be read: {e}") from e
        if hashlib.sha256(data[rel]).hexdigest() != sha:
            raise TimedError(f"{judge / rel} doesn't match the sha256 its manifest records; the directory changed "
                             "after the run, so rerun the speed bar")
    if "timed.json" not in data:
        raise TimedError(f"{judge} has no timed.json (the run's kind is {manifest.get('kind')!r}): the speed bar "
                         "decided no timed tokens")
    summary = manifest.get("summary")
    if summary is not None:
        if not (isinstance(summary, dict) and isinstance(summary.get("path"), str)
                and isinstance(summary.get("sha256"), str)):
            raise TimedError(f"{judge / MANIFEST} names its summary without a path and sha256")
        try:
            got = hashlib.sha256(read_regular(Path(summary["path"]))).hexdigest()
        except (OSError, NotRegular) as e:
            raise TimedError(f"the summary {summary['path']} that {judge / MANIFEST} names can't be read: {e}") from e
        if got != summary["sha256"]:
            raise TimedError(f"the summary {summary['path']} isn't the one this run wrote (its sha256 differs), so "
                             "agents and the judge would see different runs")
    profile = manifest.get("profile")
    if profile is not None:
        if not (isinstance(profile, dict) and isinstance(profile.get("path"), str)
                and isinstance(profile.get("sha256"), str)):
            raise TimedError(f"{judge / MANIFEST} names its profile without a path and sha256")
        try:
            got = sha256_regular(Path(profile["path"]))
        except OSError as e:
            raise TimedError(f"the profile {profile['path']} that {judge / MANIFEST} names can't be read: {e}") from e
        if got != profile["sha256"]:
            raise TimedError(f"the profile {profile['path']} isn't the one this run kept (its sha256 differs), so "
                             "agents would compare against another run's vLLM")
    try:
        doc = validate(json.loads(data["timed.json"]), identity)
    except ValueError as e:
        raise TimedError(f"{judge / 'timed.json'} isn't JSON: {e}") from e
    return data["timed.json"], doc, manifest

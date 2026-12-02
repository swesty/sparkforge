"""The oracle's prompt sets: a fixed set the agents see results for, and a held-out set they never
see, so passing on the fixed prompts alone can't pass the judge.

The fixed texts live here, since agents are meant to see them. They are written for this
repository and vary in kind (prose, code, a list, dialogue) so the reference exercises more than
one distribution of tokens. The held-out texts are never in this package: the judge supplies them
in its own file (`oracle --held-out-prompts`), outside the repository, the installed package and
everything agents can read, and their token ids go only to the judge-only directory.
"""
from __future__ import annotations

import json
from pathlib import Path

FIXED = [
    "The lighthouse keeper kept two logs. The first recorded the weather every four hours: wind, "
    "visibility, the height of the swell against the north rocks. The second recorded the ships, and "
    "it was the one he reread at night. Most entries were short, a name and a heading, but some ran "
    "to a page, because a ship that turned back in fog always had a reason, and he liked to guess it.",
    "def merge_intervals(intervals):\n    \"\"\"Merge overlapping [start, end] pairs and return them sorted.\"\"\"\n"
    "    out = []\n    for start, end in sorted(intervals):\n        if out and start <= out[-1][1]:\n"
    "            out[-1][1] = max(out[-1][1], end)\n        else:\n            out.append([start, end])\n"
    "    return out\n\n\nprint(merge_intervals([[1, 3], [2, 6], [8, 10], [9, 12]]))\n",
    "Packing list for a three-day ridge walk:\n1. Two litres of water capacity and a filter.\n"
    "2. A shell jacket, even if the forecast is clear.\n3. A paper map of the range; phones lose signal "
    "below the saddle.\n4. Food that needs no cooking for the first night.\n5. A headlamp with spare "
    "batteries.\n6. A note left with someone at home saying where you will camp each night.",
    "\"You moved the meeting again,\" Ana said.\n\"I moved it once,\" Tomas said. \"The room moved it "
    "the second time.\"\n\"Rooms don't move meetings.\"\n\"This one does. It floods when it rains, and "
    "it rained.\"\nAna looked out of the window at the dry street and said nothing for a while.",
]


class PromptError(Exception):
    """The held-out prompt file can't be used."""


def load_held_out(path: Path) -> list[str]:
    """The judge's held-out prompts: a JSON array of non-empty strings, none of them a fixed prompt."""
    try:
        texts = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise PromptError(f"can't read held-out prompts from {path}: {e}") from e
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        raise PromptError(f"{path} must hold a JSON array of one or more non-empty strings")
    if set(texts) & set(FIXED):
        raise PromptError(f"{path} repeats a fixed prompt, which agents can see")
    return texts


def tokenize_sets(tokenizer, max_tokens: int, held_out: list[str]) -> dict[str, list[list[int]]]:
    """Token ids for each set, each prompt cut to `max_tokens`. These ids are what every engine
    sees, so the oracle, sparkforge and vLLM run on byte-identical input.

    Distinct texts can still give overlapping inputs once special tokens are added and both are
    cut: a held-out text that extends a fixed one becomes the same ids at a short `max_tokens`. A
    held-out sequence equal to a fixed one, or a prefix of one either way, is refused, since a causal
    model's reference for a prefix is the start of the longer sequence's reference, which agents can
    read.

    That is the whole check. Every position a held-out sequence shares with the start of a fixed
    one is still exposed: one that differs from a fixed prompt only in its last token has almost
    every reference row public. How much divergence is enough is the judge's policy, not a rule
    here, so whoever writes the held-out file must make each prompt differ from every fixed one
    within its first few tokens (not by reusing a fixed prompt's opening). The same goes for any text
    that has been public before, such as a held-out set an earlier revision of this repository
    shipped: only the current fixed set is checked here, so the judge must not reuse a prompt that
    was ever published."""
    def ids(text: str) -> list[int]:
        return list(tokenizer(text, add_special_tokens=True)["input_ids"][:max_tokens])
    sets = {"fixed": [ids(t) for t in FIXED], "held_out": [ids(t) for t in held_out]}
    for h, held in enumerate(sets["held_out"]):
        for f, fixed in enumerate(sets["fixed"]):
            n = min(len(held), len(fixed))
            if held[:n] == fixed[:n]:
                raise PromptError(f"held-out prompt {h} is {'the same as' if len(held) == len(fixed) else 'a prefix of, or extends,'} "
                                  f"fixed prompt {f} after tokenizing and cutting to {max_tokens} tokens, so agents "
                                  "would see its reference; make it differ within the first tokens")
    return sets

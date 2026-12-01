"""The oracle's prompt sets: a fixed set the agents see results for, and a held-out set they never
see, so passing on the fixed prompts alone can't pass the judge. The texts are written for this
repository and vary in kind (prose, code, a list, dialogue) so the reference exercises more than
one distribution of tokens.
"""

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

HELD_OUT = [
    "A bread starter is a small, stubborn ecosystem. Feed it flour and water at the same hour each "
    "day and it settles into a rhythm, rising and falling like a slow tide. Neglect it for a week and "
    "it turns sour and thin, but it rarely dies; two careful feedings usually bring it back.",
    "SELECT region, COUNT(*) AS orders, ROUND(AVG(total), 2) AS avg_total\nFROM orders\n"
    "WHERE placed_at >= DATE '2026-01-01'\nGROUP BY region\nHAVING COUNT(*) > 100\n"
    "ORDER BY avg_total DESC;\n-- Regions with fewer than a hundred orders are left out on purpose.",
]


def tokenize_sets(tokenizer, max_tokens: int) -> dict[str, list[list[int]]]:
    """Token ids for each set, each prompt cut to `max_tokens`. These ids are what every engine
    sees, so the oracle, sparkforge and vLLM run on byte-identical input."""
    def ids(text: str) -> list[int]:
        return list(tokenizer(text, add_special_tokens=True)["input_ids"][:max_tokens])
    return {"fixed": [ids(t) for t in FIXED], "held_out": [ids(t) for t in HELD_OUT]}

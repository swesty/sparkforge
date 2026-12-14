"""The oracle's prompt sets: a fixed set the agents see results for, and a held-out set they never
see, so passing on the fixed prompts alone can't pass the judge.

The fixed texts live here, since agents are meant to see them. They are written for this
repository and vary in kind (prose, code, a list, dialogue, a table) so the reference exercises more
than one distribution of tokens. The last four are long enough to reach the default 256-token cut:
an engine's error grows with position (SHA-1001 measured relative RMS rising from about 1.1e-2 near
the start to 2.0e-2 near position 250 on Llama 3.1 8B), and the noise floor comes from the fixed
set, so it must reach every position the held-out set is judged at. The held-out texts are never in this package: the judge supplies them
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
    "How a tide table is made. A harbour authority does not measure tomorrow's tide; it predicts it "
    "from a sum of cosines. Each term is a constituent: a period fixed by astronomy, such as the "
    "principal lunar semidiurnal of 12.42 hours or the principal solar of exactly 12, with an amplitude "
    "and a phase that belong to one harbour alone. Those two numbers come from a long record. A gauge "
    "on the quay logs the water level every six minutes for at least a year, and a least-squares fit "
    "finds the amplitude and phase of each constituent that best reproduce the record. Small ports use "
    "a few dozen constituents; a port with a shallow, funnel-shaped estuary may need more than a "
    "hundred, because friction in shallow water creates overtides at multiples of the main periods. "
    "Once the constants are known, the prediction is arithmetic: add the cosines for each minute of "
    "the coming year and read off the turning points. What the sum cannot know is the weather. A "
    "strong onshore wind piles water against the coast, and low air pressure lifts the sea surface by "
    "about a centimetre for each hectopascal below normal, so a storm can put the real high water half "
    "a metre above the printed one. That difference, the surge, is why forecasters publish a second "
    "number beside the table, and why a harbour master reads both before letting a deep ship in.",
    "use std::collections::VecDeque;\n\n/// A fixed-capacity log of the most recent readings, with a running "
    "mean.\npub struct Window {\n    cap: usize,\n    items: VecDeque<f64>,\n    sum: f64,\n}\n\n"
    "impl Window {\n    pub fn new(cap: usize) -> Self {\n        assert!(cap > 0, \"a window holds at least one "
    "reading\");\n        Window { cap, items: VecDeque::with_capacity(cap), sum: 0.0 }\n    }\n\n"
    "    /// Adds a reading, dropping the oldest when full, and returns the dropped one.\n"
    "    pub fn push(&mut self, x: f64) -> Option<f64> {\n        let dropped = if self.items.len() == self.cap "
    "{\n            let old = self.items.pop_front();\n            self.sum -= old.unwrap_or(0.0);\n"
    "            old\n        } else {\n            None\n        };\n        self.items.push_back(x);\n"
    "        self.sum += x;\n        dropped\n    }\n\n    pub fn mean(&self) -> Option<f64> {\n"
    "        (!self.items.is_empty()).then(|| self.sum / self.items.len() as f64)\n    }\n}\n\n"
    "#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn drops_the_oldest_when_full() {\n"
    "        let mut w = Window::new(3);\n        for x in [1.0, 2.0, 3.0] {\n            assert_eq!(w.push(x), None);\n"
    "        }\n        assert_eq!(w.push(10.0), Some(1.0));\n        assert_eq!(w.mean(), Some(5.0));\n    }\n}\n",
    "station,date,max_c,min_c,rain_mm,wind_kmh,note\n"
    "Harrow Point,2026-03-01,11.2,4.8,0.0,22,clear after dawn\n"
    "Harrow Point,2026-03-02,9.7,5.1,6.4,41,squalls from the west\n"
    "Harrow Point,2026-03-03,8.9,3.2,12.8,55,gauge cleared of leaves\n"
    "Harrow Point,2026-03-04,10.4,2.9,1.2,30,\n"
    "Kell Moor,2026-03-01,7.5,-1.3,0.0,14,frost in the hollows\n"
    "Kell Moor,2026-03-02,6.8,0.4,3.9,37,\n"
    "Kell Moor,2026-03-03,5.1,-0.6,9.1,48,sleet at noon\n"
    "Kell Moor,2026-03-04,8.0,-2.2,0.0,19,thermometer screen repainted\n"
    "Saltby Quay,2026-03-01,12.0,6.6,0.2,26,\n"
    "Saltby Quay,2026-03-02,10.9,7.0,4.7,44,spray reached the instruments\n"
    "Saltby Quay,2026-03-03,9.6,5.4,10.3,61,anemometer reading suspect above 55\n"
    "Saltby Quay,2026-03-04,11.5,4.1,0.8,28,\n"
    "Totals and checks: the three stations recorded 49.4 mm of rain over the four days, most of it on "
    "the third, when the front crossed from the coast inland in about five hours. Kell Moor stayed "
    "below freezing on three nights out of four, which matches its height and its sheltered hollows. "
    "The Saltby Quay wind on the third is flagged rather than dropped; the next calibration is due in April.",
    "INTERVIEWER: You restored the clock in the old corn exchange. What state was it in?\n"
    "RESTORER: Stopped at twenty past four, which people liked to say was the time of some disaster. It "
    "wasn't. The pendulum rod had rusted through and dropped into the case, probably in a wet winter.\n"
    "INTERVIEWER: Was the movement damaged?\nRESTORER: Less than I feared. The escape wheel had two bent "
    "teeth and the pivots were worn oval, so the wheels wobbled and stole power. I re-bushed every pivot "
    "hole by hand. That is most of the job, and nobody ever sees it.\n"
    "INTERVIEWER: And the dial?\nRESTORER: The dial I left mostly alone. Someone in the nineteen-fifties "
    "had painted over the original numerals in a brighter gold, and the town argued for a month about "
    "which version to keep. We kept the fifties paint, because that is the clock people remember.\n"
    "INTERVIEWER: How accurate is it now?\nRESTORER: About ten seconds a week, if the caretaker winds it "
    "on Mondays and nobody opens the case door in a draught. Temperature matters more than anything: "
    "a steel rod grows in summer, the clock slows, and in winter it gains again. A better rod would fix "
    "that, but then it wouldn't be quite the same clock.\nINTERVIEWER: Would you do it again?\n"
    "RESTORER: Tomorrow. Though I would ask for a warmer workshop.",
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
    was ever published.

    A held-out sequence longer than the longest fixed one is refused too: the limits come from the
    fixed set's noise floor, and an engine's error grows with position, so positions the floor never
    saw would be judged against a floor that is too low."""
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
    longest = max(map(len, sets["fixed"]))
    for h, held in enumerate(sets["held_out"]):
        if len(held) > longest:
            raise PromptError(f"held-out prompt {h} is {len(held)} tokens, longer than the longest fixed prompt "
                              f"({longest}) after cutting to {max_tokens}; the noise floor comes from the fixed set "
                              "and covers only the positions it reaches, so shorten the prompt or lower --max-tokens")
    return sets

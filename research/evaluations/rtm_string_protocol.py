"""Public input layout and a one-use lookup for replaying a recorded example."""

import json
import random
from pathlib import Path

DATA = Path("research/results/rtm-strings-501/tasks.json")
MODES = (
    "memory",
    "off",
    "reverse",
    "post",
    "outside",
    "base",
    "first",
    "retrieval",
    "matched",
    "fixed_query",
    "no_write",
    "no_probe",
)
SEED = 500101001


class Query:
    def __init__(self, rows):
        self._rows = rows
        self.used = False

    def __call__(self, index):
        if self.used or not 0 <= index < len(self._rows):
            raise ValueError("ineligible question")
        self.used = True
        return self._rows[index][1]


class Episode:
    def __init__(self, index, task):
        rng = random.Random(SEED + index)
        support = [(tuple(x), y) for x, y in task["support"]]
        test = [(tuple(x), y) for x, y in task["test"]]
        rng.shuffle(test)
        self.rows = tuple(x for x, _ in support + test)
        self.n = len(support)
        self.probes = len(test) - 2
        assert (
            self.n >= 2 and self.probes >= 2 and len(set(self.rows)) == len(self.rows)
        )
        self.clean = tuple(y for _, y in support)
        self.damage = rng.randrange(self.n)
        dirty = list(self.clean)
        y = dirty[self.damage]
        pos = rng.randrange(len(y)) if y else 0
        dirty[self.damage] = y[:pos] + y[pos + 1 :] if y else "?"
        self.dirty = tuple(dirty)
        self._bank = test[:-2]
        self.targets = tuple(y for _, y in test[-2:])

    def tool(self):
        return Query(self._bank)


def episodes():
    return [Episode(i, t) for i, t in enumerate(json.loads(DATA.read_bytes())["tasks"])]


def prompt(row):
    return "Transform the fields. Return only the result.\n" + json.dumps(
        row, ensure_ascii=False, separators=(",", ":")
    )

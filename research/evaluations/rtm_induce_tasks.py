"""Fixed program split, private evaluator and a one-use environment."""

import itertools
import random
from dataclasses import dataclass
from functools import cache

from rtm_induce_lang import enumerate_all, program

ANCHORS = (
    ((2, -3, 0, 4, 1), (-5, 4, 3, 9, 6)),
    ((-2, -1, 5, 0, -4, 1), (1, 2, -3)),
    ((1, 8, -3, 9, 6, 0), (-4, 2, 4, -3, 0, 1, 9)),
    ((0, -5, 4, -1, 6, 3, 1), (3, 8, -7, 0, 5, 6, -1)),
    ((-3, -3, 5, 2, 1, -9, 0, 8), (-4, -3, 2, -5, -2, 8, 1, 4)),
    ((6, 5, 8, -2, 0, 1), (-5, 3, -2, 0, 1, 7)),
)
SEEDS = (503101001, 503102001)
PROBES = tuple(range(3, 8))
LIMITS = (12, 12, 12, 18, 30)


def held(code):
    return any((b - a) % 12 in (2, 5) for a, b in itertools.pairwise(code))


@cache
def split():
    codes = [v for v in enumerate_all(ANCHORS).values() if len(v) == 3]
    train = [v for v in codes if not held(v)]
    test = [v for v in codes if held(v)]
    assert (len(train), len(test)) == (612, 384)
    random.Random(503100001).shuffle(test)
    return tuple(train), tuple(test[:192]), tuple(test[192:])


def inputs(gen, n=10):
    rows = []
    while len(rows) < n:
        length, limit = (4, 2) if len(rows) < 3 else (7, 6)
        row = tuple(
            tuple(gen.randint(-limit, limit) for _ in range(gen.randint(1, length)))
            for _ in range(2)
        )
        if row not in rows:
            rows.append(row)
    return tuple(rows)


def error(gen, targets):
    k = gen.randrange(3)
    damaged = list(targets)
    y = damaged[k]
    if y:
        j = gen.randrange(len(y))
        damaged[k] = y[:j] + (y[j] + gen.choice([-2, -1, 1, 2]),) + y[j + 1 :]
    else:
        damaged[k] = (gen.choice([-2, -1, 1, 2]),)
    return tuple(damaged)


class Tool:
    def __init__(self, code, rows):
        self._code = code
        self._rows = rows
        self.used = 0

    def __call__(self, index):
        if self.used or type(index) is not int or index not in PROBES:
            raise ValueError("one eligible check only")
        self.used += 1
        return program(self._code, self._rows[index])


@dataclass(frozen=True)
class World:
    code: tuple
    rows: tuple
    clean: tuple
    dirty: tuple

    def oracle(self):
        return Tool(self.code, self.rows)


def cases(repeat):
    gen = random.Random(SEEDS[repeat] + 1)
    corrupt = random.Random(SEEDS[repeat] + 2)
    values = []
    for code in split()[1 + repeat]:
        rows = inputs(gen)
        past = tuple(program(code, v) for v in rows[:3])
        values.append(World(code, rows, past, error(corrupt, past)))
    return values

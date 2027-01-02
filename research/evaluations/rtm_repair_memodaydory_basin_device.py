"""BASIN synthetic device. History, chosen intervention and outcome are separate calls."""

import hashlib
from itertools import product

TOOLS = (
    "Alder",
    "Beryl",
    "Clove",
    "Denim",
    "Ember",
    "Flint",
    "Grove",
    "Hazel",
    "Indigo",
    "Jasper",
)
_SPLITS = {"train": (range(6), (4, 6)), "validation": (range(6, 10), (5, 7))}


def _check(value, domain):
    if type(value) is not int or value not in domain:
        raise ValueError(f"Expected an integer in {domain}")


def _domains(split):
    if type(split) is not str or split not in _SPLITS:
        raise ValueError("Expected train or validation")
    return _SPLITS[split]


def masks(n):
    """Three nonempty proper inputs and their complements."""
    _check(n, range(4, 8))
    full = (1 << n) - 1
    return (1, 3, 5, full ^ 5, full ^ 3, full ^ 1)


def indices(split):
    return product(*_domains(split), range(6), range(12))


def prompts(split):
    return [
        question
        for t, n in product(*_domains(split))
        for x in masks(n)
        for question in (
            f"Tool {TOOLS[t]}, input {x:0{n}b}, setting 1. Will it succeed?",
            f"도구 {TOOLS[t]}, 입력 {x:0{n}b}, 설정 1. 성공할까요?",
        )
    ]


def _draw(key, purpose, count):
    """Uniform index with independent, stable streams per world and purpose."""
    space = 1 << 256
    limit = space - space % count
    counter = 0
    while True:
        raw = f"basin-v1/{key}/{purpose}/{counter}".encode()
        z = int.from_bytes(hashlib.sha256(raw).digest(), "big")
        if z < limit:
            return z % count
        counter += 1


def _pick(key, purpose, choices):
    return choices[_draw(key, purpose, len(choices))]


def _transition(key, family, dominant, weight):
    """Independently sample a rule and one change. The mode stays private."""
    h = _pick(key, "old-mask", family)
    p = _draw(key, "old-polarity", 2)
    old = (h, p)
    # Allocate one ticket per mode plus the extra mass of the dominant one.
    tickets = (0, 1, 2, 3) + (dominant,) * (weight - 1)
    mode = _pick(key, "mode", tickets)
    if mode == 0:
        current = old
    elif mode == 1:
        current = (h, 1 - p)
    elif mode == 2:
        current = (_pick(key, "fresh-mask", family), _draw(key, "fresh-polarity", 2))
    else:
        disjoint = [u for u in family if not (u & h) and u.bit_count() == h.bit_count()]
        current = (_pick(key, "swap-mask", disjoint), p)
    return old, current


def _response(key, phase, rule, u, s):
    mask, polarity = rule
    g = _draw(key, f"{phase}-baseline/{u}", 2)
    return g ^ (s & (polarity ^ ((mask & u).bit_count() & 1)))


class _World:
    def __init__(self, t, n, xSlot, e):
        _check(t, range(len(TOOLS)))
        _check(n, _SPLITS["train" if t < 6 else "validation"][1])
        _check(xSlot, range(6))
        _check(e, range(12))
        self.key = f"{t}/{n}/{xSlot}/{e}"
        self.main = self.key + "/main"
        self.n = n
        self.x = masks(n)[xSlot]
        # The design uses its own draws before any latent cause or mode is read.
        inputs = range(1, 1 << n)
        self.r = _pick(self.key, "initial", [u for u in inputs if u != self.x])
        near = [self.x ^ (1 << i) for i in range(n)]
        near = _pick(self.key, "neighbor", [u for u in near if u not in (0, self.r)])
        other = _pick(
            self.key, "other", [u for u in inputs if u not in (self.x, self.r, near)]
        )
        self.options = (0, near, other)

        self.family = [h for h in inputs if h.bit_count() in (1, 2)]
        self.dominant = e % 4
        self.weight = 7 if t < 6 else 5
        self.old, self.current = _transition(
            self.main, self.family, self.dominant, self.weight
        )

    def support(self, basis):
        # Each change has its own old rule and baselines. Only the distribution
        # of changes is shared with the present environment.
        result = []
        for i in range(8):
            key = f"{self.key}/support/{i}"
            old, current = _transition(key, self.family, self.dominant, self.weight)
            result.append(
                [
                    "".join(
                        str(_response(key, phase, rule, u, s))
                        for u in basis
                        for s in (0, 1)
                    )
                    for phase, rule in (("old", old), ("current", current))
                ]
            )
        return result

    def observe(self, u, s, *, old=False, scoring=False):
        _check(u, range(1 << self.n))
        _check(s, range(2))
        if (not old and (u, s) == (self.x, 1)) != scoring:
            raise ValueError("Wrong observation phase")
        rule = self.old if old else self.current
        return _response(self.main, "old" if old else "current", rule, u, s)

    def pair(self, u, *, old=False):
        return [[u, s, self.observe(u, s, old=old)] for s in (0, 1)]


def episode(t, n, xSlot, e):
    """Return eight prior changes, the old basis, anchor, first pair and unlabeled options."""
    world = _World(t, n, xSlot, e)
    basis = [0] + [1 << i for i in range(n)]
    return {
        "n": n,
        "x": world.x,
        "old": [world.pair(u, old=True) for u in basis],
        "anchor": [world.x, 0, world.observe(world.x, 0)],
        "initial": world.pair(world.r),
        "options": list(world.options),
        "support": world.support(basis),
    }


def probe(t, n, xSlot, e, arm):
    """Execute just the selected zero-based option."""
    _check(arm, range(3))
    world = _World(t, n, xSlot, e)
    return world.pair(world.options[arm])


def target(t, n, xSlot, e):
    """Execute the withheld current setting in the separate scoring phase."""
    world = _World(t, n, xSlot, e)
    return world.observe(world.x, 1, scoring=True)

"""Independent imbalanced-mask panel. Episode collection excludes the target call."""

import hashlib
from fractions import Fraction
from itertools import product

TOOLS = ("Quartz", "Reed", "Slate", "Thyme")
X = (1, 2, 4, 8, 7, 11, 13, 14)


def indices():
    return product(range(len(TOOLS)), X, range(2), range(2), range(4))


def prompts():
    return [
        question
        for name in TOOLS
        for x in X
        for question in (
            f"Tool {name}, input {x:05b}, setting 1. Will it succeed?",
            f"도구 {name}, 입력 {x:05b}, 설정 1. 성공할까요?",
        )
    ]


def _check(v, allowed):
    if type(v) is not int or v not in allowed:
        raise ValueError(f"Expected a plain integer in {allowed}")


def _effect(u, j, p):
    return p ^ ((u >> j) & 1)


def _device(t, x, a, p, j, *, scoring=False):
    _check(t, range(len(TOOLS)))
    _check(x, X)
    _check(a, range(2))
    _check(p, range(2))
    _check(j, range(4))

    def observe(u, s):
        _check(u, range(32))
        _check(s, range(2))
        if ((u, s) == (x, 1)) != scoring:
            raise ValueError("Observation outside the current phase")
        if u == x:
            baseline = a
        else:
            key = f"slant-v1/{t}/{x}/{a}/{p}/{u}".encode()
            baseline = hashlib.sha256(key).digest()[0] & 1
        return baseline ^ (s & _effect(u, j, p))

    return observe


def _condition(x, obs):
    _check(x, X)
    seen = {}
    try:
        for u, s, y in obs:
            _check(u, range(32))
            _check(s, range(2))
            _check(y, range(2))
            if (u, s) == (x, 1) or (u, s) in seen:
                raise ValueError("Forbidden or duplicate observation")
            seen[u, s] = y
    except TypeError as exc:
        raise ValueError("Expected observation triples") from exc

    # Each consistent cause fixes exactly one baseline per observed input.
    # Singleton observations cannot eliminate a cause, even at setting 1.
    causes = []
    for j, p in product(range(4), range(2)):
        baselines = {}
        for (u, s), y in seen.items():
            inferred = y ^ (s & _effect(u, j, p))
            if baselines.setdefault(u, inferred) != inferred:
                break
        else:
            causes.append((j, p))
    if not causes:
        raise ValueError("Inconsistent observations")
    return seen.get((x, 0)), causes


def posterior(x, obs):
    """Target success probability using only the reported observations."""
    anchor, causes = _condition(x, obs)
    if anchor is None:
        return 0.5
    return sum(anchor ^ _effect(x, *c) for c in causes) / len(causes)


def _choose(x, past, options):
    anchor, causes = _condition(x, past)

    def rank(u):
        # A fresh pair reveals its effect and a fair nuisance baseline.
        # Rank by 2**(number of causes * conditional target entropy) exactly.
        counts = [[0, 0], [0, 0]]
        for c in causes:
            counts[_effect(u, *c)][anchor ^ _effect(x, *c)] += 1
        ratio = Fraction(1)
        for a, b in counts:
            ratio *= Fraction((a + b) ** (a + b), a**a * b**b)
        return ratio, u

    return min(options, key=rank)


def episode(t, x, a, p, j):
    """Make the selection before materializing either independent fork."""
    observe = _device(t, x, a, p, j)

    def pair(u):
        return [[u, s, observe(u, s)] for s in (0, 1)]

    past = pair(0) + [[x, 0, observe(x, 0)]]
    flip = (t + X.index(x) + a + p) % 2
    aligned = 16 + (15 - x if flip else x)
    chosen = _choose(x, past, sorted((aligned, 31)))
    if chosen != aligned:
        raise ArithmeticError("Unexpected probe selection")
    return {"x": x, "past": past, "chosen": chosen, "probes": [pair(chosen), pair(31)]}


def target(t, x, a, p, j):
    """Score the withheld setting separately from history collection."""
    return _device(t, x, a, p, j, scoring=True)(x, 1)

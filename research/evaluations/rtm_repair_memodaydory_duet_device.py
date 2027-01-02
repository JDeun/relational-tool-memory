"""Local paired interventions. Only target() may request the held setting."""

import hashlib
from itertools import product

from rtm_repair_memodaydory_duet_posterior import choose

X = (3, 5, 6, 9, 10, 12)


def indices(split):
    """Enumerate the allowed tools. The reserved tools have no public path."""
    if type(split) is not str or split not in ("train", "validation"):
        raise ValueError("Expected train or validation")
    start = 0 if split == "train" else 8
    return product(range(start, start + 8), X, range(2), range(2), range(4))


def _check(v, limit):
    if type(v) is not int or v not in range(limit):
        raise ValueError(f"Expected a plain integer between 0 and {limit - 1}")


def _device(t, x, a, p, j, *, allow_target=False):
    _check(t, 16)
    _check(x, 16)
    if x not in X:
        raise ValueError("Expected balanced target")
    _check(a, 2)
    _check(p, 2)
    _check(j, 4)
    if type(allow_target) is not bool:
        raise ValueError("Expected Boolean target permission")

    def observe(u, s):
        _check(u, 32)
        _check(s, 2)
        if ((u, s) == (x, 1)) != allow_target:
            raise ValueError("Wrong observation phase")
        if u == x:
            g = a
        else:
            key = f"duet-v1/{t}/{x}/{a}/{p}/{u}".encode()
            g = hashlib.sha256(key).digest()[0] & 1
        return g ^ (s & (p ^ ((u >> j) & 1)))

    return observe


def episode(t, x, a, p, j):
    """Collect a common history, then three distinct two-call alternatives."""
    observe = _device(t, x, a, p, j)

    def pair(u):
        return [[u, s, observe(u, s)] for s in (0, 1)]

    past = pair(0) + [[x, 0, observe(x, 0)]]
    flip = (t + X.index(x) + a + p) % 2
    aligned = 16 + (15 - x if flip else x)
    orthogonal = 16 + next(m for m in X if m not in (x, 15 - x))
    # The selection sees only the common past. The independent forks are
    # materialized after selection and ordered by experimental role.
    chosen = choose(x, past, sorted((aligned, orthogonal, 31)))
    if chosen != aligned:
        raise ArithmeticError("Unexpected information-maximizing probe")
    probes = [pair(u) for u in (chosen, orthogonal, 31)]
    return {"x": x, "past": past, "probes": probes, "chosen": chosen}


def target(t, x, a, p, j):
    """Open the target setting separately after predictions are sealed."""
    return _device(t, x, a, p, j, allow_target=True)(x, 1)

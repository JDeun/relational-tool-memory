"""HARE. Robust value of an independent reset after a shared noisy reading."""

import json
from fractions import Fraction as Q

STRONG = Q(3, 4)
WEAK = Q(1, 4)
M = STRONG * WEAK
D = (STRONG - WEAK) / 4
FALL = Q(3, 4)
FIRST = Q(1, 16384)
RESET = Q(1, 1024)
STRONG_FRESH = 1 - WEAK**2
WEAK_FRESH = 1 - STRONG**2
LIMIT = WEAK_FRESH / STRONG_FRESH
POINTS = (Q(0), LIMIT, Q(31, 64), Q(1, 2), Q(33, 64), Q(3, 4), Q(1))


def first(x):
    return (1 + x * M) / 2


def joint(x, y, fresh, strong):
    # E[XY] is one on replay, b^2 on a fresh response.
    loss = STRONG_FRESH if strong else WEAK_FRESH
    return (1 + (x + y) * M + x * y * (1 - fresh * loss)) / 4


def least(u):
    if not 0 <= u <= 1:
        raise ValueError("freshness outside unit interval")
    # Make the two laws coincide if possible. Otherwise minimize separation.
    return max(LIMIT, u), Q(1)


def thresholds():
    # A reset is first attractive after the rare first sign. The entry
    # cost must be recovered once; it is sunk when adding the other branch.
    def cross(fee):
        return (WEAK_FRESH + 8 * fee / D) / STRONG_FRESH

    cuts = cross(FIRST + RESET * first(-1)), cross(RESET * first(1))
    if not LIMIT < cuts[0] < cuts[1] < 1:
        raise ValueError("different stopping order required")
    return cuts


def score(stage, p, q):
    if stage not in (0, 1, 2):
        raise ValueError("bad stage")
    value = FALL
    if not stage:
        return value
    value -= FIRST
    for x in (-1, 1)[:stage]:
        value += (
            D * (joint(x, -x, p, True) - joint(x, -x, q, False)) / 2 - first(x) * RESET
        )
    return value


def upper(p, q):
    gain = -FIRST
    for x in (-1, 1):
        reward = -RESET * first(x)
        for y in (-1, 1):
            reward += max(0, D * (joint(x, y, p, True) - joint(x, y, q, False)) / 2)
        gain += max(0, reward)
    return FALL + max(0, gain)


def report(u):
    p, q = least(u)
    stage = sum(u > threshold for threshold in thresholds())
    value = min(score(stage, s, w) for s in (u, 1) for w in (u, 1))
    if value != upper(p, q):
        raise ArithmeticError("open gap")
    return {
        "stage": stage,
        "value": value,
        "p_strong": p,
        "p_weak": q,
        "guarantees": [
            min(score(k, s, w) for s in (u, 1) for w in (u, 1)) for k in range(3)
        ],
    }


if __name__ == "__main__":
    out = {
        "limit": LIMIT,
        "thresholds": thresholds(),
        "plans": {str(u): report(u) for u in POINTS},
        "always_replay": {"positive": first(1), "negative": first(-1)},
    }
    print(json.dumps(out, default=str, sort_keys=True, separators=(",", ":")))

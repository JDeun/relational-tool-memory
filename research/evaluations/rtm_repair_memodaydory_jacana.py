"""JACANA. Compare a retrospective check with a forced-setting clone probe."""

import json
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product

S = (-1, 1)
ACTIONS = ("none", "prior", "clone")
COST = Q(1, 64)
P = Q(5, 8)
R = Q(3, 4)
PAIRS = tuple(product(S, repeat=2))


def reward(action):
    return COST if action != "none" else Q()


def choose(scores):
    return max(ACTIONS, key=lambda k: scores[k] - reward(k))


@lru_cache(None)
def probability(a, b, y, t, prev):
    # Conditional report likelihood given this outcome, old outcome and wiring.
    z = a if t * prev == 1 else b
    return (1 + y * z * R) / 4


def next_joint(p, a, b):
    # All observed pairs have mass 1/4, including those on the probe device.
    joint = {
        (t, old, y): p[t, old] * probability(a, b, y, t, old) * 2
        for t, old, y in product(S, repeat=3)
    }
    if sum(joint.values()) != 1:
        raise ArithmeticError("likelihood mismatch")
    return joint


def marginal(joint):
    return {(t, y): sum(joint[t, old, y] for old in S) for t, y in product(S, repeat=2)}


@lru_cache(None)
def raw_values(items):
    d = dict(items)
    none = max(sum(w for (_, _, y), w in d.items() if y == v) for v in S)
    check = sum(max(sum(d[t, x, v] for t in S) for v in S) for x in S)
    by = {(t, y): sum(d[t, x, y] for x in S) for t, y in product(S, repeat=2)}
    probe = Q()
    for a, b, verified in product(S, repeat=3):
        # Verify only the fresh clone's outcome. The target stays marginalized.
        probe += max(
            sum(by[t, y] * probability(a, b, verified, t, 1) / 2 for t in S) for y in S
        )
    return dict(zip(ACTIONS, (none, check, probe), strict=True))


def compact(k, reset, agreement, p=P, r=R):
    if agreement:
        return dict.fromkeys(ACTIONS, (1 + r) / 2)
    # E[old|wiring] = sign * r^(k+reset) * wiring^k.
    bias = abs(2 * p - 1)
    mag = r ** (k + int(reset))
    current = mag * (1 if k % 2 else bias)
    verify = max(current, bias)
    clone = mag * (1 if k % 2 else (bias + max(bias, r)) / 2)
    return {
        name: (1 + r * m) / 2
        for name, m in zip(ACTIONS, (current, verify, clone), strict=True)
    }


def all_rows(n):
    if n < 1:
        raise ValueError("positive horizon")
    ini = {
        (t, x): (P if t == 1 else 1 - P) * int(x == 1) for t, x in product(S, repeat=2)
    }

    def walk(d, k, reset, depth):
        for a, b in PAIRS:
            joint = next_joint(d, a, b)
            if depth == 1:
                yield k, reset, a == b, raw_values(tuple(joint.items()))
            elif a == b:
                yield from walk(marginal(joint), 0, True, depth - 1)
            else:
                yield from walk(marginal(joint), k + 1, reset, depth - 1)

    yield from walk(ini, 0, False, n)


def audit(n):
    counts = dict.fromkeys(ACTIONS, 0)
    total = dict.fromkeys((*ACTIONS, "adaptive"), Q())
    groups = {}
    for k, reset, agree, z in all_rows(n):
        if compact(k, reset, agree) != z:
            raise ArithmeticError("reduction mismatch")
        action = choose(z)
        counts[action] += 1
        for name in ACTIONS:
            total[name] += z[name]
        total["adaptive"] += z[action]
        label = "agree" if agree else f"{k}/reset={int(reset)}"
        item = groups.setdefault(
            label, {"n": 0, "action": action, "hits": {k: str(v) for k, v in z.items()}}
        )
        item["n"] += 1
    count = sum(counts.values())
    fees = {
        "none": 0,
        "prior": count,
        "clone": count,
        "adaptive": count - counts["none"],
    }
    return {
        "n": count,
        "choices": counts,
        "groups": groups,
        "rates": {k: str(v / count) for k, v in total.items()},
        "net": {k: str((v - fees[k] * COST) / count) for k, v in total.items()},
    }


if __name__ == "__main__":
    print(json.dumps(audit(6), sort_keys=True))

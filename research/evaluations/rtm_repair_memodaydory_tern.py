"""TERN. Exact minimum fixed-length messages for synthetic two-check decisions."""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from typing import NamedTuple

SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
ACTIONS = ("stop", "D", "V", "K")
D_KEYS = ("D-", "D+")
LABELS = ("--", "-+", "+-", "++")


class Policy(NamedTuple):
    history: tuple[int, ...]
    rt_positive: Fraction
    action: str
    answers: dict[str, str | None]


def likelihood(value, reference, correct):
    return correct if value == reference else 16 - correct


def policy(history, flips):
    """flips is the numerator of q in quarters. All rows use a common scale."""
    a, b, c, s, u, link = history
    rows = {key: [0] * 4 for key in ("stop", *D_KEYS, "V-", "V+", "K-", "K+")}
    positive = 0
    for i, (x, y) in enumerate(PAIRS):
        for r, t in product(SIGNS, repeat=2):
            rt = r * t
            weight = (
                (flips if t == -1 else 4 - flips)
                * likelihood(a, x * r, 13)
                * likelihood(b, y * r, 14)
                * likelihood(c, r, 11)
                * likelihood(s, t, 12)
                * likelihood(u, x * rt, 13)
            )
            rows["stop"][i] += 16 * weight
            if rt == 1:
                positive += 16 * weight
            for value, suffix in zip(SIGNS, "-+", strict=True):
                d = 16 * (value == u) if link else likelihood(value, x * rt, 15)
                rows["D" + suffix][i] += weight * d
                rows["V" + suffix][i] += weight * likelihood(value, y * rt, 12)
                rows["K" + suffix][i] += weight * likelihood(value, rt, 12)

    total = sum(rows["stop"])
    scores = {"stop": 64 * max(rows["stop"])}
    for action in ACTIONS[1:]:
        minus, plus = rows[action + "-"], rows[action + "+"]
        assert [m + p for m, p in zip(minus, plus, strict=True)] == rows["stop"]
        scores[action] = 64 * (max(minus) + max(plus)) - total
    # Both max and index retain the first tie in the registered order.
    best = max(ACTIONS, key=scores.__getitem__)
    answers = {
        key: LABELS[row.index(max(row))] if any(row) else None
        for key, row in rows.items()
    }
    return Policy(history, Fraction(positive, total), best, answers)


def d_states(pairs):
    """Minimum codewords within one group whose non-D outputs are identical.

    Distinct complete pairs require separate codewords. Cover matching one-sided
    requests with those first. Remaining labels on opposite sides can be paired
    arbitrarily, with each extra codeword covering at most one per side.
    """
    complete = {p for p in pairs if None not in p}
    missing = [
        {p[i] for p in pairs if p[i] is not None} - {p[i] for p in complete}
        for i in (0, 1)
    ]
    return max(1, len(complete) + max(map(len, missing)))


def minimum(policies, mode):
    groups = defaultdict(set)
    for p in policies:
        a = p.answers
        d = (a["D-"], a["D+"])
        if mode == "all":
            fixed = (a["stop"], a["V-"], a["V+"], a["K-"], a["K+"])
        elif mode == "stop":
            fixed, d = (a["stop"],), (None, None)
        elif mode == "optimal":
            if p.action == "D":
                fixed = ("D",)
            elif p.action == "stop":
                fixed, d = ("stop", a["stop"]), (None, None)
            else:
                fixed = (p.action, a[p.action + "-"], a[p.action + "+"])
                d = (None, None)
        else:
            raise ValueError(mode)
        groups[fixed].add(d)
    count = sum(d_states(pairs) for pairs in groups.values())
    return {"states": count, "bits": (count - 1).bit_length()}


def sign(p):
    return (p.rt_positive > Fraction(1, 2)) - (p.rt_positive < Fraction(1, 2))


def witness(policies):
    """Prefer the same stop answer, then equal RT probability and link."""
    candidates = []
    for left, right in combinations(policies, 2):
        if sign(left) != sign(right):
            continue
        for key, first in left.answers.items():
            second = right.answers[key]
            if key == "stop" or None in (first, second) or first == second:
                continue
            rank = (
                left.answers["stop"] != right.answers["stop"],
                left.rt_positive != right.rt_positive,
                left.history[-1] != right.history[-1],
                left.action == right.action,
            )
            candidates.append((rank, key, left, right))
    if not candidates:
        return None
    _, key, left, right = min(candidates, key=lambda item: item[0])
    return {
        "response": key,
        "cases": [
            {
                "history": dict(zip("ABCSUL", p.history, strict=True)),
                "p_RT_positive": str(p.rt_positive),
                "stop": p.answers["stop"],
                "optimal_action": p.action,
                "answer": p.answers[key],
            }
            for p in (left, right)
        ],
    }


def study(flips):
    policies = [
        policy(h, flips) for h in product(SIGNS, SIGNS, SIGNS, SIGNS, SIGNS, (0, 1))
    ]
    return {
        "histories": len(policies),
        **{mode: minimum(policies, mode) for mode in ("stop", "all", "optimal")},
        "witness": witness(policies),
    }


if __name__ == "__main__":
    results = {str(Fraction(q, 4)): study(q) for q in (1, 2, 3)}
    print(json.dumps({"study": "TERN", "by_q": results}, indent=2, sort_keys=True))

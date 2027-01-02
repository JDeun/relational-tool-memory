"""Paired intervention vs disjoint checks with identical budgets."""

import json
from fractions import Fraction as Q
from math import comb

import rtm_repair_memodaydory_jaybird as j


def probs(match):
    return j.predict((match / 2, (1 - match) / 2, (1 - match) / 2, match / 2))


def hits(p):
    return max(p, 1 - p)


def study():
    lo = probs(Q(1, 8))
    hi = probs(Q(7, 8))
    oracle = [(hits(a) + hits(b)) / 2 for a, b in zip(lo, hi, strict=True)]
    rows = []
    for n in range(17):
        score = [Q(0)] * len(lo)
        total = success = 0
        for k in range(n + 1):
            neg = Q(comb(n, k) * 7 ** (n - k), 2 * 8**n)
            pos = Q(comb(n, k) * 7**k, 2 * 8**n)
            total += neg + pos
            success += max(neg, pos)
            for t, (a, b) in enumerate(zip(lo, hi, strict=True)):
                target = neg * a + pos * b
                score[t] += max(target, neg + pos - target)
        assert total == 1
        gap = [a - b for a, b in zip(oracle, score, strict=True)]
        assert min(gap) >= 0
        rows.append(
            {
                "pairs": n,
                "cost": 2 * n,
                "accuracy": str(success),
                "avg": str(sum(gap) / len(gap)),
                "worst": str(max(gap)),
            }
        )
    return {
        "first": next(
            (t["pairs"] for t in rows if Q(t["accuracy"]) >= Q(19, 20)), None
        ),
        "disjoint": rows[0],
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

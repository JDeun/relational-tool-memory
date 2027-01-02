"""Out-of-family and quality misspecification risk at a fixed clarification cost."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_jacamartree as j


@cache
def risk(state, n, assumed, rate, row):
    k = j.plan(state, n, assumed, 1)[1]
    if k < 0:
        actions = j.stop(state, assumed)[1]
        errs = sum(a is not None and a != b for a, b in zip(actions, row, strict=True))
        return (errs * 8**n, actions.count(None) * 8**n, 0)
    children = [risk(j.move(state, k, b), n - 1, assumed, rate, row) for b in j.f.BITS]
    v = [
        sum(
            child[i] * (rate if bit == row[k] else 8 - rate)
            for bit, child in enumerate(children)
        )
        for i in range(3)
    ]
    v[2] += 8**n
    return tuple(v)


def evaluate(assumed, rate, truth, n):
    outcomes = [risk(j.ZERO, n, assumed, rate, r) for r in j.GROUPS[truth - 1]]
    error, skip, count = (
        Q(sum(v), len(outcomes) * 8**n) for v in zip(*outcomes, strict=True)
    )
    loss = error / 4 + skip / 16 + count / 64
    return {
        "truth": truth,
        "assumed": assumed,
        "rate": rate,
        "error": error / 4,
        "abstain": skip / 4,
        "checks": count,
        "loss": loss,
    }


def study(n=6):
    rows = [evaluate(a, p, t, n) for a in (0, 1, 3) for p in (7, 5) for t in (1, 2, 3)]
    for a in (0, 1, 3):
        target = [
            r["loss"]
            for r in rows
            if r["assumed"] == a and r["rate"] == 7 and a in (0, r["truth"])
        ]
        assert sum(target) / len(target) == j.solve(n, a, 1)[0]
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))

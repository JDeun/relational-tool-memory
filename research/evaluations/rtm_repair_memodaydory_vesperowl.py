"""Condition on the experiment performed when a prior report is revised."""

import json
from fractions import Fraction as Q
from itertools import product

SIG = (-1, 1)


def rows(report, act):
    for x, r, k in product(SIG, repeat=3):
        w = Q(2 + report * k, 16)
        yield x, r, x if k == act else r, w


def value(report, act):
    return [
        sum(
            max(
                sum(t[3] for t in rows(report, act) if t[2] == y and t[i] == guess)
                for guess in SIG
            )
            for y in SIG
        )
        for i in (0, 1)
    ]


def update(report, act):
    obs = [t for t in rows(report, act) if t[2] == 1]
    return [sum(t[3] for t in obs if t[i] > 0) / sum(t[3] for t in obs) for i in (0, 1)]


def study():
    return {
        "accuracy": [[value(h, a) for a in (1, -1)] for h in (1, -1)],
        "replay": [update(h, 1) for h in (1, -1, 0, -1)],
        "wrong": update(-1, -1),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))

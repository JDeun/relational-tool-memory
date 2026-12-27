"""Distinguish a true null from small and shrinking effects at finite sample size."""

import json
from fractions import Fraction as Q

from rtm_repair_memodaydory_tuftedowl import metric, signs


def trial(n, name, q):
    arms = signs(n, q, Q(0), (0, 20, n + 1))
    if name == "null":
        assert sum(arms[2]) <= Q(1, n + 1)
        assert arms[0][0] == arms[0][1]
    return {"n": n, "q": q, "name": name, "metrics": [metric(q, Q(0), x) for x in arms]}


def study():
    rows = []
    for m in (2, 4, 8, 16):
        laws = {
            "null": Q(1, 2),
            "weak": Q(9, 16),
            "strong": Q(7, 8),
            "local": Q(1, 2) + Q(1, 2 * m),
        }
        for name, v in laws.items():
            rows.append(trial(2 * m * m, name, v))
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))

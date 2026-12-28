"""A duplicated audit overstates confidence even when its decision is unchanged."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

ERR = Q(1, 10)


def mass(y, p):
    return p if y else 1 - p


def audit(r, copy=1):
    score = acc = Q(0)
    rows = []
    for report in product((0, 1), repeat=r):
        like = [
            prod((mass(a, ERR + (1 - 2 * ERR) * g) for a in report), start=Q(1))
            for g in range(2)
        ]
        belief = like[1] ** copy / sum(v**copy for v in like)
        prob = Q(1, 2) + belief * Q(2, 5)
        for g, v in enumerate(like):
            for y in (0, 1):
                weight = v * mass(y, Q(9, 10) if g else Q(1, 2)) / 2
                score += weight * (prob - y) ** 2
                acc += weight * int((prob > Q(1, 2)) == y)
        rows.append([report, str(belief), str(prob)])
    return {"brier": str(score), "accuracy": str(acc), "rows": rows}


def study():
    return {
        "before": audit(0),
        "single": audit(1),
        "duplicate": audit(1, 3),
        "independent": audit(3),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

"""A late selector is usable for prediction but never for an earlier action."""

import json
from fractions import Fraction as Q
from itertools import product


def prob(on, p):
    return p if on else 1 - p


def read(index, ledger):
    actual, answer = ledger
    return index, answer if index == actual and answer else -1


def solve(a, b, adaptive):
    total = Q(0)
    for r, u, v, early, arrived in product(range(2), repeat=5):
        values = (2 * u - 1, 2 * v - 1)
        action = r if adaptive and early else 0
        ledger = action, values[action] if arrived else 0
        w = prob(u, Q(1, 4)) * prob(v, Q(1, 4)) * prob(early, a) * prob(arrived, b) / 2
        total += w * (read(r, ledger)[1] == values[r])
    assert total == Q(3, 4) + b * (1 + a * adaptive) / 8
    return total


def study():
    rows = []
    for i, j in product(range(5), repeat=2):
        a, b = Q(i, 4), Q(j, 4)
        rows.append([a, b, solve(a, b, False), solve(a, b, True)])
    checks = 0
    for orig, seen in product(range(2), (-1, 0, 1)):
        ledger = orig, seen
        seq = [read(index, ledger) for index in (orig, 1 - orig, orig, 1 - orig)]
        assert seq[1] == seq[3] == (1 - orig, -1) and seq[0] == seq[2] == (
            orig,
            seen or -1,
        )
        checks += 3
    return {"checks": checks, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))

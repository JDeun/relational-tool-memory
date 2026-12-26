"""LYCHEE. Integer enumeration of one useful calibration experiment."""

import json
from fractions import Fraction
from functools import cache
from itertools import product
from math import prod

import rtm_repair_memodaydory_almond as a

GRID = (range(8, 16), (8, 10, 12, 14), (8, 10, 12, 14), (0, 1), (0, 1))
UNIT = 4 * 16**3 * 32 * 64


@cache
def front(rates):
    return tuple(
        (
            h[0],
            tuple(
                prod(
                    k if o == v else 16 - k
                    for k, o, v in zip(rates, h, (x, y, x * y), strict=True)
                )
                for x, y in a.PAIRS
            ),
        )
        for h in a.HIST
    )


@cache
def predictive(r, b, t, u, s):
    # t is a pair of integer masses on c=0 and c=1.
    return tuple(
        sum(w * a.response((r, b, c), (x, y, u * x, s)) for c, w in enumerate(t))
        for x, y in a.PAIRS
    )


@cache
def value(setting, t):
    *p, r, b = setting
    total = 32 * sum(t)
    result = 0
    for u, row in front(tuple(p)):
        best = total * 64 * max(row)
        for s in (1, -1):
            v = predictive(r, b, t, u, s)
            yes = max(x * y for x, y in zip(row, v, strict=True))
            no = max(x * (total - y) for x, y in zip(row, v, strict=True))
            best = max(best, 64 * (yes + no) - total * sum(row))
        result += best
    return result


def evaluate(setting):
    r, b = setting[-2:]

    def score(control):
        plus = tuple(a.response((r, b, c), control) for c in (0, 1))
        child = (plus, tuple(32 - x for x in plus))
        return sum(value(setting, t) for t in child), sum(
            Fraction(x * x + y * y, x + y) for x, y in child
        )

    outcomes = {z: score(z) for z in a.CONTROL}
    best = max(a.CONTROL, key=lambda z: outcomes[z][0])
    probe = max(a.CONTROL, key=lambda z: outcomes[z][1])
    passive = value(setting, (1, 1)) * 32
    oracle = 32 * (value(setting, (1, 0)) + value(setting, (0, 1)))
    if not passive <= outcomes[probe][0] <= outcomes[best][0] <= oracle:
        raise ArithmeticError("information ordering broken")
    return {
        "setting": setting,
        "best": best,
        "probe": probe,
        **{
            k: str(Fraction(v, 64 * UNIT))
            for k, v in {
                "passive": passive,
                "active": outcomes[best][0],
                "gini": outcomes[probe][0],
                "oracle": oracle,
            }.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps([evaluate(setting) for setting in product(*GRID)], sort_keys=True))

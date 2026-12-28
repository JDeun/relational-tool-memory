"""The old prediction, its risk and the value of one delayed recheck are distinct."""

import json
from fractions import Fraction as Q
from itertools import product

E = Q(1, 10)


def solve(rate, on_time, price):
    v = rate * (1 - E)
    u = (1 - rate) * E
    p = v / (v + u)
    baseline = max(p, 1 - p)
    agree, conflict = [(p * z, (1 - p) * (1 - z)) for z in (E, 1 - E)]
    after = max(agree) + max(conflict)
    value = (1 - on_time) * baseline + on_time * after - price - baseline
    assert (p > Q(1, 2)) == (rate > E)
    assert value == on_time * max(0, min(p, 1 - p) - E) - price
    return [
        rate,
        on_time,
        price,
        p,
        conflict[0] / sum(conflict),
        agree[0] / sum(agree),
        value,
        value > 0,
    ]


def study():
    return [
        solve(*args)
        for args in product(
            (Q(1, 100), Q(1, 20), E, Q(1, 5), Q(1, 2)),
            (Q(0), Q(1, 5), Q(1, 2), Q(1)),
            (Q(0), Q(1, 20), Q(1, 5)),
        )
    ]


if __name__ == "__main__":
    print(json.dumps(study(), default=str))

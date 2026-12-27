"""WOODHEN. Verified execution versus reports from a shared sign."""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import product

SIG = (-1, 1)


def law(rate, mode, restrict=False, view=0):
    pmf = defaultdict(F)
    for first, last, a, b in product(SIG, repeat=4):
        mass = F((2 + a) * (2 + b), 64)
        p = rate if not restrict or first != last else F(0)
        for issue, w in ((True, p), (False, 1 - p)):
            actual = first if issue and mode == "fail" else last
            executed = not (issue and mode in ("copy", "aware"))
            y = first * a
            z = actual * b
            if issue:
                if mode == "copy":
                    z = y
                elif mode == "aware":
                    z = actual * first * y
                else:
                    z = actual * a
            obs = (first, last, y, z) + (actual, executed)[:view]
            pmf[obs] += mass * w
    assert sum(pmf.values()) == 1
    return pmf


def tv(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()) / 2


def study():
    out = []
    for rate, restrict in product((F(1, 4), F(3, 4)), (False, True)):
        row = {"rate": str(rate), "different_only": restrict}
        for x, y in (("fail", "copy"), ("aware", "share")):
            values = [
                tv(law(rate, x, restrict, v), law(rate, y, restrict, v))
                for v in range(3)
            ]
            assert values[0] == 0
            assert values[1] == (rate / 2 if x == "fail" else 0)
            assert values[2] == (rate / 2 if restrict else rate)
            row[x] = list(map(str, values))
        out.append(row)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

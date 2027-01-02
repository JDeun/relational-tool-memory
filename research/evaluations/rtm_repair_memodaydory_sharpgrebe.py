"""Two observationally indistinguishable common-error mechanisms."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

SIG = (-1, 1)
RATES = ((Q(1, 8), Q(1, 4)), (Q(1, 4), Q(1, 8)))


def prob(v, e):
    return e if v == -1 else 1 - e


def states(world):
    pf, pr = RATES[world]
    for s, f, r in product(SIG, repeat=3):
        yield s, f, r, prob(f, pf) * prob(r, pr) / 2


def joint(world):
    out = defaultdict(lambda: [Q(0), Q(0)])
    for s, f, r, v in states(world):
        for es in product(SIG, repeat=4):
            w = v
            for e in es:
                w *= prob(e, Q(1, 8))
            key = (f * r, *(s * f * e for e in es))
            out[key][int(s == 1)] += w
    return dict(out)


def study():
    a, b = map(joint, range(2))
    assert all(sum(a[k]) == sum(b[k]) for k in a)
    answers = []
    agree = common = Q(0)
    correct = [Q(0), Q(0)]
    for k in sorted(a):
        m = sum(a[k])
        x, y = a[k][1] / m, b[k][1] / m
        if (2 * x - 1) * (2 * y - 1) > 0:
            agree += m
            for j, p in enumerate((x, y)):
                correct[j] += m * max(p, 1 - p)
        common += m * max((x + y) / 2, 1 - (x + y) / 2)
        answers.append([k, str(m), str(x), str(y)])
    return {
        "table": answers,
        "coverage": str(agree),
        "conditional": [str(v / agree) for v in correct],
        "common": str(common),
        "known": [str(sum(max(v) for v in law.values())) for law in (a, b)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

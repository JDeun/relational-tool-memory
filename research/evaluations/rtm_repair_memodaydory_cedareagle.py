"""Compare predictive mixtures with a single inferred population for probe routing."""

import json
from fractions import Fraction as Q
from math import comb, prod

import rtm_repair_memodaydory_thornkite as t


def best(p):
    return (int(t.hit(p, (1,)) > t.hit(p, (0,))),)


def trial(n):
    total = Q(0)
    acc = [Q(0)] * 6
    choices = Q(0)
    for a in range(n + 1):
        for b in range(n + 1 - a):
            counts = (a, b, n - a - b)
            z = [prod(v**i for i, v in zip(counts, p, strict=True)) for p in t.P]
            mass = sum(z) * comb(n, a) * comb(n - a, b) / 2
            total += mass
            p = tuple(
                sum(v * h for v, h in zip(z, r, strict=True)) / sum(z)
                for r in zip(*t.P, strict=True)
            )
            pick = t.P[z.index(max(z))]
            route = best(p)
            choices += mass * route[0]
            for i, acts in enumerate(((), (0,), (1,), route, (0, 1))):
                acc[i] += mass * t.hit(p, acts)
            acc[-1] += mass * t.hit(p, best(pick), pick)
    assert total == 1
    assert acc[4] >= acc[3] >= max(acc[:3] + acc[-1:])
    return {"hits": list(map(str, acc)), "second": str(choices)}


def study():
    return [trial(n) for n in range(13)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

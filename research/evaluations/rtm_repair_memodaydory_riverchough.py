"""One more read at an anchor or at the target family, before observing either answer."""

import json
from fractions import Fraction as Q
from itertools import product

STATE = list(product((0, 1), repeat=2))


def like(g, b):
    return Q(9 if g == b else 1, 10)


def event(z, a, v):
    return [p * like(k[a], v) for p, k in zip(z, STATE, strict=True)]


def utility(z, a):
    return sum(max(event(z, a, v)) for v in range(2))


def score(p):
    # State order is common direction, then local direction.
    prior = [(p if g else 1 - p) * Q(1 if g != x else 15, 16) for g, x in STATE]
    choices = []
    vals = [0] * 5
    for u, v in STATE:
        z = event(event(prior, 0, u), 1, v)
        anchor, local = (utility(z, a) for a in range(2))
        choices.append((anchor > local) - (anchor < local))
        stale = event(z, 1, v)
        scores = (max(z), anchor, local, max(anchor, local), z[stale.index(max(stale))])
        vals = [a + b for a, b in zip(vals, scores, strict=True)]
    return {"prior": str(p), "choices": choices, "hits": list(map(str, vals))}


def study():
    return [score(p) for p in (Q(0), Q(1, 20), Q(1, 5), Q(1, 2))]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

"""Enumerate all assignments of eight distinct cause masses."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import permutations

import rtm_repair_memodaydory_seaquail as s


def study():
    losses = Counter()
    worst = -1
    for w in permutations(s.WEIGHTS):
        p = s.counts(w)
        axes = s.choose(p)
        loss = min(s.gap(w, s.forecast(p, a)) for a in axes)
        losses[loss] += 1
        if loss > worst:
            worst = loss
            example = w
    return {
        "hist": dict(losses),
        "worst": str(Q(worst, s.S)),
        "example": example,
        "winners": [s.errors(example, a) for a in s.choose(s.counts(example))],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

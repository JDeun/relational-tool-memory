"""An archived audit and a new execution can support different incident hypotheses."""

import json
from fractions import Fraction as Q

CAUSE = ((0, 0), (1, 0), (1, 1))
P = tuple(tuple(Q(x, 5) for x in z) for z in ((2, 2, 1), (1, 2, 2)))


def kernel(j, a, y):
    p = Q(4, 5) if CAUSE[j][a] else Q(1, 20)
    return p if y else 1 - p


def outcomes(prior, actions):
    def branches(p, seen, k):
        if k == len(actions):
            yield p
            return
        a = actions[k]
        if a in seen:
            assert a == 0
            yield from branches(p, seen, k + 1)
            return
        for v in (0, 1):
            yield from branches(
                tuple(x * kernel(i, a, v) for i, x in enumerate(p)), seen | {a}, k + 1
            )

    return tuple(branches(prior, set(), 0))


def hit(p, actions, use=None):
    truth = outcomes(p, actions)
    belief = truth if use is None else outcomes(use, actions)
    return sum(a[b.index(max(b))] for a, b in zip(truth, belief, strict=True))


def audit(p):
    return [str(hit(p, acts)) for acts in ((), (0,), (1,), (0, 1), (0, 0))]


def study():
    return [audit(p) for p in P]


if __name__ == "__main__":
    print(json.dumps(study()))

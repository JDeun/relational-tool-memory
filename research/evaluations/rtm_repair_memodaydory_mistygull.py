"""Exact finite-horizon audit policy and false correction under a cloned report."""

import json
from fractions import Fraction as Q
from functools import cache

from rtm_repair_memodaydory_orchidtern import branches


def risks(w):
    return 9 * (sum(w) - max(w[1:])), sum(w[1:]), Q(sum(w), 4)


def decision(w):
    return min(range(3), key=risks(w).__getitem__)


@cache
def best(w, k, noise):
    # Weighted terminal loss and masses of false edits, true edits and abstentions.
    if not sum(w):
        return (0, 0, 0, 0)
    a = decision(w)
    value = (
        risks(w)[a],
        int(a == 0) * (sum(w) - max(w[1:])),
        int(a == 0) * max(w[1:]),
        int(a == 2) * sum(w),
    )
    if not k:
        return value
    for i in range(1, len(w)):
        if not w[i] or (i > 1 and w[i] == w[i - 1]):
            continue
        pair = [
            best((v[0], *sorted(v[1:])), k - 1, noise) for v in branches(w, i, noise)
        ]
        candidate = tuple(Q(x + y, noise[1]) for x, y in zip(*pair, strict=True))
        if candidate[0] < value[0]:
            value = candidate
    return value


def copy_bias(w, k):
    actual = false = Q(0)
    for yes, v in enumerate(branches(w, 1, (1, 10))):
        fake = v
        for _ in range(k - 1):
            fake = list(branches(fake, 1, (1, 10)))[yes]
        pick = decision(fake)
        j = max(range(1, len(w)), key=fake.__getitem__)
        if pick == 0:
            false += sum(v) - v[j]
        actual += [9 * (sum(v) - v[j]), sum(v[1:]), Q(sum(v), 4)][pick]
    return [str(Q(a, 10 * sum(w))) for a in (actual, false)]


def study():
    def stats(w):
        def series(e):
            return [[str(Q(v, sum(w))) for v in best(w, k, e)] for k in range(7)]

        return {
            "perfect": series((0, 1)),
            "noisy": series((1, 10)),
            "same_record": str(Q(min(risks(w)), sum(w))),
            "repeated": [copy_bias(w, k) for k in range(1, 7)],
        }

    return [stats((t,) + (1,) * 8) for t in (8, 1)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

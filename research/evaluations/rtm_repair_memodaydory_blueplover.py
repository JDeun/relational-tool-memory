"""Tap signatures and a complete-distribution counterexample for mixed taps."""

import json
from collections import defaultdict
from itertools import product

from rtm_repair_memodaydory_sharpgrebe import SIG, Q, prob, states


def distribution(world, mix, delta):
    out = defaultdict(Q)
    for s, f, r, w in states(world):
        for u, d, es in product(SIG, SIG, product(SIG, repeat=4)):
            signal = sum(j * k for j, k in zip((s * f, f, 1, 0), mix, strict=True))
            p = w * (1 + delta * u * d * signal) / 4
            for e in es:
                p *= prob(e, Q(1, 8))
            out[u * d, f * r, *(s * f * e for e in es)] += p
    return dict(out)


def pure(k):
    return tuple(int(j == k) for j in range(4))


def moments(p):
    return tuple(
        sum(v * k[0] * (k[j] if j else 1) for k, v in p.items()) for j in range(3)
    )


def study():
    rows = []
    for world in range(2):
        sig = []
        for k in range(4):
            a = moments(distribution(world, pure(k), Q(1)))
            assert moments(distribution(world, pure(k), Q(3, 8))) == tuple(
                x * Q(3, 8) for x in a
            )
            sig.append(list(map(str, a)))
        rows.append(sig)
    for k in (0, 2, 3):
        assert distribution(0, pure(k), Q(1)) == distribution(1, pure(k), Q(1))
    assert distribution(0, pure(1), Q(0)) == distribution(1, pure(1), Q(0))
    ref = distribution(0, pure(1), Q(1))
    hidden = distribution(1, (0, Q(7, 17), Q(10, 17), 0), Q(17, 18))
    assert ref == hidden
    return {"unit": rows, "mixed_match": len(ref), "mass": str(sum(ref.values()))}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

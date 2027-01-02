"""Unbiased single and joint scores with one fresh four-probe audit."""

import json
from fractions import Fraction as Q
from math import prod

from rtm_repair_memodaydory_lilacpuffin import WORLD, encode

RATES = (Q(1, 8), Q(1, 4))


def weight(pred, out, e):
    return prod(
        (Q(int(a == b)) - e) / (1 - 2 * e)
        for a, b in zip(encode(pred), out, strict=True)
    )


def density(h, out, e):
    return prod((1 - e if a == b else e) for a, b in zip(encode(h), out, strict=True))


def scores(pred, out, e):
    joint = weight(pred, out, e)
    single = (
        sum(
            weight(w, out, e) * sum(a == b for a, b in zip(w, pred, strict=True))
            for w in WORLD
        )
        / 4
    )
    return single, joint


def expect(pairs):
    return sum(x * y for x, y in pairs)


def check(e):
    peak = [Q(0), Q(0)]
    lo = [Q(1)] * 2
    hi = [Q(0)] * 2
    miss = drift = Q(0)
    for pred in WORLD:
        lookup = [scores(pred, u, e) for u in WORLD]
        for h in WORLD:
            prob = [density(h, u, e) for u in WORLD]
            target = (
                Q(sum(a == b for a, b in zip(h, pred, strict=True)), 4),
                int(h == pred),
            )
            for j in range(2):
                values = [a[j] for a in lookup]
                assert expect(zip(values, prob, strict=True)) == target[j]
                peak[j] = max(
                    peak[j],
                    sum(
                        p * (v - target[j]) ** 2
                        for p, v in zip(prob, values, strict=True)
                    ),
                )
                lo[j] = min(lo[j], min(values))
                hi[j] = max(hi[j], max(values))
            wrong = sum(
                lookup[i][1] * density(h, u, e / 2) for i, u in enumerate(WORLD)
            )
            drift = max(drift, abs(wrong - target[1]))
            # The same flip in all four coordinates maintains the marginal e.
            copy = (1 - e) * weight(pred, encode(h), e) + e * weight(
                pred, tuple(1 - v for v in encode(h)), e
            )
            miss = max(miss, abs(copy - target[1]))
    return {
        "variance": list(map(str, peak)),
        "minimum": list(map(str, lo)),
        "maximum": list(map(str, hi)),
        "shared_bias": str(miss),
        "half_rate_bias": str(drift),
        "checked": 2 * 16 * 16,
    }


if __name__ == "__main__":
    print(json.dumps({str(e): check(e) for e in RATES}, sort_keys=True))

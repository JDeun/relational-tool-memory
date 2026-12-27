"""HONKER. Exact value of selecting one action after merging relation hypotheses."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod


def mass(z, p, d, asymmetric=False):
    def channel(u):
        if u == 0:
            return p
        return (1 - p) * u / 28 if asymmetric else (1 - p) / 7

    return tuple(
        (1 - d) * prod(channel(v ^ r) for v in z)
        + d * (len(set(z)) == 1) * channel(z[0] ^ r)
        for r in range(8)
    )


def pair(a, b):
    return a + b, a - b


def merged(pairs):
    # Eight times the expected correlation, not normalized by total evidence.
    wide = [4 * m for m, _ in pairs]
    focus = [3 * (m + q * s) for m, s in pairs for q in (1, -1)]
    return wide + focus


def direct(w):
    return [
        sum(
            v * (4 * (r // 2 == i) if i < 4 else 6 * (r == i - 4))
            for r, v in enumerate(w)
        )
        for i in range(12)
    ]


def best(scores, options):
    return max(options, key=lambda i: (scores[i], -i))


def record(p, d):
    expected = defaultdict(Q)
    wide = Q(0)
    total = Q(0)
    changed = 0
    for z in product(range(8), repeat=3):
        w = mass(z, p, d)
        weight = sum(w) / 8
        total += weight
        pairs = [pair(a, b) for a, b in zip(w[::2], w[1::2], strict=True)]
        scores = merged(pairs)
        assert scores == direct(w)
        all_actions = range(12)
        chosen = best(scores, all_actions)
        i = best(w, range(8))
        coarsened = merged([(m, 0) for m, _ in pairs])
        arms = {
            "merged": chosen,
            "wide": best(scores, range(4)),
            "focus": best(scores, range(4, 12)),
            "first": best(scores, [i // 2, 4 + i]),
            "sum_only": best(coarsened, all_actions),
            "direct": best(direct(w), all_actions),
        }
        wide += weight * (chosen < 4)
        changed += int(chosen != arms["first"])
        for k, a in arms.items():
            expected[k] += weight / 2 + scores[a] / 128
    assert total == 1
    return {"accuracy": dict(expected), "wide_rate": wide, "first_changes": changed}


def study():
    return {
        str(p): {str(d): record(p, d) for d in (Q(0), Q(1, 4), Q(3, 4))}
        for p in (Q(1, 8), Q(3, 16), Q(3, 8), Q(5, 8))
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))

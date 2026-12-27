"""NATTERER. Enumerate report triples and compare value-aware measurement policies."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_honker as h
import rtm_repair_memodaydory_marshbird as m


def choose(z, opts):
    high = max(z[i] for i in opts)
    return next(i for i in opts if z[i] >= high - 1e-12)


def study():
    result = []
    for p in (Q(3, 16), Q(3, 8), Q(5, 8)):
        prior = []
        for z in product(range(8), repeat=3):
            weights = h.mass(z, p, Q(1, 4))
            prior.append(
                (tuple(v / sum(weights) for v in weights), float(sum(weights) / 8))
            )
        for a, b in m.AXES:
            stats = defaultdict(float)
            changes = count = 0
            for w, prob in prior:
                pairs = [h.pair(x, y) for x, y in zip(w[::2], w[1::2], strict=True)]
                wide = [
                    0.5
                    * float(total)
                    * (2 * m.accuracy(a, b, float(abs(diff) / total)) - 1)
                    for total, diff in pairs
                ]
                focused = [0.75 * float(s) * (2 * m.cdf(m.hypot(a, b)) - 1) for s in w]
                scores = wide + focused
                old = h.best(h.direct(w), range(12))
                best = choose(scores, range(12))
                changes += int(best != old)
                count += int(best < 4)
                for k, i in (
                    ("optimal", best),
                    ("previous", old),
                    ("wide", choose(scores, range(4))),
                    ("focus", choose(scores, range(4, 12))),
                ):
                    stats[k] += prob * (1 + scores[i]) / 2
                stats["wide_rate"] += prob * (best < 4)
            result.append(
                {
                    "a": a,
                    "b": b,
                    "p": str(p),
                    "wide": count,
                    "changed": changes,
                    "rates": dict(stats),
                }
            )
    return result


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

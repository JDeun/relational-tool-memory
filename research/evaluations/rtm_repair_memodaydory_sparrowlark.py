"""Exact risks under transfer, reversal and abstention."""

import json
from collections import Counter
from fractions import Fraction as Q
from math import comb

SIGNS = (1, -1, 0)


def weights(c, n, prior):
    return tuple(
        v * (2 + s) ** c * (2 - s) ** (n - c) for v, s in zip(prior, SIGNS, strict=True)
    )


def score(w):
    return Q(1, 2) + Q(w[0] - w[1], 4 * sum(w))


def repair(prior, seq):
    phase = []
    history = list(seq)
    for t in (0, 1, 0, 1):
        history[0] = seq[0] ^ t
        w = weights(sum(history), len(history), prior)
        old = prior
        for bit in history:
            old = tuple(
                v * (2 + (2 * bit - 1) * s) for v, s in zip(old, SIGNS, strict=True)
            )
        assert old == w
        phase.append((w, score(w), score(w) >= Q(1, 2)))
    assert phase[:2] == phase[2:]
    return [[w, str(p), int(y)] for w, p, y in phase]


def risks(prior, n):
    states = []
    for s in SIGNS:
        p = Q(2 + s, 4)
        record = {}
        for mode in ("posterior", "majority", "share", "oracle"):
            stats = Counter()
            for c in range(n + 1):
                freq = comb(n, c) * p**c * (1 - p) ** (n - c)
                pred = {
                    "posterior": score(weights(c, n, prior)),
                    "majority": Q(c, n) if n else Q(1, 2),
                    "share": Q(3, 4),
                    "oracle": p,
                }[mode]
                hit = p if pred >= Q(1, 2) else 1 - p
                answer = min(pred, 1 - pred) <= Q(1, 3)
                for k, v in {
                    "hit": hit,
                    "coverage": int(answer),
                    "loss": 1 - hit if answer else Q(1, 3),
                    "brier": p * (1 - pred) ** 2 + (1 - p) * pred**2,
                }.items():
                    stats[k] += freq * v
            record[mode] = {k: str(v) for k, v in stats.items()}
        states.append(record)
    return states


if __name__ == "__main__":
    print(
        json.dumps(
            [
                {
                    "prior": prior,
                    "edit": repair(prior, [1, 1, 0]),
                    "rows": [risks(prior, n) for n in range(13)],
                }
                for prior in ((6, 1, 1), (1, 1, 1))
            ],
            sort_keys=True,
        )
    )

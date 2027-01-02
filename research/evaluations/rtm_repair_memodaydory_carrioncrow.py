"""Old pairs, latent reversal, and the value of an independent new check."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_hoodedcrow as h


def change(x, y, s):
    return (1 - s) * x + s * y, (1 - s) * y + s * x


def run(s):
    rows = list(h.worlds(Q(5, 8)))
    trust = ignore = adapt = new = 0
    for x, y in h.evidence(3):
        i, j = change(x, y, s)
        for a, b, _ in rows:
            pos = i * a + j * b
            neg = i + j - pos
            trust += pos if x * a + y * b > (x + y) / 2 else neg
            ignore += pos if a + b > 1 else neg
            adapt += max(pos, neg)
            for u, v in h.evidence(1):
                new += 2 * max(i * u * a + j * v * b, i * u * (1 - a) + j * v * (1 - b))
    n = len(rows)
    assert new >= adapt >= max(ignore, trust)
    return {
        "trust": str(trust / n),
        "ignore": str(ignore / n),
        "shift": str(adapt / n),
        "fresh": str(new / n),
        "net": str(64 * (new - adapt) / n - 1),
    }


if __name__ == "__main__":
    print(json.dumps({str(Q(i, 4)): run(Q(i, 4)) for i in range(5)}, sort_keys=True))

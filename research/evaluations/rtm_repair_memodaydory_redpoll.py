"""REDPOLL. Evaluate the full decision space for two order-dependent sensors."""

import json
from fractions import Fraction as F
from itertools import product


def law(preferred, a, b, truth, reliable=F(7, 8), weak=F(5, 8)):
    left, right = (reliable, weak) if preferred == 0 else (weak, reliable)
    return (left if a == truth else 1 - left) * (right if b == truth else 1 - right) / 4


def classes(bits):
    # An arbitrary two-row threshold table has additive logits iff the positive
    # columns are nested: choose one common column score below, between, or
    # above the two row thresholds. No XOR minor is allowed.
    if len(bits) != 8:
        raise ValueError("two by four")
    a, b = ({i for i, x in enumerate(row) if x} for row in (bits[:4], bits[4:]))
    return {"ignore": a == b, "add": a <= b or b <= a, "joint": True}


def enumerate_rules(reliable=F(7, 8), weak=F(5, 8)):
    pairs = list(product(range(2), repeat=2))
    mass = [
        [law(c, a, b, y, reliable, weak) for y in range(2)]
        for c in range(2)
        for a, b in pairs
    ]
    if sum(map(sum, mass)) != 1:
        raise ArithmeticError("bad mass")
    counts = {k: 0 for k in classes([0] * 8)}
    best = {k: F() for k in counts}
    for rule in product(range(2), repeat=8):
        score = sum(x[r] for x, r in zip(mass, rule, strict=True))
        for name, ok in classes(rule).items():
            if ok:
                counts[name] += 1
                best[name] = max(best[name], score)
    conflict = sum(
        sum(x)
        for x, (_, a, b) in zip(mass, product(range(2), repeat=3), strict=True)
        if a != b
    )
    return {
        "counts": counts,
        "best": {k: str(v) for k, v in best.items()},
        "disagree": str(conflict),
        "prefer_given_disagreement": str(reliable * (1 - weak) / conflict)
        if conflict
        else None,
        "outcome_mass": [list(map(str, x)) for x in mass],
    }


if __name__ == "__main__":
    print(json.dumps(enumerate_rules(), sort_keys=True))

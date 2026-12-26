"""ALDER. Source identifiability from simultaneous readouts and fresh probes.

At fixed F=f, the change (X,Y) -> (fX,fY) maps R=-1 to R=+1
without changing the noiseless A,B,C or P. It preserves the independent
fair prior on X,Y. Applying the same independent noise to both sides
proves equality of these observed laws for every distribution of F.

If F=1 almost surely, the substitution is the identity, so all observations
except K still agree in law. Otherwise E[AU | R=-1] = (15/32) E[F]
differs from E[AU | R=+1] = 15/32; the analogous BV contrast is reversed.
K has conditional mean (7/8)R regardless of F. A difference of moments
implies positive total variation, and adding observations cannot reduce it.
These arguments cover all fixed probe subsets; distinguishability does
not imply perfect identification. With the fair prior on R, the maximum
classification accuracy is the sum of the larger masses per cell divided
by two, equal to (1+TV)/2. This objective is separate from predicting X,Y.
"""

import json
from fractions import Fraction as F
from itertools import combinations, product
from math import prod

SIGNS = (-1, 1)
PROBES = "UVPK"
ACCURACY = dict(
    zip(
        "ABCUVPK",
        (F(7, 8), F(7, 8), F(15, 16), F(13, 16), F(13, 16), F(7, 8), F(15, 16)),
        strict=True,
    )
)


def distribution(source, positive, probes):
    """P(ABC, requested probe signs | R=source), integrating X,Y,F."""
    if source not in SIGNS or not 0 <= positive <= 1 or len(probes) > 2:
        raise ValueError("invalid source, F probability or probe count")
    if not set(probes) <= set(PROBES) or len(set(probes)) != len(probes):
        raise ValueError("unknown or repeated probe")
    channels = "ABC" + probes
    noise = [
        (
            e,
            prod(
                ACCURACY[c] if s == 1 else 1 - ACCURACY[c]
                for c, s in zip(channels, e, strict=True)
            ),
        )
        for e in product(SIGNS, repeat=len(channels))
    ]
    law = dict.fromkeys((e for e, _ in noise), F(0))
    for x, y, f in product(SIGNS, repeat=3):
        mass = F(1, 4) * (positive if f == 1 else 1 - positive)
        a, b = (x * f, y) if source == -1 else (x, y * f)
        values = {
            "A": a,
            "B": b,
            "C": x * y * f,
            "U": x,
            "V": y,
            "P": x * y,
            "K": source,
        }
        for err, p in noise:
            outcome = tuple(values[c] * e for c, e in zip(channels, err, strict=True))
            law[outcome] += mass * p
    if sum(law.values()) != 1:
        raise ArithmeticError("lost response probability")
    return law


def compare(positive, probes):
    left, right = (distribution(r, positive, probes) for r in SIGNS)
    tv = sum(abs(left[k] - right[k]) for k in left) / 2
    hit = sum(max(left[k], right[k]) for k in left) / 2
    identifiable = "K" in probes or (positive < 1 and bool(set(probes) & {"U", "V"}))
    if (tv > 0) != identifiable or 2 * hit != 1 + tv:
        raise ArithmeticError("source identifiability or optimal accuracy mismatch")
    return {
        "tv": tv,
        "bayes": hit,
        "minus": list(left.values()),
        "plus": [right[k] for k in left],
    }


def audit():
    plans = ["".join(p) for n in range(3) for p in combinations(PROBES, n)]
    return {
        "order": "ABC followed by probe letters; lexicographic signs with -1 first",
        "laws": {
            str(p): {plan or "none": compare(p, plan) for plan in plans}
            for p in (F(1, 4), F(1, 2), F(1))
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, default=str))

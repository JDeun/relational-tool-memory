"""ACTINIUM. Decision signatures for the four marginal predictions.

Let x be the common X sign or zero on disagreement. Write u=4x/5,
v=3y/4, t=3j/4. In coordinates A=S0 W and B=S1 W the likelihood times
the prior is proportional to
  (1+u A)(1+v B D)(1+3 H A B/4)(1+t W).
Summing the four H,D cells gives common normalizer 1+3uvk/4 >= 11/20.
Taking moments, the signs of S0, S1, S0 S1 and W are consequently those of
  j(4x/5+9yk/16), jy(d+4xyh/5), h+4xyd/5, j.
When x is nonzero, 4/5 > 9/16 bounds the k term uniformly. Otherwise
the first sign depends on jyk. In the middle two tests only opposite
signs require comparing magnitudes. The thresholds in |d|/|h| are
4/5 and 5/4. Zero is resolved as positive only after all sign factors.
These arguments hold for every distribution, including mass on one cell.

For a prescribed set of possible future reports, a vector of decisions
is a sufficient state. Distinct vectors require distinct states because
some allowed report separates them. The counts below thus give exact
finite-grid minima for these decisions, not for retaining calibrated
probabilities or supporting later observations and corrections.
"""

import json
from functools import lru_cache
from itertools import product

SIGNS = (-1, 1)
WORLDS = tuple(product(SIGNS, repeat=2))
CASES = tuple(product((-1, 0, 1), SIGNS, SIGNS))


def grid(total):
    for a in range(total + 1):
        for b in range(total - a + 1):
            for c in range(total - a - b + 1):
                yield a, b, c, total - a - b - c


def moments(mass):
    """Signed counts. All three share the same strictly positive denominator."""
    a, b, c, d = mass
    return c + d - a - b, b + d - a - c, a + d - b - c


def sign(z):
    return 1 if z >= 0 else -1


def compare(left, right):
    """Sign of 5 left + 4 right, keeping an exact zero until the final decision."""
    if not left or not right or left * right > 0:
        return (left + right > 0) - (left + right < 0)
    a, b = 5 * abs(left), 4 * abs(right)
    return sign(left) * ((a > b) - (a < b))


def decode(h, d, k, x, y, j):
    return (
        sign(j * x if x else j * y * k),
        sign(j * y * compare(d, x * y * h)),
        sign(compare(h, x * y * d)),
        j,
    )


@lru_cache(None)
def evidence(h, d, x, y, j):
    """Unnormalized signed truth counts for one H,D cell, without any moments."""
    contrasts = [0] * 4
    for a, b, w in product(SIGNS, repeat=3):
        # Here a,b are the actual S0,S1. On split X both orders have weight 3.
        votes = (2 + x * a * w) ** 2 if x else 6
        weight = votes * (4 + 3 * h * a * b) * (4 + 3 * y * b * w * d) * (4 + 3 * j * w)
        for index, value in enumerate((a, b, a * b, w)):
            contrasts[index] += weight * value
    return tuple(contrasts)


def direct(mass, case):
    columns = zip(*(evidence(h, d, *case) for h, d in WORLDS), strict=True)
    return tuple(sum(n * v for n, v in zip(mass, col, strict=True)) for col in columns)


def minimum(signatures):
    count = len(signatures)
    return {"states": count, "bits": (count - 1).bit_length()}


def run():
    categories = {
        "all": (-1, 0, 1),
        "aligned": (-1, 1),
        "split": (0,),
        "minus": (-1,),
        "plus": (1,),
    }
    signatures = {name: set() for name in categories}
    grouped = {}
    counts = {
        name: {"rows": 0, "ties": [0] * 4, "inconsistent": 0}
        for name in ("split", "aligned")
    }
    checked = 0
    for mass in grid(20):
        h, d, k = moments(mass)
        row = []
        for case in CASES:
            reference = direct(mass, case)
            answer = decode(h, d, k, *case)
            if answer != tuple(map(sign, reference)):
                raise ArithmeticError((mass, case, answer, reference))
            row.append(answer)
            group = counts["aligned" if case[0] else "split"]
            group["rows"] += 1
            group["inconsistent"] += int(answer[0] * answer[1] != answer[2])
            for index, signal in enumerate(reference):
                group["ties"][index] += int(signal == 0)
        for name, allowed in categories.items():
            signatures[name].add(
                tuple(v for c, v in zip(CASES, row, strict=True) if c[0] in allowed)
            )
        grouped.setdefault((h, d), {})[k] = (mass, tuple(row))
        checked += 1
    changed = {name: 0 for name in categories}
    witness = None
    for (h, d), alternatives in grouped.items():
        low, high = min(alternatives), max(alternatives)
        left, a = alternatives[low]
        right, b = alternatives[high]
        diff = [i for i in range(len(CASES)) if a[i] != b[i]]
        for name, allowed in categories.items():
            changed[name] += int(any(CASES[i][0] in allowed for i in diff))
        if diff and low < 0 < high and h == d == 0:
            i = diff[0]
            witness = {
                "case": CASES[i],
                "mass": [left, right],
                "answers": [a[i], b[i]],
                "h": h,
                "d": d,
                "k": [low, high],
            }
    return {
        "total": 20,
        "distributions": checked,
        "verified": checked * len(CASES),
        "counts": counts,
        "minimum": {name: minimum(values) for name, values in signatures.items()},
        "fixed_hd": {"groups": len(grouped), "changing": changed, "witness": witness},
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))

"""RAZORFISH. Distinguishing a shared source from asymmetric error rates.

Let A=1-2u, B=1-2v and D=1-2delta. Then 1-2P(X)=ABD, while
1-2P(Y)=A^2 and 1-2P(Z)=B^2. For error rates below 1/2 the positive
roots recover both reliabilities. Without Z, Y fixes u but X fixes only
BD. A null setting (u,v0,0) mimics (u,v,delta) exactly when
v0=v+delta*(1-2v). The null cannot mimic delta>=1/2 on this domain.
At delta=1/2, X alone identifies delta, but does not identify the errors.
A sensor at 1/2 would destroy the inversion for delta.

Each aggregate uses two fresh reports. Conditional on the wiring, Y and Z
depend only on their own independent errors and their laws do not depend
on the wiring. They remain independent of X and each other after mixing
over the wiring at fixed u,v. Equal X,Y rates therefore give equal laws
for these two aggregate bits and for any iid stream of such aggregates.
This does not identify any joint law of the raw reports or extend to hidden
mixtures of sensor error rates. Exact identification at population rates
does not guarantee high power with few tools.
"""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, isqrt, prod

BITS = (0, 1)
XYZ = tuple(product(BITS, repeat=3))
XY = tuple(product(BITS, repeat=2))


def rates(u, v, delta):
    base = u + v - 2 * u * v
    return base + delta * (1 - 2 * base), 2 * u * (1 - u), 2 * v * (1 - v)


def root(x):
    if x <= 0:
        raise ValueError("strictly positive reliability required")
    value = Q(isqrt(x.numerator), isqrt(x.denominator))
    if value * value != x:
        raise ValueError("not a rational square")
    return value


def invert(x, y, z):
    a, b = root(1 - 2 * y), root(1 - 2 * z)
    return (1 - a) / 2, (1 - b) / 2, (1 - (1 - 2 * x) / (a * b)) / 2


@cache
def conditional(u, v, shared):
    """Independently enumerate six distinct noisy reports on one wiring."""
    laws = []
    for r in BITS:
        t = r if shared else 1 - r
        result = dict.fromkeys(XYZ, Q())
        for errors in product(BITS, repeat=6):
            i, j, k, l, m, n = errors
            p = prod(
                rate if e else 1 - rate
                for e, rate in zip(errors, (u, v, u, u, v, v), strict=True)
            )
            x = int((r ^ i) == (t ^ j))
            y = int((r ^ k) != (r ^ l))
            z = int((t ^ m) != (t ^ n))
            result[x, y, z] += p
        laws.append(result)
    if laws[0] != laws[1] or sum(laws[0].values()) != 1:
        raise ArithmeticError("source-label symmetry")
    return tuple(laws[0][bits] for bits in XYZ)


def joint(u, v, delta):
    null = conditional(u, v, False)
    same = conditional(u, v, True)
    return tuple((1 - delta) * p + delta * q for p, q in zip(null, same, strict=True))


def marginal(law, width):
    out = defaultdict(Q)
    for bits, mass in zip(XYZ, law, strict=True):
        out[bits[:width]] += mass
    return tuple(out[key] for key in product(BITS, repeat=width))


def variation(left, right):
    return sum(abs(x - y) for x, y in zip(left, right, strict=True)) / 2


def witness(groups):
    if not groups:
        return None

    def gap(group):
        ds = [x[2] for x in group]
        return max(ds) - min(ds)

    group = max(groups, key=gap)
    low = min(group, key=lambda x: x[2])
    high = max(group, key=lambda x: x[2])
    return {
        "low": low,
        "high": high,
        "rates": [rates(*low), rates(*high)],
        "delta_gap": gap(group),
    }


def summarize(buckets):
    mixed = []
    nulls = []
    pairs = null_pairs = 0
    for group in buckets.values():
        counts = Counter(setting[2] for setting in group)
        if len(counts) > 1:
            mixed.append(group)
            pairs += comb(len(group), 2) - sum(comb(n, 2) for n in counts.values())
            if counts[0]:
                nulls.append(group)
                null_pairs += counts[0] * (len(group) - counts[0])
    example = witness(mixed)
    return {
        "class_count": len(buckets),
        "different_delta": {
            "classes": len(mixed),
            "settings": sum(map(len, mixed)),
            "unordered_pairs": pairs,
            "max_gap": example["delta_gap"] if example else Q(),
            "witness": example,
        },
        "null_and_positive": {
            "classes": len(nulls),
            "settings": sum(map(len, nulls)),
            "unordered_pairs": null_pairs,
            "witness": witness(nulls),
        },
        "groups": [
            {"rates": key, "settings": values}
            for key, values in sorted(buckets.items())
        ],
    }


def contrast(example):
    """Only the two- and three-bit aggregate alphabets are compared."""
    a, b = example["low"], example["high"]
    if a[2] != 0 or b[2] <= 0 or a[0] != b[0] or a[1] != b[1] + b[2] * (1 - 2 * b[1]):
        raise ArithmeticError("null mimicry")
    left, right = joint(*a), joint(*b)
    xy_left, xy_right = marginal(left, 2), marginal(right, 2)
    tv = variation(left, right)
    if xy_left != xy_right or not 0 < tv < 1 or tv != abs(rates(*a)[2] - rates(*b)[2]):
        raise ArithmeticError("aggregate witness")
    return {
        "settings": [a, b],
        "xy_laws": [xy_left, xy_right],
        "xyz_laws": [left, right],
        "tv_xy": variation(xy_left, xy_right),
        "tv_xyz": tv,
        "one_tool_equal_prior_best_success_xy": Q(1, 2),
        "one_tool_equal_prior_best_success_xyz": (1 + tv) / 2,
        "scope": "Best discrimination for this pair of known settings with equal priors and one fresh tool. This is not power at a fixed false-positive threshold.",
    }


def study():
    buckets = [defaultdict(list) for _ in range(3)]
    laws = [{} for _ in range(3)]
    errors = tuple(Q(i, 16) for i in range(8))
    fractions = tuple(Q(i, 8) for i in range(9))
    for params in product(errors, errors, fractions):
        probs = rates(*params)
        if invert(*probs) != params:
            raise ArithmeticError("inversion")
        law = joint(*params)
        for bits, weight in zip(XYZ, law, strict=True):
            if weight != prod(
                p if bit else 1 - p for bit, p in zip(bits, probs, strict=True)
            ):
                raise ArithmeticError("aggregate factorization")
        for i in range(3):
            key = probs[: i + 1]
            buckets[i][key].append(params)
            projected = marginal(law, i + 1)
            if laws[i].setdefault(key, projected) != projected:
                raise ArithmeticError("matching rates disagree on aggregate law")
    rows = {
        name: summarize(groups)
        for name, groups in zip(("X", "XY", "XYZ"), buckets, strict=True)
    }
    if any(len(group) != 1 for group in buckets[2].values()):
        raise ArithmeticError("full rates not injective")
    return {
        "setting_order": ["u", "v", "delta"],
        "xy_order": XY,
        "xyz_order": XYZ,
        "settings": sum(map(len, buckets[0].values())),
        "information": rows,
        "xy_contrast": contrast(rows["XY"]["null_and_positive"]["witness"]),
        "proof": __doc__,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )

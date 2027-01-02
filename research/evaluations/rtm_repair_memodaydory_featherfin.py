"""FEATHERFIN. Identify tool changes even if the devices themselves can drift.

Write a=1-2p, b=1-2r0, c=1-2r1, k=(3/4)^2. Divide each observed sign
moment of order j by k^j. A single X0 gives u=ab. The X1 marginal adds
v=ac. For free error directions the possible a have |a| between
max(|u|,|v|) and 1 (replace v by zero for X0 only). If all observed means
vanish, every a is possible. Otherwise b=u/a and c=v/a realize the bounds.

The X joint also gives w=bc. With all products nonzero, a^2=uv/w, and
(a,b,c) and (-a,-b,-c) are equivalent. Exactly two nonzero products cannot
occur. If w alone is nonzero, a=0 is forced. If u alone is nonzero then
c=0 and |a| ranges from |u| to 1; interchange devices for v alone. If all
products vanish, b=c=0 accommodates every a. Thus on the unrestricted
cube only w alone nonzero identifies p from the X joint. A fair tool flip
is identifiable here only when both device biases are nonzero. A fair
device flip removes its own X marginal and the X cross moment.

With both r_i strictly below 1/2 as prior knowledge, b,c>0. An observed
zero X mean forces a=0; otherwise its sign fixes that of a. Marginals
alone still allow all magnitudes from the largest observed magnitude to 1
unless this interval collapses. The X joint always identifies a via w>0.
Even then a=0 generally leaves only the product bc, not both device rates.

Adding the independent reference pair Y0 gives a through X0*Y0, b through
Y0, and c through X0*X1*Y0, including every zero-bias case. Y1 is redundant
for population identification. A fixed past device sign cancels in a
same-device H*N comparison, but its drift G remains. A cross-device
comparison also retains both past device signs. These claims require fixed
rates, the specified independent changes and fresh independent errors.
"""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb, prod

SIGNS = (1, -1)
READINGS = tuple(product(SIGNS, repeat=4))
MASKS = tuple(product((0, 1), repeat=4))
DEN = 8**3 * 32**4
K = Q(9, 16)
VIEWS = ("X0", "X_marginals", "X_joint", "X_with_Y0", "all")
PARAMS = tuple(product(range(9), repeat=3))


def noise():
    """Enumerate both elementary errors, then convolve independently."""
    counts = Counter()
    for a, b in product(SIGNS, repeat=2):
        counts[a * b] += (7 if a > 0 else 1) * (7 if b > 0 else 1)
    if counts[1] + counts[-1] != 64 or any(v % 2 for v in counts.values()):
        raise ArithmeticError("pair error")
    return {s: v // 2 for s, v in counts.items()}


def kernels():
    errors = noise()
    rows = {}
    for f, g, h in product(SIGNS, repeat=3):
        truth = (f * g, f * h, g, h)
        rows[f, g, h] = tuple(
            prod(
                errors[true * report] for true, report in zip(truth, word, strict=True)
            )
            for word in READINGS
        )
    return rows


def law(params, rows):
    out = [0] * 16
    for latent, channel in rows.items():
        mass = prod(p if s < 0 else 8 - p for p, s in zip(params, latent, strict=True))
        for i, x in enumerate(channel):
            out[i] += mass * x
    if sum(out) != DEN:
        raise ArithmeticError("total mass")
    return tuple(out)


def moments(counts):
    """Walsh transform for lexicographic sign words ordered positive first."""
    n = len(counts)
    if not n or n & (n - 1):
        raise ValueError("power-of-two alphabet required")
    out = list(counts)
    stride = 1
    while stride < n:
        for start in range(0, n, 2 * stride):
            for i in range(start, start + stride):
                x, y = out[i], out[i + stride]
                out[i], out[i + stride] = x + y, x - y
        stride *= 2
    return out


def identity(a, b, c, mask):
    i, j, k, l = mask
    return K ** sum(mask) * a ** (i ^ j) * b ** (i ^ k) * c ** (j ^ l)


def verify(params, counts):
    a, b, c = (1 - Q(x, 4) for x in params)
    transformed = moments(counts)
    for raw, mask in zip(transformed, MASKS, strict=True):
        if Q(raw, DEN) != identity(a, b, c, mask):
            raise ArithmeticError("independent latent moment identity")
    # Order is X0, X1, Y0, Y1, hence masks 1010, 0010 and 1110.
    recovered = (
        Q(transformed[10], DEN) / K**2,
        Q(transformed[2], DEN) / K,
        Q(transformed[14], DEN) / K**3,
    )
    if recovered != (a, b, c):
        raise ArithmeticError("Y0 inversion")


def projections(counts):
    """Exact marginal laws. Denominator DEN is common to all settings."""
    three = tuple(counts[i] + counts[i + 1] for i in range(0, 16, 2))
    two = tuple(three[i] + three[i + 1] for i in range(0, 8, 2))
    first = two[0] + two[1]
    second = two[0] + two[2]
    return ((first,), (first, second), two, three, counts)


def fractions(index):
    return tuple(Q(x, 8) for x in PARAMS[index])


def summarize(groups):
    different = ambiguous = pairs = 0
    maximum = -1
    witness = None
    null_positive = 0
    for key, indices in groups.items():
        counts = Counter(PARAMS[i][0] for i in indices)
        if len(counts) == 1:
            continue
        different += 1
        ambiguous += len(indices)
        pairs += comb(len(indices), 2) - sum(comb(v, 2) for v in counts.values())
        null_positive += int(0 in counts)
        lo, hi = min(counts), max(counts)
        if hi - lo > maximum:
            maximum = hi - lo
            a, b = (next(i for i in indices if PARAMS[i][0] == p) for p in (lo, hi))
            witness = {
                "parameters": [fractions(a), fractions(b)],
                "observed": tuple(Q(m, DEN) for m in key),
            }
    return {
        "classes": len(groups),
        "ambiguous_classes": different,
        "ambiguous_settings": ambiguous,
        "different_p_pairs": pairs,
        "null_and_positive_classes": null_positive,
        "max_gap": Q(max(maximum, 0), 8),
        "witness": witness,
    }


def profile(groups):
    """Counts using the unrestricted ambiguity sets even in a subgroup."""
    flags = {
        "p_half": lambda p, r, s: p == 4,
        "one_or_both_fair_devices": lambda p, r, s: 4 in (r, s),
        "both_fair_devices": lambda p, r, s: r == s == 4,
        "neither_fair_device": lambda p, r, s: 4 not in (r, s),
        "both_devices_below_half": lambda p, r, s: r < 4 and s < 4,
    }
    totals = {key: Counter(settings=0, p_identified=0) for key in flags}
    for indices in groups.values():
        unique = len({PARAMS[i][0] for i in indices}) == 1
        for index in indices:
            for key, test in flags.items():
                if test(*PARAMS[index]):
                    totals[key]["settings"] += 1
                    totals[key]["p_identified"] += int(unique)
    return totals


def study():
    rows = kernels()
    groups = {name: defaultdict(list) for name in VIEWS}
    restricted = {name: defaultdict(list) for name in VIEWS}
    for index, params in enumerate(PARAMS):
        counts = law(params, rows)
        verify(params, counts)
        for name, key in zip(VIEWS, projections(counts), strict=True):
            groups[name][key].append(index)
            if max(params[1:]) < 4:
                restricted[name][key].append(index)
    for name in ("X_with_Y0", "all"):
        if len(groups[name]) != len(PARAMS):
            raise ArithmeticError("incomplete reference identification")
    for indices in groups["X_joint"].values():
        unique = len({PARAMS[i][0] for i in indices}) == 1
        for index in indices:
            p, r, s = PARAMS[index]
            if unique != (p == 4 and r != 4 and s != 4):
                raise ArithmeticError("global sign symmetry")
    if any(
        len({PARAMS[i][0] for i in row}) != 1 for row in restricted["X_joint"].values()
    ):
        raise ArithmeticError("positive-bias inversion")
    return {
        "settings": len(PARAMS),
        "unrestricted": {k: summarize(g) for k, g in groups.items()},
        "known_both_devices_below_half": {
            k: summarize(g) for k, g in restricted.items()
        },
        "profiles_unrestricted": {k: profile(g) for k, g in groups.items()},
        "equivalence_classes": {k: list(g.values()) for k, g in groups.items()},
        "proof": __doc__,
        "scope": "Parameters p,r0,r1. Class indices equal 81*(8p)+9*(8r0)+8r1. X marginals list probabilities of +1. Joint cells are lexicographic, positive before negative. Profiles test uniqueness against the full grid; the restricted comparison assumes r0,r1<1/2 in advance. Grid counts are not finite-sample detection rates.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )

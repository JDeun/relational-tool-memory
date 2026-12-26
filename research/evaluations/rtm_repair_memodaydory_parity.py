"""Exact binary margins and the four parts of a matched readout difference."""

import math


def _units(pair):
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError("Expected a pair of margins")
    if any(
        type(x) not in (int, float) or (type(x) is float and not math.isfinite(x))
        for x in pair
    ):
        raise ValueError("Expected finite real margins")
    return [x.as_integer_ratio() for x in pair]


def _parts(x, p, n, d):
    pairs = [_units(z) for z in (x, p, n, d)]
    scale = max(b for pair in pairs for _, b in pair)
    # All denominators divide scale, a power of two. Keep four times the
    # integral margins to represent both half-differences without rounding.
    x, p, n, d = [[a * (scale // b) for a, b in pair] for pair in pairs]
    odd = [p[i] - n[i] - 2 * (d[i] - x[i]) for i in range(2)]
    even = [p[i] + n[i] - 2 * x[i] for i in range(2)]
    terms = []
    for a, b in (odd, even):
        terms.extend(((a + b, a + b), (a - b, b - a)))
    for i in range(2):
        o = terms[0][i] + terms[1][i]
        e = terms[2][i] + terms[3][i]
        if 4 * d[i] + o + e != 4 * p[i] or 4 * (2 * x[i] - d[i]) - o + e != 4 * n[i]:
            raise ArithmeticError("Failed reconstruction of a signed endpoint")
    return (4 * d[0], 4 * d[1]), terms


def decisions(x, p, n, d):
    """Compute only the paired signs. Targets are deliberately unavailable here."""
    start, terms = _parts(x, p, n, d)
    totals = [start]
    for a, b in terms:
        totals += [(u + a, v + b) for u, v in totals]
    return [[a > 0, b > 0] for a, b in totals]


def decompose(x, p, n, d, y):
    """Return counts over 24 permutations using 16 subsets. A tie means no."""
    if not isinstance(y, tuple) or len(y) != 2 or any(type(t) is not bool for t in y):
        raise ValueError("Expected a pair of binary targets")
    masks = decisions(x, p, n, d)
    fixed = [[0, 0] for _ in range(4)]
    lost = [[0, 0] for _ in range(4)]
    for j in range(4):
        bit = 1 << j
        for mask, before in enumerate(masks):
            if mask & bit:
                continue
            # k! (3-k)! permutations have exactly this predecessor set.
            weight = (6, 2, 2, 6)[mask.bit_count()]
            after = masks[mask | bit]
            for i in range(2):
                if before[i] != after[i]:
                    changed = fixed if after[i] == y[i] else lost
                    changed[j][i] += weight
    for i in range(2):
        total = sum(fixed[j][i] - lost[j][i] for j in range(4))
        if total != 24 * ((p[i] > 0) == y[i]) - 24 * ((d[i] > 0) == y[i]):
            raise ArithmeticError("Contributions do not sum to the measured difference")
    return {"fixed": fixed, "lost": lost, "masks": masks}

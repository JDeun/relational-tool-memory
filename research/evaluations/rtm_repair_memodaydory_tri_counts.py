"""Three effect bits of a mixture with unknown cause masks of size one or two."""

from fractions import Fraction
from math import comb


def signed_sum(pool, mask, k):
    """Sum (-1)^parity over weight k subsets of a pool, without listing any."""
    n = pool.bit_count()
    balance = n - 2 * (pool & mask).bit_count()
    if k == 1:
        return balance
    if k == 2:
        return (balance * balance - n) // 2
    raise ValueError("Only singles and unordered distinct pairs")


def joint(n, h, p, r, x, u, weights):
    if (
        type(n) is not int
        or not 4 <= n <= 64
        or any(type(w) is not int or not 0 <= w < 1 << n for w in (h, r, x, u))
        or h.bit_count() not in (1, 2)
        or type(p) is not int
        or p not in (0, 1)
        or type(weights) is not tuple
        or len(weights) != 4
        or any(type(v) is not int or v < 0 for v in weights)
        or sum(weights) == 0
    ):
        raise ValueError("Invalid moment query")
    full = (1 << n) - 1
    remain = full ^ h
    k = h.bit_count()
    rest = comb(n - k, k)
    total = n + comb(n, 2)
    keep, invert, fresh, swap = weights
    norm = sum(weights) * 8 * total * rest
    spectrum = []
    for i in range(8):
        mask = (r if i & 4 else 0) ^ (x if i & 2 else 0) ^ (u if i & 1 else 0)
        odd = i.bit_count() & 1
        bias = 1 - 2 * (p & odd)
        identical = bias * (1 - 2 * ((mask & h).bit_count() & 1))
        moment = total * rest * identical * (keep + invert * (1 - 2 * odd))
        if not odd:
            moment += (
                fresh * rest * (signed_sum(full, mask, 1) + signed_sum(full, mask, 2))
            )
        moment += swap * total * bias * signed_sum(remain, mask, k)
        spectrum.append(moment)
    # Unnormalized Walsh inverse followed by a single common normalization.
    for step in (1, 2, 4):
        for i in range(8):
            if not i & step:
                a, b = spectrum[i], spectrum[i + step]
                spectrum[i] = a + b
                spectrum[i + step] = a - b
    if min(spectrum) < 0 or sum(spectrum) != norm:
        raise ArithmeticError("Invalid joint mass")
    return tuple(Fraction(v, norm) for v in spectrum)


def posterior(table, first):
    if type(first) is not int or first not in (0, 1):
        raise ValueError("Observe one bit")
    a, b, c, d = table[4 * first : 4 * first + 4]
    z = a + b + c + d
    if not z:
        return None
    # Sum variance times each outcome probability. Impossible events have zero mass.
    loss = (a * c / (a + c) if a + c else 0) + (b * d / (b + d) if b + d else 0)
    return (c + d) / z, loss / z

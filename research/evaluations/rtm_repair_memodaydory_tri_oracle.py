"""Exact reference by enumerating latent rules, including overlapping modes."""

from fractions import Fraction
from itertools import combinations


def _bounded(value, limit):
    return type(value) is int and 0 <= value < limit


def oracle(n, h, p, r, x, u, weights):
    """Joint law of effects at r, x and u, with r the most significant bit.

    The four weights apply to keep, invert, independent and swap in order.
    Independent draws are uniform over the union of singleton and pair masks.
    """
    if type(n) is not int or not 4 <= n <= 64:
        raise ValueError("Expected 4 to 64 variables")
    if not all(_bounded(v, 1 << n) for v in (h, r, x, u)):
        raise ValueError("Mask or input outside the n-bit domain")
    if h.bit_count() not in (1, 2) or not _bounded(p, 2):
        raise ValueError(
            "Old rule requires one or two active bits and a binary polarity"
        )
    if (
        type(weights) is not tuple
        or len(weights) != 4
        or any(type(w) is not int or w < 0 for w in weights)
        or not sum(weights)
    ):
        raise ValueError("Expected four nonnegative integer weights with positive sum")

    def index(j, q):
        a = q ^ ((r & j).bit_count() % 2)
        b = q ^ ((x & j).bit_count() % 2)
        c = q ^ ((u & j).bit_count() % 2)
        return 4 * a + 2 * b + c

    keep, invert, independent, swap = weights
    total = sum(weights)
    result = [Fraction(0)] * 8
    result[index(h, p)] += Fraction(keep, total)
    result[index(h, 1 - p)] += Fraction(invert, total)
    basis = tuple(1 << i for i in range(n))
    if independent:
        counts = [0] * 8
        for size in (1, 2):
            for bits in combinations(basis, size):
                j = sum(bits)
                for q in (0, 1):
                    counts[index(j, q)] += 1
        unit = Fraction(independent, total * sum(counts))
        for i, count in enumerate(counts):
            result[i] += count * unit
    if swap:
        counts = [0] * 8
        unused = [b for b in basis if not (b & h)]
        for bits in combinations(unused, h.bit_count()):
            counts[index(sum(bits), p)] += 1
        unit = Fraction(swap, total * sum(counts))
        for i, count in enumerate(counts):
            result[i] += count * unit
    return tuple(result)


def risk(probs, first):
    """Return conditional target probability and residual Bayes Brier risk.

    An impossible first observation returns None. Impossible next observations
    contribute no mass to the conditional expectation.
    """
    if not _bounded(first, 2):
        raise ValueError("First effect must be zero or one")
    if (
        type(probs) not in (list, tuple)
        or len(probs) != 8
        or any(type(v) not in (int, Fraction) or v < 0 for v in probs)
        or sum(probs) != 1
    ):
        raise ValueError(
            "Expected eight exact nonnegative probabilities summing to one"
        )
    cells = tuple(Fraction(v) for v in probs[4 * first : 4 * first + 4])
    mass = sum(cells)
    if not mass:
        return None
    positive = (cells[2] + cells[3]) / mass
    residual = Fraction(0)
    for z in (0, 1):
        branch = cells[z] + cells[2 + z]
        if branch:
            posterior = cells[2 + z] / branch
            residual += (branch / mass) * posterior * (1 - posterior)
    return positive, residual

"""R7152. Exact rational Bayes risk comparisons as a function of q."""

from fractions import Fraction as F
from itertools import pairwise

WORLD = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def masses(q, first, candidate, copy):
    """Unnormalized losses for either sign of each label and second response.

    By symmetry the first check is on input 0. The sum of minima has the
    same positive denominator under either choice of second input.
    """
    prior = [7 * q, q, 1 - q, 1 - q]
    for second in (1, -1):
        weight = []
        for w, h in enumerate(WORLD):
            a = int(h[0] != first)
            b = int(h[candidate] != second)
            joint = F(4 if not a else 1, 5) * (
                (1 - copy) * F(4 if not b else 1, 5) + copy * (a == b)
            )
            weight.append(prior[w] * joint)
        for label in range(2):
            yield tuple(
                sum(x for x, h in zip(weight, WORLD, strict=True) if h[label] == sign)
                for sign in (1, -1)
            )


def risk(q, first, candidate, copy):
    return sum(min(x) for x in masses(q, first, candidate, copy))


def root(u, v):
    return u / (u - v)


def regions(first, copy):
    """Enumerate every change in the lower envelopes and in the better action."""
    points = {F(0), F(1)}
    for i, rho in [(0, copy), (1, F(0))]:
        left = masses(F(0), first, i, rho)
        right = masses(F(1), first, i, rho)
        for (a, b), (c, d) in zip(left, right, strict=True):
            u, v = a - b, c - d
            if u * v < 0:
                points.add(root(u, v))

    def diff(q):
        return risk(q, first, 0, copy) - risk(q, first, 1, F(0))

    base = sorted(points)
    for a, b in pairwise(base):
        u, v = diff(a), diff(b)
        if u * v < 0:
            points.add(a + (b - a) * root(u, v))
    knots = sorted(points)
    # Report exact signs at knots and midpoints. Negative favors repeating.
    rows = []
    for a, b in pairwise(knots):
        rows.append((a, b, diff(a), diff((a + b) / 2), diff(b)))
    return rows


if __name__ == "__main__":
    for rho in (F(0), F(1, 2)):
        for first in (1, -1):
            for a, b, u, v, w in regions(first, rho):
                print(rho, first, a, b, u, v, w)

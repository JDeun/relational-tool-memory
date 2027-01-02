"""Enumerate the exact vertices of a paired execution-order timing envelope."""

from itertools import product
from numbers import Integral


def _integer(x):
    if isinstance(x, bool) or not isinstance(x, Integral):
        raise TypeError("Expected integers")
    return int(x)


def vertices(a, b, u, v, slots, left, right):
    """Return low and high (intercept, slope) pairs for nonnegative delta."""
    slots, left, right = map(_integer, (slots, left, right))
    columns = (a, b, u, v)
    if (
        slots < 2
        or min(left, right) < 1
        or not all(isinstance(x, tuple) for x in columns)
        or not 1 <= len(a) <= 8
        or any(len(x) != len(a) for x in columns)
    ):
        raise ValueError("Expected one to eight paired measurements")
    rows = [tuple(map(_integer, row)) for row in zip(*columns, strict=True)]
    for x, y, i, j in rows:
        if min(x, y) <= 0 or not (0 <= i < slots and 0 <= j < slots) or i == j:
            raise ValueError("Expected positive times and distinct valid positions")

    def evaluate(delta, signs):
        total = 0
        for (x, y, i, j), sign in zip(rows, signs, strict=True):
            total += left * x * (slots - 1 + sign * delta * (2 * i - slots + 1))
            total -= right * y * (slots - 1 + sign * delta * (2 * j - slots + 1))
        return total

    constant = evaluate(0, (1,) * len(rows))
    shared, separate = [], []
    for signs in product((-1, 1), repeat=len(rows)):
        slope = evaluate(1, signs) - constant
        separate.append(slope)
        if len(set(signs)) == 1:
            shared.append(slope)

    def bounds(slopes):
        return [(constant, min(slopes)), (constant, max(slopes))]

    return {"shared": bounds(shared), "separate": bounds(separate)}

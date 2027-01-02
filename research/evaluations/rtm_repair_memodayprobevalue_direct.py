"""R9014. Group-local value of a third diagnostic under a fixed error budget."""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb

import numpy as np


def _joint(reply, rates):
    """Unnormalized mass and correct-first-receipt masses in query order."""
    mass = [0] * 9
    for error in product((0, 1), repeat=3):
        # Fixing this particular error pattern leaves 21 slots to fill.
        ways = comb(21, 6 - sum(error))
        actual = [r ^ e for r, e in zip(reply, error, strict=True)]
        k = sum(actual)
        for rate in rates:
            for p in (rate, 1 - rate):
                # All rates and both preferred positions have equal prior mass.
                # The five untouched sources are conditionally exchangeable.
                weight = ways * p**k * (1 - p) ** (3 - k)
                for i, value in enumerate([1, *actual, *([p] * 5)]):
                    mass[i] += weight * value
    return mass


def _correct(mass):
    return sum(max(v, mass[0] - v) for v in mass[1:])


@lru_cache(maxsize=32)
def _tables(rates):
    """Only the agreement pattern matters. Exact arithmetic preserves gain ties."""
    if not rates or not all(0 <= r <= 1 for r in rates):
        raise ValueError("Expected a nonempty sequence of probabilities")
    rates = tuple(Fraction(str(r)) for r in rates)
    three = [_joint(reply, rates) for reply in product((0, 1), repeat=3)]
    two, gain = [], []
    for left, right in zip(three[::2], three[1::2], strict=True):
        total = [a + b for a, b in zip(left, right, strict=True)]
        two.append(total)
        gain.append((_correct(left) + _correct(right) - _correct(total)) / total[0])

    def normalize(rows):
        return np.array(
            [[v / row[0] for v in row[1:]] for row in rows], dtype=np.float64
        )

    return normalize(two), normalize(three), np.array(gain, dtype=np.float64)


def _lookup(h, a, y, rates, n):
    h, a, y = map(np.asarray, (h, a, y))
    if h.shape[-1:] != (8,) or a.shape[-1:] != (3,) or y.shape[-1:] != (n,):
        raise ValueError(f"Expected eight signs, three actions and {n} replies")
    if not np.all((h == -1) | (h == 1)) or not np.all((y == -1) | (y == 1)):
        raise ValueError("Receipts and diagnostics must be signed votes")
    if (
        a.dtype.kind not in "iu"
        or np.any((a < 0) | (a > 7))
        or np.any(np.diff(np.sort(a, axis=-1), axis=-1) == 0)
    ):
        raise ValueError("Expected three distinct local indices in [0, 7]")
    batch = np.broadcast_shapes(h.shape[:-1], a.shape[:-1], y.shape[:-1])
    indices = np.broadcast_to(a[..., :n], batch + (n,))
    h = np.broadcast_to(h, batch + (8,))
    match = np.take_along_axis(h, indices, axis=-1) == y
    code = match @ (1 << np.arange(n - 1, -1, -1))
    two, three, gains = _tables(tuple(rates))
    row = (two if n == 2 else three)[code]
    p = np.broadcast_to(row[..., -1:], h.shape).copy()
    np.put_along_axis(p, indices, row[..., :n], axis=-1)
    return np.where(h > 0, p, 1 - p), gains[code] if n == 2 else None


def expected(h, a, y, rates):
    """Return P(B) after two replies and expected additional correct sources."""
    return _lookup(h, a, y, rates, 2)


def posterior(h, a, y, rates):
    """Return P(B) for each of eight policies after all three replies."""
    return _lookup(h, a, y, rates, 3)[0]

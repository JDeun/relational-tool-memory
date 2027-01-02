"""Exhaustive two-probe control using Python integers and direct leaf counts."""

from itertools import product
from numbers import Integral


def _sequence(value):
    # Convert array inputs to ordinary values without casting floats to ints.
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (tuple, list)):
        return value
    raise ValueError("Expected a sequence")


def _integer(value, high, *, binary=False):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if (
        not isinstance(value, Integral)
        or (not binary and isinstance(value, bool))
        or not 0 <= value <= high
    ):
        raise ValueError("Invalid discrete value")
    return int(value)


def _bits(row):
    row = _sequence(row)
    if len(row) != 5:
        raise ValueError("Expected five binary columns")
    return tuple(_integer(x, 1, binary=True) for x in row)


def _rows(probes, targets, mass):
    p, y, w = map(_sequence, (probes, targets, mass))
    if not p or len(p) != len(y) or len(p) != len(w):
        raise ValueError("Expected matching nonempty trace counts")
    result = [
        (_bits(test), _bits(label), _integer(weight, 4096))
        for test, label, weight in zip(p, y, w, strict=True)
    ]
    if not any(weight for _, _, weight in result):
        raise ValueError("At least one trace must have positive mass")
    return result


def summarize(probes, targets, mass, observations):
    """Return matching mass and five positive masses for up to two observations."""
    rows = _rows(probes, targets, mass)
    observations = _sequence(observations)
    if len(observations) > 2:
        raise ValueError("At most two observations")
    required = {}
    for observation in observations:
        pair = _sequence(observation)
        if len(pair) != 2:
            raise ValueError("Expected (probe index, observed bit)")
        index = _integer(pair[0], 4)
        if index in required:
            raise ValueError("Duplicate probe")
        required[index] = _integer(pair[1], 1, binary=True)
    total = 0
    positive = [0] * 5
    for test, label, weight in rows:
        if all(test[k] == answer for k, answer in required.items()):
            total += weight
            for j, bit in enumerate(label):
                if bit:
                    positive[j] += weight
    return total, tuple(positive)


def plans(probes, targets, mass):
    """Score every (first, next if zero, next if one) tree by total errors.

    The second probe may coincide across the two branches. Each leaf chooses
    its five majorities separately. At a tie the two counts both equal half
    the leaf mass, so the exact expected error remains an integer.
    """
    rows = _rows(probes, targets, mass)
    losses = {}
    for first, if_zero, if_one in product(range(5), repeat=3):
        if first in (if_zero, if_one):
            continue
        leaves = {}
        for test, label, weight in rows:
            initial = test[first]
            second = if_one if initial else if_zero
            key = initial, test[second]
            if key not in leaves:
                leaves[key] = [[0, 0] for _ in range(5)]
            for j, bit in enumerate(label):
                leaves[key][j][bit] += weight
        losses[first, if_zero, if_one] = sum(
            min(counts) for leaf in leaves.values() for counts in leaf
        )
    return losses

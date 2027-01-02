"""Exact minimax audit given independently certified relay reachability."""

from itertools import product

import numpy as np
from rtm_repair_memodaydory_epochproof import (
    BITS,
    GEOMETRIES,
    MASS,
    SIGNS,
    _trajectories,
)

TOTAL = 2 * MASS * GEOMETRIES


def _array(data, name, shape, dtype):
    x = data[name]
    if not isinstance(x, np.ndarray) or x.dtype != dtype or x.shape != shape:
        raise ValueError(f"Invalid {name} layout")
    return x


def _actions(raw, epoch):
    """Index by desired sign relative to old A, route, and common geometry."""
    size = 2 * GEOMETRIES
    rows = _array(raw, "rows", (size, 8), np.int64)
    layout = product(SIGNS, SIGNS, (0,), SIGNS, range(3), range(3), (0, 1, 4), range(8))
    if not np.array_equal(rows, list(layout)) or not np.array_equal(
        rows, epoch["rows"]
    ):
        raise ValueError("Geometry differs from registered relay rows")
    late = _array(raw, "reachable", (size,), np.bool_)
    early = _array(raw, "early", (size,), np.bool_)
    reach = np.stack([late, early, late | early, np.ones_like(late)])
    pred = _array(raw, "pred", (4, size, 2), np.int64)
    if not np.isin(pred, SIGNS).all():
        raise ValueError("Expected binary relay predictions")
    old, neighbor, desired = rows[:, 0], rows[:, 1], rows[:, 3]
    picks = [old * desired == relative for relative in SIGNS]
    possible = np.stack([reach[:, pick] for pick in picks])
    returned = []
    for i, pick in enumerate(picks):
        preferred, opposite = possible[i], possible[1 - i]
        a, b = pred[:, pick].transpose(2, 0, 1)
        valid = preferred | opposite
        target = np.where(preferred, desired[pick], -desired[pick])
        if np.any((b == neighbor[pick]) != valid) or np.any(valid & (a != target)):
            raise ValueError("Wrong preference, fallback, or impossible joint sign")
        # A zero marks a wrong B, so neither possible truth can be a joint hit.
        returned.append(np.where(valid, a * old[pick], 0))
    return possible, np.stack(returned)


def _observations(epoch):
    layout = list(product(BITS, BITS, SIGNS, SIGNS, range(7)))
    events = _array(epoch, "events", (len(layout), 5), np.int64)
    choices = _array(epoch, "decision", (5, len(layout)), np.int64)[3]
    if not np.array_equal(events, layout) or not np.isin(choices, SIGNS).all():
        raise ValueError("Expected complete current-only report decisions")
    policy = dict(zip(layout, choices, strict=True))
    for reset in BITS:
        worlds = [_trajectories(i, reset) for i in range(3)]
        for x, y, k in product(SIGNS, SIGNS, range(7)):
            pair = [(h, reset, x, y, k) for h in BITS]
            if policy[pair[0]] != policy[pair[1]]:
                raise ValueError("Current-only choice used historical reliability")
            for truth in SIGNS:
                # The independent law is the mixture even before dropping
                # the historical bit. After dropping it, all laws agree.
                for event in pair:
                    m, n, r = (world[event, truth] for world in worlds)
                    if m + r != 2 * n:
                        raise ArithmeticError("Historical mixture identity failed")
                if len({sum(w[e, truth] for e in pair) for w in worlds}) != 1:
                    raise ArithmeticError("Different history-free observation laws")
            for e in pair:
                minus, plus = (worlds[1][e, sign] for sign in SIGNS)
                if policy[e] != (1 if plus >= minus else -1):
                    raise ValueError(
                        "Current decision differs from the independent MAP"
                    )
                yield minus, plus, int(policy[e] == 1)


def verify(raw, epoch, counts, denominator):
    """Audit the independent upper bound and its attainment in each world."""
    if (
        not isinstance(denominator, (int, np.integer))
        or int(denominator) != TOTAL
        or not isinstance(counts, np.ndarray)
        or counts.dtype != np.int64
        or counts.shape != (3, 4)
    ):
        raise ValueError("Expected unconditional three-world joint tallies")
    possible, returned = _actions(raw, epoch)
    optimal = np.zeros(4, dtype=np.int64)
    total = 0
    events = 0
    for minus, plus, choice in _observations(epoch):
        total += minus + plus
        events += 1
        # Maximize the two posterior masses separately for each geometry.
        # The common denominator is applied only after summation.
        best = np.maximum(possible[0] * minus, possible[1] * plus)
        signed = returned[choice]
        achieved = (signed == -1) * minus + (signed == 1) * plus
        if not np.array_equal(achieved, best):
            raise ValueError("Failed to attain the event-specific upper bound")
        optimal += best.sum(axis=1)
    if total * GEOMETRIES != TOTAL or not np.all(counts == optimal):
        raise ValueError("Joint counts do not attain the exact bound in every world")
    return {
        "reproduced": True,
        "denominator": TOTAL,
        "optimal": optimal.tolist(),
        "events": events,
        "geometryCount": GEOMETRIES,
        "historyInvariant": True,
        "mixtureVerified": True,
    }

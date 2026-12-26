"""R6843. Verify all request-level optima by exact signed event updates."""

from collections import defaultdict
from fractions import Fraction

import numpy as np
import rtm_repair_envelope_bound as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6843, "verify")
RANGES = ("tangent", "tangentInternal", "offTangent", "offInternal", "joint", "free")
EPS = Fraction(1, 10**12)
TOL = 1e-12


def windows(row):
    """Build closed intervals from the three probabilities for one model."""
    live, tangent, off = (Fraction(float(row[k])) for k in (0, 1, 3))
    return (
        (tangent, tangent),
        tuple(sorted((live, tangent))),
        tuple(sorted((off, tangent))),
        tuple(sorted((off, live))),
        (min(live, tangent, off), max(live, tangent, off)),
        (Fraction(0), Fraction(1)),
    )


def sweep(signals, rewards, bounds):
    """Sweep left to right from negative infinity, sharing events across windows."""
    if not len(signals) or not len(bounds):
        raise ValueError("Empty event sweep")
    enter = defaultdict(Fraction)
    leave = defaultdict(Fraction)
    total = Fraction(0)
    for (x, y), reward in zip(signals, rewards, strict=True):
        # Convert before adding so an inexact floating sum cannot move a tie.
        x, y, weight = Fraction(float(x)), Fraction(float(y)), Fraction(float(reward))
        slope = x + y
        if not slope:
            total += weight * (int(-y > EPS) - int(-y < -EPS))
            continue
        direction = 1 if slope > 0 else -1
        change = direction * weight
        total -= change
        # On entry the previous nonzero sign becomes a tie. Only strictly
        # after exit does the opposite sign become active.
        enter[(y - direction * EPS) / slope] += change
        leave[(y + direction * EPS) / slope] += change

    start, stop = defaultdict(set), defaultdict(set)
    for k, (left, right) in enumerate(bounds):
        if not 0 <= left <= right <= 1:
            raise ValueError("Invalid probability interval")
        start[left].add(k)
        stop[right].add(k)
    best = [None] * len(bounds)
    active = set()
    for point in sorted(enter.keys() | leave.keys() | start.keys() | stop.keys()):
        active.update(start.get(point, ()))
        total += enter.get(point, 0)
        # All coincident entries are applied before comparing the exact point.
        for k in active:
            if best[k] is None or best[k] < total:
                best[k] = total
        active.difference_update(stop.get(point, ()))
        total += leave.get(point, 0)
        # No closed window ending here includes the open interval on the right.
        for k in active:
            best[k] = max(best[k], total)
    if active or any(value is None for value in best):
        raise ValueError("Incomplete sweep")
    return np.array(
        [
            float(Fraction(491, 800) + Fraction(171, 800) * value / len(signals))
            for value in best
        ]
    )


def verify(history, probability, edge, rate):
    if (
        history.shape != (48, 2, 2, 16, 2, 2)
        or probability.shape != (2, 12, 48)
        or edge.shape != (48, 2, 16)
        or rate.shape != (2, 6, 48)
        or any(
            a.dtype.kind != "f" or not np.isfinite(a).all()
            for a in (history, probability, edge, rate)
        )
        or probability.min() < 0
        or probability.max() > 1
        or np.abs(edge).max() > 1 + TOL
    ):
        raise ValueError("Unexpected histories, reader probabilities or reward layout")
    values = history.sum(-1, dtype=np.float64)
    weights = np.broadcast_to(edge[:, None], values.shape[:-1])
    checked = np.empty(rate.shape, dtype=np.float64)
    for ticket in range(48):
        bounds = windows(probability[0, :, ticket]) + windows(probability[1, :, ticket])
        checked[:, :, ticket] = sweep(
            values[ticket].reshape(64, 2), weights[ticket].reshape(64), bounds
        ).reshape(2, 6)
    error = np.max(abs(checked - rate))
    if error > TOL:
        raise ValueError("Independent event sweep disagrees with the reported maximum")
    return {
        "checked": checked,
        "maxError": np.asarray(error),
        "passed": np.asarray(True),
    }


def report():
    if tuple(src.RANGES) != RANGES:
        raise ValueError("Unexpected probability window order")
    data = io.load(src.data.DEST, PINS[6835])
    policy = io.load(src.data.file(6838, "policy"), PINS[6838])
    score = io.load(src.data.file(6839, "score"), PINS[6839])
    bound = io.load(src.DEST, PINS[6842])
    return {
        "run": 6843,
        "registration": REG,
        "sources": [PINS[k] for k in (6835, 6838, 6839, 6842)],
        "models": src.data.MODELS,
        "ranges": RANGES,
        "layout": (
            "Checked maxima by model, window and ticket. A rational event sweep over "
            "64 outcomes per ticket updates all entries to the tie band at a point "
            "and all exits strictly after that point. MaxError compares all 576 "
            "optima with R6842 using an absolute tolerance of 1e-12."
        ),
    }, verify(data["history"], policy["probability"], score["edge"], bound["rate"])


if __name__ == "__main__":
    io.save(DEST, *report())

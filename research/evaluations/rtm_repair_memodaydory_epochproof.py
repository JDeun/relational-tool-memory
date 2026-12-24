"""Exact trajectory audit of the sealed synthetic relay scores."""

from collections import Counter
from itertools import product

import numpy as np

SIGNS = (-1, 1)
BITS = (0, 1)
# Conditional on reset: history, mixture coin, two state draws, eight probes.
MASS = 2 * 2 * 4**2 * 16**8
GEOMETRIES = 2 * 2 * 3 * 3 * 3 * 8


def _trajectories(world, reset):
    """Enumerate individual probe errors rather than using binomial counts."""
    mass = Counter()
    for high, coin in product(BITS, repeat=2):
        good = (high, coin, 1 - high)[world]
        p = 15 if good else 10
        for first, redraw in product(SIGNS, repeat=2):
            last = redraw if reset else first
            weight = (2 + first) * (2 + redraw)
            for noise in product(SIGNS, repeat=8):
                right = noise.count(1)
                x, y = first * noise[0], last * noise[1]
                event = high, reset, x, y, noise[2:].count(1)
                mass[event, last] += weight * p**right * (16 - p) ** (8 - right)
    if mass.total() != MASS:
        raise ArithmeticError("Inconsistent conditional trajectory mass")
    return mass


def _geometry(rows, scores):
    expected = product(
        SIGNS, SIGNS, (0,), SIGNS, range(3), range(3), (0, 1, 4), range(8)
    )
    if rows.dtype != np.int64 or not np.array_equal(rows, list(expected)):
        raise ValueError("Unexpected relay geometry")
    if (
        scores.shape != (6, len(rows), 2)
        or scores.dtype != np.float64
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected all six finite pairs of relay scores")
    # A decision is relative to old A, while the stored scores and the B
    # reference are absolute. Correct this independently for every geometry.
    hits = {}
    for choice, truth in product(SIGNS, repeat=2):
        pick = rows[:, 3] == choice * rows[:, 0]
        a, b = (scores[:, pick] > 0).transpose(2, 0, 1)
        a_ok = a == (truth * rows[pick, 0] > 0)
        b_ok = b == (rows[pick, 1] > 0)
        hits[choice, truth] = np.stack((a_ok, b_ok, a_ok & b_ok), axis=2).sum(axis=1)
    return hits


def _reference(raw):
    events, decisions = raw["events"], raw["decision"]
    expected = list(product(BITS, BITS, SIGNS, SIGNS, range(7)))
    if (
        events.dtype != np.int64
        or not np.array_equal(events, expected)
        or decisions.dtype != np.int64
        or decisions.shape != (5, len(expected))
        or not np.isin(decisions, SIGNS).all()
    ):
        raise ValueError("Incomplete policy capture")
    hits = _geometry(raw["rows"], raw["scores"])
    inspect = dict(zip(expected, decisions.T, strict=True))
    reference = np.zeros((3, 2, 5, 6, 3), dtype=np.int64)
    for world, reset in product(range(3), BITS):
        groups = Counter()
        for (event, truth), weight in _trajectories(world, reset).items():
            for policy, choice in enumerate(inspect[event]):
                groups[policy, int(choice), truth] += weight
        for (policy, choice, truth), weight in groups.items():
            reference[world, reset, policy] += weight * hits[choice, truth]
    return reference


def verify(raw, counts, denominator):
    """Compare all conditional ratios, using Python integers for cross products."""
    if (
        not isinstance(counts, np.ndarray)
        or counts.dtype != np.int64
        or counts.shape != (3, 2, 5, 6, 3)
        or isinstance(denominator, bool)
        or not isinstance(denominator, (int, np.integer))
        or denominator <= 0
    ):
        raise ValueError(
            "Expected conditional integer tallies and a positive denominator"
        )
    reference = _reference(raw)
    total = MASS * GEOMETRIES
    for cell in np.ndindex(counts.shape):
        if int(counts[cell]) * total != int(reference[cell]) * int(denominator):
            raise ValueError(f"Exact trajectory audit failed at {cell}")
    return {
        "reproduced": True,
        "cells": int(reference.size),
        "probePatterns": 2**8,
        "geometryCountPerDecision": GEOMETRIES,
        "conditionalDenominator": total,
    }

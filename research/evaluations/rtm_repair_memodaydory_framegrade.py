"""Exact grading for the registered equal-sized raw and polar relay memories."""

from itertools import product

import numpy as np
import rtm_repair_memodaydory_epochgrade as eg
from rtm_repair_memodaydory_epochproof import _trajectories
from rtm_repair_memodaydory_frame import ARMS, JITTER

DEN = 2 * eg.PER_RESET


def capture(raw, epoch):
    weights = eg.mass(epoch["events"])
    choices = raw["stages"][:, :, None] == [-1, 1]
    mass = np.einsum("wet,sed->wsdt", weights, choices)
    # Conditional on the relative desired sign, all 864 geometries are equiprobable.
    old, other, desired = raw["rows"][:, [0, 1, 3]].T
    hits = np.zeros((2, 2, len(ARMS), 5, 3), np.int64)
    for d in (0, 1):
        mask = old * desired == 2 * d - 1
        score = raw["scores"][:, :, mask, :] > 0
        neighbor = score[:, :, :, 1] == (other[mask] > 0)
        for t in (0, 1):
            target = score[:, :, :, 0] == (old[mask] * (2 * t - 1) > 0)
            hits[d, t] = np.stack([target, neighbor, target & neighbor], -1).sum(2)
    return np.einsum("wsdt,dtajm->wsajm", mass, hits)


def replay(raw, epoch):
    """Accumulate individual signal sequences separately from conditional mass."""
    decisions = dict(zip(map(tuple, epoch["events"]), raw["stages"].T, strict=True))
    counts = np.zeros((3, 4, 7, 5, 3), np.int64)
    for w in range(3):
        lookup = {}
        for flag in (0, 1):
            for (event, truth), amount in _trajectories(w, flag).items():
                for phase, decision in enumerate(decisions[event]):
                    key = (phase, decision, truth)
                    lookup[key] = lookup.get(key, 0) + amount

        # Expand the four old sign pairs instead of using one geometry mask.
        def by_old():
            for a, b, d, t in product((-1, 1), repeat=4):
                selected = (raw["rows"][:, [0, 1, 3]] == [a, b, a * d]).all(axis=1)
                n = raw["scores"][:, :, selected, :]
                ok = np.where(n > 0, 1, -1) == [a * t, b]
                assert len(n[0, 0]) == 216
                yield (
                    d,
                    t,
                    np.concatenate((ok, ok.all(-1, keepdims=True)), axis=3).sum(2),
                )

        for d, t, hit in by_old():
            for phase in range(4):
                counts[w, phase] += lookup.get((phase, d, t), 0) * hit
    return counts


def grade(raw, epoch):
    counts = capture(raw, epoch)
    np.testing.assert_array_equal(counts, replay(raw, epoch))
    np.testing.assert_array_equal(counts[:, 0:2], counts[:, 2:4])
    np.testing.assert_array_equal(counts[0], counts[1])
    np.testing.assert_array_equal(counts[0], counts[2])
    best = eg.mass(epoch["events"])[1].max(1).sum() * 864
    if (counts[:, 0, :, :, -1] > best).any() or (counts[:, 0, -1, :, -1] != best).any():
        raise ArithmeticError("Unexpected direct ceiling")
    results = counts[0, 0]
    clean = results[:, 0, -1]
    worst = results[:, 1:, -1].min(axis=1)
    gates = {
        "cleanImproved": bool(clean[5] > clean[2]),
        "worstImproved": bool(worst[5] > worst[2]),
        "primary": bool(clean[5] > clean[2] and worst[5] > worst[2]),
        "robustImprovesWorst": bool(worst[5] > worst[4]),
        "robustHoldsClean": bool(clean[5] >= clean[4]),
        "secondary": bool(worst[5] > worst[4] and clean[5] >= clean[4]),
        "tiesDirect": bool((results[5, :, -1] == best).all()),
    }
    return {
        "worlds": eg.WORLD,
        "arms": list(ARMS),
        "metrics": eg.OUTCOMES,
        "jitters": JITTER.tolist(),
        "counts": counts.tolist(),
        "denominator": DEN,
        "cleanAccuracy": (results[:, 0] / DEN).tolist(),
        "jointByJitter": (results[:, :, 2] / DEN).tolist(),
        "worstJoint": (worst / DEN).tolist(),
        "feasible": raw["possible"].sum(axis=1).tolist(),
        "evaluatedCells": int(counts.size),
        "gates": gates,
    }

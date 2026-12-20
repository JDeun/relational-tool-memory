"""R5609. Expected validity loss and conflict decisions for one history length and law."""

from itertools import product

import numpy as np

BITS = np.array(list(product((0, 1), repeat=3)))


def _flip(probability, same):
    """Strictly prefer Q over R. A tie retains R."""
    return np.where(same, probability < 0.5, probability > 0.5)


def _conflicts(p, mass, truth):
    e, r, q = BITS.T
    conflict = r != q
    same = e == r
    total = float(mass[:, conflict].sum())
    if total <= 0:
        raise ValueError("No conflicts to evaluate")

    directions = {}
    for name, retain in (("down", True), ("up", False)):
        take = conflict & (same == retain)
        # Equal weight for both bit complements, all writers and all rotations.
        mean = p[..., :2, :][..., take].mean((0, 1, -1))
        target = truth[..., take].mean(-1)
        required = _flip(target[:, 1], retain)
        predicted = _flip(mean[:, 1], retain)
        directions[name] = {
            "mean": mean.tolist(),
            "target": target.tolist(),
            "required": np.flatnonzero(required).tolist(),
            "predicted": np.flatnonzero(predicted).tolist(),
            "missed": np.flatnonzero(required & ~predicted).tolist(),
            "false": np.flatnonzero(predicted & ~required).tolist(),
        }

    # Classify each individual prediction before averaging the indicators.
    want = _flip(truth[:, 1], same)
    got = _flip(p[..., 1, :], same)

    def rate(event):
        return float((mass * conflict * event.mean((0, 1))).sum() / total)

    return {
        "conflicts": directions,
        "conflictMass": total,
        "falseMass": rate(got & ~want),
        "missedMass": rate(want & ~got),
    }


def metrics(p, mass, target, bits):
    """Score [writer, rotation, k, stage, E/R/Q] probabilities under joint mass.

    The last axis has eight lexicographic bit triples. Losses use only the
    initial and added stages. Corruption and restoration are replay checks.
    """
    p, mass, target = (np.asarray(x, dtype=np.float64) for x in (p, mass, target))
    if (
        mass.ndim != 2
        or mass.shape[1] != 8
        or target.shape != mass.shape
        or p.shape != (5, 3, len(mass), 4, 8)
        or not np.array_equal(bits, BITS)
        or not np.isclose(mass.sum(), 1, atol=1e-12, rtol=0)
        or any(not ((0 <= x) & (x <= 1)).all() for x in (p, mass, target))
    ):
        raise ValueError("Invalid probabilities, world order or prediction axes")

    first = p[..., 0, :]
    future = float(abs(first[..., ::2] - first[..., 1::2]).max())
    restore = float(abs(p[..., 1, :] - p[..., 3, :]).max())
    if future >= 1e-8:
        raise ArithmeticError("First forecast depends on the future answer")
    if restore >= 1e-8:
        raise ArithmeticError("Restoration changed the verified forecast")

    # Marginalize the unseen Q separately at every (k, E, R).
    pair = mass.reshape(-1, 4, 2).sum(-1)
    if (pair <= 0).any():
        raise ValueError("Missing initial observation")
    joint = (mass * target).reshape(-1, 4, 2).sum(-1)
    truth = np.stack((np.repeat(joint / pair, 2, axis=-1), target), axis=1)
    forecasts = p[..., :2, :]
    w = mass[:, None, :]
    t = target[:, None, :]

    def integrate(x):
        return (w * x).sum((-3, -1))

    brier = integrate(t * (1 - forecasts) ** 2 + (1 - t) * forecasts**2)
    irreducible = integrate(truth * (1 - truth))
    excess = integrate((forecasts - truth) ** 2)
    return {
        "brier": brier.mean((0, 1)).tolist(),
        "irreducible": irreducible.tolist(),
        "excess": excess.mean((0, 1)).tolist(),
        "byWriter": brier.mean(1).tolist(),
        "decompositionError": float(abs(brier - irreducible - excess).max()),
        "firstError": future,
        "restoreError": restore,
        "corruptionChange": float(abs(p[..., 1, :] - p[..., 2, :]).max()),
        **_conflicts(p, mass, truth),
    }

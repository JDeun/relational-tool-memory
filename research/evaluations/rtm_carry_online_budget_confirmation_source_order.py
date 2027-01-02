"""R5634. Post hoc value of distinguishing (a,b,c) from (b,a,c)."""

import numpy as np


def _swap(grid):
    if (
        grid.ndim != 2
        or grid.shape[1] != 3
        or grid.dtype.kind not in "iu"
        or not ((0 <= grid) & (grid <= 16)).all()
    ):
        raise ValueError("Expected three mismatch counts in [0,16]")
    index = {tuple(row): i for i, row in enumerate(grid)}
    if len(index) != len(grid):
        raise ValueError("Duplicate observation")
    try:
        swap = np.array([index[b, a, c] for a, b, c in grid], dtype=int)
    except KeyError as error:
        raise ValueError("Missing swapped observation") from error
    if not (grid[:, 0] != grid[:, 1]).any():
        raise ValueError("At least one distinct pair is required")
    return swap


def _audit(p, target, mass, swap):
    """Decompose only within-pair changes, keeping their true relative weights."""
    distinct = swap != np.arange(len(swap))
    fraction = mass[swap] / (mass + mass[swap])
    dp, dt = p - p[swap], target - target[swap]
    # Deviations from E[p | {a,b},c] and E[target | {a,b},c].
    x = fraction[:, None] * dp
    y = fraction[:, None] * dt
    weighted = mass[:, None] * p
    pool = (weighted + weighted[swap]) / (mass + mass[swap])[:, None]
    pool = np.where(dp == 0, p, pool)
    if not (np.abs(p - pool - x) < 1e-12).all():
        raise ArithmeticError("Incorrect swap weights")

    def brier(v):
        # One column gives binary loss. Three columns give the sum of the
        # three one-hot losses, as in R5631.
        return (target * (1 - v) ** 2 + (1 - target) * v**2).sum(1)

    def accuracy(v):
        if v.shape[1] == 1:
            t = target[:, 0]
            return np.where(v[:, 0] > 0.5, t, 1 - t)
        return target[np.arange(len(v)), v.argmax(1)]

    original, pooled = brier(p), brier(pool)
    chosen, pooled_chosen = accuracy(p), accuracy(pool)
    direction = (dp * dt).sum(1)
    informative = (dt != 0).any(1)
    same_prediction = (dp == 0).all(1)
    predicted = (x**2).sum(1)
    bound = (y**2).sum(1)
    alignment = (x * y).sum(1)
    residual = ((x - y) ** 2).sum(1)

    def summarize(mask):
        subtotal = float(mass[mask].sum())
        weights = np.where(mask, mass / subtotal, 0)

        def mean(values):
            return float(weights @ values)

        risk, baseline = mean(original), mean(pooled)
        gain = mean(pooled - original)
        pred, limit = mean(predicted), mean(bound)
        cross, excess = mean(alignment), mean(residual)
        error = max(
            abs(gain - (2 * cross - pred)),
            abs(gain - (limit - excess)),
            abs(gain - (baseline - risk)),
        )
        if not error < 1e-12:
            raise ArithmeticError("Within-pair Brier excess identity failed")
        denom = np.sqrt(pred * limit)
        available = mean(informative)
        return {
            "mass": subtotal,
            "brier": risk,
            "pooledBrier": baseline,
            "gain": gain,
            "bound": limit,
            "predictedVariance": pred,
            "alignment": cross,
            "cosine": float(cross / denom) if denom > 0 else None,
            "residualExcess": excess,
            "identityError": error,
            "modeAccuracy": mean(chosen),
            "pooledModeAccuracy": mean(pooled_chosen),
            "informativeMass": available,
            "directionAgreement": mean(direction > 0) / available
            if available > 0
            else None,
            "samePredictionMass": mean(same_prediction),
        }

    row = summarize(np.ones_like(distinct))
    row["distinct"] = summarize(distinct)
    return row


def analyze(probs, data):
    """Audit one R5631 forecast matrix under the population and its no-change subset.

    Pooling uses the population only for evaluation. A pair fixes the unordered
    first two counts as well as their sum and the most recent count.
    """
    grid = np.asarray(data["grid"])
    swap = _swap(grid)
    joint = np.asarray(data["joint"], float)
    p = np.asarray(probs, float)
    if (
        p.shape != (len(grid), 4)
        or not ((p >= 0) & (p <= 1)).all()
        or not np.allclose(p[:, 1:].sum(1), 1, rtol=0, atol=1e-6)
        or joint.shape != (len(grid), 3, 2)
        or not (joint >= 0).all()
        or not abs(joint.sum() - 1) < 1e-12
        or not (joint[:, 0].sum(1) > 0).all()
    ):
        raise ValueError("Invalid R5631 probabilities or population")
    mass = joint.sum((1, 2))
    current = joint[:, :, 1].sum(1) / mass
    timing = joint.sum(2) / mass[:, None]
    # Recompute both the group weights and labels under no change. The
    # current class then depends on the total alone, so order can only hurt.
    none = joint[:, 0]
    if not np.allclose(none, none[swap], rtol=1e-12, atol=0):
        raise ValueError("The no-change reference must be exchangeable")
    null_mass = none.sum(1)
    null_high = none[:, 1] / null_mass
    null = _audit(p[:, :1], null_high[:, None], null_mass / null_mass.sum(), swap)
    for row in (null, null["distinct"]):
        row["damage"] = -row["gain"]
        if (
            row["bound"] > 1e-12
            or abs(row["damage"] - row["predictedVariance"]) > 1e-12
        ):
            raise ArithmeticError("Order benefit under an exchangeable reference")
    return {
        "pairCount": int((grid[:, 0] < grid[:, 1]).sum()),
        "diagonalCount": int((grid[:, 0] == grid[:, 1]).sum()),
        "current": _audit(p[:, :1], current[:, None], mass, swap),
        "timing": _audit(p[:, 1:], timing, mass, swap),
        "noChange": null,
    }

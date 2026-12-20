"""Population recheck losses across many strengths for a single frozen forecast."""

import numpy as np

FIELDS = ("current", "selectedWithCost", "probeMass")
CHUNK_ELEMENTS = 65536


def evaluate(joint, p, fitted, actual, cost, lambdas):
    """Return the three R5636 population metrics at each supplied strength.

    Only the frozen forecast, fitted reply rates and price determine the action.
    Paths and true reply rates enter the population weighting, never the policy.
    """
    joint, p, fitted, actual, cost, lambdas = (
        np.asarray(v, dtype=np.float64)
        for v in (joint, p, fitted, actual, cost, lambdas)
    )
    if (
        p.ndim != 1
        or not len(p)
        or joint.shape not in ((len(p), 3, 2), (len(p), 5, 2))
        or not (joint >= 0).all()
        or not abs(joint.sum() - 1) < 1e-12
        or not (joint.sum((0, 2)) > 0).all()
        or fitted.shape != (2,)
        or not ((fitted > 0) & (fitted < 1)).all()
        or actual.shape != (2,)
        or cost.ndim != 0
        or not 0 <= cost < 1
        or any(not ((v >= 0) & (v <= 1)).all() for v in (p, actual, lambdas))
    ):
        raise ValueError("Invalid law, forecast, reply rates, cost or strengths")
    unique, inverse = np.unique(lambdas.ravel(), return_inverse=True)
    out = np.empty((len(unique), len(FIELDS)))
    low, high = fitted
    weight = joint.sum(1)
    mass = weight.sum(1)
    w0, w1 = weight.T
    no0, no1 = (weight * (1 - actual)).T
    yes0, yes1 = (weight * actual).T
    width = max(1, CHUNK_ELEMENTS // len(p))
    delta = p - 0.5
    for start in range(0, len(unique), width):
        strength = unique[start : start + width]
        u = 0.5 + strength[:, None] * delta
        # Preserve the unmodified arm exactly, even at a strict decision tie.
        if strength[-1] == 1:
            u[-1] = p
        avg = (1 - u) * low + u * high
        denominator = avg * (1 - avg)
        if not (denominator > 0).all():
            raise ValueError("Undefined conditional reply probability")
        gain = (u * (1 - u) * (high - low)) ** 2 / denominator
        probe = gain > cost
        no = u * (1 - high) / (1 - avg)
        yes = u * high / avg
        before = w0 * u**2 + w1 * (1 - u) ** 2
        after = (
            no0 * no**2 + no1 * (1 - no) ** 2 + yes0 * yes**2 + yes1 * (1 - yes) ** 2
        )
        rate = (mass * probe).sum(1)
        chunk = out[start : start + len(strength)]
        chunk[:, 0] = before.sum(1)
        chunk[:, 1] = np.where(probe, after, before).sum(1) + cost * rate
        chunk[:, 2] = rate
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite recheck score")
    return out[inverse].reshape(*lambdas.shape, len(FIELDS))

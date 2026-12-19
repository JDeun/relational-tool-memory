"""Use the past calibration set to constrain false corrections at low prevalence."""

import numpy as np


def vertices(low):
    if (
        low.ndim != 2
        or not len(low)
        or low.shape[-1] != 2
        or not np.isfinite(low).all()
    ):
        raise ValueError("One row of strict and old gains per condition")
    points = list(np.eye(3))
    for a, b in low:
        if a * b < 0:
            t = b / (b - a)
            points.append([0.0, t, 1 - t])
    candidates = np.asarray(points)
    valid = (low @ candidates[:, 1:].T >= -1e-12).all(0)
    # The keep vertex always survives, and every constraint plane includes it.
    return candidates[valid]


def mix(rate, performance, low):
    if not ((rate >= 0) & (rate <= 1)).all():
        raise ValueError("Invalid estimated prevalence")
    v = vertices(low)
    perf = np.asarray(performance)
    if perf.shape != (2, 2) or not ((perf >= 0) & (perf <= 1)).all():
        raise ValueError("Expected two pairs of harm and recovery probabilities")
    gain = rate[..., None] * perf[:, 1] - (1 - rate[..., None]) * perf[:, 0]
    score = gain @ v[:, 1:].T
    winner = (score >= score.max(-1, keepdims=True) - 1e-12).argmax(-1)
    return v[winner]

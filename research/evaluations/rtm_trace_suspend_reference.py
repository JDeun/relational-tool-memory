"""Independent pre-observation reference for active and suspended flag states."""

import numpy as np


def _tables():
    # Group orientation is unknown. Marginalize its likelihood and the rate
    # before taking logs; the predictive disagreement itself is never tempered.
    grids = (np.arange(3, 13) / 100, np.arange(32, 51) / 100, np.array([0.5]))
    logs = np.zeros((9, 9, 3))
    disagreement = np.empty(3)
    for index, grid in enumerate(grids):
        rates = np.concatenate([grid, 1 - grid])
        for a in range(9):
            for b in range(9 - a):
                logs[a, b, index] = np.log(np.mean(rates**a * (1 - rates) ** b))
        disagreement[index] = np.mean(2 * grid * (1 - grid))
    return logs, disagreement


def _scalar(value):
    a = np.asarray(value)
    if a.ndim != 0 or a.dtype.kind not in "iuf" or not np.isfinite(a):
        raise ValueError("Expected a finite real scalar")
    return float(a)


def reference(keys, counts, active, win, beta, forget=False):
    """Return state probabilities and peer disagreement before each group.

    State indices 0..5 are flag-major, bit-minor. Indices 6..11 retain the
    identity of the suspended state. Forgetting affects reactivation only.
    """
    keys, counts, active = map(np.asarray, (keys, counts, active))
    if (
        keys.ndim != 3
        or keys.shape[1:] != (24, 3)
        or not len(keys)
        or keys.dtype.kind not in "biu"
        or not ((keys == 0) | (keys == 1)).all()
    ):
        raise ValueError("Expected three binary flags for each of 24 groups")
    if (
        counts.shape != (len(keys), 24, 2)
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
        or np.any(counts > 8)
        or np.any(counts.sum(-1) > 8)
    ):
        raise ValueError("Expected AB and BA counts totaling at most eight")
    if (
        active.shape != (4,)
        or active.dtype.kind not in "iuf"
        or not np.isfinite(active).all()
        or np.any(active <= 0)
        or abs(active.sum(dtype=float) - 1) > 1e-12
    ):
        raise ValueError(
            "Expected four positive active transition probabilities summing to one"
        )
    win, beta = _scalar(win), _scalar(beta)
    if not 0 < win < 1 or not beta > 0 or not isinstance(forget, (bool, np.bool_)):
        raise ValueError(
            "Invalid reactivation probability, evidence exponent or forgetting mode"
        )

    stay, flip, move, sleep = active.astype(float)
    live = np.full((6, 6), move / 4)
    states = np.arange(6)
    live[states, states] = stay
    live[states, states ^ 1] = flip
    logs, mismatch = _tables()
    n = len(keys)
    history = np.empty((n, 24, 12))
    prediction = np.empty((n, 24))
    category = np.full((n, 12), 2, dtype=np.int8)
    current = np.zeros((n, 12))
    current[:, :6] = 1 / 6
    for t in range(24):
        category[:, :6] = keys[:, t, states // 2] != (states % 2)
        history[:, t] = current
        prediction[:, t] = (current * mismatch[category]).sum(axis=1)
        if t == 23:
            break
        ab, ba = counts[:, t].T
        score = np.take_along_axis(logs[ab, ba], category, axis=1)
        # Subtract a shared log likelihood on the current support before
        # exponentiation so a sharply tempered observation remains normalizable.
        high = np.where(current > 0, score, -np.inf).max(axis=1, keepdims=True)
        with np.errstate(over="ignore", under="ignore"):
            likelihood = np.exp(np.minimum(score - high, 0) * beta)
        weighted = current * likelihood
        weighted /= weighted.sum(axis=1, keepdims=True)
        awake, dormant = np.split(weighted, 2, axis=1)
        returning = dormant.mean(axis=1, keepdims=True) if forget else dormant
        current[:, :6] = awake @ live + win * returning
        current[:, 6:] = sleep * awake + (1 - win) * dormant
    return history, prediction

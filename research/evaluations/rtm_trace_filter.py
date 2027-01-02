"""Sequential peer mismatch forecasts from count evidence and a hidden flag."""

import numpy as np


def _transition():
    # The first six states are (flag 0, bit 0), (flag 0, bit 1), ..., then null.
    matrix = np.full((7, 7), 0.005)
    i = np.arange(6)
    matrix[i, i] = 0.92
    matrix[i, i ^ 1] = 0.025
    matrix[:6, 6] = 0.035
    matrix[6, :6] = 0.025
    matrix[6, 6] = 0.85
    return matrix


def _tables(*grids):
    """Integrate each group rate, including a fresh unknown direction."""
    a, b = np.indices((9, 9))[..., None, :, :]
    likelihood = []
    mismatch = []
    for grid in grids:
        f = np.asarray(grid, dtype=float)[:, None, None]
        orient = (1 - f) ** a * f**b
        likelihood.append(((orient + orient.swapaxes(1, 2)) / 2).mean(0))
        mismatch.append(np.mean(2 * f * (1 - f)))
    return np.stack(likelihood, axis=-1), np.asarray(mismatch)


def _forecast(match, counts, tables, transition):
    # category 0 = matching active flag, 1 = other, 2 = no active flag.
    emission, expected = tables
    n = len(match)
    size = 6 if transition is None else 7
    posterior = np.zeros((n, size))
    posterior[:, :6] = 1 / 6
    category = np.full((n, size), 2, dtype=np.int8)
    out = np.empty((n, 24))
    for t in range(24):
        category[:, :6] = ~match[:, t]
        out[:, t] = np.sum(posterior * expected[category], axis=-1)
        # Only completed groups provide counts. The update concerns the
        # current state, while the transition predicts the next one.
        likelihood = emission[counts[:, t, 0], counts[:, t, 1]]
        posterior *= np.take_along_axis(likelihood, category, axis=1)
        posterior /= posterior.sum(-1, keepdims=True)
        if transition is not None:
            posterior = posterior @ transition
    return out


def predict(keys, counts):
    """Return [stream, group, method] probabilities of two failures disagreeing.

    Method 0 is a seven-state filter. Method 1 uses fixed deployment rates
    and a permanent flag, and is a stable-environment diagnostic only.
    """
    keys, counts = map(np.asarray, (keys, counts))
    if (
        keys.ndim != 3
        or keys.shape[1:] != (24, 3)
        or not len(keys)
        or keys.dtype.kind not in "biu"
        or not ((keys == 0) | (keys == 1)).all()
    ):
        raise ValueError("Expected three binary flags for each of 24 groups per stream")
    if (
        counts.shape != (len(keys), 24, 2)
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
        or np.any(counts > 8)
        or np.any(counts.sum(-1) > 8)
    ):
        raise ValueError("Expected integer AB and BA counts totaling at most eight")
    match = (keys[..., None] == np.arange(2)).reshape(len(keys), 24, 6)
    online = _tables(np.arange(3, 13) / 100, np.arange(32, 51) / 100, [0.5])
    stable = _tables([0.09], [0.47])
    return np.stack(
        (
            _forecast(match, counts, online, _transition()),
            _forecast(match, counts, stable, None),
        ),
        axis=-1,
    )

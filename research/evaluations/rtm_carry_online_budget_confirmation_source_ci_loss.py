"""R5731/32. Costed CI forecasts and paired UTC-hour bootstrap intervals."""

from numbers import Integral

import numpy as np

FIELDS = ("loss", "before", "after", "ask", "top", "prediction")
FEE = 0.02


def _finite(values):
    arr = np.asarray(values)
    if arr.dtype.kind not in "fiu" or not arr.size:
        raise ValueError("Expected a nonempty real array")
    arr = arr.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("Expected finite values")
    return arr


def forecast(p):
    """Return initial probability, expected gross gain, and unfinished posterior."""
    p = _finite(p)
    if (
        p.ndim < 2
        or p.shape[-1] != 3
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(axis=-1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Expected probability triples on the final axis")
    a, b, c = np.moveaxis(p, -1, 0)
    mass = b + c
    # When the model assigns zero mass to unfinished runs, it never asks.
    unfinished = np.divide(c, mass, out=np.zeros_like(c), where=mass > 0)
    gain = a * c * unfinished
    return c, gain, unfinished


def actions(p):
    """Choose checks without access to any realized outcomes."""
    return forecast(p)[1] > FEE


def score(p, y):
    """Score final delay after revealing only early completion for chosen rows."""
    before, gain, unfinished = forecast(p)
    y = np.asarray(y)
    if (
        y.shape != (len(before),)
        or y.dtype.kind not in "iu"
        or not np.isin(y, (0, 1, 2)).all()
    ):
        raise ValueError("Expected one integer class in 0..2 per row")
    ask = gain > FEE
    labels = y.reshape((len(y),) + (1,) * (before.ndim - 1))
    prediction = before.copy()
    prediction[ask] = unfinished[ask]
    prediction[ask & (labels == 0)] = 0.0
    delayed = labels == 2
    initial_error = (before - delayed) ** 2
    final_error = (prediction - delayed) ** 2
    loss = final_error + FEE * ask
    correct = (prediction >= 0.5) == delayed
    return np.stack(
        (loss, initial_error, final_error, ask, correct, prediction), axis=-1
    )


def bootstrap(deltas, start, draws=5000, seed=573200):
    """Paired percentile intervals of row means after resampling whole UTC hours."""
    deltas = _finite(deltas)
    start = np.asarray(start)
    if deltas.ndim < 1 or start.shape != (len(deltas),) or start.dtype.kind not in "iu":
        raise ValueError("Expected one integer POSIX timestamp per row")
    for value, minimum in ((draws, 1), (seed, 0)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < minimum
        ):
            raise ValueError("Invalid bootstrap draw count or seed")
    _, hour, counts = np.unique(start // 3600, return_inverse=True, return_counts=True)
    flat = deltas.reshape(len(deltas), -1)
    sums = np.zeros((len(counts), flat.shape[1]), dtype=np.float64)
    np.add.at(sums, hour, flat)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    draws = int(draws)
    means = np.empty((draws, flat.shape[1]), dtype=np.float64)
    for first in range(0, draws, 256):
        size = min(256, draws - first)
        ids = rng.integers(len(counts), size=(size, len(counts)))
        multiplicity = np.zeros(ids.shape, dtype=np.int64)
        np.add.at(multiplicity, (np.arange(size)[:, None], ids), 1)
        totals = multiplicity @ sums
        means[first : first + size] = totals / (multiplicity @ counts)[:, None]
    if not np.isfinite(means).all():
        raise ArithmeticError("Nonfinite bootstrap means")
    bounds = np.quantile(means, (0.025, 0.975), axis=0)
    return bounds.T.reshape((*deltas.shape[1:], 2))

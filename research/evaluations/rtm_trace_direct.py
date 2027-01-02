"""Prequential direct predictors of peer disagreement from previous group counts."""

import numpy as np

_GRID = np.array([0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
_DISAGREE = 2 * _GRID * (1 - _GRID)
_DISCOUNT = 2 ** (-1 / 6)


def _log_evidence():
    # Integrate out the group's unknown orientation. Combinatorial factors
    # and the likelihood of the total failures are common to all candidates.
    a = np.arange(9)[:, None, None]
    b = np.arange(9)[None, :, None]
    return np.log(((1 - _GRID) ** a * _GRID**b + _GRID**a * (1 - _GRID) ** b) / 2)


def _mean_and_log_mass(logs):
    """Posterior mean and log evidence under a uniform discrete prior."""
    shift = logs.max(-1, keepdims=True)
    weights = np.exp(logs - shift)
    mean = (weights @ _DISAGREE) / weights.sum(-1)
    return mean, shift[..., 0] + np.log(weights.mean(-1))


def _predict(keys, counts, table):
    n = len(keys)
    out = np.empty((n, 24, 3), dtype=np.float64)
    # Stream, static/discounted, hypothesized flag, bit value, error grid.
    evidence = np.zeros((n, 2, 3, 2, len(_GRID)))
    pooled = np.zeros((n, len(_GRID)))
    for t in range(24):
        bit = keys[:, t, None, :]
        means, marginal = _mean_and_log_mass(evidence)
        current = np.where(bit, means[..., 1], means[..., 0])
        # One latent flag per stream. Its likelihood uses *both* bit values,
        # including a neutral factor for any value not yet observed.
        score = marginal.sum(-1)
        mass = np.exp(score - score.max(-1, keepdims=True))
        out[:, t, :2] = (current * mass).sum(-1) / mass.sum(-1)
        out[:, t, 2] = _mean_and_log_mass(pooled)[0]

        # Update only after forecasting. The newest completed group has
        # weight one at the next step, regardless of discount.
        latest = table[counts[:, t, 0], counts[:, t, 1]]
        evidence[:, 1] *= _DISCOUNT
        selected = bit[..., None] == np.arange(2)
        evidence += selected[..., None] * latest[:, None, None, None, :]
        pooled += latest
    return out


def predict(keys, counts):
    """Return static BMA, six-group half-life BMA and pooled predictions.

    Inputs describe streams of 24 groups with three binary flags and observed
    (AB, BA) counts. Each prediction precedes the current group's observations.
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
    out = np.empty((len(keys), 24, 3), dtype=np.float64)
    table = _log_evidence()
    # Bound the temporary posterior arrays independently of the stream count.
    for start in range(0, len(keys), 2048):
        rows = slice(start, start + 2048)
        out[rows] = _predict(keys[rows], counts[rows], table)
    return out

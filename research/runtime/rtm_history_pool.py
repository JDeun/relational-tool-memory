"""Infer the short-duration mixture across completed streams without group labels."""

import numpy as np


def pool(log_odds):
    """Uniform mixture proportion, conditionally independent streams, two hypotheses."""
    x = np.asarray(log_odds, dtype=float)
    if x.ndim < 1 or x.shape[0] != 8 or not np.isfinite(x).all():
        raise ValueError("Expected eight finite log likelihood ratios")
    p = np.exp(-np.logaddexp(0, -x))
    grid, weight = np.polynomial.legendre.leggauss(5)
    den = np.zeros_like(x)
    num = np.zeros_like(x)
    for t, w in zip((1 + grid) / 2, weight / 2, strict=True):
        likelihood = (1 - t) * (1 - p) + t * p
        others = w * likelihood.prod(0) / likelihood
        num += t * others
        den += others
    prior = num / den
    return p, prior, prior * p / (prior * p + (1 - prior) * (1 - p))


def completed(log):
    if (
        log.ndim != 3
        or log.shape[0] != 8
        or log.shape[-1] % 2
        or not np.isfinite(log).all()
    ):
        raise ValueError("Expected aligned completed pairs")
    obs = log[..., ::2] + log[..., 1::2]
    totals = np.zeros_like(obs, dtype=float)
    totals[..., 1:] = np.cumsum(obs[..., :-1], axis=-1)
    return np.repeat(totals, 2, axis=-1)

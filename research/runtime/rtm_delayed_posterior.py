"""Delayed Bayesian prevalence updates using only past proposals."""

import numpy as np

RATES = np.array([0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16])


def posterior(counts, table, reset=0.125):
    """Return predictive state weights, before processing each cohort."""
    x = np.asarray(counts)
    t = np.asarray(table, dtype=float)
    if (
        x.ndim != 3
        or x.shape[-1] not in (2, 4)
        or not np.issubdtype(x.dtype, np.integer)
        or (x < 0).any()
        or not (x.sum(-1) == 16).all()
    ):
        raise ValueError("Expected 16 proposals per cohort")
    if (
        t.shape != (2, x.shape[-1])
        or not (t >= 0).all()
        or not np.allclose(t.sum(-1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Expected two calibrated event distributions")
    if not 0 <= reset <= 1:
        raise ValueError("Invalid reset probability")
    t = (1 - 1e-6) * t + 1e-6 / t.shape[1]
    likelihood = (1 - RATES[:, None]) * t[0] + RATES[:, None] * t[1]
    log_evidence = x @ np.log(likelihood.T)
    states = np.empty((*x.shape[:2], len(RATES)))
    prior = np.full((len(x), len(RATES)), 1 / len(RATES))
    for i in range(x.shape[1]):
        states[:, i] = prior
        logp = np.log(prior.clip(min=np.finfo(float).tiny)) + log_evidence[:, i]
        weights = np.exp(logp - logp.max(-1, keepdims=True))
        prior = (1 - reset) * weights / weights.sum(-1, keepdims=True) + reset / len(
            RATES
        )
    return states

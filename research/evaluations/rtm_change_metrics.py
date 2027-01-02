"""Evaluator-only path metrics for three changing Bernoulli tools."""

from math import fsum

import numpy as np


def path_stats(mu, actions):
    """Sum dynamic pseudo-regret and recovery costs on one independent path.

    The evaluator alone has access to the full probability sequence. Count an
    action as optimal if it picks any maximizer. Partial overlaps between old
    and new optimal sets contribute only to unconditional metrics.
    """
    mu = np.asarray(mu)
    actions = np.asarray(actions)
    if mu.ndim != 2 or mu.shape[1] != 3 or not len(mu) or mu.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty real horizon-by-three probability table")
    mu = mu.astype(np.float64, copy=False)
    if not np.isfinite(mu).all() or mu.min() < 0 or mu.max() > 1:
        raise ValueError("probabilities must be finite and in [0, 1]")
    if (
        actions.shape != (len(mu),)
        or actions.dtype.kind not in "iu"
        or actions.min() < 0
        or actions.max() >= 3
    ):
        raise ValueError("expected one integer action in [0, 2] per round")
    boundaries = np.flatnonzero(np.any(mu[1:] != mu[:-1], axis=1)) + 1
    if len(boundaries) and np.any(np.diff(boundaries, prepend=0, append=len(mu)) < 30):
        raise ValueError("each regime on a changing path needs at least 30 rounds")

    best = mu.max(axis=1)
    regret = best - mu[np.arange(len(mu)), actions]
    optimal = regret == 0
    changed = lag = missed = stable = 0
    switch_loss = stable_loss = 0.0
    for t in boundaries:
        old = mu[t - 1] == best[t - 1]
        new = mu[t] == best[t]
        if np.array_equal(old, new):
            stable += 1
            stable_loss += float(regret[t : t + 25].sum())
        elif not np.any(old & new):
            changed += 1
            switch_loss += float(regret[t : t + 25].sum())
            # Window starts 0..20 must fit completely in the 25-round horizon.
            prefix = np.empty(26, dtype=np.int64)
            prefix[0] = 0
            np.cumsum(optimal[t : t + 25], out=prefix[1:])
            hits = np.flatnonzero(prefix[5:] - prefix[:-5] >= 4)
            if hits.size:
                lag += int(hits[0])
            else:
                lag += 25
                missed += 1
    return {
        "regret": float(regret.sum()),
        "changed": changed,
        "lag": lag,
        "missed": missed,
        "switch_loss": switch_loss,
        "stable": stable,
        "stable_loss": stable_loss,
        "tail": float(regret[160:].sum()),
        "optimal": int(optimal.sum()),
    }


def paired_stats(diff, seed):
    """Paired path differences, positive when candidate has lower regret.

    Resample entire paths. The lower leave-one-out mean omits one maximum.
    """
    diff = np.asarray(diff)
    if diff.ndim != 1 or len(diff) < 2 or diff.dtype.kind not in "iuf":
        raise ValueError("expected at least two real paired differences")
    diff = diff.astype(np.float64, copy=False)
    if not np.isfinite(diff).all():
        raise ValueError("expected finite differences")
    draws = np.random.default_rng(seed).choice(diff, size=(4000, len(diff)))
    low, high = np.quantile(draws.mean(axis=1), [0.025, 0.975], method="linear")
    return {
        "mean": fsum(diff) / len(diff),
        "low": float(low),
        "high": float(high),
        "worst": fsum(np.delete(diff, diff.argmax())) / (len(diff) - 1),
    }

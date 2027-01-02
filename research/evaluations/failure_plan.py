"""Bayes decisions from a predicted joint law of cause, X and Y.

Stopping earns N for a correct cause. Probes cost their listed amount and
can each be used at most once. No independence assumption is needed.
"""

import numpy as np


def _observation(obs, batch):
    if obs is None:
        return np.full(batch, -1, dtype=np.int8)
    a = np.asarray(obs)
    if a.shape != (batch,) or not np.all((a == -1) | (a == 0) | (a == 1)):
        raise ValueError("Expected one -1, 0 or 1 per observation")
    return a


def _scores(joint, n, costs, x, y):
    p = np.asarray(joint, dtype=np.float64)
    reward = np.asarray(n, dtype=np.float64)
    cost = np.asarray(costs, dtype=np.float64)
    if p.ndim != 4 or p.shape[1:] != (3, 2, 2):
        raise ValueError("Expected joint shape (batch, 3, 2, 2)")
    batch = len(p)
    if reward.shape != (batch,) or cost.shape != (batch, 2):
        raise ValueError("Expected n (batch,) and costs (batch, 2)")
    if any(not np.isfinite(a).all() or (a < 0).any() for a in (p, reward, cost)):
        raise ValueError("Weights, rewards and costs must be finite and nonnegative")
    if not p.any(axis=(1, 2, 3)).all():
        raise ValueError("Each row needs positive total mass")
    x = _observation(x, batch)
    y = _observation(y, batch)
    outcomes = np.arange(2)
    if np.any(x >= 0):
        p = p * ((x[:, None] == outcomes) | (x[:, None] == -1))[:, None, :, None]
    if np.any(y >= 0):
        p = p * ((y[:, None] == outcomes) | (y[:, None] == -1))[:, None, None, :]
    # Zero posterior mass gives zero utility to all stops. With nonnegative
    # costs this yields the documented deterministic fallback.
    mass = p.sum(axis=(1, 2, 3), keepdims=True)
    if not np.isfinite(mass).all():
        raise ValueError("Total mass overflowed")
    p = p / np.where(mass > 0, mass, 1.0)
    stop = reward[:, None] * p.sum(axis=(2, 3))
    leaf = p.max(axis=1)

    def probe(first, second, axis, seen_first, seen_second):
        # Work in probability-weighted values, avoiding division by zero at
        # unreachable children. 'axis' sums away the second probe's outcome.
        after_first = p.sum(axis=axis)
        settle = reward[:, None] * after_first.max(axis=1)
        use_second = reward[:, None] * leaf.sum(axis=axis - 1) - cost[
            :, second, None
        ] * after_first.sum(axis=1)
        child = np.where(
            seen_second[:, None] == -1, np.maximum(settle, use_second), settle
        )
        return np.where(seen_first == -1, child.sum(axis=1) - cost[:, first], -np.inf)

    scores = np.column_stack((stop, probe(0, 1, 3, x, y), probe(1, 0, 2, y, x)))
    return scores, reward


def plan(joint, n, costs, x=None, y=None):
    """Choose one action per row, conditioning only on observations received.

    joint[b,c,x,y] contains nonnegative probabilities (normalized per row),
    n[b] is the reward for the correct cause and costs[b] lists X,Y prices.
    Observations x[b], y[b] use -1 for unseen, or None for an unseen batch.
    Return 0, 1 or 2 to stop with that cause, 3 for X or 4 for Y. Already
    incurred costs are sunk. Among actions within 1e-12*N of the best value,
    prefer the smallest code. A zero-mass observation stops with cause 0.
    """
    scores, reward = _scores(joint, n, costs, x, y)
    cutoff = scores.max(axis=1) - 1e-12 * reward
    return (scores >= cutoff[:, None]).argmax(axis=1)


def value(joint, n, costs):
    """Return optimal expected net reward before any probes, without tie snapping."""
    scores, _ = _scores(joint, n, costs, None, None)
    return scores.max(axis=1)

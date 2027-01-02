"""R5811. Integrate decisions based on a noisy diagnostic over the R5807 population."""

from collections import Counter
from functools import cache

import numpy as np
import rtm_failure_log_ceiling as ceiling

task = ceiling.task


def _unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("Expected finite nonzero vectors for cosine similarity")
    return x / norm


def char_features(messages):
    """L2-normalized counts of overlapping, case-sensitive Unicode trigrams."""
    messages = np.asarray(messages)
    if messages.shape != (8, 2) or not all(isinstance(s, str) for s in messages.flat):
        raise ValueError("Expected eight pairs of diagnostic strings")
    counts = [Counter(s[i : i + 3] for i in range(len(s) - 2)) for s in messages.flat]
    vocab = sorted(set().union(*counts))
    x = np.array([[row[gram] for gram in vocab] for row in counts], dtype=float)
    return _unit(x.reshape(8, 2, len(vocab)))


def centroid(data):
    """Fit two centers on four development pairs, then use cosine for every probe."""
    x = np.asarray(data)
    if x.ndim != 3 or x.shape[:2] != (8, 2) or x.dtype.kind not in "iuf":
        raise ValueError("Expected a real [8,2,d] feature array")
    x = x.astype(np.float64, copy=False)
    centers = _unit(x[:4].mean(axis=0))
    gap = _unit(x) @ (centers[1] - centers[0])
    return 1 / (1 + np.exp(-10 * gap))


@cache
def _population():
    _, _, mass, base = ceiling.population()
    return mass, base


def assess(probabilities, error):
    """Score P(log on) for [off message, on message] with a fixed 25% assumed flip.

    The actual flip rate affects only the integration over log meanings and causes.
    The cost vector is conditional on history, before the log or check is observed.
    """
    p = np.asarray(probabilities)
    if (
        p.shape[-1:] != (2,)
        or p.dtype.kind not in "iuf"
        or not ((p >= 0) & (p <= 1)).all()
        or np.ndim(error) != 0
        or error not in (0.25, 0.5)
    ):
        raise ValueError("Expected probability pairs and actual flip rate 0.25 or 0.5")
    shape = p.shape[:-1]
    pairs = p.astype(np.float64, copy=False).reshape(-1, 2)
    mass, base = _population()
    n = len(mass)
    actions = np.empty((len(pairs), 2, n), np.uint8)
    cost = np.zeros((len(pairs), n))
    rates = np.zeros((len(pairs), 3))
    targets = task.PAIRS
    # Skip gives the same observation in every world. Each paid action reveals
    # exactly one bit, leaving any worlds with that same bit indistinguishable.
    reports = np.vstack((np.zeros(3, dtype=np.uint8), targets.T))
    for meaning in (0, 1):
        actual = base * np.where(targets[:, 0] == meaning, 1 - error, error)
        chance = actual.sum(axis=1)
        for start in range(0, len(pairs), 32):
            batch = slice(start, start + 32)
            on = 0.25 + 0.5 * pairs[batch, meaning, None, None]
            posterior = base * np.where(targets[:, 0], on, 1 - on)
            posterior /= posterior.sum(axis=-1, keepdims=True)
            choice = task.choose(posterior)
            actions[batch, meaning] = choice
            rates[batch] += (choice[..., None] == np.arange(3)).transpose(0, 2, 1) @ (
                mass * chance
            )
            cost[batch] += task.FEE * (choice != 0) * chance
            reply = reports[choice]
            for cause, truth in enumerate(targets):
                compatible = reply == reply[..., cause, None]
                weights = posterior * compatible
                forecast = (weights @ targets) / weights.sum(-1, keepdims=True)
                cost[batch] += actual[:, cause] * ((forecast - truth) ** 2).mean(-1)
    np.testing.assert_allclose(rates.sum(-1), 1, atol=1e-12, rtol=0)
    return {
        "risk": (cost @ mass).reshape(shape),
        "rates": rates.reshape(*shape, 3),
        "actions": actions.reshape(*shape, 2, n),
        "cost": cost.reshape(*shape, n),
    }

"""Independent external calculation of the learned alias posterior in NumPy."""

from itertools import combinations, permutations
from math import comb

import numpy as np


def _sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def _edges(x, rate):
    """Accumulate emission log probabilities on every alias-role edge and class."""
    share = x.mean(axis=-1, keepdims=True)
    likelihood = (1.0 - rate) * x[..., None] + rate * share[..., None]
    return np.log(likelihood).sum(axis=1)


def _memory(previous, sharp):
    # Scaling in log space avoids materializing an unnormalized matrix of tiny values.
    log_m = np.exp(sharp) * previous.mean(axis=-1)
    for axis in [-1, -2] * 6 + [-1]:
        log_m -= np.logaddexp.reduce(log_m, axis=axis, keepdims=True)
    return np.exp(log_m)


def _rates(x, memory, w, mode):
    a = x.mean(axis=-1, keepdims=True)
    local = np.concatenate((a, 1.0 - a), axis=-1)
    h = local @ w["local.weight"].T + w["local.bias"]
    alignment = (x * memory[:, None]).sum(axis=-1, keepdims=True) - a
    concentration = np.square(memory).sum(axis=-1, keepdims=True) - 1.0 / x.shape[-1]
    read = np.concatenate(
        (alignment, np.broadcast_to(concentration[:, None], a.shape)), axis=-1
    )
    g = read @ w["read.weight"].T
    if mode == "inside":
        hidden = np.tanh(h + g)
    elif mode == "late":
        hidden = np.tanh(h) + g
    elif mode == "off":
        hidden = np.tanh(h)
    elif mode == "reverse":
        hidden = np.tanh(h - g)
    else:
        raise ValueError(f"Unknown mode {mode!r}")
    return _sigmoid(w["noise"] + hidden @ w["out.weight"].T)


def replica(old, recent, weights, mode="inside"):
    """Return [batch, n!] probabilities in lexicographic alias-to-role order."""
    old = np.asarray(old, dtype=np.float64)
    recent = np.asarray(recent, dtype=np.float64)
    w = {key: np.asarray(value, dtype=np.float64) for key, value in weights.items()}
    n = old.shape[-1]
    rows = np.arange(n)
    orders = np.array(list(permutations(range(n))), dtype=np.intp)
    previous = _edges(old, _sigmoid(w["noise"]))
    memory = _memory(previous, w["sharp"])
    rates = _rates(recent, memory, w, mode)
    current = _edges(recent, rates[..., None, :])

    # Under a uniform initial order its common mass cancels in normalization.
    # Build each predecessor directly by switching two assigned edges.
    unchanged = previous[:, rows, orders]
    prior = unchanged.sum(axis=2) - np.logaddexp(0.0, w["swap"])
    log_pair = -np.logaddexp(0.0, -w["swap"]) - np.log(comb(n, 2))
    for i, j in combinations(range(n), 2):
        changed = unchanged.copy()
        changed[:, :, i] = previous[:, i, orders[:, j]]
        changed[:, :, j] = previous[:, j, orders[:, i]]
        prior = np.logaddexp(prior, changed.sum(axis=2) + log_pair)
    log_mix = w["mix"] - np.logaddexp.reduce(w["mix"])
    joint = prior + current[:, rows, orders].sum(axis=2) + log_mix
    logits = np.logaddexp.reduce(joint, axis=-1)
    return np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True))

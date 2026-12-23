"""Exact local mixture and protected logistic routing for three distinct probes."""

import numpy as np


def _agreement_table():
    """P(first receipt correct) given count and own probe, under the R9008 prior.

    The preferred receipt position is fair. Conditional on its reliability and
    position, each source independently matches the first receipt with chance q.
    Marginalize the six equiprobable q values and the eight local error masks.
    As in R9008, other groups' replies are unobserved in this local posterior.
    """
    q = np.array([0.9, 0.1, 0.7, 0.3, 0.5, 0.5])
    errors = (np.arange(8)[:, None] >> np.arange(3)) & 1
    # A specified mask with e errors permits C(21, 6-e) global completions.
    ways = np.array([54264, 20349, 5985, 1330])[errors.sum(1)]
    table = np.full((4, 3), np.nan)
    for k in range(4):
        # Exchangeability lets us put the k confirming replies first.
        truth = (np.arange(3) < k) ^ errors
        n = truth.sum(1, keepdims=True)
        mass = ways[:, None] * q**n * (1 - q) ** (3 - n)
        mass /= mass.sum()
        # Columns are disagreement, unprobed, agreement. Impossible cells stay NaN.
        if k < 3:
            table[k, 0] = mass.sum(1) @ truth[:, -1]
        table[k, 1] = mass.sum(0) @ q
        if k > 0:
            table[k, 2] = mass.sum(1) @ truth[:, 0]
    return table


_DIRECT = _agreement_table()
_GROUPS = np.arange(8)[:, None]


def route(history, actions, observed, params, direct):
    """Return P(source B) for each of 64 policies in one world."""
    if (
        history.shape != (64, 2, 3)
        or actions.shape != (8, 3)
        or observed.shape != (8, 3, 3)
        or actions.dtype.kind not in "iu"
        or actions.min() < 0
        or actions.max() > 7
    ):
        raise ValueError("Expected two receipts per policy and three probes per group")
    votes = history[..., 1] == history[..., 2]
    if np.any(votes[:, 0] == votes[:, 1]):
        raise ValueError("Expected conflicting receipts")
    h = 2 * votes[:, 0].reshape(8, 8) - 1
    v = np.zeros((8, 8), dtype=np.int8)
    v[_GROUPS, actions] = 2 * (observed[..., 1] == observed[..., 2]) - 1
    if np.count_nonzero(v) != 24:
        raise ValueError("Probes must use distinct policies within each group")
    own = h * v
    total = own.sum(1, keepdims=True)
    if direct:
        agreement = _DIRECT[(total + 3) // 2, own + 1]
        return np.where(h > 0, agreement, 1 - agreement).ravel()
    # R8999 weights with R9004 protection. Only unprobed policies use peers.
    logits = params[0] * v + params[1] * np.where(v == 0, h * total, 0)
    return 1 / (1 + np.exp(-logits.ravel()))

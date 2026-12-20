"""R5838–5843. Compare context predictions using twelve paired tool blocks."""

from itertools import combinations
from math import fsum

import numpy as np
from rtm_context_predict import ARMS

TOOLS = 12
ITEMS = 4


def _sign_tail(differences):
    """Exact one-sided sign-flip fraction for a positive RTM saving, ties included."""
    # Flipping subset S changes the sum by -2 * sum(S). Test that increment
    # directly to avoid subtracting two rounded totals at a tie.
    count = sum(
        fsum(subset) <= 0
        for n in range(TOOLS + 1)
        for subset in combinations(differences, n)
    )
    return count / (1 << TOOLS)


def metrics(prob, truth, cost):
    """Consume rows in ARMS order and four consecutive questions per tool.

    The two phrasings for each operation are adjacent. Costs are already
    inclusive of any purchased answers. Each comparison shares the RTM row.
    """
    prob = np.asarray(prob, dtype=float)
    truth = np.asarray(truth, dtype=float)
    cost = np.asarray(cost, dtype=float)
    if (
        prob.shape != (len(ARMS), TOOLS * ITEMS)
        or cost.shape != prob.shape
        or truth.shape != (TOOLS * ITEMS,)
        or not np.isin(truth, (0, 1)).all()
        or not ((0 <= prob) & (prob <= 1)).all()
        or not np.isfinite(cost).all()
        or (cost < 0).any()
    ):
        raise ValueError(
            "Expected aligned context probabilities, binary labels and costs"
        )

    pre = ((prob - truth) ** 2).mean(axis=1)
    post = cost.mean(axis=1)
    pairs = prob.reshape(len(ARMS), TOOLS, 2, 2)
    averages = pairs.mean(axis=-1)
    order = (averages[:, :, 0] > averages[:, :, 1]).sum(axis=1)
    votes = pairs > 0.5
    agree = (votes[..., 0] == votes[..., 1]).mean(axis=(1, 2))

    delta = post - post[0]
    paired = (cost - cost[0]).reshape(len(ARMS), TOOLS, ITEMS).mean(axis=-1)
    se = paired.std(axis=1, ddof=1) / np.sqrt(TOOLS)
    sign = np.array([_sign_tail(row) for row in paired])
    return {
        "pre": pre,
        "post": post,
        "order": order,
        "agree": agree,
        "delta": delta,
        "se": se,
        "sign": sign,
        "passes": (delta >= 0.005) & (delta - 2 * se > 0),
        "semantic": (0.25 - pre >= 0.01) & (order >= 9),
    }

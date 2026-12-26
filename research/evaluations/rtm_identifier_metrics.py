"""Integrate over mapping changes, then compare methods on twelve paired tools."""

import numpy as np
import rtm_identifier_policy as policy
from rtm_context_metrics import ITEMS, TOOLS, _sign_tail


def metrics(prob, mask, reply, truth, q=0.25, price=0.04, *, pre_override=None):
    """Score [method, direction, flip, item] branches without pooling them as trials.

    A purchased reply identifies the mapping change, not the correct meaning.
    The method in row zero is the reference for all paired comparisons.
    A complete pre_override can preserve mapping-blind forecasts before checks.
    """
    prob = policy._probabilities(prob)
    mask, reply, truth = map(np.asarray, (mask, reply, truth))
    q, price = policy._scalar(q), policy._scalar(price)
    if not 0 <= q <= 1 or price < 0:
        raise ValueError("Invalid mapping change probability or inspection price")
    if (
        prob.ndim != 3
        or not len(prob)
        or prob.shape[1:] != (2, TOOLS * ITEMS)
        or mask.shape != prob.shape
        or mask.dtype != bool
        or truth.shape != (2, 2, TOOLS * ITEMS)
        or truth.dtype.kind not in "biuf"
        or not np.isin(truth, (0, 1)).all()
        or reply.shape != (len(prob), *truth.shape)
        or reply.dtype.kind not in "biuf"
    ):
        raise ValueError(
            "Misaligned identifier probabilities, answers or binary targets"
        )

    pre = q + (1 - 2 * q) * prob
    if pre_override is not None:
        pre = policy._probabilities(pre_override)
        if pre.shape != prob.shape:
            raise ValueError("Expected a complete unverified forecast for each method")
    selected = np.broadcast_to(mask[:, :, None, :], reply.shape)
    if not np.array_equal(reply, np.where(selected, np.arange(2)[:, None], 2)):
        raise ValueError("Only a requested mapping check may reveal the actual flip")
    unverified = np.broadcast_to(pre[:, :, None, :], reply.shape)
    updated = policy.update(
        np.broadcast_to(prob[:, :, None, :], reply.shape), unverified, selected, reply
    )
    cost = (updated - truth) ** 2 + price * selected

    def marginal(values):
        return ((1 - q) * values[:, :, 0] + q * values[:, :, 1]).mean(axis=1)

    before = marginal((unverified - truth) ** 2).mean(axis=1)
    items = marginal(cost)
    post = items.mean(axis=1)
    tool = items.reshape(len(prob), TOOLS, ITEMS).mean(axis=2)
    paired = (items - items[0]).reshape(len(prob), TOOLS, ITEMS).mean(axis=2)
    delta = post - post[0]
    se = paired.std(axis=1, ddof=1) / np.sqrt(TOOLS)
    return {
        "pre": pre,
        "updated": updated,
        "cost": cost,
        "before": before,
        "post": post,
        "tool": tool,
        "delta": delta,
        "se": se,
        "sign": np.array([_sign_tail(row) for row in paired]),
        "passes": (delta >= 0.005) & (delta - 2 * se > 0),
    }

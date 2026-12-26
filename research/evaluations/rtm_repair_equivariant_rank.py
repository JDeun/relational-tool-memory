"""R6528. Rank rechecks by predicted correction gain without an answer key."""

import numpy as np
import rtm_repair_equivariant_check as check

core = check.core
PINS = core.PINS
io = core.io
REG = "6f0d8851a3c1d6000bcf66dc660bc8647d5a4e99"
DEST = core.data.file(6528, "rank")
RULES = ("value", "magnitude", "combined")


def top(scores, cost):
    # Each independent budget covers the last two axes, including all signs.
    if (
        scores.shape[:-2] != cost.shape
        or not np.isfinite(scores).all()
        or not np.isfinite(cost).all()
        or cost.min() < 0
        or cost.max() > 1
    ):
        raise ValueError("Invalid scores or density")
    rows = scores.reshape(*cost.shape, -1)
    size = rows.shape[-1]
    budget = cost[..., None] * size
    index = (budget.astype(int)).clip(0, size - 1)
    threshold = np.take_along_axis(np.sort(rows, axis=-1)[..., ::-1], index, -1)
    up = rows > threshold
    tied = rows == threshold
    share = (budget - up.sum(-1, keepdims=True)) / tied.sum(-1, keepdims=True)
    p = up + share * tied
    if p.min() < -1e-12 or p.max() > 1 + 1e-12:
        raise ArithmeticError("Invalid inclusion probability")
    p = p.clip(0, 1)
    np.testing.assert_allclose(p.mean(-1), cost, rtol=0, atol=1e-12)
    return p.reshape(scores.shape)


def proxy(q, xy):
    a = q[:, None, None, None] * xy[..., 0]
    b = -(1 - q[:, None, None, None]) * xy[..., 1]
    first = abs(a) >= abs(b)
    d = np.where(first, b - a, a - b)
    value = (abs(d) - np.sign(a + b) * d) * 0.5
    return value, np.maximum(abs(a), abs(b)), np.stack([first, ~first], -1)


def report():
    z = io.load(core.sample.DEST, PINS[6516])
    v = io.load(core.sample.source.previous.score.channel.DEST, PINS[6412])
    xy = v["part"][z["eval"]].sum(-1)
    x = io.load(check.DEST, PINS[6524])
    q = io.load(core.DEST, PINS[6519])["prob"][:, core.routed.GATES.index("routeHalf")]
    budgets = x["cost"][:, 0]
    rows = []
    for j, focus in enumerate(q):
        value, peak, source = proxy(focus, xy)
        np.testing.assert_allclose(
            peak[..., None] * source, x["inspect"][j, 0], rtol=0, atol=1e-12
        )
        included = np.stack([top(s, budgets[j]) for s in (value, peak)])
        rows.append(
            np.concatenate([included[..., None] * source, x["inspect"][j, 2:3]])
        )
    out = np.stack(rows)
    cost = out.sum(-1).mean((-1, -2))
    error = abs(cost - budgets[:, None])
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    return {
        "run": 6528,
        "registration": REG,
        "sources": [PINS[i] for i in (6412, 6516, 6519, 6524)],
        "rules": RULES,
        "layout": "R6524 inspection probabilities under fixed per-ticket population budgets. Ranked by predicted gain or by magnitude with uniform inclusion of ties, and frozen combined allocation.",
    }, {"inspect": out, "cost": cost, "error": error}


if __name__ == "__main__":
    io.save(DEST, *report())

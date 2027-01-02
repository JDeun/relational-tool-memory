"""R6144. Calibrated costs using exact enumeration of the source error patterns."""

import numpy as np
import rtm_repair_vote_actions as actions
import rtm_repair_vote_check as audit

plan = actions.plan
io = plan.io
PINS = plan.PINS
DEST = plan.file(6144, "vote-score")


def evaluate(layout, v, t, a):
    s = str(layout)
    weights = t["weight" + s]
    first = a["first" + s]
    success = a["success" + s]
    truth = np.where(success, first, ~first)
    # Recover the uncorrupted labels from actual calls, never from reported votes.
    np.testing.assert_array_equal(
        truth, np.broadcast_to(truth[0, 0, :, 0, :][None, None, :, None], truth.shape)
    )
    prices = a["trace" + s]
    count = (prices >= 0).sum(-1)
    used = np.where(prices >= 0, np.asarray(plan.SOURCES[layout])[prices], -1)
    distinct = sum((used == i).any(-1).astype(int) for i in set(plan.SOURCES[layout]))
    p = a["prob" + s][..., None]
    loss = np.where(v["expected"][None, None, :, 0, None, 3:], p, 1 - p) - truth
    fee = float(plan.FEE)
    failure = (~success).mean(-1)
    raw = {
        "failure": failure,
        "brier": (loss**2).mean(-1),
        "purchases": count,
        "sources": distinct,
        "cost": failure + fee * count,
        "sourceCost": failure + fee * distinct,
    }
    # Preserve all true/assumed combinations for the predeclared transfer test.
    return {
        k: np.einsum("ajcm,tm->taj", x, weights) / len(plan.data.CONDITIONS)
        for k, x in raw.items()
    }


def report():
    v = io.load(plan.DEST, PINS[6141])
    t = io.load(actions.env.DEST, PINS[6142])
    a = io.load(actions.DEST, PINS[6143])
    rows = [evaluate(i, v, t, a) for i in range(2)]
    ix = np.arange(4)
    table = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    metrics = {k: z[:, ix, ix] for k, z in table.items()}
    cost = metrics["cost"]
    by_arm = cost.mean(1)
    best = by_arm[:, :4].min(-1)
    savings = best - by_arm[:, 4]
    checked = audit.verify(cost)
    return {
        "run": 6144,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6141, 6142, 6143)],
        "arms": plan.ARMS,
        "passed": bool(checked["passed"].all()),
        "layout": "Each layout, calibrated error, arm. Cross arrays add assumed error after true error. Actual call fees are primary, distinct sources secondary.",
    }, {
        **metrics,
        "saving": savings,
        **checked,
        **{"cross_" + k: x for k, x in table.items()},
    }


if __name__ == "__main__":
    io.save(DEST, *report())

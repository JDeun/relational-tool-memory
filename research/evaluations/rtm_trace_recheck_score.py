"""R6077. Score mixing, replacement, robust recovery and internal advantage."""

import numpy as np
import rtm_trace_recheck_plan as plan
from rtm_trace_return_score import paired

io = plan.io
PINS = plan.PINS
feed = plan.feed
DEST = feed.data.data.file(6077, "recheck-score")
CRITERIA = ("improved", "mixing", "distinguish", "robust", "unique", "predicted")


def evaluate(v, r):
    c = v["choice"]
    reject = r["reject"][:, :, 16:]
    loss = np.where(c, reject[..., 1] + 0.65, reject[..., 0])
    cost = loss.mean(-1)
    gap = cost - cost[:, :1]
    delta, se = paired(gap)
    overall, overall_se = paired(gap.mean(2))
    freq = c.mean(-1)
    response, err = paired(freq[:, :, 1] - freq[:, :, 0])
    distinguish = (response[:, 0] >= 0.2) & (response[:, 0] > 2 * err[:, 0])
    safe = delta.min(-1) >= -0.05
    improved = (
        safe[:, 1] & (delta[:, 1, 3] >= 0.05) & (delta[:, 1, 3] > 2 * se[:, 1, 3])
    )
    mixing = (overall[:, 3] >= 0.01) & (overall[:, 3] > 2 * overall_se[:, 3])
    robust = (
        distinguish
        & safe[:, 2]
        & (delta[:, 2, 1] >= 0.05)
        & (delta[:, 2, 1] > 2 * se[:, 2, 1])
    )
    direct = (
        safe[:, 7:]
        & (overall[:, 7:] >= 0.05)
        & (overall[:, 7:] > 2 * overall_se[:, 7:])
    )
    unique = robust & direct.all(-1)
    predicted = (delta[:, 1, 3] > 0) & (delta[:, 1, 1] < 0)
    return {
        "cost": cost,
        "mean": cost.mean(-1),
        "loss": loss,
        "delta": delta,
        "se": se,
        "overall": overall,
        "overallSE": overall_se,
        "response": response,
        "responseSE": err,
        "share": freq.mean(-1),
        "weightByTime": v["weight"].mean(-2),
        "switches": (c != c[:, :1]).sum((-2, -1)),
        "improved": improved,
        "mixing": mixing,
        "robust": robust,
        "unique": unique,
        "distinguish": distinguish,
        "predicted": predicted,
    }


def report():
    v = io.load(plan.DEST, PINS[6076])
    for name, a in plan.report()[1].items():
        np.testing.assert_array_equal(v[name], a)
    r, _, _ = feed.held(io.load(feed.data.DEST, PINS[6039]))
    metrics = evaluate(v, r)
    return {
        "run": 6077,
        "registration": feed.REG,
        "sources": [PINS[n] for n in (6039, 6076)],
        "arms": plan.ARMS,
        "worlds": feed.WORLDS,
        "layout": "Mean group cost in groups 17 to 24. Positive delta favors adaptive. Overall averages conditions inside each paired stream.",
        **{name: bool(metrics[name].all()) for name in CRITERIA},
    }, {**r, **metrics}


if __name__ == "__main__":
    io.save(DEST, *report())

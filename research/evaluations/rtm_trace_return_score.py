"""R6071. Paired test of benefit when old relations return and harm when replaced."""

import numpy as np
import rtm_trace_return_plan as plan

feed = plan.feed
io = plan.io
PINS = plan.PINS
DEST = feed.data.data.file(6071, "return-score")


def paired(v):
    return v.mean(-1), v.std(-1, ddof=1) / np.sqrt(v.shape[-1])


def evaluate(c, reject):
    # Every extra inspection displaces a paid deferral in the high-cost pool.
    loss = np.where(c, reject[..., 1] + 0.65, reject[..., 0])
    cost = loss.mean(-1)
    delta, se = paired(cost - cost[:, :1])
    freq = c.mean(-1)
    response, uncertainty = paired(freq[:, :, 1] - freq[:, :, 0])
    correct = (response[:, 0] >= 0.2) & (response[:, 0] > 2 * uncertainty[:, 0])
    beats = (
        (delta[:, :, 1] >= 0.05)
        & (delta[:, :, 1] > 2 * se[:, :, 1])
        & (delta[:, :, [0, 2, 3]].min(-1) >= -0.05)
    )
    return {
        "loss": loss,
        "cost": cost,
        "mean": cost.mean(-1),
        "delta": delta,
        "se": se,
        "share": freq.mean(-1),
        "time": c.mean(-2),
        "response": response,
        "responseSE": uncertainty,
        "robust": correct & beats[:, 1],
        "unique": correct & beats[:, 1:].all(-1),
        "prediction": (delta[:, 1, 1] > 0) & (delta[:, 1, 2] < 0),
        "distinguish": correct,
    }


def report():
    v = io.load(plan.DEST, PINS[6070])
    for key, z in plan.report()[1].items():
        np.testing.assert_array_equal(z, v[key])
    r, _, _ = feed.held(io.load(feed.data.DEST, PINS[6039]))
    values = evaluate(v["choice"], r["reject"][:, :, 16:])
    return {
        "run": 6071,
        "registration": feed.REG,
        "arms": plan.ARMS,
        "worlds": feed.WORLDS,
        "sources": [PINS[n] for n in (6039, 6070)],
        "layout": "Cost per group for groups 17-24, excluding common inspection fees. Positive delta means joint is cheaper.",
        **{
            k: bool(values[k].all())
            for k in ("robust", "unique", "prediction", "distinguish")
        },
    }, {**r, **values}


if __name__ == "__main__":
    io.save(DEST, *report())

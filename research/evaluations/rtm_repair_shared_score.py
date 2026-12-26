"""R6094. Paired costs under shared and localized misbinding."""

import numpy as np
import rtm_repair_shared_actions as actions

plan = actions.plan
data = plan.data
PINS = plan.PINS
io = plan.io
DEST = data.file(6094, "shared-score")


def aggregate(x):
    return np.stack(
        [x[..., 0, :], x[..., 1, :], x[..., 2:6, :].mean(-2), x[..., 6:, :].mean(-2)],
        -2,
    )


def stat(x):
    return x.mean(-1), x.std(-1, ddof=1) / np.sqrt(12)


def evaluate(v):
    exact = v["exact"]
    accuracy = aggregate(exact.mean(-1))
    main = accuracy[:, 0, 0, 1]
    gains = main - accuracy[:, 0, 0, 0]
    delta, se = stat(gains)
    candidate = (
        (delta[:, 1] >= 0.2)
        & (delta[:, 1] > 2 * se[:, 1])
        & (delta[:, [0, 2]].min(-1) >= -0.03)
    )
    diff = main[:, None] - accuracy[:, 1:, 0, 1]
    direct, uncertainty = stat(diff.mean(-2))
    better = (
        (direct >= 0.03) & (direct > 2 * uncertainty) & (diff.mean(-1).min(-1) >= -0.03)
    )
    return {
        "accuracy": accuracy,
        "rate": accuracy.mean(-1),
        "delta": delta,
        "se": se,
        "candidate": candidate,
        "meanAdvantage": direct,
        "meanSE": uncertainty,
        "unique": better.all(-1),
        "switch": aggregate(v["reverse"]).mean(-1),
    }


def report():
    v = io.load(actions.DEST, PINS[6093])
    result = evaluate(v)
    earlier = io.load(data.file(6085, "actions"), PINS[6085])
    return {
        "run": 6094,
        "registration": plan.REG,
        "sources": [PINS[6085], PINS[6093]],
        "worlds": plan.WORLDS,
        "readers": plan.READERS,
        "selectors": plan.RULES,
        "policies": plan.POLICIES,
        "layout": "Mean fraction of successful repairs. Average local masks within a pair before estimating uncertainty. All methods use one probe per four cases.",
        "candidate": bool(result["candidate"].all()),
        "unique": bool(result["unique"].all()),
    }, {**result, "off": earlier["exact"][:, 3].mean((-1, -2))}


if __name__ == "__main__":
    io.save(DEST, *report())

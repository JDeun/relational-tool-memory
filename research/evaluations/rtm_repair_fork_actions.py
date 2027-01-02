"""R6138. Public update from one receipt, then actual held field repairs."""

import numpy as np
import rtm_repair_fork_plan as plan

data = plan.data
io = data.io
PINS = data.PINS
DEST = data.data.file(6138, "fork-actions")


def update(old, query, keep, index, yes):
    outcomes = plan.predictions(np.concatenate([old, query]))
    agree = outcomes[:, index].T == yes[:, None]
    remaining = keep & agree
    if not remaining.any(1).all():
        raise ValueError("Selected observation disconfirmed every surviving hypothesis")
    return remaining, (
        remaining.astype(int) @ plan.predictions(query).astype(int)
    ) / remaining.sum(1, keepdims=True)


def report():
    a = io.load(data.DEST, PINS[6136])
    v = io.load(plan.DEST, PINS[6137])
    for key, value in plan.decide(a["old"], a["query"], a["stored"]).items():
        np.testing.assert_array_equal(v[key], value)
    x = np.concatenate((a["old"], a["query"]))
    index = v["selected"]
    if not ((index[:, 0] < 8) & (index[:, 1] >= 8)).all():
        raise ValueError("Unexpected probe location")
    pairs = data.data.identical.pairs()
    readings = []
    for i, (k, r, _) in enumerate(data.CONDITIONS):
        readings.append([data.call(pairs[k], r, x[j], 4, 0) for j in index[i]])
    receipt = np.asarray(readings)
    survivors = []
    prob = [v["first"]]
    for arm in (0, 1):
        kept, p = update(
            a["old"], a["query"], v["keep"], index[:, arm], receipt[:, arm] == ""
        )
        survivors.append(kept)
        prob.append(p)
    prob = np.stack(prob, 1)
    held = np.arange(8)[None] != (index[:, 1, None] - 8)
    repairs = []
    for i, (k, r, _) in enumerate(data.CONDITIONS):
        repairs.append(
            [
                [
                    data.call(pairs[k], r, a["query"][j], 2, int(prob[i, h, j] < 0.5))
                    for j in np.flatnonzero(held[i])
                ]
                for h in range(3)
            ]
        )
    return {
        "run": 6138,
        "registration": data.REG,
        "sources": [PINS[6136], PINS[6137]],
        "arms": ["none", "revisit", "distinguish"],
        "layout": "Two independent one-inspection budgets. All three repair arms exclude the query setting used by the distinguishing intervention. Empty receipt means success.",
    }, {
        "probe": receipt,
        "keep": np.stack(survivors, 1),
        "prob": prob,
        "held": held,
        "repair": np.array(repairs),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

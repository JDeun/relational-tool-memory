"""R6193. Freeze blind state-dependent decisions, separate from the schedule."""

import numpy as np
import rtm_repair_write_score as source

prior = source.prior
io = source.io
PINS = source.PINS
data = source.plan.data
REG = "82665dfbddd9612e00fc9b6129a65b1c9ea236a4"
DEST = data.file(6193, "switch-plan")
COHORTS = source.plan.COHORTS
HAZARD = 0.02
ARMS = (
    "mix",
    "hard",
    "off",
    "external",
    "logistic",
    "outside",
    "counts",
    "double",
    "nodecay",
)
DENSE = ("external129", "logistic129", "double129")


def schedule():
    t = np.arange(128)
    normal = np.zeros_like(t)
    rows = np.stack([normal, t >= 40, (t >= 40) & (t < 88)])
    return np.stack((rows, 1 - rows), 1).reshape(6, 128).astype(np.int8)


def choose(x, p, pre):
    fixed = x[pre + "_action"]
    more = p[pre + "12"]
    return np.concatenate(
        (fixed[:, :, [0, 1, 3]], more[:, :, [0, 2, 3, 4, 5]], fixed[:, :, :1]), axis=2
    )


def report():
    x = io.load(source.actions.DEST, PINS[6188])
    p = io.load(prior.policy.DEST, PINS[6179])
    out = {"grid": p["w12"], "fine": np.linspace(0, 1, 129), "schedule": schedule()}
    for pre in COHORTS:
        prob = p[pre + "_prob"]
        out[pre + "_action"] = choose(x, p, pre)
        out[pre + "_dense"] = prior.policy.decisions(prob[:, :, [0, 2, 5]], out["fine"])
        witness = prob[0, 0, 5]
        np.testing.assert_array_equal(
            prob[:, :, 5], np.broadcast_to(witness, prob[:, :, 5].shape)
        )
        out[pre + "_witness"] = witness
    return {
        "run": 6193,
        "registration": REG,
        "sources": [PINS[n] for n in (6188, 6179)],
        "arms": ARMS,
        "dense": DENSE,
        "hazard": HAZARD,
        "layout": "Policies by seed, model, arm, visible row and prior state. All share the same normal-direction direct forecast for updates. Schedule rows alternate initial orientations within stable, switch and return. Only the evaluator uses schedules.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())

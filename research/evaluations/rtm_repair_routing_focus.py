"""R6472. Isolate topic classification, confidence and action switching."""

import numpy as np
import rtm_repair_routing_score as score

io = score.io
PINS = score.PINS
DEST = score.data.file(6472, "focus")
ROUTES = ("centered-soft", *score.policy.GATES)
READS = (24, 28, 29, 30, 31, 32, 33)


def calibration(q, topic):
    target = 1.0 - topic
    correct = 0.5 + 0.5 * np.sign(q - 0.5) * (2 * target - 1)
    return {
        "hits": correct.sum(-1),
        "brier": ((q - target) ** 2).mean(-1),
        "highWrong": ((correct == 0) & (abs(q - 0.5) >= 0.25)).sum(-1),
    }


def report():
    p = io.load(score.policy.DEST, PINS[6469])
    y = io.load(score.DEST, PINS[6470])
    _, _, choices, c = score.inputs()
    raw = 1 / (1 + np.exp(-p["text"][:, 8:9].clip(-60, 60)))
    prob = np.concatenate([raw, p["prob"]], 1)
    if tuple(score.policy.HEADS[k] for k in READS) != (
        "soft-centered-sum",
        *score.policy.GATES,
    ):
        raise ValueError("Wrong selectors")
    np.testing.assert_array_equal(choices[:, 0, READS], choices[:, 1, READS])
    fixed = choices[:, 0, READS[1]]
    selected = choices[:, 0, READS]
    changes = (fixed[:, None] != selected).mean((-1, -2, -4))
    net = score.scores(selected - fixed[:, None], y["topic"], c)[0] - 0.61375
    np.testing.assert_allclose(
        net, y["rate"][:, 0, READS] - y["rate"][:, 0, 28:29], atol=1e-12, rtol=0
    )
    return {
        "run": 6472,
        "registration": score.data.REG,
        "sources": [PINS[k] for k in (6441, 6462, 6466, 6469, 6470)],
        "routes": ROUTES,
        "layout": "By model and route. Hits give half for ties. Brier uses probability of topic 0. HighWrong counts errors with assigned probability >=0.75 for the wrong topic. Action changes and net gain relative to hard hidden-probe selection keep both groups separate.",
    }, {"prob": prob, **calibration(prob, y["topic"]), "changes": changes, "gain": net}


if __name__ == "__main__":
    io.save(DEST, *report())

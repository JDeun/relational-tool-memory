"""R9392. Evaluate frozen readers at every source, trust and item without labels."""

import numpy as np
import rtm_repair_memodaymixfit_data as m
from rtm_repair_memodayconfidencepair_policy import table
from rtm_repair_memodaymixfit_fit import heads, states
from rtm_repair_memodayreflect_linear import predict


def scores(raw, new, old):
    previous = table(raw, old)
    out = np.empty((13, 2, 5, 16, 16))
    out[6:12] = previous[[0, 8, 3, 4, 5, 1]]
    out[12] = predict(raw["off"], new, "inside").reshape(16, 16)

    def fill(arm, name, features):
        values = np.stack([predict(a, new, name) for a in features]).reshape(9, 16, 16)
        out[arm, 0] = values[4:]
        out[arm, 1] = values[4::-1]

    for j, (key, a) in enumerate(states(raw, raw["combined"])):
        fill(j, key, a)
        if key == "inside":
            fill(5, "avgZ", a)
        if key == "avgZ":
            fill(4, "inside", a)
    return out


def report():
    saved = m.read(9389)
    out = np.stack(
        [
            scores(m.read(9390 + i), heads(saved, i), m.pair.transfer.fresh.old(k))
            for i, k in enumerate("qg")
        ]
    )
    return {
        "run": 9392,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9269, 9311, 9389, 9390, 9391)],
        "arms": m.ARMS,
        "layout": "Scores by model, arm, side, confidence, context and item.",
    }, {"scores": out}


if __name__ == "__main__":
    m.io.save(m.file(9392, "policy"), *report())

"""R9515. Separate route choice from the predictions conditional on each route."""

import numpy as np
import rtm_repair_memodaytailgate_fit as gate
import rtm_repair_memodaytailselect_fit as m
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayreflect_linear import predict
from rtm_repair_memodaytailgate_policy import choose


def report():
    fitted = m.read(9514)
    margins = np.stack(
        [
            predict(
                m.expand(m.pair.read(9487 + i)), heads(fitted, i), "relevant"
            ).reshape(16, 16)
            for i in (0, 1)
        ]
    )
    source = m.pair.read(9489)["scores"]
    opened = np.stack(
        [choose(base, np.ones((16, 16), bool))[[0, 3, 4, 5]] > 0 for base in source]
    )
    return {
        "run": 9515,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9487, 9488, 9489, 9498, 9514)],
        "arms": m.ARMS,
        "layout": "Answer sign for open and closed routes plus original and expanded gate margins by model, context and item. No history, test labels or aggregation.",
    }, {
        "margin": np.stack([gate.read(9498)["margin"], margins], axis=1),
        "opened": opened,
        "closed": source[:, 6, 4] > 0,
    }


if __name__ == "__main__":
    m.io.save(m.file(9515, "policy"), *report())

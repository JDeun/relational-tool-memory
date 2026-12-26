"""R9368. Apply frozen bilingual readouts without observing direction labels."""

import numpy as np
import rtm_repair_memodayconfidencepair_data as m
from rtm_repair_memodayfocuspair_fit import features
from rtm_repair_memodayreflect_linear import predict


def table(raw, heads):
    def two(a, key):
        return np.stack([predict(x, heads, key) for x in a])

    by = {k: two(a, k) for k, a in features(raw).items()}
    hz = two(raw["z"], "shared")
    off = predict(raw["off"], heads, "shared")
    out = np.empty((len(m.ARMS), 2, 5, 16, 16))
    for s, j in np.ndindex(2, 5):
        w = 4 + j if not s else 4 - j
        p = w / 8

        def mix(y, p=p):
            return p * y[0] + (1 - p) * y[1]

        product, d = (predict(a[w], heads, "shared") for a in raw["combined"])
        scores = [
            product,
            off,
            by["shared"][s],
            by["direct"][s],
            by["post"][s],
            hz[s],
            mix(by["direct"]),
            mix(by["post"]),
            mix(hz),
            d,
            mix(by["shared"]),
            product,
            by["concat"][s],
            by["postConcat"][s],
        ]
        out[:, s, j] = np.stack(scores).reshape(len(m.ARMS), 16, 16)
    return out


def report():
    scores = np.stack(
        [
            table(m.read(n), m.transfer.fresh.old(k))
            for n, k in [(9366, "q"), (9367, "g")]
        ]
    )
    return {
        "run": 9368,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9269, 9311, 9366, 9367)],
        "arms": list(m.ARMS),
        "layout": "Frozen score by model, arm, chosen side, trust 4/8 through 8/8, context and item. Rotated trust is assigned during scoring.",
    }, {"scores": scores}


if __name__ == "__main__":
    m.io.save(m.file(9368, "policy"), *report())

"""R9269. Frozen shared-gate and four direct readers on matched data."""

import numpy as np
import rtm_repair_memodayfocuspair_data as d
import rtm_repair_memodayreflect_linear as linear


def features(panel):
    x, z = panel["x"].astype(float), panel["z"].astype(float)

    def joined(a):
        return np.concatenate([a, np.broadcast_to(a.mean(0), a.shape)], axis=-1)

    return {
        "shared": panel["h"].astype(float),
        "direct": x,
        "post": z,
        "concat": joined(x),
        "postConcat": joined(z),
    }


def fit(panel, labels):
    y = (labels.astype(float) * 2 - 1).transpose(2, 0, 1).reshape(128, 4)
    readers = {}
    for key, states in features(panel).items():
        readers.update(linear.fit(np.vstack(states), y, key, copies=2))
    return readers


def report():
    return {
        "run": 9269,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9267, 9268)],
        "layout": "Five matched standardized ridge readouts, with two language-specific parameter sets per reader. Both source roles receive half weight.",
    }, fit(d.read(9268), d.labels(d.read(9267)["train_index"]))


if __name__ == "__main__":
    d.io.save(d.file(9269, "fit"), *report())

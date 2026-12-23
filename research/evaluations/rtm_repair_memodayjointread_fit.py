"""R9436. Fit separate channels for the residual and the contribution of the block."""

import numpy as np
import rtm_repair_memodayjointread_data as m
from rtm_repair_memodaymixfit_fit import blend, fit


def pairs(training, mixed):
    x = blend(training["x"])
    z = blend(training["z"])
    p = np.arange(9, dtype=float)[:, None, None, None] / 8
    left, right = training["x"].astype(float)
    for term in (
        mixed[0] - x,
        z - x,
        mixed[1] - x,
        x,
        p * (1 - p) * np.abs(left - right),
    ):
        yield np.concatenate((x, term), axis=-1)


def report():
    index = m.pair.focus.read(9267)["train_index"]
    target = blend(np.moveaxis(m.pair.focus.labels(index), -1, 0) * 2.0 - 1.0)
    out = {}
    for i, k in enumerate("qg"):
        train = m.pair.transfer.fresh.training(k)
        mixed = m.previous.read(9387 + i)["combined"]
        for name, states in zip(m.ARMS[:5], pairs(train, mixed), strict=True):
            head = fit(name, states, target)
            out.update({k + "_" + key: a for key, a in head.items()})
    return {
        "run": 9436,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9268, 9310, 9387, 9388)],
        "layout": "Five equal-width, standardized bilingual ridge heads for each backbone. Alpha 0.1 times concatenated width times nine, all trust ticks.",
    }, out


if __name__ == "__main__":
    m.io.save(m.file(9436, "fit"), *report())

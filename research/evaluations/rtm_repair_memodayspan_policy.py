"""R9210. Apply the recorded institution's retrieved source to every path."""

import numpy as np
import rtm_repair_memodayreflect_linear as linear
import rtm_repair_memodayspan_data as d
from rtm_repair_memodayspan_fit import paths
from rtm_repair_memodaytenantflip_policy import direction


def combine(bank, heads, raw):
    signs = direction(bank).astype(int)
    np.testing.assert_array_equal(raw["direction"], signs)
    scores = {}
    for key, xx, shared in paths(raw):
        a, b = (
            linear.predict(x, heads, key if shared else key + letter)
            for x, letter in zip(xx, "AB", strict=True)
        )
        scores[key] = np.where(signs[..., None] > 0, a, b)
    scores["erased"] = np.broadcast_to(
        linear.predict(raw["z17"], heads, "internal"), scores["internal"].shape
    )
    y = np.stack([scores[key] for key in d.ARMS], axis=1)
    return {"direction": signs, "scores": y, "pred": (y > 0).astype(np.int8)}


def report():
    stages = (9206, 9208, 9209)
    return {
        "run": 9210,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in stages],
        "arms": d.ARMS,
        "layout": "Scores and decisions by phase, path, tenant, bilingual slot and report pair.",
    }, combine(*(d.read(k) for k in stages))


if __name__ == "__main__":
    d.io.save(d.file(9210, "policy"), *report())

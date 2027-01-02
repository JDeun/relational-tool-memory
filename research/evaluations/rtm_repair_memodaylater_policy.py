"""R9196. One source per request, choices from the two-hop experience join."""

import numpy as np
import rtm_repair_memodaylater_data as d
import rtm_repair_memodayreflect_linear as linear
from rtm_repair_memodaylater_fit import paths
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
        linear.predict(raw["z20"], heads, "internal20"), scores["internal20"].shape
    )
    y = np.stack([scores[key] for key in d.ARMS], axis=1)
    return {
        "direction": signs,
        "scores": y,
        "pred": (y > 0).astype(np.int8),
        "splitScores": linear.predict(raw["split"], heads, "internal20"),
    }


def report():
    stages = (9192, 9194, 9195)
    return {
        "run": 9196,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in stages],
        "arms": d.ARMS,
        "layout": "Scores and decisions by phase, path, tenant, bilingual slot, report pair. Split cache probe ordered A, B, erased.",
    }, combine(*(d.read(k) for k in stages))


if __name__ == "__main__":
    d.io.save(d.file(9196, "policy"), *report())

"""R9227. Keep the selected external report fixed when intervening inside the MLP."""

import numpy as np
import rtm_repair_memodaygate_data as d
import rtm_repair_memodayreflect_linear as linear
from rtm_repair_memodaygate_fit import paths
from rtm_repair_memodaytenantflip_policy import direction


def combine(bank, heads, raw):
    signs = direction(bank).astype(int)
    np.testing.assert_array_equal(raw["direction"], signs)
    scores = {}
    for key, states in paths(raw):
        name = "gate" if key in ("off", "reverse", "erased") else key
        a, b = (linear.predict(x, heads, name) for x in states)
        scores[key] = np.where(signs[..., None] > 0, a, b)
    y = np.stack([scores[key] for key in d.ARMS], axis=1)
    return {"direction": signs, "scores": y, "pred": (y > 0).astype(np.int8)}


def report():
    keys = (9223, 9225, 9226)
    return {
        "run": 9227,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in keys],
        "arms": d.ARMS,
        "layout": "Clean, damaged, restored by arm, institution, bilingual slot, report pair. Off and reverse keep external source. Erased removes the source from both paths.",
    }, combine(*(d.read(k) for k in keys))


if __name__ == "__main__":
    d.io.save(d.file(9227, "policy"), *report())

"""R6012. Same topics and writers, with reference error disclosed as 25 percent."""

import json

import numpy as np
import rtm_patch_feed as prev

REG = "2caafd0b95e6bfecd37fe741f7221479b1d29950"
d = prev.d
DEST = d.file(6012, "doubt-feed")
STRENGTH = 0.5


def report():
    m = json.loads(prev.DEST.read_text())
    x = d.io.load(prev.DEST, d.PINS[6005])
    for name in m["models"]:
        z = x[name + "_prior"]
        signal = np.array([-STRENGTH, STRENGTH])[:, None]
        x[name + "_axes"][:, :, 0] = (z + signal) / (1 + z * signal)
    return {
        **{k: m[k] for k in ("models", "revisions", "layout")},
        "run": 6012,
        "registration": REG,
        "sources": [d.PINS[6005]],
        "strength": STRENGTH,
    }, x


if __name__ == "__main__":
    d.io.save(DEST, *report())

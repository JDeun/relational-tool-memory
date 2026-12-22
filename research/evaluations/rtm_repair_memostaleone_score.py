"""R8261. Score the same intervention after a single stored example is inverted."""

import numpy as np
import rtm_repair_memostaleone_policy as p
from rtm_repair_memodiscount_metrics import corruption

io, PINS = p.io, p.PINS
LOCK = "1886511bce004223e64ae58ca0d49b025262116a23df7d258c84cb592ae23194"
COMMIT = "d931821eb8c753722a5cd8a23ee38b17d0177a26"
DEST = p.file(8261, "score")


def report():
    if PINS.get(8260) != LOCK:
        raise ValueError("Stale decisions not frozen")
    h = io.load(p.DEST, LOCK)
    base = io.load(p.p.file(8257, "policy"), PINS[8257])
    z = io.load(p.p.file(8258, "score"), PINS[8258])
    a = h["actions"][np.arange(2)[:, None], np.arange(128), z["reply"]]
    return {
        "run": 8261,
        "registration": p.REG,
        "sources": [PINS[8257], PINS[8258], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Stale adaptive minus skip, opposite, noQuery, hard read, and strongest of the 24 corrupted direct readers.",
    }, corruption(a, z["target"], z["keep"], z["group"], base["restored"])


if __name__ == "__main__":
    io.save(DEST, *report())

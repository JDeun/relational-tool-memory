"""R8138. One fresh 99% interval for the four-record mean information gap."""

import numpy as np
import rtm_repair_memooriginrepeat_policy as p
from rtm_repair_memooriginbound_score import risk

io, PINS = p.io, p.PINS
LOCK = "cdf94ac6956ecf206d9a5a5fe4ed9f7197baf1851764fd1821d893a1d1c70fe1"
COMMIT = "fd8302d81698ed8e64f28e14d22fef9a05912b3a"
DEST = p.file(8138, "score")


def interval(x):
    center = x.mean()
    radius = 2 / np.e * np.sqrt(np.log(200) / (2 * len(x)))
    return np.array([center - radius, center + radius])


def report():
    if PINS[8137] != LOCK:
        raise ValueError("Expected preregistered fresh calibration data")
    h = io.load(p.DEST, LOCK)
    if h["belief"].shape != (p.N, 3):
        raise ValueError("Sample size changed")
    values = risk(h["belief"]).mean(1)
    band = interval(values)
    return {
        "run": 8138,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [LOCK],
        "layout": "Single equal-weighted conditional information contrast at four past reports. Two-sided 99 percent Hoeffding bound.",
    }, {
        "values": values,
        "estimate": np.array(values.mean()),
        "band": band,
        "lowerExceeds": np.array(band[0] > 0.01),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

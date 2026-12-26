"""R7284. Check the rational witness independently of the search grid."""

from fractions import Fraction

import numpy as np
import rtm_repair_smallmix_score as s
from rtm_repair_smallmix_check import exact

io, PINS, p = s.io, s.PINS, s.p
DEST = p.file(7284, "verify")


def check(lower, upper, trial):
    if (
        str(lower) != str(trial["lower"])
        or str(upper) != str(trial["upper"])
        or lower > upper
        or bool(trial["excluded"]) != (100 * upper < 1)
    ):
        raise ValueError("Unconfirmed rational bounds")
    return np.asarray([float(lower), float(upper)])


def report():
    idx, f, _, _ = p.prev.inputs()
    counts = io.load(p.prev.DEST, PINS[7279])["slot"][0]
    trial = io.load(s.DEST, PINS[7283])
    prior = io.load(p.DEST, PINS[7282])
    lo, hi = exact(idx, f["state"], f["raw"][0], counts, trial["mix"])
    interval = check(lo, hi, trial)
    k = int(trial["index"])
    np.testing.assert_array_equal(trial["mix"][prior["support"]], prior["grid"][k])
    # Re-check the saved search ordering by cross multiplication. The full
    # grid need not be optimal for the single witness to rule out the target.
    num = list(map(int, trial["numerators"]))
    denom = list(map(int, prior["grid"].sum(-1)))
    if (
        len(num) != len(denom)
        or Fraction(num[k], denom[k] * 256 * p.DEN) != hi
        or any(
            num[i] * denom[k] < num[k] * denom[i]
            or (i < k and num[i] * denom[k] == num[k] * denom[i])
            for i in range(len(num))
        )
    ):
        raise ValueError("Invalid recorded witness")
    return {
        "run": 7284,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7282, 7283)],
        "layout": "Reconstructed finite path fractions and weighted action differences directly from signed votes. Interval is for Qwen's shared slot policies only.",
    }, {"interval": interval, "mix": trial["mix"], "excluded": trial["excluded"]}


if __name__ == "__main__":
    io.save(DEST, *report())

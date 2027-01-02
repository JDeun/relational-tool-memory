"""R6179. Freeze a direction posterior and decisions for every purchased prefix."""

from fractions import Fraction as F

import numpy as np
import rtm_repair_triplet_policy as base

PINS = base.PINS
data = base.data
io = base.io
REG = "8991b6688da41e68caf7164200c4e10d5309777d"
DEST = data.file(6179, "invert-policy")
PREFIX = (12, 4, 24)
BLOCK = 64
READERS = ("joint", "off", "logistic", "outside", "counts", "double")


def posterior(n, k):
    normal = 37**k * 13 ** (n - k)
    reverse = 13**k * 37 ** (n - k)
    return F(normal, normal + reverse)


def decisions(prob, w):
    # 0 replace second, 1 replace first, 2 inspect then accept the report.
    # Prefix counts are the last axis. The exact orientation prior is .5.
    adjusted = prob[..., None] * w + (1 - prob[..., None]) * (1 - w)
    return np.where(
        np.maximum(adjusted, 1 - adjusted) < 0.86, 2, adjusted >= 0.5
    ).astype(np.int8)


def report():
    a = io.load(base.DEST, PINS[6173])
    out = {}
    for n in PREFIX:
        out[f"w{n}"] = np.array([float(posterior(n, k)) for k in range(n + 1)])
    for pre in base.COHORTS:
        p = a[pre + "_prob"][:, :, [0, 3, 6, 7, 8], :]
        direct = p[:, :, -1:]
        doubled = direct**2 / (direct**2 + (1 - direct) ** 2)
        p = np.concatenate([p, doubled], 2)
        out[pre + "_prob"] = p
        out[pre + "_initial"] = p >= 0.5
        out[pre + "_ignore"] = decisions(p, np.array([1.0]))[..., 0]
        for n in PREFIX:
            out[pre + str(n)] = decisions(p, out[f"w{n}"])
    return {
        "run": 6179,
        "registration": REG,
        "source": PINS[6173],
        "readers": READERS,
        "prefix": PREFIX,
        "block": BLOCK,
        "layout": "Seed, model, reader, visible case, prefix agreement count. 0 and 1 choose a field, 2 pays and adopts the inspection. No observed outcome or environment in the plan.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())

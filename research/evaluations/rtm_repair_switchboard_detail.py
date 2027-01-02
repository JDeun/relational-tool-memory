"""R6728. Setting-level, paired-client and post-correction diagnostics."""

import numpy as np
import rtm_repair_switchboard_paths as paths

src = paths.src
io, PINS = src.io, src.PINS
DEST = src.file(6728, "detail")


def report():
    w = io.load(src.DEST, PINS[6721])
    u = io.load(src.file(6722, "policy"), PINS[6722])
    z = io.load(src.file(6724, "score"), PINS[6724])
    y = io.load(src.file(6723, "revise"), PINS[6723])
    active, _ = paths.masks(w)
    both = z["exact"].all(-1, keepdims=True)
    flags = []
    for bit in (2, 1):
        correct = (u["codes"] & bit) == (z["key"] & bit)
        flags.append(paths.average(correct, active))
    delta = z["fixed"].astype(int) - z["bad"].astype(int)
    if delta[..., :37, :].any():
        raise ValueError("Future answer leaked")
    pair = paths.average(both, active)
    return {
        "run": 6728,
        "registration": src.REG,
        "freeze": PINS[6723],
        "sources": [PINS[k] for k in (6721, 6722, 6723, 6724, 6725)],
        "layout": "Mean setting-specific match and both-service success on the changed interval. Counts of repairs, losses and changed predictions after step 36 with the original intervention list fixed. Flip counts per path.",
    }, {
        "flag": np.stack(flags),
        "both": pair,
        "repaired": (delta > 0).sum((-2, -1)),
        "lost": (delta < 0).sum((-2, -1)),
        "changed": (y["bad"] != y["fixed"]).sum((-2, -1)),
        "flips": (u["flip"] >= 0).sum(-1),
        "alteredState": (y["wrongMax"] > 1e-12).sum(-1),
        "restored": np.asarray(not y["fixedMax"].any()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

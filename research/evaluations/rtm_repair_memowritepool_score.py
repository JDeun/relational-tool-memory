"""R8312. Score the three actual writes and eleven matched direct alternatives."""

import numpy as np
import rtm_repair_memowritepool_policy as p
from rtm_repair_memoreadfirst_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "70129433baa9122aa5beba355d178525318bc7b16ad83d7a6e3210ab12bf14ed"
COMMIT = "23e4ca52a956c128ac714342c634b42fc4c51e22"
DEST = p.file(8312, "score")


def one(a, g, z, truth, j):
    ix = z["ix"]
    pos = a["position"][j]
    bit = truth["reply"][j]
    target = truth["target"][np.arange(128), pos]
    direct = a["direct"][j, np.arange(128), bit]
    actions = a["actions"][j, ix[:, :, 1], bit[:, None]]
    y = metrics(
        g["allow"][j, ix],
        actions,
        direct,
        target,
        z["top"][j],
        z["kl"][j],
        z["template"],
    )
    for k in ("counts", "changes", "meanKL", "transfer", "noRead"):
        np.testing.assert_allclose(y[k], z[k][j], atol=1e-12, rtol=0)
    return y


def report():
    if PINS.get(8311) != LOCK:
        raise ValueError("Unfrozen actions")
    a = io.load(p.DEST, LOCK)
    g = io.load(p.h.DEST, PINS[8308])
    z = io.load(p.p.file(8309, "score"), PINS[8309])
    truth = io.load(p.p.p.file(8276, "score"), PINS[8276])
    return {
        "run": 8312,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8276, 8308, 8309, 8311)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Joint success requires both directives correct and action correct on permitted input.",
    }, p.h.stack([one(a, g, z, truth, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())

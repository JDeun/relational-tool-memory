"""R6701. Freeze contribution magnitudes on prior data only."""

import numpy as np
import rtm_repair_retrust_search as old

io = old.io
PINS = old.PINS
REG = "ba64e28f075aa399e93d5b67bc550a3e28860110"
RULES = (
    "random",
    "alternate",
    "entropy",
    "latentVariance",
    "brier",
    "action",
    "brierLimit",
    "actionLimit",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-nextcheck-{label}.json"


DEST = file(6701, "bank")


def load(n, key):
    return io.load(io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{key}.json", PINS[n])


def report():
    prior = load(6591, "replica-trust")
    u = load(6412, "reweight-channel")
    setting = load(6687, "retrust-select")["setting"]
    np.testing.assert_array_equal(setting, [0.5, 1.5, 96])
    mag = abs(u["part"].sum(-1)[prior["observed"][0]])
    q = prior["q"]
    prob = q[:, prior["ticket"][0]]
    a = (prob * mag[..., 0]).ravel()
    b = ((1 - prob) * mag[..., 1]).ravel()
    if (
        a.shape != (46080,)
        or b.shape != a.shape
        or min(a.min(), b.min()) < 0
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Unexpected contribution magnitudes")
    return {
        "run": 6701,
        "registration": REG,
        "rules": RULES,
        "sources": [PINS[k] for k in (6412, 6591, 6687)],
        "layout": "R6591 first scenario. Both models and both populations weighted equally. A and B are unsigned historical contributions for the delayed action-value proxy; q and channel are fixed inputs for reading.",
    }, {"a": a, "b": b, "q": q, "channel": u["part"].sum(-1), "setting": setting}


if __name__ == "__main__":
    io.save(DEST, *report())

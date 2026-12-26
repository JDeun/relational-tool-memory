"""R6381. Evaluate the frozen policies under four observation shifts."""

from itertools import product
from math import comb

import numpy as np
import rtm_repair_cause_balance as balance

support = balance.support
io = balance.io
PINS = balance.PINS
LOCK = "a1c2165c87d54b6b723e248e1c5e6c7324b1d177"
DEST = support.file(6381, "shift")
GRID = np.array(list(product((1, 3), (3, 1))))


def masses(c, z, wrong, weak):
    i, _, bits, e, k = z["context"].T
    split = support.PAIR[i]
    history = np.stack([0 * split, 1 + 0 * split, split, 1 - split], 1)
    truth = support.rule(history, c["kind"], c["mask"], c["reverse"])
    match = (truth == ((bits[:, None] >> np.arange(4)) % 2)[..., None]).sum(1)
    p = (20 - wrong) ** match * wrong ** (4 - match)
    audit = np.asarray([comb(4, int(cnt)) for cnt in k])
    quality = 0
    for r in (weak, 10 - weak):
        quality += (
            r ** k[:, None]
            * (10 - r) ** (4 - k[:, None])
            * np.where(e[:, None] == z["target"], r, 10 - r)
        )
    w = p * quality * audit[:, None] * np.where(c["kind"] == 0, 3, 2)
    if w.sum() != 24 * 20**4 * 10**5 * 2 * 72:
        raise ValueError("Wrong shifted mass")
    return w


def report():
    c = io.load(support.DEST, PINS[6376])
    z = io.load(balance.mixed.DEST, PINS[6378])
    p = io.load(balance.DEST, PINS[6380])
    raw = []
    for error, weak in GRID:
        w = masses(c, z, error, weak)
        values = balance.credits(c, z, w)
        raw.append(
            np.stack([balance.aggregate(values, r, w.sum()) for r in p["policy"]])
        )
    rates = np.stack(raw)
    diff = rates - rates[:, :2].max(1, keepdims=True)
    nominal = p["nominal"] - p["nominal"][:2].max(0)
    checks = np.stack(
        [
            nominal[:, 0] >= 0.005 - 1e-12,
            diff[:, :, 0].mean(0) >= 0.005 - 1e-12,
            diff[:, :, 1:].min((0, 2)) >= -0.01 - 1e-12,
        ],
        1,
    )
    return {
        "run": 6381,
        "registration": balance.REG,
        "freeze": LOCK,
        "methods": balance.NAMES,
        "sources": [PINS[n] for n in (6376, 6378, 6380)],
        "layout": "Error numerator over 20, weaker reliability numerator over 10. Rates by environment, action policy, overall and individual classes. Regret comparator chosen per environment and class.",
    }, {
        "grid": GRID,
        "rate": rates,
        "delta": diff,
        "nominal": nominal,
        "checks": checks,
        "passed": checks.all(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

"""R6164. Plan from visible disagreements only. No clock, regime or outcomes."""

from fractions import Fraction as F

import numpy as np
import rtm_repair_balance_policy as base

REG = "3212fcedc3f840bc1407a5a655e1a9027a432f19"
data = base.data
PINS = data.PINS
io = data.io
DEST = data.file(6164, "window-policy")
WINDOWS = (32, 8, 128)
RATES = (F(1, 20), F(3, 25))
ARMS = ("qwen", "gemma", "counts")
PRICE = F(7, 50)


def law(q):
    # Conditional on the latent orientation, each three-hop estimate is
    # correct with probability r, independently across the two paths.
    r = (1 + (1 - 2 * q) ** 3) / 2
    disagree = 2 * r * (1 - r)
    error_joint = q * r**2 + (1 - q) * (1 - r) ** 2
    return disagree, error_joint


def decide(n, k):
    if n < 0 or not 0 <= k <= n:
        raise ValueError("Bad prior count")
    joint = normal = F(0)
    for q in RATES:
        d, error = law(q)
        weight = d**k * (1 - d) ** (n - k)
        joint += weight * error
        normal += weight * (1 - d)
    return joint / normal, joint > PRICE * normal


def report():
    a = io.load(data.DEST, PINS[6156])
    z = io.load(base.DEST, PINS[6159])
    path = z["paths"][1, data.N :]
    conflict = path.sum(1) == 0

    def read(name):
        x = z[name][1]
        return np.stack([x[0, 0], x[1, 0], x[0, 6]])

    first = read("first")
    existing = read("buy")
    if not np.all(existing == conflict):
        raise ValueError("Unregistered base policy")
    orientation = a["raw"][data.N :] * path[:, 0]
    if not (first[:, ~conflict] == (orientation[~conflict] > 0)).all():
        raise ValueError("Incompatible first decision on path agreement")
    buy = np.stack((existing, existing | ~conflict), 1)
    out = {
        "first": np.repeat(first[:, None, :], 2, axis=1),
        "buy": buy,
        "conflict": conflict,
        "pair": a["pair"][data.N :] - 3,
        "rates": np.array([float(law(q)[0]) for q in RATES]),
    }
    for n in WINDOWS:
        risk, take = zip(*(decide(n, k) for k in range(n + 1)), strict=True)
        out[f"risk{n}"] = np.array(risk, float)
        out[f"take{n}"] = np.array(take)
    return {
        "run": 6164,
        "registration": REG,
        "sources": [PINS[6156], PINS[6159]],
        "arms": ARMS,
        "windows": WINDOWS,
        "layout": "Decision table maps prior conflict count to additional inspection when the current paths agree. Risk includes likelihood of current agreement. Receipt plans are indexed by reader, no override / override, held observation. Counterfactual plans do not include observations.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())

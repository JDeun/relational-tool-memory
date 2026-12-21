"""R6380. Adjust the choice of experiment, keeping receipt decoding fixed."""

import numpy as np
import rtm_repair_cause_mixed as mixed

support = mixed.limit.support
io = support.io
PINS = support.PINS
REG = "99b50c5f28fd3f50bae9e4e2794dfe50db13854e"
DEST = support.file(6380, "balance")
NAMES = ("fromZero", "fromOne", "unweighted", "half", "weighted")


def credits(c, z, w):
    # Twice the correct joint mass for each action and each true class.
    # Compute the final prediction once from the nominal, unweighted posterior.
    counts = np.zeros((len(w), 8, 3), dtype=np.int64)
    sign = 2 * z["target"] - 1
    for j, bit in enumerate(c["answers"]):
        for reply in (0, 1):
            keep = bit == reply
            decision = np.sign((z["weight"] * sign) @ keep.astype(np.int64))
            paid = w * keep * (1 + sign * decision[:, None])
            for k in range(3):
                counts[:, j, k] += paid[:, c["kind"] == k].sum(-1)
    return counts


def aggregate(credit, selection, total):
    blend = np.einsum("rij,ri->j", credit, selection) / total / 2
    return np.r_[blend.sum(), 3 * blend]


def choose(credit, tick):
    utility = 100 * credit.sum(-1) + tick * credit[:, :, 1]
    chosen = utility == utility.max(-1, keepdims=True)
    return chosen / chosen.sum(-1, keepdims=True)


def report():
    c = io.load(support.DEST, PINS[6376])
    z = io.load(mixed.DEST, PINS[6378])
    credit = credits(c, z, z["weight"])
    np.testing.assert_array_equal(credit.sum(-1), 2 * z["utility"][0, :, 1:])
    total = z["weight"].sum()
    base = z["choices"][1:, 0, :, 1:].astype(float)
    base /= base.sum(-1, keepdims=True)
    curves = np.stack([aggregate(credit, choose(credit, t), total) for t in range(201)])
    np.testing.assert_allclose(curves[0], z["rate"][3, 0], atol=1e-13, rtol=0)
    ref = z["rate"][1:3, 0].max(0)
    floor = (curves - ref)[:, 1:].min(-1)
    valid = floor >= -0.0075 - 1e-12
    if valid.any():
        eligible = valid & (curves[:, 0] >= curves[valid, 0].max() - 1e-12)
    else:
        eligible = floor >= floor.max() - 1e-12
    tick = int(np.flatnonzero(eligible)[0])
    rules = np.stack([*base, (base[1] + base[2]) / 2, choose(credit, tick)])
    values = np.stack([aggregate(credit, r, total) for r in rules])
    return {
        "run": 6380,
        "registration": REG,
        "methods": NAMES,
        "tick": tick,
        "sources": [PINS[6376], PINS[6378]],
        "layout": "Credit in twice-mass units by context, action and class. Each curve row uses an additional XOR mass multiplier of row/100. Compare against fixed single-start policies.",
    }, {
        "credit": credit,
        "curve": curves,
        "valid": valid,
        "tick": np.asarray(tick),
        "policy": rules,
        "nominal": values,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

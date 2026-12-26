"""R6393. Bayes limits for a fixed intervention or an optimal single intervention."""

import numpy as np
import rtm_repair_transfer_product as product

score = product.score
io = score.io
PINS = score.PINS
DEST = score.channel.file(6393, "bound")


def bounds(c, z, b, w):
    cell, pick = score.joint_mass(c, z, b, w)
    # Give the reader perfect text, knowledge of the population and the public
    # observations only. Average over the latent mechanism before taking max.
    best = cell.sum(0).max(0)
    same = (pick * best[None]).sum((1, 2)) / w.sum()
    action = best[1:].reshape(8, 2, len(w)).sum(1)
    adaptive = (
        np.stack([action[:4].max(0), action[4:].max(0), action.max(0)]).sum(1) / w.sum()
    )
    return 0.4 + 0.4275 * np.r_[same, adaptive]


def report():
    c, z, b, _, _, _ = score.inputs()
    a = io.load(score.DEST, PINS[6388])
    r = io.load(product.DEST, PINS[6392])
    upper = np.stack(
        [bounds(c, z, b, score.shift.masses(c, z, e, t)) for e, t in score.GRID]
    )
    fixed = r["perfectText"][..., 0]
    competitive = np.maximum(r["rate"].max((0, 1, 2)), a["rate"].max((0, 1, 2)))[..., 0]
    if (upper[:, :6] + 1e-12 < np.maximum(competitive, fixed)).any() or (
        upper[:, 8] + 1e-12 < upper.max(1)
    ).any():
        raise ArithmeticError("Bound violation")
    np.testing.assert_allclose(fixed[0], upper[0, :6], atol=1e-12, rtol=0)
    np.testing.assert_allclose(upper[0, 3], upper[0, -1], atol=1e-12, rtol=0)
    reduction = upper[:, -1] - upper[:, 6:8].max(1)
    effect = fixed[:, -1] - fixed[:, 1:3].max(1)
    return {
        "run": 6393,
        "registration": product.separate.REG,
        "sources": [PINS[k] for k in (6376, 6378, 6380, 6388, 6392)],
        "layout": "Limits with perfect text and correct population parameters. Six fixed inspection policies then best adaptive from zero, from one, and from both. Pooled over mechanisms. Fixed direction estimates may be suboptimal after shifts.",
    }, {
        "upper": upper,
        "fixed": fixed,
        "bestObserved": competitive,
        "adaptiveGain": reduction,
        "weightedGain": effect,
        "multiplier": 2 * r["text"] - 1,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

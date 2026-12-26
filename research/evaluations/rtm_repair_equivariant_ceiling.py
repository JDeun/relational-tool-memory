"""R6527. Attainable conditional success for complete and absent priority information."""

import numpy as np
import rtm_repair_equivariant_score as score

io = score.io
PINS = score.PINS
DEST = score.data.file(6527, "ceiling")
REG = "7d7e25102598ea4669ae9a368b8b5e693294c67e"


def bounds(c, topic, xy):
    # The reward is affine in the action sign. Maximizing over either sign
    # gives the absolute conditional mean. For an unseen, balanced priority,
    # first average the two opposite reward directions, then take the maximum.
    if (
        c.shape != xy.shape
        or c.shape[-2:] != (4, 2)
        or not np.isfinite(c).all()
        or abs(c).max() > 1 + 1e-12
    ):
        raise ValueError("Invalid pair")
    if not np.isin(topic, [0, 1]).all() or topic.mean() != 0.5:
        raise ValueError("Expected balanced priority")
    known = 0.61375 + 0.21375 * abs(c).mean((1, 2, 3))
    unknown = 0.61375 + 0.21375 * abs(c[..., 0] - c[..., 1]).mean((1, 2)) * 0.5
    edge = np.where(topic[:, None, None, None] == 0, c[..., 0], -c[..., 1])
    ideal = np.sign(edge)
    universal = np.broadcast_to(np.sign(edge.mean(0)), ideal.shape)
    split = score.partition(np.stack([ideal, universal]), topic, c, xy)
    np.testing.assert_allclose(
        split[0], np.stack([known, known], -1), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(split[1].mean(-1), unknown, rtol=0, atol=1e-12)
    return known, unknown, split


def report():
    _, z, _, c = score.inputs()
    y = io.load(score.DEST, PINS[6520])
    v = io.load(score.sample.source.previous.score.channel.DEST, PINS[6412])
    xy = v["part"][z["eval"]].sum(-1)
    upper, blind, split = bounds(c, y["topic"], xy)
    gaps = upper[None, None, None, :, None] - y["split"]
    nofocus = score.policy.HEADS.index("noFocus")
    if gaps.min() < -1e-12 or (y["rate"][:, :, nofocus] - blind).max() > 1e-12:
        raise ArithmeticError("Ceiling exceeded")
    direct = y["baseline"][..., 1]
    room = np.stack([gaps[:, :, 2, :, 1], upper - direct], -1)
    feasible = room >= np.array([0.001, 0.01]) - 1e-12
    needed = 2 * (direct + 0.01) - upper
    return {
        "run": 6527,
        "registration": REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6412, 6441, 6513, 6516, 6519, 6520)],
        "layout": "Clean action ceiling by population with known priority and without ticket information. Split by oracle, group, conflict or agreement. Gap to ceiling for each reader and split. Room and feasible compare base agreement and best external overall by model, seed, group. Needed is the minimum conflict success at perfect agreement to exceed external by one point.",
    }, {
        "upper": upper,
        "blind": blind,
        "split": split,
        "gap": gaps,
        "room": room,
        "feasible": feasible,
        "needed": needed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

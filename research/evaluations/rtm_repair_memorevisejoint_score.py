"""R7874. Count helped and harmed decisions at each ablation."""

import numpy as np
import rtm_repair_memorevisejoint_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memorevise_score import RATES

io, PINS = p.io, p.PINS
LOCK = "24f415d15c1ed1d003e44c10509a9fba9c28832f4494c2e6ead421d3af5b640b"
COMMIT = "541f04dff534629eda05eef0a7f3265f0a69265f"
DEST = p.file(7874, "score")


def evaluate(x):
    v = x["vote"]
    if v.shape != (2, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid votes")
    g = np.zeros((2, 16, 4, 17))
    flips = np.zeros((2, 16, 4, 5, 2))
    a, b = np.asarray(RATES).T
    left, right = [0, 0, 0, 10, 0], [10, 11, 15, 16, 4]
    for t, e, f in np.ndindex(2, 2, 2):
        w = (a if e else 1 - a) * (b if f else 1 - b) / 2
        score = (1 + (1 - 2 * t) * v[:, :, :, t ^ e, t ^ f]) / 2
        delta = score[..., left] - score[..., right]
        parts = np.stack([np.maximum(delta, 0), np.maximum(-delta, 0)], -1)
        g += w[:, None] * score.reshape(2, 16, 8, 17).mean(2)[:, :, None]
        flips += w[:, None, None] * parts.reshape(2, 16, 8, 5, 2).mean(2)[:, :, None]
    diff = g[..., left] - g[..., right]
    np.testing.assert_allclose(diff, flips[..., 0] - flips[..., 1], rtol=0, atol=1e-12)
    gain = diff.mean(2)
    a, b = adjusted(gain[..., :2]), adjusted(gain[..., [2, 4]])
    keep = (a <= 0.05).all(1) & (gain[..., :2].mean(1) >= 0.01).all(1)
    useful = (b <= 0.05).all(1) & (gain[..., [2, 4]].mean(1) >= 0.01).all(1)
    return {
        "groups": g,
        "summary": g.mean((1, 2)),
        "flips": flips,
        "gain": gain.mean(1),
        "adjusted": a,
        "againstSum": b,
        "keep": keep,
        "useful": useful,
    }


def report():
    if PINS[7873] != LOCK:
        raise ValueError("Changed controls")
    return {
        "run": 7874,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, environment, readout. Flips are helped/harmed against individuals, joint, sum, individual vs own sum, full vs constant.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())

"""R8202. Audit counterfactual source changes with identical requests and draws."""

import numpy as np
import rtm_repair_memoauditscope_policy as p
from rtm_repair_memoauditroute_check import check
from rtm_repair_memoauditscope_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8202, "verify")


def validate(h, z, score, s):
    env = replay(s)
    eq = np.testing.assert_array_equal
    for k in ("order", "gate", "outside", "inside"):
        eq(h[k][s], env[k])
    for k in ("state", "inversion", "error"):
        eq(score[k], env[k])
    values = h["actions"] == z["target"][None, :, None, :, None]
    total = np.where(z["keep"][:, :, None, :, None], values, False).sum(3)
    ix = env["order"]
    hits = np.empty((2, 8192, 5, 26), int)
    for m, k in np.ndindex(2, 5):
        g = np.repeat(env["gate"][..., k], 8)
        signed = np.where(env["error"], -1, 1) * (2 * z["reply"][m, ix] - 1)
        code = np.where(
            g == 0, 0, np.where(signed * np.choose(g, [0, 1, -1]) > 0, 2, 1)
        )
        hits[m, :, k] = total[m, ix, code]
    eq(hits, score["hits"])
    if s == 0:
        eq(hits[:, :, 0], hits[:, :, 1])
    return check(hits, z["group"][ix], 820004 + s, score)


def report():
    h = io.load(p.DEST, PINS[8200])
    z = io.load(p.previous.p.file(8195, "score"), PINS[8195])
    scores = io.load(p.file(8201, "score"), PINS[8201])
    eq = np.testing.assert_equal
    eq(io.load(p.previous.DEST, PINS[8197])["actions"], h["actions"])
    eq(scores["hits"][0, :, :, 2], scores["hits"][1, :, :, 2])
    eq(h["order"][0], h["order"][1])
    same = ~scores["inversion"][1]
    eq(scores["error"][0][same.repeat(8)], scores["error"][1][same.repeat(8)])
    checked = [
        validate(h, z, {k: v[s] for k, v in scores.items()}, s) for s in range(2)
    ]
    return {
        "run": 8202,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8195, 8197, 8200, 8201)],
        "layout": "Repeated hidden transitions, one-source filters, branch counts, no-shift control and two-axis bootstrap.",
    }, {k: np.stack([x[k] for x in checked]) for k in checked[0]}


if __name__ == "__main__":
    io.save(DEST, *report())

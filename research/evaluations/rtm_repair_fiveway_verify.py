"""R7296. Audit fixed stage alignment, grouped scores, and held-panel fitting."""

import numpy as np
import rtm_repair_fiveway_score as s
from rtm_repair_fiveway_counts import reduce_votes
from rtm_repair_reliant_audit import _vote
from rtm_repair_reproduce import compare
from rtm_repair_reweigh_check import read

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7296, "verify")


def check(data, raw, bank):
    d, _, case, _ = read(data, raw["hidden"])
    values = raw["logits"].astype(float)
    score = values[..., 0] - values[..., 1]
    m = score[..., 0] - score[..., 1]
    first = {44: 24, 17: 1, 23: 1}[len(m)]
    for k in range(4):
        rel = d[1 + k]
        part = case[k + 5]
        e = (part[:, 0] - part[:, 1]) / 2 * (1 - abs(rel))
        a = np.stack([m[0], m[first + k], m[first + 4 + k], rel + e], 1)
        np.testing.assert_array_equal(_vote(a), bank[k, :, :4])
        for i, (g, h) in enumerate(p.base.gain.PAIRS):
            np.testing.assert_array_equal(
                _vote(m[0] + g * rel + h * e), bank[k, :, 4 + i]
            )


def summary(g):
    difference = np.stack([g[..., 2] - g[..., j] for j in (0, 1, 3, 4, 5)], -1)
    delta = difference.mean(2).mean(1)
    omit = np.stack([(5 * delta - difference[:, n].mean(1)) / 4 for n in range(5)])
    status = _vote(difference)
    w = np.stack([(status == value).sum(2).sum(1) for value in (1, 0, -1)], -1)
    passed = np.all(omit > 1e-12, axis=0) & (delta >= 0.01 - 1e-12)
    passed[..., 0] &= delta[..., 0] >= 0.03 - 1e-12
    return {
        "delta": delta,
        "win": w,
        "omit": omit,
        "robust": passed,
        "inspectionGain": (g[2, ..., 2] - g[1, ..., 2]).mean((0, 1)),
    }


def report():
    index, f, mass = s.inputs()
    for i, ((n, src), data) in enumerate(zip(p.PANELS, p.load_data(), strict=True)):
        for j in (0, 1):
            check(data, p.get_raw(n, src, j), f["raw"][i, j])
    t = reduce_votes(index, f, mass)
    t.update(summary(t["group"]))
    compare(io.load(s.DEST, PINS[7295]), t)
    return {
        "run": 7296,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7160, 7294, 7295)],
        "layout": "Every vote and direct setting replayed. Score and omissions independently tallied. Existing probe paths used as fixed inputs.",
    }, {"robust": t["robust"], "calls": t["stats"][:, 2]}


if __name__ == "__main__":
    io.save(DEST, *report())

"""Descriptive checks on the frozen predictions. These do not change any gate."""

from itertools import combinations

import numpy as np
import rtm_repair_memotwin_policy as h
import rtm_repair_memotwinignore_policy as stale
import rtm_repair_memotwintext_policy as words


def best_segments(counts):
    """Intervals of stale prevalence where each internal policy wins on this panel."""
    valid, invalid = counts[:, :3]
    slopes = invalid - valid
    cuts = {0.0, 1.0}
    for i, j in combinations(range(3), 2):
        if slopes[i] != slopes[j]:
            w = float((valid[j] - valid[i]) / (slopes[i] - slopes[j]))
            if 0 < w < 1:
                cuts.add(w)
    out = []
    for lo, hi in zip(sorted(cuts)[:-1], sorted(cuts)[1:], strict=True):
        value = valid + slopes * (lo + hi) / 2
        winners = np.flatnonzero(value == value.max()).tolist()
        if out and winners == out[-1][2]:
            out[-1][1] = hi
        else:
            out.append([lo, hi, winners])
    return out


def inspect(gate, t, z, y, s, j):
    i = np.arange(128)
    first = z["reply"]
    actions = t["actions"][j, i, first]
    actual = y["success"][j]
    keep = z["keep"]
    soft, hard, direct = (actions[..., k] for k in (0, 1, 6))
    right = gate["one"][j, i, first]
    wrong = gate["one"][j, i, first ^ 1]
    h.eq(right, soft)
    h.eq((soft == z["target"])[keep].reshape(128, 7).all(1), actual[:, 0])
    err = ((wrong == z["target"]) | ~keep).all(1)
    switched = (wrong != right) & keep
    direct_only = actual[:, 6] & ~actual[:, 0]
    soft_only = actual[:, 0] & ~actual[:, 6]
    # This is a descriptive decomposition. Changing the conditional reply
    # reuses a stored branch with a clean cache, never persistent mutation.
    return {
        "families": np.stack(
            [
                actual[z["group"] // 8 == lang][:, [0, 1, 4, 6, 7, 8, 9]].sum(0)
                for lang in (0, 1)
            ]
        ).tolist(),
        "gapHardRows": int(((hard != direct) & keep).sum()),
        "gapSoftRows": int(((soft != direct) & keep).sum()),
        "directOnly": int(direct_only.sum()),
        "softOnly": int(soft_only.sum()),
        "wrongThenRight": [
            int(err.sum()),
            int((~err & actual[:, 0]).sum()),
            int((err & ~actual[:, 0]).sum()),
            int(actual[:, 0].sum()),
        ],
        "switchedRows": int(switched.sum()),
        "switchRequests": int(switched.any(1).sum()),
        "mixture": best_segments(s["counts"][j]),
    }


def report():
    io, pins = h.io, h.PINS
    gate = io.load(h.DEST, pins[8335])
    t = io.load(words.DEST, pins[8338])
    z = io.load(h.p.file(8336, "score"), pins[8336])
    y = io.load(words.file(8339, "score"), pins[8339])
    s = io.load(stale.file(8342, "score"), pins[8342])
    return [inspect(gate, t, z, y, s, j) for j in range(2)]


if __name__ == "__main__":
    import json

    print(json.dumps(report()))

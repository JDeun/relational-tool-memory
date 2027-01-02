"""R6641. Independent top-k feasibility and one-fewer checks."""

import numpy as np
import rtm_repair_span_minimum as measure

room = measure.room
io = room.io
PINS = room.PINS
data = room.data
DEST = data.file(6641, "necessary")


def top(x, k):
    if k == 0:
        return 0.0
    return np.partition(x, -k)[-k:].sum(dtype=np.float64)


def report():
    a = io.load(room.DEST, PINS[6639])
    b = io.load(measure.DEST, PINS[6640])
    v, ids, mask, edge = room.panel()
    s = io.load(room.paired.protect.DEST, PINS[6629])
    t = io.load(room.paired.DEST, PINS[6635])
    previous = room.combine(s["loss"], t["loss"])[:, :, :, 0]
    n = ids[0, 0].size
    np.testing.assert_allclose(previous.mean(-1), b["lost"] / n, rtol=0, atol=1e-12)
    ok = b["count"] >= 0
    np.testing.assert_array_equal(ok, a["slack"] >= -1e-12)
    margins = np.zeros((*ok.shape, 2))
    for m, j, k, c, g in np.ndindex(ok.shape):
        i = m, j, k, c, g
        picks = v[m, j, 0, :2, c, g]
        enabled = mask[m, k, :48][ids[c, g]]
        chosen = np.where(enabled, picks[0], picks[1])
        e = edge[c, g]
        base = (0.61375 + 0.21375 * e * chosen).mean()
        target = a["targets"][i].max()
        x = (np.maximum(0.21375 * e, -0.21375 * e) - 0.21375 * e * chosen)[enabled]
        if abs(base - a["actual"][i]) > 1e-12:
            raise ArithmeticError("Incorrect starting score")
        p = b["count"][i]
        if p < 0:
            if base + x.sum() / n >= target - 1e-12:
                raise ArithmeticError("Reachable")
            continue
        high = base + top(x, p) / n - target
        low = base + top(x, max(p - 1, 0)) / n - target
        if high < -1.0e-12 or (p > 0 and low >= -1.0e-12):
            raise ArithmeticError("Nonminimal count")
        margins[i] = [low, high]
    np.testing.assert_array_equal(b["excess"], np.maximum(0, b["lost"] - n // 100))
    return {
        "run": 6641,
        "registration": room.REG,
        "sources": [
            PINS[n] for n in (6591, 6596, 6622, 6627, 6629, 6633, 6635, 6639, 6640)
        ],
        "layout": "Per-cell gaps after one fewer and the minimum number of changes. Only defined for reachable cells with positive minimum counts. Core reach counts out of 16 by gate.",
    }, {
        "margins": margins,
        "positive": b["count"] > 0,
        "reachable": ok[:, :, :, :2].sum((0, 1, 3, 4)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

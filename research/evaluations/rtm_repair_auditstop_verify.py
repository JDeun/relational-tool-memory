"""R7425. Check every training decision and independently enumerate terminal paths."""

from fractions import Fraction as F
from math import comb

import numpy as np
import rtm_repair_auditstop_score as s
from rtm_repair_auditstop_check import optimal
from rtm_repair_conflictaudit_counts import _channel
from rtm_repair_reproduce import compare

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7425, "verify")


def paths(d, method, actions, schedules):
    todo = [(0, 0, 0, 0)]
    while todo:
        m, u, n, v = todo.pop()
        a, b, k = actions[d, m, u, n, v]
        if method < 2:
            next_move = (a, b)[method]
        else:
            target = {2: schedules[d], 3: (min(d, 3), 3 - min(d, 3)), 4: (0, 0)}[method]
            next_move = 0 if (m, n) == target else (1 if m < target[0] else 2)
        if next_move == 0:
            yield m, u, n, v, float(k)
        elif next_move == 1:
            todo.extend((m + 1, u + t, n, v) for t in (0, 1))
        else:
            todo.extend((m, u, n + 1, v + t) for t in (0, 1))


def check(f):
    acts, plans = optimal()
    if set(acts) != set(map(tuple, f["states"])):
        raise ValueError("Incomplete action space")
    for i, r in enumerate(f["states"]):
        a, b, c = acts[tuple(r)]
        if list(f["actions"][i]) != [a, b] or f["keep"][i] != c:
            raise ValueError(f"Different policy for {r}")
    np.testing.assert_array_equal(f["schedules"], [plans[d] for d in range(15)])
    grid = np.array([0.125, 0.375, 0.625, 0.875])
    mass = np.zeros((5, 4, 2, 5))
    cnt = np.zeros((5, 4, 2))
    keep = np.zeros_like(cnt)
    for j, r in enumerate(grid):
        for w, (h, q) in enumerate([(F(19, 20), F(13, 20)), (F(13, 20), F(19, 20))]):
            delta, (ag, conf) = _channel(h, q, F(float(r)), F(9, 10))
            same, diff = float(ag), float(conf)
            for d in range(15):
                prob = float(comb(14, d) * delta**d * (1 - delta) ** (14 - d))
                for method in range(5):
                    for m, u, n, v, k in paths(d, method, acts, plans):
                        wt = (
                            prob
                            * same**v
                            * (1 - same) ** (n - v)
                            * diff**u
                            * (1 - diff) ** (m - u)
                        )
                        mass[method, j, w, m + n] += wt
                        keep[method, j, w] += wt * k
                        cnt[method, j, w] += wt * n * float(delta)
    uses = mass @ np.array([0, 0.365, 0.73, 1.095, 1.46])
    acc = keep * np.array([0.95, 0.65]) + (1 - keep) * np.array([0.65, 0.95])
    net = acc - uses / 100
    gain = np.stack([(net[0] - net[i]).mean(-1) for i in (2, 1)])
    passed = np.array(
        [
            sum(gain[0]) >= 0.008 - 1e-12 and min(gain[0]) >= -0.01 - 1e-12,
            sum(gain[1]) >= 0.004 - 1e-12,
        ]
    )
    return {
        "accuracy": acc,
        "uses": uses,
        "net": net,
        "distribution": mass,
        "keep": keep,
        "agreement": cnt,
        "gain": gain,
        "benefit": passed,
        "grid": grid,
    }


def report():
    y = check(io.load(p.DEST, PINS[7423]))
    compare(io.load(s.DEST, PINS[7424]), y)
    return {
        "run": 7425,
        "registration": p.REG,
        "sources": [PINS[7423], PINS[7424]],
        "layout": "Independent rational decisions at all training states, all ordered terminal paths on unseen copy fractions.",
    }, {k: y[k] for k in ("gain", "benefit")}


if __name__ == "__main__":
    io.save(DEST, *report())

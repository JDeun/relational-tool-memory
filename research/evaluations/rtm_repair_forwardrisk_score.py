"""R7388. Held-out mixtures and co-failing records beyond training support."""

from itertools import product

import numpy as np
import rtm_repair_forwardguard_score as old
import rtm_repair_forwardrisk_policy as p

io, PINS, EPS = p.io, p.PINS, old.EPS
DEST = p.file(7388, "score")
LOCK = "f8988698be229a5362966ac17a7a0039eb069d63fd8891a0c3cee4ee844ddcba"
COMMIT = "afd05f80df36c077307ef9d8d3cb84b77afd5231"


def panels():
    validation = [
        (a, b * (1 - a), e)
        for a, e, b in product(
            (0.3, 0.4, 0.6, 0.8, 0.9), (0.1, 0.25, 0.3), (1 / 6, 1 / 3, 0.5)
        )
    ]
    stress = [(a, 1 - a, e) for a, e in product((0.3, 0.6, 0.9), (0.1, 0.3))]
    return np.array(validation + stress)


def decisions(g, passed):
    d = g[..., 4, None] - g[..., [1, 2, 8, 0]]
    by = d.mean(2)
    avg = by.mean(1)
    worst = by.min(1)
    omit = (avg[:, None] * 8 - d.mean(1)) / 7
    valid = (
        (avg >= np.array([0.01, -0.005, 0.01, 0.03]) - EPS)
        & (omit.min(1) > EPS)
        & passed[:, None]
    )
    reduction = worst[:, 0] - (g[..., 2] - g[..., 1]).mean(2).min(1)
    return {
        "avg": avg,
        "worst": worst,
        "safer": passed & (avg[:, 1] >= -0.005 - EPS) & (reduction >= 0.005 - EPS),
        "reduction": reduction,
        "priority": valid[:, 0] & (worst[:, 0] >= -0.01 - EPS),
        "internal": valid[:, 2:],
    }


def evaluate(index, truth, f, weights):
    env = np.vstack((weights["env"], panels()))
    g, _ = old.combined(index, truth, f, env, weights["policy"])
    x = g[..., [0, 3, 4, 5, 6, 7, 8, 9, 10, 11]]
    return {"env": env, "groups": x, **decisions(x[:, 36:81], f["passed"])}


def inputs():
    if LOCK != PINS[7387]:
        raise ValueError("Changed policy")
    idx, t, g = old.inputs()
    return idx, t, g, io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7388,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7369, 7384, 7387)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "First 36 train constraints, then 45 validation, last 6 extrapolation. Groups by model, environment, operation, method. Off, fixed, guard, LP12, LP36, Bayes, then four matching direct controls. LP36 minus fixed, guard, LP36 direct and off.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())

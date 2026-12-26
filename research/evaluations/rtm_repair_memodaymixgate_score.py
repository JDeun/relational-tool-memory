"""R9235. Do the blended values reproduce the measured prediction endpoints?"""

import numpy as np
import rtm_repair_memodaymixgate_measure as m


def grade(raw, base, p):
    points = raw["points"]
    prob = p[points[:, 0], points[:, 1], points[:, 2], 1, :]
    weight = prob.repeat(2, axis=-1)[:, None, None, :, None]
    paths = base[[0, 0, 0, 2, 2]].reshape(5, 2, 64, 4)
    expected = (1 - weight) * paths + weight * paths[:, ::-1]
    diff = np.abs(raw["scores"] - expected)
    error = diff.max((0, 2, 3, 4))
    mismatch = np.count_nonzero(
        (raw["scores"] > 0) != (expected > 0), axis=(0, 2, 3, 4)
    )
    valid = ((error <= 1e-4) & (mismatch == 0))[[0, 1, 3, 4]].reshape(2, 2).all(1)
    wall = raw["wall"]
    phase = wall.sum(0)
    savings = 1 - phase[[0, 3]] / phase[[1, 4]]
    draw = np.random.default_rng(923501).integers(24, size=(4096, 24))
    totals = wall[draw].sum(1)
    ci = np.quantile(
        1 - totals[:, [0, 3]] / totals[:, [1, 4]], [0.025, 0.975], axis=0
    ).T
    return {
        "maxError": error,
        "mismatch": mismatch,
        "valid": valid,
        "control": np.asarray(error[2] > 1e-4),
        "wallMs": wall.mean(0) / 1e6,
        "cpuMs": raw["cpu"].mean(0) / 1e6,
        "p95Ms": np.quantile(wall, 0.95, axis=0) / 1e6,
        "saving": savings,
        "ci": ci,
        "faster": valid & (10 * phase[[0, 3]] <= 9 * phase[[1, 4]]) & (ci[:, 0] > 0),
    }


def report():
    return {
        "run": 9235,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9230, 9231, 9234)],
        "seed": 923501,
        "arms": m.ARMS,
        "layout": "Maximum absolute point error and binary mismatches against double-precision endpoint mixtures. Average ms per 512, p95 and savings on sums. Gate and direct separately.",
    }, grade(m.read(9234), m.soft.read(9231)["base"], m.soft.read(9230)["posterior"])


if __name__ == "__main__":
    m.io.save(m.file(9235, "score"), *report())

"""R9044. Freeze group decisions with shared selection, before any labels."""

import numpy as np
import rtm_repair_memodaysignshift_data as data


def decide(matrix, d, a, y):
    if (
        a.shape != (len(d), 2)
        or y.shape != (2, len(d), 2)
        or d.shape != (len(d), 8)
        or not np.isin(d, (0, 1)).all()
        or not np.isin(y, (0, 1)).all()
        or np.any(a[:, 1] <= a[:, 0])
        or a.min() < 0
        or a.max() > 7
    ):
        raise ValueError("Bad diagnostic inputs")
    tested = np.zeros_like(d, dtype=bool)
    np.put_along_axis(tested, a, True, axis=1)
    if np.any((d * tested).sum(-1) != np.minimum(2, d.sum(-1))):
        raise ValueError("Conflict priority violated")
    signs = np.zeros((2, len(d), 8), dtype=np.int64)
    for i in range(2):
        np.put_along_axis(signs[i], a, 2 * y[i].astype(int) - 1, axis=1)
    evidence = signs * d
    vote = np.einsum("mij,btj->mbti", matrix, evidence)
    choice = np.where(tested, evidence, vote)
    return ((choice > 1e-12) & (d == 1)).astype(np.int64)


def freeze(matrix, d, a, y):
    if matrix.shape != (4, 24, 6, 8, 8) or np.any(np.abs(matrix) > 1 + 1e-10):
        raise ValueError("Invalid fitted matrix")
    pred = np.stack(
        [
            [decide(matrix[r, j], d[r, j], a[r, j], y[r, j]) for j in range(24)]
            for r in range(4)
        ]
    )
    return {"pred": pred, "matrix": matrix, "probes": a, "reply": y, "conflict": d}


def report():
    obs = data.read(9042)
    return {
        "run": 9044,
        "registration": data.REG,
        "arms": data.ARMS,
        "sources": [data.PINS[n] for n in (9042, 9043)],
        "layout": "Before scoring. Estimated monitor fault by condition, structure, arm, twin, episode and group. All methods have the same two conflict-prioritized SQL controls.",
    }, freeze(
        data.read(9043)["matrix"], *(obs["test_" + key] for key in ("d", "a", "y"))
    )


if __name__ == "__main__":
    data.io.save(data.file(9044, "policy"), *report())

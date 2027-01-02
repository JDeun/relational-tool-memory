"""R1412–1443. Paired inference at the historical-source level, not request level."""

import numpy as np
import rtm_trust_unique_grade as prior

PRIMARY = "attention"
LIMIT = 0.0005
ERAS = {"usual": slice(0, 16), "shifted": slice(16, 32)}


def paired(x):
    assert x.shape == (16, 8, 64)
    return np.concatenate((x[:8], x[8:]), axis=1)


def ceiling(p, c):
    return np.maximum(c**2 - p**2, (1 - c) ** 2 - (1 - p) ** 2)


def possible(arms):
    result = {}
    for name, sl in ERAS.items():
        p = arms[PRIMARY][sl]
        row = {}
        for k, arm in arms.items():
            if k == PRIMARY:
                continue
            bounds = paired(ceiling(p, arm[sl]))
            parts = bounds.mean((1, 2)).reshape(2, 4).mean(0)
            row[k] = {
                "maximum": float(bounds.mean()),
                "familyMaxima": parts.tolist(),
                "impossible": bool(bounds.mean() < LIMIT or parts.min() <= 0),
            }
        result[name] = row
    return result


def wins(row, threshold=0):
    return bool(
        (row["gain"] >= threshold if threshold else row["gain"] > 0)
        and row["bounds"][0] > 0
        and min(row["families"]) > 0
    )


def grade(y, linked, phase, same, arms, oracle, counts):
    assert y.shape == phase.shape == oracle.shape == (16, 8, 64)
    assert np.isin(y, [0, 1]).all() and set(np.unique(phase)) == set(range(5))
    assert (phase[:, 4:] == 0).all() and np.all(np.max(phase[:, :4], axis=-1) >= 3)
    assert (
        same.dtype == linked.dtype == bool
        and same.shape == (16,)
        and linked.shape == (16, 8)
    )
    assert (same[:8] != same[8:]).all() and linked.any() and (~linked).any()
    assert len(arms) == 38 and all(
        v.shape == y.shape and v.min() >= 0 and v.max() <= 1 for v in arms.values()
    )
    costs = {k: (p - y) ** 2 for k, p in arms.items()}

    def contrasts(keys, reference):
        return {
            k: prior.compare(paired(costs[k] - costs[reference]), counts) for k in keys
        }

    vs = contrasts([k for k in arms if k != PRIMARY], PRIMARY)
    aux = contrasts(
        [
            "old",
            "neither",
            "fresh",
            "same",
            "reversed",
            "simple",
            "simple_old",
            "simple_fresh",
        ],
        "joint",
    )

    def split(d):
        return {
            "same": float(d[same].mean()),
            "reversed": float(d[~same].mean()),
            "correct": float(d[linked].mean()),
            "wrong": float(d[~linked].mean()),
            "stages": [float(d[phase == i].mean()) for i in range(5)],
        }

    details = {k: split(costs["off"] - v) for k, v in costs.items()}
    s = details[PRIMARY]
    guard = (
        min(s["same"], s["reversed"], s["correct"], s["wrong"], *s["stages"][3:]) >= 0
    )
    return {
        "pass": guard and all(wins(row, LIMIT) for row in vs.values()),
        "guard": guard,
        "vs": vs,
        "details": details,
        "brier": {k: float(v.mean()) for k, v in costs.items()},
        "knownRateBrier": float(((oracle - y) ** 2).mean()),
        "jointPass": all(wins(aux[k]) for k in ("old", "neither")),
        "historyAdds": wins(aux["fresh"]),
        "joint": aux,
        "historyEffects": {k: split(costs[k] - costs["joint"]) for k in aux},
        "stageCount": np.bincount(phase.ravel()).tolist(),
        "linkedCount": int(linked.sum()),
    }

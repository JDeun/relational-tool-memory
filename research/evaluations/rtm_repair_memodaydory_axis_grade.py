"""Compare three frozen relation-conditioned direction readouts."""

import numpy as np
from rtm_repair_memodaydory_compass_grade import grade as compass_grade

MODELS = ("pooled", "separate", "centered")
CONTROLS = (0, 1, 5)


def _check(a, shape, dtype):
    if (
        type(a) is not np.ndarray
        or a.shape != shape
        or a.dtype != dtype
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Expected finite {dtype} array of shape {shape}")


def _scores(values):
    if not len(values):
        return {"min": None, "median": None, "max": None}
    x = np.sort(abs(values))
    lo, hi = float(x[(len(x) - 1) // 2]), float(x[len(x) // 2])
    # Finite nonnegative inputs can still overflow when averaged by summation.
    return {"min": float(x[0]), "median": lo + (hi - lo) / 2, "max": float(x[-1])}


def _slice(mask, p, accept, right):
    selected = mask & accept
    a, b = right.T
    return {
        "pairs": int(mask.sum()),
        "accepted": int(selected.sum()),
        "forcedA": int((mask & a).sum()),
        "acceptedA": int((selected & a).sum()),
        "bothCorrect": int((selected & a & b).sum()),
        "bothWrong": int((selected & ~a & ~b).sum()),
        "oneWrong": int((selected & (a ^ b)).sum()),
        "absoluteScore": _scores(p[mask]),
    }


def grade(raw, yes):
    """Score requested direction pairs separately from observed fallback outcomes.

    Split diagnostics force the sign of z even for weak relation predictions.
    Only the eligible split is used for the direction coverage comparison.
    """
    if (
        not isinstance(raw, dict)
        or type(yes) is not np.ndarray
        or yes.ndim != 2
        or not len(yes)
        or len(yes) % 4
    ):
        raise ValueError("Expected complete groups of four pairs")
    n = len(yes)
    _check(yes, (n, 2), np.bool_)
    _check(raw.get("p"), (3, n), np.float64)
    _check(raw.get("z"), (n,), np.float64)
    _check(raw.get("ref"), (n, 6), np.int64)
    _check(raw.get("eligible"), (n,), np.bool_)
    _check(raw.get("stop"), (3, 9, n, 2), np.bool_)
    _check(raw.get("pred"), (3, 2, 9, n, 2), np.bool_)
    _check(raw.get("work"), (3, 9, n // 4), np.int64)
    for key, axis in (("stop", 1), ("pred", 2), ("work", 1)):
        values = np.take(raw[key], CONTROLS, axis=axis)
        if not np.all(values == values[:1]):
            raise ValueError(f"Model-independent control changed in {key}")

    panel = raw["ref"][:, 0]
    if not np.isin(panel, (0, 1, 2)).all():
        raise ValueError("Unexpected panel")
    p, eligible = raw["p"], raw["eligible"]
    conflict = raw["z"] > 0
    relation_right = conflict == (yes[:, 0] ^ yes[:, 1])
    a = p > 0
    right = np.stack((a, a ^ conflict), axis=-1) == yes
    accept = abs(p) >= 0.25
    masks = {
        "all": np.ones(n, bool),
        "same": ~conflict,
        "conflict": conflict,
        "wrongRelation": ~relation_right,
        "rightRelation": relation_right,
        "eligible": eligible,
        **{f"panel{i}": panel == i for i in range(3)},
    }
    models, splits = {}, {}
    for i, name in enumerate(MODELS):
        single = {key: raw[key][i] for key in ("stop", "pred", "work")}
        models[name] = compass_grade({**single, "ref": raw["ref"]}, yes)
        splits[name] = {
            key: _slice(mask, p[i], accept[i], right[i]) for key, mask in masks.items()
        }
    counts = (accept & eligible).sum(1)
    new = eligible & accept[2] & ~accept[0]
    both = new & right[2].all(1)
    coverage = bool(counts[2] > max(counts[:2]) and np.array_equal(new, both))
    return {
        "models": models,
        "splits": splits,
        "newEligible": int(new.sum()),
        "newEligibleBoth": int(both.sum()),
        "coverage": coverage,
        "useful": coverage and models["centered"]["useful"],
    }

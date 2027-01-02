"""Separate a shared pair direction from the antisymmetric pair direction."""

import numpy as np
from rtm_repair_memodaydory_site_fit import _features, _labels, _ridge, _unit

HEADS = ("individual", "relation", "common", "difference")


def features(h):
    if not isinstance(h, np.ndarray) or h.ndim != 3:
        raise ValueError("Expected scenario-ordered states")
    x, relation = _features(h)
    a, b = x[:, ::2], x[:, 1::2]
    return {
        "individual": x,
        "relation": relation,
        "common": _unit(a + b),
        "difference": _unit(a - b),
    }


def fit(h, y):
    data = features(h)
    individual, relation = _labels(y, h.shape[:2])
    same = relation > 0
    if same.all() or not same.any():
        raise ValueError("Training needs both matching and mismatching answers")
    first = individual[:, ::2]
    return {
        "individual": _ridge(data["individual"], individual),
        "relation": _ridge(data["relation"], relation),
        "common": _ridge(data["common"][same], first[same]),
        "difference": _ridge(data["difference"][~same], first[~same]),
    }


def read(h, weights):
    data = features(h)
    if set(weights) != set(HEADS):
        raise ValueError("Unexpected head set")
    scores = {}
    for k, x in data.items():
        w = weights[k]
        if (
            not isinstance(w, np.ndarray)
            or w.dtype != np.float64
            or w.shape != (x.shape[-1],)
            or not np.isfinite(w).all()
        ):
            raise ValueError("Require a finite FP64 direction for each head")
        scores[k] = x @ w
        if not np.isfinite(scores[k]).all():
            raise ArithmeticError("Nonfinite score")
    rel = scores["relation"]
    active = np.where(rel > 0, scores["common"], scores["difference"])
    select = (rel != 0) & (active != 0)
    # A zero relational score cannot dictate a direction.
    pair = scores["individual"] > 0
    pair[:, ::2] = np.where(select, active > 0, pair[:, ::2])
    pair[:, 1::2] = np.where(select, (active > 0) == (rel > 0), pair[:, 1::2])
    return {**scores, "pair": pair}


def fold(h, y, held):
    """Hold out an entire eight-scenario cohort. Only its hidden states are read."""
    if (
        not isinstance(h, np.ndarray)
        or h.ndim != 4
        or h.shape[:3] != (3, 8, 8)
        or h.dtype != np.float32
    ):
        raise ValueError("Need three eight-scenario panels")
    if (
        not isinstance(y, np.ndarray)
        or y.dtype != np.bool_
        or y.shape != h.shape[:3]
        or type(held) is not int
        or held not in range(3)
    ):
        raise ValueError("Invalid cohort or labels")
    inds = np.arange(3) != held
    w = fit(h[inds].reshape(16, 8, -1), y[inds].reshape(16, 8))
    scores = read(h[held], w)
    p = np.arange(8) ^ 1
    flip = read(h[held][:, p], w)
    for k in HEADS:
        v = scores[k]
        ref = v[:, p] if k == "individual" else (-v if k == "difference" else v)
        if not np.allclose(ref, flip[k], rtol=1e-12, atol=1e-12):
            raise ArithmeticError("Inconsistent scores after row swap")
    if not np.array_equal(scores["pair"][:, p], flip["pair"]):
        raise ArithmeticError("Row swap changed decisions")
    return {**scores, **{"weight_" + k: v for k, v in w.items()}}

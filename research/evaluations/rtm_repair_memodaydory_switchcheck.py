"""Independent explicit-weight replay of answer-state switch features."""

import numpy as np
from rtm_repair_memodaydory_budgetcert import certificate
from rtm_repair_memodaydory_budgetcheck import _project


def _validate(raw, y, layout, prior, arrays):
    if (
        y.shape != (64,)
        or y.dtype != np.bool_
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
        or raw["pre"].ndim != 2
        or raw["pre"].shape[1] < 4
    ):
        raise ValueError(
            "Expected 32 distinct pairs, binary labels and rank-four gradients"
        )
    d = raw["pre"].shape[1]
    for key, shape in (
        ("pre", (64, d)),
        ("base", (64,)),
        ("norm", (64,)),
        ("x", (64, 2 * d + 1)),
        ("z", (64, 2 * d + 1)),
    ):
        a = raw[key]
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid training field {key}")
    if (raw["norm"] <= 0).any():
        raise ValueError("Expected positive state norms")
    for data, shape in (
        (prior["basis"], (8, 4, d)),
        (arrays["coef"], (8, 3, 2, 56, 4)),
        (arrays["normal"], (8, 3, 2, 56, 4)),
        (arrays["scores"], (3, 2, 3, 64)),
        (arrays["scale"], (3, 2, 3, 64)),
    ):
        if (
            data.shape != shape
            or data.dtype != np.float64
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid basis, coefficients, scores or clipping factors")
    if (arrays["scale"] < 0).any() or (arrays["scale"] > 1).any():
        raise ValueError("Invalid clipping factors")
    if any(arrays[k][:, :2, :, :, 1:].any() for k in ("coef", "normal")):
        raise ValueError("Expected zero padding on direct paths")
    n = arrays["iterations"]
    if n.shape != (8, 3, 2) or n.dtype != np.int64 or (n <= 0).any():
        raise ValueError("Expected positive iteration counts")


def _design(u, pair_id, fold, centered):
    """Use only training pairs of the same language to define each center."""
    delta = u[::2] - u[1::2]
    if centered:
        for lang in (0, 1):
            rows = pair_id % 2 == lang
            sample = rows & (pair_id // 4 != fold)
            if sample.sum() != 14:
                raise ValueError("Expected fourteen training pairs per language")
            delta[rows] -= delta[sample].mean(axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if (lengths <= 1e-12).any():
        raise ValueError("Undefined switch direction")
    signed = np.empty_like(u)
    signed[::2] = delta / lengths[:, None]
    signed[1::2] = -signed[::2]
    return np.column_stack((u, signed, np.ones(len(u)))), float(lengths.min())


def verify(raw, y, layout, prior, arrays):
    """Certify all fits and replay original, erased and reversed differences."""
    y, layout = np.asarray(y), np.asarray(layout)
    _validate(raw, y, layout, prior, arrays)
    pair_id = layout.ravel()
    groups = np.repeat(pair_id // 4, 2)
    jac, base, norms = (raw[k].astype(np.float64) for k in ("pre", "base", "norm"))
    d = jac.shape[1]
    x, z = (raw[k][:, :d].astype(np.float64) for k in ("x", "z"))
    scores, scale, bounds = (np.empty((3, 2, 3, 64)) for _ in range(3))
    proofs = []
    minimum = np.full(2, np.inf)
    for fold, basis in enumerate(prior["basis"]):
        train = np.flatnonzero(groups != fold)
        held = np.flatnonzero(groups == fold)
        writer, sigma = _project(jac, train, basis)
        radius = 0.05 * sigma * norms
        sign = 2 * y[train].astype(np.float64) - 1
        target = 2 - sign * base[train]
        for path, u in enumerate((x, z, x)):
            g = writer if path == 2 else np.ones((64, 1))
            a = sign[:, None] * g[train]
            for mode in range(2):
                f, smallest = _design(u, pair_id, fold, mode)
                minimum[mode] = min(minimum[mode], smallest)
                idx = (fold, path, mode, slice(None), slice(g.shape[1]))
                coef = arrays["coef"][idx]
                proof = certificate(
                    f[train], a, target, radius[train], coef, arrays["normal"][idx]
                )
                proofs.append(proof)
                w = f[train].T @ coef
                for view, multiplier in enumerate((1, 0, -1)):
                    inputs = f[held].copy()
                    inputs[:, d:-1] *= multiplier
                    move = inputs @ w
                    length = np.linalg.norm(move, axis=1)
                    ratio = np.minimum(1.0, radius[held] / np.maximum(length, 1e-12))
                    move *= ratio[:, None]
                    if (np.linalg.norm(move, axis=1) > radius[held] + 1e-9).any():
                        raise ArithmeticError("Held movement exceeds the radius")
                    index = (path, mode, view, held)
                    scale[index] = ratio
                    scores[index] = base[held] + (move * g[held]).sum(axis=1)
                    bounds[index] = (
                        proof["parameterError"]
                        * np.linalg.norm(inputs, axis=1)
                        * np.linalg.norm(g[held], axis=1)
                    )

    if not np.isfinite(bounds).all():
        raise ArithmeticError("Nonfinite numerical error bounds")
    for key, replay in (("scores", scores), ("scale", scale)):
        np.testing.assert_allclose(
            arrays[key], replay, atol=1e-9, rtol=1e-9, equal_nan=False
        )
    np.testing.assert_array_equal(scores > 0, arrays["scores"] > 0)
    return {
        "reproduced": True,
        "fits": len(proofs),
        "maxGap": float(max(p["gap"] for p in proofs)),
        "maxRelative": float(max(p["relative"] for p in proofs)),
        "maxViolation": float(max(p["maxViolation"] for p in proofs)),
        "maxScoreError": float(abs(scores - arrays["scores"]).max()),
        "maxScaleError": float(abs(scale - arrays["scale"]).max()),
        "minDifferenceNorm": minimum.tolist(),
        "maxBound": float(bounds.max()),
        "ambiguous": int((abs(scores) <= bounds).sum()),
    }

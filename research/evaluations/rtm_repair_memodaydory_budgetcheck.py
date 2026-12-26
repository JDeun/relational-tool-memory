"""Replay held-context budgeted decisions and certify all training fits."""

import numpy as np
from rtm_repair_memodaydory_budgetcert import certificate


def _validate(raw, y, group, arrays, prior):
    if (
        y.shape != (64,)
        or not np.isin(y, [0, 1]).all()
        or group.shape != (64,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or not np.array_equal(group[::2], group[1::2])
        or raw["pre"].ndim != 2
        or raw["pre"].shape[1] < 4
    ):
        raise ValueError("Expected eight groups of paired training rows")
    d = raw["pre"].shape[1]
    for name, width in (
        ("x", 2 * d + 1),
        ("z", 2 * d + 1),
        ("pre", d),
        ("norm", 0),
        ("base", 0),
    ):
        x = raw[name]
        shape = (64, width) if width else (64,)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid training {name}")
    if (raw["norm"] <= 0).any() or any((raw[k][:, -1] != 1).any() for k in ("x", "z")):
        raise ValueError("Expected positive state norms and unit intercepts")
    for source, shape in ((arrays, (3, 2, 3, 64)), (prior, (3, 3, 64))):
        for key in ("scores", "scale"):
            x = source[key]
            if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
                raise ValueError(f"Invalid {key} array")
        if ((source["scale"] < 0) | (source["scale"] > 1)).any():
            raise ValueError("Invalid clip factors")
    if (prior["scale"][:2] != 1).any():
        raise ValueError("Prior direct paths must be unclipped")
    for key in ("coef", "normal", "basis"):
        x = arrays[key]
        shape = (8, 4, d) if key == "basis" else (8, 3, 2, 56, 4)
        if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} capture")
        if key != "basis" and (x[:, :2, :, :, 1:] != 0).any():
            raise ValueError("Direct fits must have zero padding")
    steps = arrays["iterations"]
    if steps.shape != (8, 3, 2) or steps.dtype != np.int64 or (steps <= 0).any():
        raise ValueError("Invalid iteration counts")


def _project(jac, train, basis):
    """Verify the Gram-based basis against training SVD, allowing tied directions."""
    j = jac[train]
    _, singular, rows = np.linalg.svd(j, full_matrices=False)
    if singular[3] <= singular[0] * max(j.shape) * np.finfo(float).eps:
        raise ValueError("Insufficient gradient rank")
    np.testing.assert_allclose(basis @ basis.T, np.eye(4), atol=1e-8, rtol=0)
    # The span must contain every direction strictly above the cutoff and
    # exclude all directions below it. No large d-by-d projector is needed.
    ratio = (singular / singular[0]) ** 2
    allowed = rows[ratio >= ratio[3] - 1e-11]
    required = rows[ratio > ratio[3] + 1e-11]
    if (
        np.linalg.norm(basis - (basis @ allowed.T) @ allowed) > 1e-7
        or np.linalg.norm(required - (required @ basis.T) @ basis) > 1e-7
    ):
        raise ValueError("Writer does not span the leading training directions")
    projected = jac @ basis.T
    sigma = np.linalg.norm(projected[train]) / np.sqrt(len(train))
    np.testing.assert_allclose(
        sigma, np.linalg.norm(singular[:4]) / np.sqrt(len(train)), rtol=1e-9, atol=0
    )
    return projected / sigma, sigma


def _clip(distance, radius):
    return np.minimum(1.0, radius / np.maximum(distance, 1e-12))


def check(raw, y, group, arrays, prior):
    """Rebuild each held score and bound the sign uncertainty of constrained fits."""
    y, group = np.asarray(y), np.asarray(group)
    _validate(raw, y, group, arrays, prior)
    x, z, jac, base, norms = (
        raw[k].astype(np.float64) for k in ("x", "z", "pre", "base", "norm")
    )
    scores, scale = (np.empty((3, 2, 3, 64)) for _ in range(2))
    for key, destination in (("scores", scores), ("scale", scale)):
        earlier = prior[key][:, [0, 2]]
        destination[:, :, 0] = destination[:, :, 1] = earlier
        np.testing.assert_array_equal(arrays[key][:, :, 0], earlier)
        np.testing.assert_array_equal(arrays[key][2, :, 1], earlier[2])

    bounds = np.empty((3, 2, 64))
    reports = []
    d = jac.shape[1]
    for fold in range(8):
        train = np.flatnonzero(group != fold)
        held = np.flatnonzero(group == fold)
        sign = 2 * y[train].astype(float) - 1
        target = 2.0 - sign * base[train]
        writer, sigma = _project(jac, train, arrays["basis"][fold])
        radius = 0.05 * sigma * norms
        for path, features in enumerate((x, z, x)):
            g = writer if path == 2 else np.ones((64, 1))
            a = sign[:, None] * g[train]
            dropped = np.column_stack((features[:, :d], features[:, -1]))
            for mode, f in enumerate((features, dropped)):
                if path != 2:
                    delta = scores[path, mode, 0, held] - base[held]
                    scale[path, mode, 1, held] = _clip(abs(delta), radius[held])
                    scores[path, mode, 1, held] = (
                        base[held] + delta * scale[path, mode, 1, held]
                    )
                idx = (fold, path, mode, slice(None), slice(g.shape[1]))
                coef, normal = arrays["coef"][idx], arrays["normal"][idx]
                proof = certificate(f[train], a, target, radius[train], coef, normal)
                reports.append(proof)
                w = f[train].T @ coef
                unbounded = f[held] @ w
                ratio = _clip(np.linalg.norm(unbounded, axis=1), radius[held])
                scale[path, mode, 2, held] = ratio
                shift = unbounded * ratio[:, None]
                scores[path, mode, 2, held] = base[held] + (g[held] * shift).sum(1)
                # Projection onto the radius ball cannot magnify parameter errors.
                bounds[path, mode, held] = (
                    np.linalg.norm(f[held], axis=1)
                    * np.linalg.norm(g[held], axis=1)
                    * proof["parameterError"]
                )

    if not np.isfinite(bounds).all() or (bounds < 0).any():
        raise ArithmeticError("Invalid score error bounds")
    for name, reference in (("scores", scores), ("scale", scale)):
        np.testing.assert_allclose(
            arrays[name], reference, atol=1e-9, rtol=1e-9, equal_nan=False
        )
    if not np.array_equal(arrays["scores"] > 0, scores > 0):
        raise ValueError("Reconstruction changed an answer")
    return {
        "reproduced": True,
        "fits": len(reports),
        "maxGap": float(max(p["gap"] for p in reports)),
        "maxRelative": float(max(p["relative"] for p in reports)),
        "maxViolation": float(max(p["maxViolation"] for p in reports)),
        "maxScoreError": float(np.abs(arrays["scores"] - scores).max()),
        "maxBound": float(bounds.max()),
        "ambiguous": int((abs(scores[:, :, 2]) <= bounds).sum()),
    }

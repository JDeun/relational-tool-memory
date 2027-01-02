"""Label-free kernel replay and cancellation bounds for the refit diagnostic."""

import numpy as np


def _validate(raw, prior, scores):
    if raw["pre"].ndim != 2 or raw["pre"].shape[1] < 4:
        raise ValueError("Expected rank-four writer inputs")
    d = raw["pre"].shape[1]
    for key, shape in (
        ("x", (64, 2 * d + 1)),
        ("z", (64, 2 * d + 1)),
        ("pre", (64, d)),
        ("base", (64,)),
        ("norm", (64,)),
    ):
        if raw[key].shape != shape or not np.isfinite(raw[key]).all():
            raise ValueError(f"Invalid training field {key}")
    if (raw["norm"] <= 0).any():
        raise ValueError("Expected positive state norms")
    for data, shape in (
        (scores, (3, 5, 64)),
        (prior["coef"], (8, 3, 2, 56, 4)),
        (prior["basis"], (8, 4, d)),
        (prior["scores"], (3, 2, 3, 64)),
    ):
        if (
            data.dtype != np.float64
            or data.shape != shape
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid frozen coefficients, basis or scores")
    if prior["coef"][:, :2, :, :, 1:].any():
        raise ValueError("Expected scalar direct fits")
    return d


def verify(raw, group, prior, scores):
    """Reconstruct F, Z, R, F0 and Z0 with rectangular held/training kernels."""
    d = _validate(raw, prior, scores)
    if (
        group.shape != (64,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
    ):
        raise ValueError("Expected eight complete folds")
    x, z, jac, base, norms = (
        raw[k].astype(np.float64) for k in ("x", "z", "pre", "base", "norm")
    )
    rebuilt = np.empty_like(scores)
    factors = np.empty((3, 2, 64))
    for fold, frame in enumerate(prior["basis"]):
        train = group != fold
        held = ~train
        np.testing.assert_allclose(frame @ frame.T, np.eye(4), rtol=0, atol=1e-8)
        sigma = np.linalg.norm(jac[train] @ frame.T) / np.sqrt(train.sum())
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Invalid projected gradient scale")
        radius = 0.05 * norms[held] * sigma
        for i, feature in enumerate((x, z, x)):
            g = jac[held] @ frame.T / sigma if i == 2 else np.ones((held.sum(), 1))
            coeff = prior["coef"][fold, i, :, :, : g.shape[1]]
            # With a zero held relation, the cross-kernel loses only its r
            # block. R uses this same kernel with the separately fitted map.
            neutral = feature[held, :d] @ feature[train, :d].T
            neutral += np.outer(feature[held, -1], feature[train, -1])
            full = neutral + feature[held, d:-1] @ feature[train, d:-1].T
            for variant, move in enumerate(
                (full @ coeff[0], neutral @ coeff[0], neutral @ coeff[1])
            ):
                distance = np.linalg.norm(move, axis=1)
                scale = np.minimum(1, radius / np.maximum(distance, 1e-12))
                delta = np.einsum("ij,ij->i", g, move)
                rebuilt[i, variant, held] = base[held] + scale * delta
                if variant < 2:
                    rebuilt[i, variant + 3, held] = base[held] + delta
                if variant != 1:
                    factors[i, variant // 2, held] = scale
    prior_scores = prior["scores"][:, :, 2]
    np.testing.assert_allclose(scores, rebuilt, atol=1e-8, rtol=0)
    np.testing.assert_allclose(scores[:, [0, 2]], prior_scores, atol=1e-8, rtol=0)
    np.testing.assert_array_equal(scores[:, [0, 2]] > 0, prior_scores > 0)
    if "scale" in prior:
        previous = prior["scale"]
        if previous.shape != prior["scores"].shape or not np.isfinite(previous).all():
            raise ValueError("Invalid prior clip factors")
        np.testing.assert_allclose(factors, previous[:, :, 2], atol=1e-8, rtol=0)
    return {"reproduced": True, "maxScoreError": float(abs(rebuilt - scores).max())}


def cancellation(raw, layout, prior, scores):
    """Bound the uncapped direct interaction without knowing the positive side."""
    d = _validate(raw, prior, scores)
    if (
        layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Expected a permutation of 32 question-language pairs")
    # Restore context, question, language, source order. Reversing the two
    # questions or the two sources changes only the sign of the contrast.
    slots = np.argsort(layout.ravel()).reshape(8, 2, 2)
    rows = 2 * slots[..., None] + np.arange(2)
    group = np.repeat(layout.ravel() // 4, 2)
    differences, contrasts, bounds = [], [], []
    for i, name in enumerate(("x", "z")):
        relation = raw[name][:, d:-1].astype(np.float64)
        drift = relation[rows[:, 0]] - relation[rows[:, 1]]
        lengths = np.linalg.norm(drift, axis=-1)
        effects = (scores[i, 3] - scores[i, 4])[rows]
        change = effects[:, 0] - effects[:, 1]
        absolute = np.abs(change[..., 0] - change[..., 1])
        bound = np.empty((8, 2))
        for fold in range(8):
            weights = relation[group != fold].T @ prior["coef"][fold, i, 0, :, 0]
            # Apply Cauchy-Schwarz separately for the two source directions.
            bound[fold] = lengths[fold].sum(-1) * np.linalg.norm(weights)
            np.testing.assert_allclose(
                change[fold], drift[fold] @ weights, atol=1e-8, rtol=0
            )
        if (absolute > bound + 2e-8).any():
            raise ArithmeticError("Direct interaction exceeds the relation drift bound")
        differences.append(float(lengths.max()))
        contrasts.append(float(absolute.max()))
        bounds.append(float(bound.max()))
    return {
        "maxRelationDifference": differences,
        "maxDirectContrast": contrasts,
        "maxDirectBound": bounds,
    }

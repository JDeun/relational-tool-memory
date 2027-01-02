"""Independent kernel replay of the held-row, global and language controls."""

import numpy as np


def _validate(raw, layout, prior, arrays):
    if (
        layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
        or raw["pre"].ndim != 2
        or raw["pre"].shape[1] < 4
    ):
        raise ValueError("Expected a permutation of 32 pairs and rank-four gradients")
    d = raw["pre"].shape[1]
    for key, shape in (
        ("x", (64, 2 * d + 1)),
        ("z", (64, 2 * d + 1)),
        ("pre", (64, d)),
        ("base", (64,)),
        ("norm", (64,)),
    ):
        a = raw[key]
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid training field {key}")
    if (raw["norm"] <= 0).any() or any((raw[k][:, -1] != 1).any() for k in ("x", "z")):
        raise ValueError("Expected positive state norms and unit intercepts")
    for data, shape in (
        (prior["coef"], (8, 3, 2, 56, 4)),
        (prior["basis"], (8, 4, d)),
        (prior["scores"], (3, 2, 3, 64)),
        (arrays["scores"], (3, 3, 64)),
        (arrays["moves"], (3, 3, 64, 4)),
    ):
        if (
            data.shape != shape
            or data.dtype != np.float64
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid captured coefficients, basis, moves or scores")
    if arrays["moves"][:2, :, :, 1:].any():
        raise ValueError("Direct corrections require zero padding")
    return d


def verify(raw, layout, prior, arrays):
    """Average unclipped training displacements before applying each held radius."""
    d = _validate(raw, layout, prior, arrays)
    pair = np.repeat(layout.ravel(), 2)
    language = pair % 2
    x, z, jac, base, norms = (
        raw[k].astype(np.float64) for k in ("x", "z", "pre", "base", "norm")
    )
    moves = np.zeros_like(arrays["moves"])
    scores = np.empty_like(arrays["scores"])
    for fold, basis in enumerate(prior["basis"]):
        held = np.flatnonzero(pair // 4 == fold)
        train = np.flatnonzero(pair // 4 != fold)
        np.testing.assert_allclose(basis @ basis.T, np.eye(4), atol=1e-9, rtol=0)
        sigma = np.linalg.norm(jac[train] @ basis.T) / np.sqrt(len(train))
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Degenerate projected training scale")
        radius = 0.05 * sigma * norms[held]
        for path, features in enumerate((x, z, x)):
            rank = 4 if path == 2 else 1
            coef = prior["coef"][fold, path, 1, :, :rank]
            # Dropping r leaves the answer-state kernel plus the intercept.
            # The same map is applied to every row before any averaging or cap.
            kernel = features[:, :d] @ features[train, :d].T + 1.0
            displacement = kernel @ coef
            global_mean = displacement[train].mean(axis=0)
            by_language = np.stack(
                [
                    displacement[train[language[train] == lang]].mean(axis=0)
                    for lang in (0, 1)
                ]
            )
            for j, row in enumerate(held):
                choices = np.stack(
                    (displacement[row], global_mean, by_language[language[row]])
                )
                lengths = np.linalg.norm(choices, axis=1)
                over = lengths > radius[j]
                choices[over] *= (radius[j] / lengths[over])[:, None]
                moves[path, :, row, :rank] = choices
                if path == 2:
                    # Evaluate each actual held gradient in hidden coordinates.
                    correction = ((choices @ basis) / sigma) @ jac[row]
                else:
                    correction = choices[:, 0]
                scores[path, :, row] = base[row] + correction
        if (np.linalg.norm(arrays["moves"][:, :, held], axis=-1) > radius + 1e-9).any():
            raise ValueError("Captured displacement exceeds a held row's budget")

    previous = prior["scores"][:, 1, 2]
    for actual, expected in (
        (arrays["moves"], moves),
        (arrays["scores"], scores),
        (arrays["scores"][:, 0], previous),
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(arrays["scores"][:, 0] > 0, previous > 0)
    return {
        "reproduced": True,
        "maxScoreError": float(abs(arrays["scores"] - scores).max()),
        "maxMoveError": float(abs(arrays["moves"] - moves).max()),
        "maxPriorError": float(abs(arrays["scores"][:, 0] - previous).max()),
    }

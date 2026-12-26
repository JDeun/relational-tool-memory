"""Independent float64 dual replay of the training-only centering screen."""

import numpy as np


def _normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


def _grams(features, fit):
    """Change only the first feature block. The second block and intercept stay fixed."""
    d = features.shape[1] // 2
    u, rest = features[:, :d], features[:, d:]
    fixed = rest @ rest[fit].T
    mu = u[fit].mean(axis=0)
    shifted = u - mu
    left, right = u[::2], u[1::2]
    center = _normalize(0.5 * (left + right) - mu)
    delta = 0.5 * (left - right)
    pairs = np.stack((center + delta, center - delta), axis=1).reshape(u.shape)
    for block in (u, shifted, _normalize(shifted), pairs):
        yield fixed + block @ block[fit].T


def _dual(train, target):
    result = np.empty((2, 3, 4, 16), dtype=np.float64)
    for loop in range(2):
        base = train["base"][loop].astype(np.float64)
        grad = train["pre"][loop].astype(np.float64)
        for held in np.arange(16).reshape(4, 4):
            fit = np.setdiff1d(np.arange(16), held)
            residual = target[fit] - base[fit]
            # SVD on the training gradients only. The tangent Gram is invariant
            # to signs and ordering of the four retained singular vectors.
            _, singular, right = np.linalg.svd(grad[fit], full_matrices=False)
            if singular[3] <= 0:
                raise ValueError("Missing rank-four gradient basis")
            projected = grad @ right[:4].T
            tangent = projected @ projected[fit].T
            for path, name in enumerate(("x", "z", "x")):
                features = train[name][loop].astype(np.float64)
                factor = tangent if path == 2 else np.ones_like(tangent)
                ridge = 0.1 * np.trace(factor[fit]) / len(fit)
                for mode, gram in enumerate(_grams(features, fit)):
                    kernel = gram * factor
                    dual = np.linalg.solve(kernel[fit] + ridge * np.eye(12), residual)
                    result[loop, path, mode, held] = base[held] + kernel[held] @ dual
    return result


def verify(train, y, scores, summary):
    """Check frozen margins, pair-error decomposition and answer counts."""
    if train["pre"].ndim != 3 or train["pre"].shape[-1] < 4:
        raise ValueError("Expected at least four gradient coordinates")
    d = train["pre"].shape[-1]
    for name, width in (("pre", d), ("x", 2 * d + 1), ("z", 2 * d + 1), ("base", None)):
        values = train[name]
        shape = (2, 16) if width is None else (2, 16, width)
        if (
            values.shape != shape
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid training block {name}")
        if name in ("x", "z") and not (values[..., -1] == 1).all():
            raise ValueError("Expected a unit intercept")
    if y.shape != (16,) or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected binary training labels")
    invariant = np.repeat(y[::2] == y[1::2], 2)
    if invariant.sum() != 8:
        raise ValueError("Expected four invariant and four conflicting pairs")
    if (
        scores.shape != (2, 3, 4, 16)
        or scores.dtype != np.float64
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid frozen centering margins")

    target = y.astype(np.float64) * 4 - 2
    replay = _dual(train, target)
    # The archived primal weights and writer basis have been rounded to FP32.
    np.testing.assert_allclose(scores, replay, atol=1e-5, rtol=0, equal_nan=False)
    error = scores - target
    a, b = error[..., ::2], error[..., 1::2]
    mse = (error**2).mean(axis=-1)
    common = ((a + b) ** 2).mean(axis=-1) / 4
    contrast = ((a - b) ** 2).mean(axis=-1) / 4
    np.testing.assert_allclose(common + contrast, mse, atol=1e-12, rtol=1e-13)
    for name, expected in (("mse", mse), ("common", common), ("contrast", contrast)):
        recorded = np.asarray(summary[name])
        if recorded.shape != expected.shape or recorded.dtype.kind not in "fiu":
            raise ValueError(f"Invalid {name} summary")
        np.testing.assert_allclose(
            recorded, expected, atol=1e-12, rtol=1e-13, equal_nan=False
        )

    # Near zero, the recorded rounded model determines the actual prediction.
    correct = (scores > 0) == y
    for name, subset in (
        ("hits", correct),
        ("invariant", correct[..., invariant]),
        ("conflict", correct[..., ~invariant]),
    ):
        recorded = np.asarray(summary[name])
        if recorded.dtype.kind not in "iu" or recorded.shape != scores.shape[:-1]:
            raise ValueError(f"Invalid {name} counts")
        np.testing.assert_array_equal(recorded, subset.sum(axis=-1))
    return {
        "reproduced": True,
        "maxError": float(np.abs(scores - replay).max()),
    }

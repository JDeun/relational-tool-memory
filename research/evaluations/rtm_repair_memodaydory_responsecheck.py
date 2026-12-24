"""Post-seal SVD replay of direct predictions of the four writer responses."""

import numpy as np


def _validate(raw, group, prior, arrays):
    if (
        group.shape != (64,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or not np.array_equal(group[::2], group[1::2])
        or raw["pre"].ndim != 2
        or raw["pre"].shape[1] < 4
    ):
        raise ValueError(
            "Expected eight groups of four pairs and four writer directions"
        )
    d = raw["pre"].shape[1]
    for name, shape in (
        ("pre", (64, d)),
        ("x", (64, 2 * d + 1)),
        ("base", (64,)),
        ("norm", (64,)),
    ):
        x = raw[name]
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid training field {name}")
    if (raw["x"][:, -1] != 1).any() or (raw["norm"] <= 0).any():
        raise ValueError("Expected unit intercept and positive state norms")
    for source, name, shape in (
        (prior, "basis", (8, 4, d)),
        (prior, "coef", (8, 3, 2, 56, 4)),
        (prior, "scores", (3, 2, 3, 64)),
        (arrays, "scores", (2, 2, 64)),
        (arrays, "step", (2, 64, 4)),
        (arrays, "response", (2, 64, 4)),
    ):
        x = source[name]
        if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError(f"Invalid frozen field {name}")


def _compare(actual, reference):
    np.testing.assert_allclose(actual, reference, atol=1e-9, rtol=1e-9, equal_nan=False)
    return float(np.max(abs(actual - reference)))


def verify(raw, group, prior, arrays):
    """Reconstruct held estimates first, then use actual gradients for diagnostics."""
    group = np.asarray(group)
    _validate(raw, group, prior, arrays)
    x, pre, base, norms = (
        raw[name].astype(float) for name in ("x", "pre", "base", "norm")
    )
    u = x[:, : pre.shape[1]]
    features = (x, np.column_stack((u, x[:, -1])))
    response = np.empty((2, 64, 4))
    step = np.empty((2, 64, 4))
    radius = 0.05 * norms
    for fold, basis in enumerate(prior["basis"]):
        fit, held = group != fold, group == fold
        np.testing.assert_allclose(basis @ basis.T, np.eye(4), atol=1e-9, rtol=0)
        j = pre[fit] @ basis.T
        sigma = np.linalg.norm(j) / np.sqrt(len(j))
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Degenerate projection scale")

        # SVD ridge uses the same training rows as the writer. It has no intercept.
        left, s, right = np.linalg.svd(u[fit], full_matrices=False)
        gain = s / (s**2 + 0.1)
        estimator = right.T @ (gain[:, None] * (left.T @ j))
        response[0, held] = j.mean(axis=0)
        response[1, held] = u[held] @ estimator
        for mode, f in enumerate(features):
            weights = f[fit].T @ prior["coef"][fold, 2, mode]
            move = (f[held] @ weights) / sigma
            distance = np.linalg.norm(move, axis=1)
            clipped = distance > radius[held]
            move[clipped] *= (radius[held][clipped] / distance[clipped])[:, None]
            step[mode, held] = move

    scores = base + np.einsum("mid,eid->mei", step, response)
    diagnostics = {
        "maxScoreError": _compare(arrays["scores"], scores),
        "maxStepError": _compare(arrays["step"], step),
        "maxResponseError": _compare(arrays["response"], response),
    }
    if not np.array_equal(arrays["scores"] > 0, scores > 0):
        raise ValueError("Replayed response changed a prediction")
    actual = np.empty((64, 4))
    for fold, basis in enumerate(prior["basis"]):
        held = group == fold
        actual[held] = pre[held] @ basis.T
    internal = base + np.einsum("mid,id->mi", step, actual)
    earlier = prior["scores"][2, :, 2]
    diagnostics["maxInternalError"] = _compare(earlier, internal)
    length = np.linalg.norm(arrays["step"], axis=-1)
    if (length > radius + 1e-9).any():
        raise ValueError("Frozen displacement exceeds the writer budget")
    response_error = np.linalg.norm(arrays["response"] - actual, axis=-1)
    bound = length[:, None] * response_error[None]
    excess = abs(arrays["scores"] - earlier[:, None]) - bound
    if (excess > 1e-9 * (1 + bound)).any():
        raise ArithmeticError("Score error exceeds the Cauchy-Schwarz bound")
    return {
        "reproduced": True,
        "maxBoundExcess": float(max(0.0, excess.max())),
        **diagnostics,
    }

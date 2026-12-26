"""Training-only audit of the question-weighted tangent diagnostic."""

import numpy as np


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _features(x, fit):
    d = x.shape[1] // 2
    pair = _unit(x[::2, :d] + x[1::2, :d])
    common = _unit(pair[fit[::2]].sum(0))
    yield x
    for query in (common, pair.repeat(2, axis=0)):
        weighted = x.copy()
        weighted[:, d : 2 * d] = _unit(
            x[:, d : 2 * d] * (1 + np.sqrt(d) * np.abs(query))
        )
        yield weighted


def _writer(grad, fit):
    # Compute the rank-four subspace from the training rows alone. Signs of
    # the singular vectors cancel in both kernel blocks.
    _, singular, right = np.linalg.svd(grad[fit], full_matrices=False)
    if singular[3] <= 0:
        raise ValueError("Rank-four tangent unavailable")
    return grad @ right[:4].T


def _replay(train, target):
    margins = np.empty((2, 3, 3, 16))
    for loop in range(2):
        base = train["base"][loop].astype(np.float64)
        grad = train["pre"][loop].astype(np.float64)
        for context in range(4):
            held = np.arange(16) // 4 == context
            fit = ~held
            residual = target[fit] - base[fit]
            for arm, key in enumerate(("x", "z", "x")):
                x = train[key][loop].astype(np.float64)
                tangent = _writer(grad, fit) if arm == 2 else np.ones((16, 1))
                gram = tangent @ tangent[fit].T
                ridge = 0.1 * np.trace(gram[fit]) / fit.sum()
                for mode, features in enumerate(_features(x, fit)):
                    # One rectangular kernel contains the training block and
                    # the cross-kernel. Never construct primal W or a held-fit basis.
                    kernel = gram * (features @ features[fit].T)
                    dual = np.linalg.solve(kernel[fit] + ridge * np.eye(12), residual)
                    margins[loop, arm, mode, held] = base[held] + kernel[held] @ dual
    return margins


def check(train, y, scores, report):
    """Compare FP64 dual estimates to frozen margins, then verify every gate."""
    if train["pre"].ndim != 3 or train["pre"].shape[-1] < 4:
        raise ValueError("Need at least four gradient coordinates")
    d = train["pre"].shape[-1]
    features = (2, 16, 2 * d + 1)
    for data, shape in (
        (train["x"], features),
        (train["z"], features),
        (train["pre"], (2, 16, d)),
        (train["base"], (2, 16)),
        (y, (16,)),
    ):
        if (
            data.shape != shape
            or data.dtype != np.float32
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid training array")
    if (
        not np.isin(y, [0, 1]).all()
        or scores.shape != (2, 3, 3, 16)
        or scores.dtype != np.float64
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid labels or frozen margins")
    target = 4 * y.astype(np.float64) - 2
    replay = _replay(train, target)
    np.testing.assert_allclose(scores, replay, atol=1e-5, rtol=0, equal_nan=False)

    # Use the recorded margins for sign decisions, including near-zero cases
    # where rounding W and the tangent basis to FP32 may change a decision.
    errors = (scores - target) ** 2
    contexts = errors.reshape(2, 3, 3, 4, 4).mean(-1)
    mse = errors.mean(-1)
    hits = ((scores > 0) == y).sum(-1)
    recorded = np.asarray(report["hits"])
    if recorded.shape != hits.shape or recorded.dtype.kind not in "iu":
        raise ValueError("Invalid hit counts")
    np.testing.assert_array_equal(recorded, hits)
    for key, expected in (("mse", mse), ("byContext", contexts)):
        values = np.asarray(report[key])
        if values.shape != expected.shape:
            raise ValueError("Invalid metric layout")
        np.testing.assert_allclose(
            values, expected, atol=1e-12, rtol=0, equal_nan=False
        )
    improved = bool(
        (mse[:, 2, 2, None] <= 0.95 * mse[:, 2, :2]).all()
        and (hits[:, 2, 2, None] >= hits[:, 2, :2]).all()
    )
    beats = bool((mse[:, 2, 2, None, None] < mse[:, :2]).all())
    for key, flag in (("improved", improved), ("beatsDirect", beats)):
        value = np.asarray(report[key])
        if value.shape or value.dtype != np.bool_ or bool(value) != flag:
            raise ValueError(f"Incorrect {key} decision")
    return {
        "reproduced": True,
        "maxError": float(np.abs(replay - scores).max()),
        "improved": improved,
        "beatsDirect": beats,
    }

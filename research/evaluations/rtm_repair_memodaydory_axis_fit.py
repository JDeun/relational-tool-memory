"""Separate unit ridge readouts for equal and opposing endpoint labels."""

import numpy as np
from rtm_repair_memodaydory_compass_fit import design

MODES = ("separate", "centered")


def _training(h, yes, mode):
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Expected separate or centered")
    if (
        type(h) is not np.ndarray
        or h.ndim != 3
        or type(yes) is not np.ndarray
        or yes.shape != (len(h), 2)
        or yes.dtype != np.bool_
    ):
        raise ValueError("Expected paired hidden states and matching boolean labels")
    sign = np.where(yes[:, 0] == yes[:, 1], 1, -1)
    target = np.where(yes[:, 0], 1.0, -1.0)
    return design(h, sign), sign, target


def _center(x, mean):
    shifted = x - mean
    return shifted / np.maximum(np.linalg.norm(shifted, axis=1, keepdims=True), 1e-12)


def _dual(x, target):
    gram = x @ x.T
    gram.flat[:: len(x) + 1] += 1.0
    return x.T @ np.linalg.solve(gram, target)


def fit(h, yes, mode):
    """Return FP32 weights and FP64 centers, ordered same then opposite.

    A branch with no observations has the zero unit-ridge solution. Its
    center also stays zero. The response vector is never centered.
    """
    x, signs, target = _training(h, yes, mode)
    centers = np.zeros((2, x.shape[1]), dtype=np.float64)
    weights = np.zeros(centers.shape, dtype=np.float32)
    for i, sign in enumerate((1, -1)):
        selected = signs == sign
        if not selected.any():
            continue
        rows = x[selected]
        if i == 0 and mode == "centered":
            centers[i] = rows.mean(axis=0)
            rows = _center(rows, centers[i])
        weights[i] = _dual(rows, target[selected])
    return weights, centers


def _validate(params, width):
    if not isinstance(params, tuple) or len(params) != 2:
        raise ValueError("Expected a weight and center tuple")
    for a, dtype in zip(params, (np.float32, np.float64), strict=True):
        if (
            type(a) is not np.ndarray
            or a.shape != (2, width)
            or a.dtype != dtype
            or not np.isfinite(a).all()
        ):
            raise ValueError("Invalid axis parameters")
    if params[1][1].any():
        raise ValueError("Opposite-label rows cannot be centered")


def predict(h, s, params):
    """Return FP64 logits using only supplied signs and stored training means."""
    x = design(h, s)
    _validate(params, x.shape[1])
    weights, centers = params
    result = np.empty(len(x), dtype=np.float64)
    for i, sign in enumerate((1, -1)):
        use = s == sign
        rows = x[use]
        # For same-sign rows the design intercept is strictly positive.
        # Its training mean cannot vanish in a nonempty centered branch.
        if i == 0 and centers[0].any():
            rows = _center(rows, centers[0])
        result[use] = rows @ weights[i].astype(np.float64)
    return result


def _error(a, b):
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _verify_fits(x, signs, target, mode, params):
    weights, centers = params
    max_error = 0.0
    exact = True
    for i, sign in enumerate((1, -1)):
        rows = x[signs == sign]
        y = target[signs == sign]
        if not len(rows):
            if weights[i].any() or centers[i].any():
                raise ValueError("Nonzero empty branch")
            continue
        if i == 0 and mode == "centered":
            mean = rows.sum(axis=0) / len(rows)
            if not np.array_equal(centers[i], mean):
                raise ValueError("Incorrect training center")
            rows -= mean
            rows /= np.maximum(np.linalg.norm(rows, axis=1), 1e-12)[:, None]
        elif centers[i].any():
            raise ValueError("Unexpected center")
        dual = _dual(rows, y)
        if not np.array_equal(weights[i], dual.astype(np.float32)):
            raise ValueError("Stored coefficients differ from the rounded dual fit")
        u, singular, vt = np.linalg.svd(rows, full_matrices=False)
        svd = vt.T @ ((singular / (1.0 + singular**2)) * (u.T @ y))
        if not np.allclose(dual, svd, atol=1e-11, rtol=1e-10):
            raise ArithmeticError("Independent SVD differs from dual fit")
        # Exact cancellation can leave different tiny residuals in two solvers.
        exact &= np.array_equal(weights[i], svd.astype(np.float32))
        max_error = max(max_error, _error(dual, svd))
    return max_error, bool(exact)


def _isolation(h, yes, mode, params, signs):
    # Flip both labels in one group. This preserves group membership and
    # therefore leaves both centers and the other group's fit unchanged.
    for i, sign in enumerate((1, -1)):
        rows = np.flatnonzero(signs == sign)
        if len(rows):
            changed = yes.copy()
            changed[rows[0]] ^= True
            other, means = fit(h, changed, mode)
            if not _same(other[1 - i], params[0][1 - i]) or not _same(means, params[1]):
                raise ArithmeticError(
                    "A within-branch correction affected another fit or center"
                )

    # Hold back one query. Changing the other queries in its batch must
    # neither alter its prediction nor update either stored training array.
    trained = fit(h[1:], yes[1:], mode) if len(h) > 1 else params
    before = tuple(a.copy() for a in trained)
    group = np.array([1, -1, 1, -1])
    queries = np.repeat(h[:1], 4, axis=0)
    queries[2:] *= -1
    alone = predict(queries[:2], group[:2], trained)
    together = predict(queries, group, trained)[:2]
    if not np.allclose(alone, together, atol=1e-12, rtol=1e-12) or not all(
        _same(a, b) for a, b in zip(before, trained, strict=True)
    ):
        raise ArithmeticError("Query batch altered the fitted response")
    return _error(alone, together)


def audit(h, yes, mode, params):
    """Verify SVD agreement, exchange, response restoration and isolation."""
    x, signs, target = _training(h, yes, mode)
    _validate(params, x.shape[1])
    error, exact = _verify_fits(x, signs, target, mode, params)
    weights, centers = params
    logits = predict(h, signs, params)
    swapped, means = fit(h[:, ::-1], yes[:, ::-1], mode)
    if not np.array_equal(means, centers) or not np.allclose(
        weights, swapped, atol=1e-7, rtol=1e-6
    ):
        raise ArithmeticError("Training endpoint exchange changed the model")
    query_error = 0.0
    for s in (signs, -signs):
        expected = s * predict(h, s, params)
        actual = predict(h[:, ::-1], s, params)
        if not np.allclose(expected, actual, atol=1e-12, rtol=1e-12):
            raise ArithmeticError("Query endpoint exchange broke sign symmetry")
        query_error = max(query_error, _error(expected, actual))

    # Changing only A moves this observation between the two training groups.
    edited = yes.copy()
    edited[0, 0] ^= True
    changed = fit(h, edited, mode)
    altered_logits = predict(h, signs, changed)
    edited[0, 0] ^= True
    restored = fit(h, edited, mode)
    if not all(_same(a, b) for a, b in zip(params, restored, strict=True)) or not _same(
        logits, predict(h, signs, restored)
    ):
        raise ArithmeticError("Undoing a correction did not restore the original fit")
    held_error = _isolation(h, yes, mode, params, signs)
    return {
        "mode": mode,
        "pairs": len(h),
        "branchCounts": [int((signs == sign).sum()) for sign in (1, -1)],
        "roundedExact": exact,
        "maxUnroundedError": error,
        "maxQuerySwapError": query_error,
        "maxFitSwapError": _error(weights, swapped),
        "editWeightChange": _error(weights, changed[0]),
        "editLogitChange": _error(logits, altered_logits),
        "restoredWeightExact": True,
        "restoredCentersExact": True,
        "restoredLogitsExact": True,
        "maxHeldQueryError": held_error,
        "branchIsolation": True,
        "verified": True,
    }

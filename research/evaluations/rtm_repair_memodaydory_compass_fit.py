"""A normalized, signed pair design and independent unit-ridge audit."""

import numpy as np


def _hidden(h):
    if (
        type(h) is not np.ndarray
        or h.dtype != np.float32
        or h.ndim != 3
        or h.shape[1] != 2
        or not h.size
        or not np.isfinite(h).all()
    ):
        raise ValueError("Expected finite FP32 endpoint pairs [N, 2, width]")


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def design(h, s):
    """Return FP64 rows from signed unit endpoints and a signed intercept."""
    _hidden(h)
    if (
        type(s) is not np.ndarray
        or s.shape != (len(h),)
        or s.dtype.kind not in "iuf"
        or not ((s == 1) | (s == -1)).all()
    ):
        raise ValueError("Expected one +1 or -1 relation sign per pair")
    endpoints = _unit(h.astype(np.float64))
    sign = s.astype(np.float64)[:, None]
    joined = endpoints[:, 0] + sign * endpoints[:, 1]
    return _unit(np.concatenate((joined, 1.0 + sign), axis=1))


def _labels(h, yes):
    _hidden(h)
    if type(yes) is not np.ndarray or yes.dtype != np.bool_ or yes.shape != (len(h), 2):
        raise ValueError("Expected one boolean response per endpoint")
    sign = np.where(yes[:, 0] == yes[:, 1], 1.0, -1.0)
    target = np.where(yes[:, 0], 1.0, -1.0)
    return sign, target


def _dual(x, target):
    gram = x @ x.T
    gram.flat[:: len(x) + 1] += 1.0
    return x.T @ np.linalg.solve(gram, target)


def fit(h, yes):
    """Fit ridge with penalty one, including the intercept, then round once."""
    sign, target = _labels(h, yes)
    return _dual(design(h, sign), target).astype(np.float32)


def predict(h, s, weight):
    """Return FP64 logits using the supplied relation signs and FP32 weight."""
    x = design(h, s)
    if (
        type(weight) is not np.ndarray
        or weight.dtype != np.float32
        or weight.shape != (x.shape[1],)
        or not np.isfinite(weight).all()
    ):
        raise ValueError("Expected a finite matching FP32 weight vector")
    return x @ weight.astype(np.float64)


def _error(a, b):
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())


def audit(h, yes, weight):
    """Check the rounded model, a reversible correction and endpoint exchange."""
    sign, target = _labels(h, yes)
    logits = predict(h, sign, weight)
    x = design(h, sign)
    dual = _dual(x, target)
    # Thin SVD of the design avoids using the dual normal equations.
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    factors = singular / (1.0 + singular**2)
    svd = vt.T @ (factors * (u.T @ target))
    if not np.array_equal(weight, dual.astype(np.float32)):
        raise ValueError("Stored coefficients differ from the rounded dual fit")
    if not np.array_equal(weight, svd.astype(np.float32)):
        raise ArithmeticError("Independent SVD does not reproduce the rounded fit")

    # Hold query signs fixed while changing just the first training response.
    edited = yes.copy()
    edited[0, 0] ^= True
    changed = fit(h, edited)
    changed_logits = predict(h, sign, changed)
    edited[0, 0] ^= True
    restored = fit(h, edited)
    restored_logits = predict(h, sign, restored)
    if not np.array_equal(weight.view(np.uint32), restored.view(np.uint32)):
        raise ArithmeticError("Restoring the response changed coefficient bits")
    if not np.array_equal(logits.view(np.uint64), restored_logits.view(np.uint64)):
        raise ArithmeticError("Restoring the response changed logit bits")

    exchanged = h[:, ::-1]
    swapped_weight = fit(exchanged, yes[:, ::-1])
    if not np.allclose(weight, swapped_weight, rtol=1e-6, atol=1e-7):
        raise ArithmeticError("Swapping training endpoints changed the fit")
    query_error = 0.0
    # Exercise both possible signs for every query, even in a single-class fit.
    for s in (sign, -sign):
        expected = s * predict(h, s, weight)
        actual = predict(exchanged, s, weight)
        if not np.allclose(expected, actual, rtol=1e-12, atol=1e-12):
            raise ArithmeticError("Swapping query endpoints broke sign symmetry")
        query_error = max(query_error, _error(expected, actual))
    return {
        "pairs": len(h),
        "coefficients": len(weight),
        "roundedExact": True,
        "maxUnroundedError": _error(svd, dual),
        "editWeightChange": _error(weight, changed),
        "editLogitChange": _error(logits, changed_logits),
        "restoredWeightExact": True,
        "restoredLogitsExact": True,
        "maxQuerySwapError": query_error,
        "maxFitSwapError": _error(weight, swapped_weight),
        "verified": True,
    }

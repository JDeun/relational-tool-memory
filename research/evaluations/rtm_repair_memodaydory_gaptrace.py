"""Independent NumPy audit of a rank-four paired Dory input write."""

import numpy as np

# Numerical audit tolerances for FP32 reduction order, not bitwise guarantees
# across BLAS implementations. Addition, subtraction and opposition are exact.
_TOL = 16 * np.finfo(np.float32).eps
_FLOOR = 1e-12


def _norm(rows):
    return np.linalg.norm(rows, axis=1)


def _bits(left, right, name):
    if not np.array_equal(left.view(np.uint32), right.view(np.uint32)):
        raise ValueError(f"Invalid {name} bits")


def validate(
    xend, gap, cap, planned, post, early, params, enable, mode="soft", reverse=False
):
    """Check four opposed writes, including the actual rounded input changes."""
    if (
        type(xend) is not np.ndarray
        or xend.ndim != 2
        or not xend.shape[1]
        or not isinstance(params, tuple)
        or len(params) != 3
        or type(enable) is not np.ndarray
        or enable.dtype != np.bool_
        or enable.shape != (4,)
        or not isinstance(mode, str)
        or mode not in ("soft", "unit", "half")
        or type(reverse) is not bool
    ):
        raise ValueError(
            "Expected four endpoint pairs, three parameters and valid flags"
        )
    d = xend.shape[1]
    a, v, sigma = params
    for arr, shape in (
        (xend, (8, d)),
        (gap, (4,)),
        (cap, (4,)),
        (planned, (8, d)),
        (post, (8, d)),
        (early, (8, d)),
        (a, (d + 1, 4)),
        (v, (4, d)),
        (sigma, (1,)),
    ):
        if (
            type(arr) is not np.ndarray
            or arr.dtype != np.float32
            or arr.shape != shape
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"Expected finite FP32 array of shape {shape}")
    if sigma[0] <= 0 or np.signbit(gap).any() or np.signbit(cap).any():
        raise ValueError("Invalid scale, gap or cap")

    # GapPath masks by multiplication. The two zero signs therefore remain
    # opposite even when disabled, and a disabled -0 input must stay -0.
    _bits(planned[::2], -planned[1::2], "opposition")
    active = enable.repeat(2)[:, None]
    if planned[::2][~enable].any():
        raise ValueError("Nonzero disabled write")
    with np.errstate(over="ignore", under="ignore"):
        _bits(post, np.where(active, xend + planned, xend), "post")
        _bits(early, post - xend, "early")

    x = xend.astype(np.float64)
    size = _norm(x)
    limit = 0.05 * np.minimum(size[::2], size[1::2])
    u = x / np.maximum(size, _FLOOR)[:, None]
    diff = u[::2] - u[1::2]
    distance = _norm(diff)
    # Subtracting two normalized states can expose the rounding errors of
    # both operands even if the relative error in their distance is large.
    diff_error = _TOL * (abs(u[::2]) + abs(u[1::2]))
    gap_error = _norm(diff_error) + _TOL * distance
    same = (x[::2] == x[1::2]).all(axis=1)
    if (
        (abs(gap - distance) > gap_error).any()
        or gap[same].any()
        or (abs(cap - limit) > _TOL * limit).any()
    ):
        raise ValueError("Invalid gap or cap")

    def denominator(norm):
        if mode == "half":
            return np.full(4, 2.0)
        if mode == "soft":
            return np.hypot(norm, 1 / 16)
        return np.maximum(norm, _FLOOR)

    divisor = denominator(distance)
    # The checked FP32 distance constrains the denominator error much more
    # tightly than a worst case estimate, especially in unit mode.
    observed = denominator(gap.astype(np.float64))
    divisor_error = abs(observed - divisor) + _TOL * observed

    # Evaluate the bias-free map in FP64. Propagate cancellation through
    # the normalization denominator and use absolute products for both
    # reductions so a near-zero dot product needs no relative error bound.
    a = a[:-1].astype(np.float64)
    v = v.astype(np.float64)
    features = diff / divisor[:, None]
    raw = (features @ a) @ v
    if reverse:
        raw = -raw
    numerator_error = diff_error + abs(features) * divisor_error[:, None]
    feature_error = numerator_error / observed[:, None]
    raw_error = ((feature_error + 2 * _TOL * abs(features)) @ abs(a)) @ abs(v)
    first = planned[::2]
    reliable = abs(raw) > raw_error
    if ((np.signbit(first) != np.signbit(raw)) & reliable).any():
        raise ValueError("Invalid write or masked zero sign")
    if first[(gap == 0) | (cap == 0)].any():
        raise ValueError("Nonzero degenerate write")

    # Projection onto a ball cannot amplify absolute errors. For strongly
    # clipped vectors the direction error is also bounded by twice the raw
    # relative error. The final allowance covers the cap and scale rounding.
    length = _norm(raw)
    ratio = np.divide(limit, length, out=np.ones(4), where=length > 0)
    ideal = raw * np.minimum(1, ratio)[:, None]
    error = np.minimum(1, 2 * ratio) * _norm(raw_error) + 2 * _TOL * _norm(ideal)
    actual = first.astype(np.float64)
    if (_norm(actual) > (1 + _TOL) * limit).any() or (
        _norm(actual - ideal)[enable] > error[enable]
    ).any():
        raise ValueError("Invalid paired write")
    return True


def validate_scalar(
    scores, margins, adjustment, xend, report, gap, cap, params, enable
):
    """Recompute both direct soft controls without vector edits or torch."""
    if (
        type(xend) is not np.ndarray
        or xend.ndim != 2
        or not xend.shape[1]
        or not isinstance(params, tuple)
        or len(params) != 3
        or type(enable) is not np.ndarray
        or enable.shape != (4,)
        or enable.dtype != np.bool_
    ):
        raise ValueError("Expected four FP32 endpoint pairs and flags")
    a, v, sigma = params
    d = xend.shape[1]
    if type(a) is not np.ndarray or a.shape not in ((d + 1, 1), (2 * d + 1, 1)):
        raise ValueError("Invalid scalar map")
    for arr, shape in (
        (scores, (8,)),
        (margins, (8,)),
        (adjustment, (8,)),
        (xend, (8, d)),
        (report, (8, d)),
        (gap, (4,)),
        (cap, (4,)),
        (a, a.shape),
        (v, (1, 1)),
        (sigma, (1,)),
    ):
        if (
            type(arr) is not np.ndarray
            or arr.dtype != np.float32
            or arr.shape != shape
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"Expected finite scalar trace array of shape {shape}")
    if (
        sigma[0] <= 0
        or np.signbit(gap).any()
        or np.signbit(cap).any()
        or adjustment[~enable.repeat(2)].any()
    ):
        raise ValueError("Invalid scalar limits or inactive adjustment")
    _bits(adjustment[::2], -adjustment[1::2], "scalar opposition")
    _bits(
        scores,
        np.where(enable.repeat(2), margins + adjustment, margins),
        "direct score",
    )

    x = xend.astype(np.float64)
    size = _norm(x)
    limit = 0.05 * float(sigma[0]) * np.minimum(size[::2], size[1::2])
    unit = x / np.maximum(size, _FLOOR)[:, None]
    diff = unit[::2] - unit[1::2]
    length = _norm(diff)
    residual = _TOL * (abs(unit[::2]) + abs(unit[1::2]))
    if (
        (abs(gap - length) > _norm(residual) + _TOL * length).any()
        or gap[(x[::2] == x[1::2]).all(1)].any()
        or (abs(cap - limit) > _TOL * limit).any()
        or (abs(adjustment[::2]) > (1 + _TOL) * limit).any()
    ):
        raise ValueError("Invalid scalar gap or cap")
    divisor = np.hypot(length, 1 / 16)
    measured = np.hypot(gap.astype(float), 1 / 16)
    features = diff / divisor[:, None]
    error = (
        residual / measured[:, None]
        + abs(features) * (abs(divisor - measured) / measured + 3 * _TOL)[:, None]
    )
    if len(a) == 2 * d + 1:
        report = report.astype(np.float64)
        contrast = report[::2] - report[1::2]
        span = contrast / np.maximum(_norm(contrast), _FLOOR)[:, None]
        features = np.concatenate((features, span), axis=1)
        error = np.concatenate((error, 3 * _TOL * abs(span)), axis=1)
    coefficient = a[:-1, 0].astype(np.float64)
    final = np.clip(features @ coefficient, -limit, limit)
    tolerance = error @ abs(coefficient) + _TOL * (limit + abs(final))
    if (abs(final - adjustment[::2])[enable] > tolerance[enable]).any():
        raise ValueError("Incorrect direct gap adjustment")
    return True

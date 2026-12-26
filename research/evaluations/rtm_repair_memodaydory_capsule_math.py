"""Independent primal fits and per-endpoint arithmetic for the capsule audit."""

import math

import numpy as np
from rtm_repair_memodaydory_capsule_fit import propose

FP64_TOL = 1e-9


def _check(data, widths, dtype):
    for key, (shape, kind) in widths.items():
        x = data.get(key)
        if (
            not isinstance(x, np.ndarray)
            or x.shape != shape
            or x.dtype != (dtype if kind == "native" else np.float64)
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid capsule field {key}")


def _primal(features, target):
    return np.linalg.solve(
        features.T @ features + np.eye(features.shape[1]),
        features.T @ target,
    )


def _error(actual, reference):
    return float(np.max(np.abs(actual.astype(float) - reference.astype(float))))


def _unit(x):
    length = math.hypot(*x)
    return x / length if length else np.zeros_like(x)


def _features(h):
    unit = np.array([_unit(row) for row in h])
    pairs = np.array(
        [np.r_[abs(a - b), a * b] for a, b in zip(unit[::2], unit[1::2], strict=True)]
    )
    return unit, pairs


def _oracle(h, x, pairs, w, r):
    """Rebuild all vector terms without the inference implementation."""
    level = x @ w
    relation = pairs @ r
    direction = _unit(w)
    lengths = np.array([math.hypot(*row) for row in h])
    message = np.empty(64)
    cap = np.empty(64)
    delta = np.empty_like(x)
    for i in range(64):
        j = i ^ 1
        q = math.tanh(relation[i // 2])
        message[i] = q * math.tanh(level[j])
        tangent = x[j] - (x[j] @ x[i]) * x[i]
        move = message[i] * direction + q * tangent
        cap[i] = 0.05 * min(lengths[i], lengths[j])
        delta[i] = move * (cap[i] / max(1.0, math.hypot(*move)))
    return level, relation, message, cap, lengths, delta


def _trace(data, w, r, training):
    h = data["h"].reshape(64, 8)
    base = data["base"].ravel().astype(float)
    x, pairs = _features(h.astype(float))
    level, relation, message, cap, lengths, expected = _oracle(
        h.astype(float), x, pairs, w, r
    )
    errors = {}
    if training:
        # Use the exact pre-addition rounding used to fit the direct control.
        proposals = [propose(batch, w, r) for batch in data["h"]]
        for key, target in (
            ("level", level),
            ("relation", relation),
            ("message", message),
            ("delta", expected),
        ):
            actual = np.concatenate([p[key] for p in proposals])
            errors[key] = _error(actual, target)
        delta = np.concatenate([p["delta"] for p in proposals]).astype(h.dtype)
    else:
        delta = data["delta"].reshape(64, 8)
    rounded = delta.astype(float)
    effective = (h + delta).astype(float) - h.astype(float)
    offered = np.array([math.hypot(*row) for row in rounded])
    moved = np.array([math.hypot(*row) for row in effective])
    # Allow a componentwise rounding unit for conversion, then one for addition.
    # Avoid relative division when either endpoint of a pair has zero length.
    finfo = np.finfo(h.dtype)
    floor = math.sqrt(8) * float(finfo.smallest_subnormal)
    rounded_cap = cap * (1.0 + finfo.eps) + floor
    effective_cap = rounded_cap + (lengths + rounded_cap) * finfo.eps + floor
    failures = (offered > rounded_cap) | (moved > effective_cap)
    failures |= (cap == 0) & (rounded != 0).any(axis=1)
    tolerance = 2e-7 if h.dtype == np.float32 else FP64_TOL
    displacement_error = _error(rounded, expected.astype(h.dtype))
    report = {
        "signalErrors": errors,
        "nativeDisplacementError": displacement_error,
        "nativeTolerance": tolerance,
        "capFailures": int(failures.sum()),
        "nonzeroProposals": int((rounded != 0).any(axis=1).sum()),
        "effectiveMoves": int((effective != 0).any(axis=1).sum()),
        "maxNorm": float(offered.max()),
        "maxEffectiveNorm": float(moved.max()),
        "passed": bool(
            not failures.any()
            and displacement_error <= tolerance
            and all(e <= FP64_TOL for e in errors.values())
        ),
    }
    features = np.column_stack((x, rounded, level, relation.repeat(2), message, base))
    return features, report


def audit(train, test):
    """Check a single precision. No test targets or test full scores are used."""
    if not isinstance(train, dict) or not isinstance(test, dict):
        raise TypeError("Expected training and test dictionaries")
    h = train.get("h")
    if not isinstance(h, np.ndarray) or h.dtype not in (np.float32, np.float64):
        raise ValueError("Expected FP32 or FP64 hidden states")
    common = {"h": ((8, 8, 8), "native"), "base": ((8, 8), "native")}
    _check(
        train,
        {
            **common,
            "full": ((8, 8), "native"),
            "w": ((8,), "float64"),
            "r": ((16,), "float64"),
            "coef": ((20,), "float64"),
        },
        h.dtype,
    )
    _check(
        test,
        {**common, "delta": ((8, 8, 8), "native"), "direct": ((8, 8), "float64")},
        h.dtype,
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        x, pairs = _features(h.reshape(64, 8).astype(float))
        yes = train["full"].ravel() > 0
        same = yes[::2] == yes[1::2]
        expected_w = _primal(x, np.where(yes, 1.0, -1.0))
        expected_r = _primal(pairs, np.where(same, 1.0, -1.0))
        w, r, coef = train["w"], train["r"], train["coef"]
        train_features, first = _trace(train, w, r, True)
        test_features, second = _trace(test, w, r, False)
        residual = train["full"].astype(float) - train["base"].astype(float)
        expected_coef = _primal(train_features, residual.ravel())
        direct = test["base"].ravel().astype(float) + test_features @ coef
        errors = {
            "levelWeight": _error(w, expected_w),
            "relationWeight": _error(r, expected_r),
            "directWeight": _error(coef, expected_coef),
            "directScore": _error(test["direct"].ravel(), direct),
        }
    return {
        "passed": first["passed"]
        and second["passed"]
        and all(e <= FP64_TOL for e in errors.values()),
        "errors": errors,
        "fp64Tolerance": FP64_TOL,
        "train": first,
        "test": second,
    }

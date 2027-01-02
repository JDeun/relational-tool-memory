"""Compare stored endpoint and final arrays with a fixed reference denominator."""

import numpy as np

PAIRS = ((3, 2), (2, 1), (1, 0), (3, 0), (5, 4), (0, 4), (1, 4), (2, 4), (3, 4))


def _array(value, shape, name):
    if (
        type(value) is not np.ndarray
        or value.dtype != np.float64
        or not value.size
        or value.shape != shape
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Expected nonempty finite float64 {name} of shape {shape}")


def _scaled(actual, ref):
    return np.abs(actual - ref) / (1 + np.abs(ref))


def _comparison(endpoints, final, j, i):
    tolerance = 1e-12 if (j, i) == (5, 4) else 2e-5
    layers = _scaled(endpoints[:, j], endpoints[:, i]).max(axis=(2, 3))
    end = _scaled(final[:, j], final[:, i]).max(axis=1)
    failures = layers > tolerance
    first = [int(np.argmax(row)) if row.any() else None for row in failures]
    sign = (final[:, j] > 0) != (final[:, i] > 0)
    x, y = endpoints[:, j, 42], endpoints[:, i, 42]
    exact = (x == y).all(axis=(1, 2))
    bits = (x.view(np.uint64) == y.view(np.uint64)).all(axis=(1, 2))
    return {
        "tolerance": tolerance,
        "maxByLayer": layers.max(axis=0).tolist(),
        "firstFailingLayer": first,
        "layer42Exceeded": np.flatnonzero(failures[:, 42]).tolist(),
        "layer42Max": float(layers[:, 42].max()),
        "layer42MaxBySeed": layers[:, 42].tolist(),
        "finalExceeded": np.flatnonzero(end > tolerance).tolist(),
        "finalMax": float(end.max()),
        "finalMaxBySeed": end.tolist(),
        "finalSignDisagreements": int(sign.sum()),
        "finalSignDisagreementsBySeed": sign.sum(axis=1).tolist(),
        "exactLayer42Seeds": int(exact.sum()),
        "bitExactLayer42Seeds": int(bits.sum()),
    }


def _residual(data):
    # Check signed differences before taking any absolute values, maxima or
    # reference scaling. The two evaluation orders need not round identically.
    a, b, c, d = (data[:, k] for k in range(4))
    via = (d - c) + (c - b) + (b - a)
    error = np.abs((d - a) - via)
    scale = 1 + np.abs(data[:, :4]).max(axis=1)
    # Six differences/sums on terms bounded by twice the input magnitude.
    if np.any(error / scale > 16 * np.finfo(np.float64).eps):
        raise ArithmeticError(
            "Signed differences do not telescope within FP64 roundoff"
        )
    return float(error.max())


def analyze(endpoints, final):
    """Return j-vs-i comparisons, using i as reference and zero-based seed indices.

    Each endpoint array stores eight rows of width eight per layer. Final
    signs compare strict positive decisions. The signed sum is an arithmetic
    check only and has no attribution semantics.
    """
    n = endpoints.shape[0] if type(endpoints) is np.ndarray and endpoints.ndim else 0
    _array(endpoints, (n, 6, 43, 8, 8), "endpoints")
    _array(final, (n, 6, 8), "final margins")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        try:
            result = {
                f"{j}vs{i}": _comparison(endpoints, final, j, i) for j, i in PAIRS
            }
            layers = _residual(endpoints)
            margins = _residual(final)
        except FloatingPointError as exc:
            raise ValueError("Differences exceed the finite FP64 range") from exc
    result["telescoping"] = {
        "endpointMaxAbsResidual": layers,
        "finalMaxAbsResidual": margins,
        "maxAbsResidual": max(layers, margins),
    }
    return result

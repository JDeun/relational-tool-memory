"""Independent NumPy checks on the signed writes archived in R5944 and R5945."""

import numpy as np

_DISPLAY = (64, 4, 2)
_CASES = (64, 4, 2, 3, 2)
_ARMS = ("joint", "permutation", "unit", "opposite", "off")


def _array(raw, key, shape):
    a = np.asarray(raw[key])
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError(f"Invalid {key} array")
    return a.astype(np.float64, copy=False)


def _compare(key, actual, expected, tol=1e-10):
    gap = np.abs(actual - expected)
    if not np.isfinite(gap).all() or (gap > tol).any():
        raise ValueError(f"Mismatch in {key}")
    return float(gap.max(initial=0))


def _training(grad, logits):
    # Only the original 16 tools. The production write stores its axis in FP32.
    rows = grad[:16].reshape(128, -1)
    lengths = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    if not (lengths > 0).all():
        raise ValueError("Zero training derivative")
    axis = (rows / lengths[:, None]).sum(axis=0)
    norm = np.sqrt(axis @ axis)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Undefined training direction")
    axis = (axis / norm).astype(np.float32).astype(float)
    projection = np.einsum("...d,d->...", grad, axis)
    k = np.sort(projection[:16].ravel())[63:65].mean()
    if not k > 0:
        raise ValueError("Nonpositive sensitivity")
    z = logits[:16]
    balanced = (z[:, :, 0, 0] + z[:, :, 1, 1] - z[:, :, 0, 1] - z[:, :, 1, 0]) / 2
    scale = np.linalg.norm(balanced.ravel()) / 8
    return axis, projection, k, scale


def _status(m, off):
    # Compare status in addition to independently checking both recorded state cycles.
    counts = {
        "mainRows": 64 * 48 * 5,
        "auditRows": 2 * 2 * 48 * 5,
        "forwardRows": 68 * 48 * 5,
        "gradientRows": 64 * 8,
        "totalRows": 68 * 48 * 5 + 64 * 8,
    }
    if (
        any(m[k] != n for k, n in counts.items())
        or m["checkedTools"] != [40, 63]
        or m["restored"] != 0
        or not off <= m["replayError"] <= 0.001
        or not all(
            np.isfinite(m[k]) and m[k] >= 0 for k in ("gradientSeconds", "tailSeconds")
        )
        or ("ordinary" in m and m["ordinary"] != [6, 0])
        or ("arms" in m and tuple(m["arms"]) != _ARMS)
    ):
        raise ValueError("Invalid replay, restoration or compute audit")


def verify(x, related, v, m):
    """Check the training fit, all transfer amounts, paired controls and no-write rows."""
    if x["mlpInput"].ndim != 4 or x["gate"].ndim != 4:
        raise ValueError("Expected four-dimensional final-layer inputs")
    width = x["mlpInput"].shape[-1]
    if not width:
        raise ValueError("Missing feature axis")
    h = _array(x, "mlpInput", (*_DISPLAY, width))
    _array(x, "residual", h.shape)
    _array(x, "gate", (*_DISPLAY, x["gate"].shape[-1]))
    base = _array(x, "logits", (*_DISPLAY, 2))
    if (
        related.shape != (64, 4, 3)
        or related.dtype != np.float64
        or not (np.abs(related) <= 1).all()
        or ("related" in v and not np.array_equal(v["related"], related))
    ):
        raise ValueError("Invalid relationship scores")
    grad = _array(v, "grad", h.shape)
    d, projected, k, scale = _training(grad, base)
    errors = {}
    for key, expected in (
        ("direction", d),
        ("sensitivity", k),
        ("scale", scale),
        ("projected", projected),
    ):
        errors[key + "Max"] = _compare(
            key, _array(v, key, np.shape(expected)), expected
        )

    # For each confirmed item the other three are in ascending original slot order.
    rest = np.array([[j for j in range(4) if j != i] for i in range(4)])
    caps = np.sqrt((h * h).sum(axis=-1))[:, rest][:, :, None] / 10
    signs = np.array([[1.0, -1.0], [-1.0, 1.0]])[:, None, :]
    unit = np.clip(signs * scale / k, -caps, caps)
    shifts = signs * related[:, :, None, :, None] * scale / k
    expected = np.clip(shifts, -caps, caps)
    step = _array(v, "step", _CASES)
    errors["stepMax"] = _compare("step", step, expected)
    errors["signedMax"] = _compare("role sign", step[:, :, 0], -step[:, :, 1])

    results = _array(v, "logits", (*_CASES, 5, 2))
    joint, perm, constant, opposite, off = np.moveaxis(results, -2, 0)
    original = base[:, rest][:, :, None]
    errors["offLogitMax"] = _compare("off logits", off, original, 0.001)
    errors["offMarginMax"] = _compare(
        "off A-B margin",
        off[..., 0] - off[..., 1],
        original[..., 0] - original[..., 1],
        0.001,
    )
    _status(m, errors["offLogitMax"])
    # Opposite writes must exchange the two report branches. At zero or equal
    # clipped displacements additional controls replay the identical input.
    errors["exchangeMax"] = _compare(
        "exchanged output", opposite, joint[:, :, ::-1], 0.001
    )
    zero = expected == 0
    same, reversed_ = expected == unit, expected == -unit
    errors["controlMax"] = max(
        _compare("no report effect off", off[:, :, 0], off[:, :, 1], 0.001),
        _compare("zero write", joint[zero], off[zero], 0.001),
        _compare("zero permutation", perm[zero], off[zero], 0.001),
        _compare("unit write", joint[same], constant[same], 0.001),
        _compare(
            "negative unit write", opposite[reversed_], constant[reversed_], 0.001
        ),
    )
    return errors


def state_cycle(v):
    width = v["direction"].size
    trace = _array(v, "exchangeTrace", (2, 3, 5, 4, 2, 3, 2, width))
    original, exchanged, restored = trace.transpose(1, 0, 2, 3, 4, 5, 6, 7)
    np.testing.assert_array_equal(restored, original)
    np.testing.assert_array_equal(exchanged, original[:, :, :, ::-1])
    np.testing.assert_array_equal(original[:, 4, :, 0], original[:, 4, :, 1])
    return int(
        np.count_nonzero(np.any(original[:, 0, :, 0] != original[:, 0, :, 1], axis=-1))
    )

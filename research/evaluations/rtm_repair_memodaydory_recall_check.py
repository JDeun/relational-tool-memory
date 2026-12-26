"""Post-seal NumPy replay of ten learned-relation and scalar-control paths."""

from collections.abc import Mapping

import numpy as np

_EPS = np.finfo(np.float32).eps


def _array(value, shape, key, dtype=np.float32):
    if (
        type(value) is not np.ndarray
        or value.dtype != dtype
        or value.shape != shape
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Invalid {key}")
    return value


def _same(a, b, key):
    if not np.array_equal(a.view(np.uint32), b.view(np.uint32)):
        raise ValueError(f"Incorrect {key}")


def _validate(raw, weight, order):
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("Expected a captured trial")
    _array(weight, (6146,), "relation weight")
    _array(order, (3, 8, 10), "expected order", np.int64)
    measured = _array(raw.get("order"), order.shape, "order", np.int64)
    if (
        not np.array_equal(measured, order)
        or (np.sort(measured) != np.arange(10)).any()
    ):
        raise ValueError("Invalid comparison schedule")
    for key, shape in (
        ("scores", (10, 8, 4, 2)),
        ("unadjusted", (10, 8, 4, 2)),
        ("h42", (10, 8, 8, 3072)),
        ("delta", (10, 8, 8, 3072)),
        ("raw", (10, 8, 4)),
        ("gate", (10, 8, 4)),
        ("probe", (8, 8)),
    ):
        _array(raw.get(key), shape, key)
    for key, shape in (
        ("ns", (3, 10, 8)),
        ("peak", (3, 10, 8)),
        ("baseline", (3, 10, 8)),
        ("lengths", (2, 8, 8)),
        ("isolatedLengths", (2, 8, 8)),
        ("briefLengths", (8, 8)),
        ("position", (8, 8)),
        ("spans", (8, 8, 2, 2)),
    ):
        if (_array(raw.get(key), shape, key, np.int64) <= 0).any():
            raise ValueError(f"Nonpositive {key}")
    if (raw["baseline"] > raw["peak"]).any():
        raise ValueError("Inconsistent RSS")
    for key in ("signal", "numeric", "shared", "near", "boundary"):
        _array(raw.get(key), (8, 4), key, np.bool_)
    signal, numeric = raw["signal"], raw["numeric"]
    near, boundary = raw["near"], raw["boundary"]
    if (
        not np.array_equal(raw["shared"], numeric & ~signal)
        or (near & boundary).any()
        or ((near | boundary) & ~(numeric & signal)).any()
    ):
        raise ValueError("Inconsistent relation masks")
    for k in range(1, 10):
        _same(raw["h42"][k], raw["h42"][0], f"pre-write h42 on path {k}")


def _gates(raw, weight, left, right):
    z, g = raw["raw"], raw["gate"]
    for k in (0, 6, 7, 8):
        if z[k].any() or g[k].any():
            raise ValueError(f"Unexpected relation on path {k}")

    def norm(x):
        return np.linalg.norm(x, axis=-1)

    # Recover the symmetric features in FP64 from the matched hidden states.
    # Bound FP32 reduction noise by absolute products, even for cancellation.
    total, distance = left + right, abs(left - right)
    ratio = 4 * norm(distance) / np.maximum(norm(left) + norm(right), 1e-12)
    phi = np.concatenate(
        (
            total / np.maximum(norm(total), 1e-12)[..., None],
            distance / np.maximum(norm(distance), 1e-12)[..., None],
            ratio[..., None],
            np.ones((*ratio.shape, 1)),
        ),
        axis=-1,
    )
    products = phi * weight
    error = abs(products.sum(axis=-1) - z[2])
    if (error > 32 * _EPS * abs(products).sum(axis=-1)).any():
        raise ValueError("Incorrect learned relation")
    # The actual FP32 dot product decides ties at the inclusive threshold.
    soft = np.where(abs(z[2]) >= 0.25, np.clip(z[2], -1, 1), np.float32(0))
    for k in (2, 3, 4, 5):
        _same(z[k], z[2], f"raw relation on path {k}")
        _same(g[k], -soft if k == 5 else soft, f"gate on path {k}")

    probe = raw["probe"].astype(float)
    gap = abs(probe[:, ::2] - probe[:, 1::2])
    ordinary = gap / (gap + np.log(3.0))
    for k, mask in ((1, raw["shared"]), (9, raw["shared"] | raw["near"])):
        _same(z[k], g[k], f"rule trace on path {k}")
        if (
            (g[k][mask] != -1).any()
            or (g[k][~mask] < 0).any()
            or (g[k][~mask] > 1).any()
            or not np.allclose(g[k][~mask], ordinary[~mask], rtol=1e-5, atol=1e-6)
        ):
            raise ValueError(f"Incorrect rule gate on path {k}")
    _same(g[9][~raw["near"]], g[1][~raw["near"]], "unchanged rule gates")
    return float(error.max())


def _writes(raw, left, right):
    delta, g, scores = raw["delta"], raw["gate"], raw["scores"]
    cap = 0.05 * np.minimum(
        np.linalg.norm(left, axis=-1), np.linalg.norm(right, axis=-1)
    )
    half = (left - right) / 2
    clipped = (
        half
        * np.minimum(1, cap / np.maximum(np.linalg.norm(half, axis=-1), 1e-30))[
            ..., None
        ]
    )
    for k in (0, 3, 4, 6, 7, 8):
        if delta[k].any():
            raise ValueError(f"Unexpected state edit on path {k}")
    if not np.array_equal(delta[5], -delta[2]):
        raise ValueError("Incorrect reverse write")
    direction_error = fraction = 0.0
    for k in (1, 2, 5, 9):
        first, second = delta[k, :, ::2], delta[k, :, 1::2]
        if not np.array_equal(first, -second) or first[g[k] == 0].any():
            raise ValueError(f"Invalid opposed write on path {k}")
        expected = g[k, ..., None] * clipped
        error = abs(first - expected)
        if (
            error > 32 * _EPS * abs(expected) + np.finfo(np.float32).smallest_subnormal
        ).any():
            raise ValueError(f"Incorrect clipped write on path {k}")
        length = np.linalg.norm(first.astype(float), axis=-1)
        ratio = length / np.maximum(cap, 1e-30)
        if (ratio > 1 + 16 * _EPS).any():
            raise ValueError(f"Write exceeds cap on path {k}")
        direction_error = max(direction_error, float(error.max()))
        fraction = max(fraction, float(ratio.max()))
        off = length == 0
        _same(scores[k][off], scores[0][off], f"inactive scores on path {k}")
    inactive = ~raw["near"]
    rows = inactive.repeat(2, axis=1)
    _same(delta[9][rows], delta[1][rows], "unchanged rule writes")
    _same(scores[9][inactive], scores[1][inactive], "unchanged rule scores")
    return direction_error, fraction


def _readouts(raw):
    scores, before = raw["scores"], raw["unadjusted"]
    base, gate = scores[0], raw["gate"][2]
    for k in range(10):
        _same(
            before[k],
            scores[k] if k in (1, 2, 5, 9) else base,
            f"unadjusted scores on path {k}",
        )
    _same(scores[6], base, "zero-weight bypass")
    # Explicit FP32 operations match the two direct controls. Bypassing
    # a zero gate avoids the rounding incurred by recombining mean and gap.
    mean = base.mean(axis=-1, dtype=np.float32)
    contrast = (base[..., 0] - base[..., 1]) * np.float32(0.5)
    for k, coeff in ((3, gate), (4, np.sign(gate))):
        moved = (np.float32(1) + coeff) * contrast
        pair = np.stack((mean + moved, mean - moved), axis=-1)
        _same(
            scores[k],
            np.where(coeff[..., None] == 0, base, pair),
            f"direct scores on path {k}",
        )
    selective = (raw["signal"] & ~raw["numeric"])[..., None]
    shifted = np.where(selective, base + np.float32(0.4), base)
    _same(scores[7], shifted, "category offset")
    mask = (raw["shared"] | raw["near"])[..., None]
    average = shifted.mean(axis=-1, keepdims=True, dtype=np.float32)
    _same(scores[8], np.where(mask, average, shifted), "averaged category offset")


def check(raw, weight, order):
    """Audit captured writes and controls without any answer keys."""
    _validate(raw, weight, order)
    states = raw["h42"][0].astype(float)
    left, right = states[:, ::2], states[:, 1::2]
    error = _gates(raw, weight, left, right)
    direction, fraction = _writes(raw, left, right)
    _readouts(raw)
    gate = raw["gate"][2]
    base = raw["scores"][0].view(np.uint32)
    learned = raw["scores"][2].view(np.uint32)
    return {
        "activePairs": int((gate != 0).sum()),
        "positivePairs": int((gate > 0).sum()),
        "negativePairs": int((gate < 0).sum()),
        "abstainedPairs": int((gate == 0).sum()),
        "unchangedPairs": int((base == learned).all(axis=-1).sum()),
        "maxRelationError": error,
        "maxDirectionError": direction,
        "maxWriteFraction": fraction,
    }

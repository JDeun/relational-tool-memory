"""Independent NumPy replay of bridge routing, writes and margin decisions."""

import numpy as np


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _array(a, shape, dtype, name):
    _require(
        type(a) is np.ndarray
        and a.shape == shape
        and a.dtype == dtype
        and np.isfinite(a).all(),
        f"Invalid {name} array",
    )


def _error(actual, expected, name):
    difference = np.abs(actual.astype(np.float64) - expected)
    _require(np.all(difference <= 2e-5 + 2e-6 * np.abs(expected)), f"{name} mismatch")
    return float(difference.max())


def _length(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)


def _unit(x):
    return x / np.maximum(_length(x), 1e-12)


def _evidence(h, relation, theta):
    # Reconstruct both heads from the first arm's pre-write states only.
    x = h.astype(np.float64)
    a, b = x[:, ::2], x[:, 1::2]
    distance = np.abs(a - b)
    gap = 4 * _length(distance) / np.maximum(_length(a) + _length(b), 1e-12)
    features = np.concatenate(
        (_unit(a + b), _unit(distance), gap, np.ones_like(gap)), axis=-1
    )
    orientation = _unit(x) @ theta[:-1] + theta[-1]
    score = features @ relation
    cap = 0.05 * np.minimum(_length(a), _length(b))
    half = (a - b) / 2
    legacy = half * np.minimum(1, cap / np.maximum(_length(half), 1e-30))
    return orientation, score, cap, legacy


def _polarity(orientation, gate):
    sign = np.where(gate < 0, np.float32(1), np.float32(-1))
    first = np.sign(orientation[:, ::2] + sign * orientation[:, 1::2])
    return np.stack((first, sign * first), axis=-1)


def _check_final(arm, tail, final, active, gate, polarity):
    expected = tail.copy().reshape(8, 4, 2)
    adjusted = np.zeros_like(active)
    if arm == 4:
        adjusted = active
        expected[active] += (
            np.float32(0.4) * np.abs(gate[active, None]) * polarity[active]
        )
    elif arm == 5:
        adjusted = active
        a, b = expected[active].T
        mean = (a + b) * np.float32(0.5)
        moved = (1 + gate[active]) * ((a - b) * np.float32(0.5))
        expected[active] = np.stack((mean + moved, mean - moved), axis=-1)
    bypass = ~np.repeat(adjusted, 2, axis=1)
    _require(
        np.array_equal(final[bypass], tail[bypass]), f"Unexpected final edit {arm}"
    )
    return _error(final, expected.reshape(8, 8), f"Final margin {arm}")


def verify(raw, relation, theta):
    """Check ten arms on eight batches without labels or a backbone forward.

    Numeric evidence is recomputed in FP64. Thresholds and polarities use
    the checked stored FP32 scores, so rounding at a boundary cannot change
    the decision being audited. Rule-specific writes are checked separately.
    """
    _require(isinstance(raw, dict), "Expected an array dictionary")
    h = raw.get("h42")
    _require(type(h) is np.ndarray and h.ndim == 4 and h.shape[-1], "Invalid h42")
    width = h.shape[-1]
    _array(relation, (2 * width + 2,), np.float32, "relation")
    _array(theta, (width + 1,), np.float32, "theta")
    for name in ("bits", "strong", "sent"):
        _array(raw.get(name), (10, 8, 8), np.bool_, name)
    for name in ("tail", "final", "orientation"):
        _array(raw.get(name), (10, 8, 8), np.float32, name)
    for name in ("raw", "gate"):
        _array(raw.get(name), (10, 8, 4), np.float32, name)
    for name in ("h42", "delta"):
        _array(raw.get(name), (10, 8, 8, width), np.float32, name)
    _require(np.all(h.view(np.uint32) == h[0].view(np.uint32)), "Unequal pre-write h42")
    for name in ("orientation", "strong", "sent"):
        _require(not raw[name][:2].any(), f"Unexpected early {name} on full reads")
    for name in ("raw", "gate", "delta"):
        _require(not raw[name][0].any(), f"Unexpected base {name}")
    for name in ("strong", "sent"):
        cuts = raw[name]
        _require(np.all(cuts[[3, 4, 5, 6, 9]] == cuts[2]), f"Unequal cuts {name}")
    _require(np.all(raw["tail"][3:6] == raw["tail"][3]), "Unequal control tails")

    theta = theta.astype(np.float64)
    orientation, score, cap, legacy = _evidence(
        h[0], relation.astype(np.float64), theta
    )
    direction = _unit(theta[:-1])
    peer = np.arange(8) ^ 1
    errors = {
        "maxOrientationError": 0.0,
        "maxRawError": 0.0,
        "maxDeltaError": 0.0,
        "maxFinalError": 0.0,
    }
    active_counts = [0, 0]
    for arm in range(10):
        tail, final = raw["tail"][arm], raw["final"][arm]
        if arm < 2:
            _require(np.array_equal(tail, final), f"Full readout mismatch {arm}")
            _require(np.array_equal(raw["bits"][arm], final > 0), f"Full bits {arm}")
            continue
        o, r, g = raw["orientation"][arm], raw["raw"][arm], raw["gate"][arm]
        errors["maxOrientationError"] = max(
            errors["maxOrientationError"], _error(o, orientation, f"Orientation {arm}")
        )
        if arm == 7:
            _require(not r.any(), "Zero-relation control has nonzero scores")
        else:
            errors["maxRawError"] = max(
                errors["maxRawError"], _error(r, score, f"Relation {arm}")
            )
        gate = np.where(np.abs(r) >= 0.25, np.clip(r, -1, 1), np.float32(0))
        _require(np.array_equal(g, gate), f"Gate mismatch {arm}")
        strong = np.abs(o) >= 0.25
        repeated = np.repeat(g, 2, axis=1)
        sent = ~strong & strong[:, peer] & (repeated != 0) & (arm != 8)
        _require(np.array_equal(raw["strong"][arm], strong), f"Strong mismatch {arm}")
        _require(np.array_equal(raw["sent"][arm], sent), f"Transfer mismatch {arm}")
        stopped = strong | sent
        _require(
            not tail[stopped].any() and not final[stopped].any(),
            f"Stopped margins {arm}",
        )
        bits = np.where(strong, o > 0, final > 0)
        bits[sent] = ((o[:, peer] > 0) ^ (repeated > 0))[sent]
        _require(np.array_equal(bits, raw["bits"][arm]), f"Decision mismatch {arm}")

        both_weak = ~(strong[:, ::2] | strong[:, 1::2])
        active = both_weak & (g != 0)
        active_counts.append(int(active.sum()))
        polarity = _polarity(o, g)
        actual = raw["delta"][arm].reshape(8, 4, 2, width)
        if arm in (2, 6, 9):
            _require(not actual[~active].any(), f"Inactive write {arm}")
            strength = np.where(active, g, 0).astype(np.float64)
            if arm == 9:
                first = strength[..., None] * legacy
                expected = np.stack((first, -first), axis=2)
            else:
                scale = cap * np.abs(strength[..., None]) * polarity
                expected = scale[..., None] * direction * (1 if arm == 2 else -1)
            _require(
                not actual[expected == 0].any(), f"Unexpected write component {arm}"
            )
            errors["maxDeltaError"] = max(
                errors["maxDeltaError"], _error(actual, expected, f"Delta {arm}")
            )
        else:
            _require(not actual.any(), f"Unexpected hidden edit {arm}")
        errors["maxFinalError"] = max(
            errors["maxFinalError"], _check_final(arm, tail, final, active, g, polarity)
        )

    remaining = ~(raw["strong"] | raw["sent"])
    return {
        **errors,
        "strong": raw["strong"].sum((1, 2)).tolist(),
        "sent": raw["sent"].sum((1, 2)).tolist(),
        "remaining": remaining.sum((1, 2)).tolist(),
        "remainingByBatch": remaining.sum(2).tolist(),
        "activePairs": active_counts,
        "activeRows": [2 * n for n in active_counts],
        "writtenRows": (raw["delta"] != 0).any(-1).sum((1, 2)).tolist(),
        "prewriteIdentical": True,
        "cutsIdentical": True,
        "controlTailsIdentical": True,
        "verified": True,
    }

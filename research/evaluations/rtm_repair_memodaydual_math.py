"""R8538. Reconstruct the two writes and their changes from frozen parameters."""

import numpy as np


def _read(raw, key, shape):
    a = np.asarray(raw[key])
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError(f"Invalid {key}")
    return a.astype(np.float64, copy=False)


def _features(raw, public, width):
    names = np.concatenate((public["trainMarked"], public["marked"]))
    flipped = np.concatenate((public["trainOpposite"], public["opposite"]))
    if names.shape != (384,) or flipped.shape != names.shape:
        raise ValueError("Expected 128 fitting and 256 test notices")
    index = {text: i for i, text in enumerate(names)}
    if len(index) != 192 or set(index) != set(flipped):
        raise ValueError("Invalid paired wording")
    reverse = np.array([index[text] for text in flipped])
    if (
        np.any((reverse < 128) != (np.arange(384) < 128))
        or np.any(flipped[reverse] != names)
        or np.any(flipped == names)
    ):
        raise ValueError("Opposite notices must form pairs within each panel")
    errors = []
    for key in ("h", "final"):
        marked = _read(raw, "marked_" + key, (384, width))
        feature = _read(raw, key, marked.shape)
        errors.append(np.abs(feature - (marked - marked[reverse])).max())
    return np.asarray(errors)


def _rms(x):
    return np.sqrt(np.maximum(np.mean(x * x, axis=-1, keepdims=True), 1e-12))


def _effective_rank(w):
    s = np.linalg.svd(w, compute_uv=False)
    if s[0] == 0:
        return 0.0
    p = s[s > 0] / s.sum()
    return np.exp(-(p * np.log(p)).sum())


def _norm(direction, scale, e, d, first, second):
    # The individual write cancels. Expand the squared length of the
    # supplier difference within each of the eight channel groups.
    a = (e[second] - e[first]).reshape(32, 8, -1)
    b = (d[second] - d[first]).reshape(32, 8, -1)
    square = (
        (a * a).sum((1, 2))
        - 2 * direction @ (a * b).sum(2).T
        + (direction**2) @ (b * b).sum(2).T
    )
    return scale * np.sqrt(np.maximum(square, 0)) / 2


def check(raw, orders, public):
    """Check the captured contrasts, all directions, slot samples and repairs."""
    width = np.shape(raw["marked_h"])[-1]
    if width < 8 or width % 8:
        raise ValueError("Eight equal channel groups required")
    errors = {"dualFeatureError": _features(raw, public, width)}
    h = np.asarray(raw["h"], dtype=np.float64)
    x = h[128:] - h[:128].mean(0)
    x /= _rms(x)
    scale = _rms(np.asarray(raw["marked_h"][128:], dtype=np.float64))
    test, wrong, restored = (
        np.asarray(orders[k]) for k in ("test", "wrong", "restored")
    )
    for pair in (test, wrong, restored):
        if (
            pair.shape != (32, 2)
            or pair.dtype.kind not in "iu"
            or np.any((pair < 0) | (pair > 7))
        ):
            raise ValueError("Expected pairs of day indices")
    np.testing.assert_array_equal(wrong[:, 0], test[:, 0])
    np.testing.assert_array_equal(restored, test)
    if np.any(wrong[:, 1] == test[:, 1]):
        raise ValueError("Corrupted receipt must change the supplier day")
    recorded = _read(raw, "dual_direction", (3, 3, 256, 8))
    samples = _read(raw, "dual_sampleSlots", (3, 2, 120, width))
    changed = _read(raw, "dual_wrongNorm", (3, 256, 32, 1))[..., 0]
    repaired = _read(raw, "dual_restoredNorm", (3, 256, 32, 1))[..., 0]
    np.testing.assert_array_equal(repaired, 0)
    if np.any(changed < 0):
        raise ValueError("Negative edit length")
    logits = _read(raw, "dual_logits", (3, 3, 256, 32, 8))
    np.testing.assert_array_equal(
        _read(raw, "dual_restored", (3, 256, 32, 8)), logits[:, 0]
    )
    control = _read(raw, "dual_general", (3, 120, 4))
    if np.any(control[..., 0] < 0) or control[..., 0].max() > 0.003:
        raise ValueError("Disabled intervention changed general logits")
    row = np.arange(120)
    p, o = row * 256 // 120, row % 32
    ranks = np.empty((3, 3))
    errors["dualDirectionError"] = np.empty((3, 3))
    errors["dualSlotError"] = np.empty((3, 2))
    errors["dualWrongNormError"] = np.empty(3)
    errors["dualRestoredNormError"] = np.empty(3)
    for seed in range(3):
        for k, path in enumerate(("internal", "external", "direct")):
            prefix = f"j{seed}_{path}_"
            w = _read(raw, prefix + "project_weight", (8, width))
            ranks[seed, k] = _effective_rank(w)
            direction = np.tanh(x @ w.T)
            errors["dualDirectionError"][seed, k] = np.abs(
                direction - recorded[seed, k]
            ).max()
            if k:
                continue
            e = _read(raw, prefix + "E", (8, width))
            d = _read(raw, prefix + "D", (8, width))
            t = np.repeat(direction[p], width // 8, axis=1)
            for slot, sign in enumerate((1, -1)):
                day = test[o, slot]
                estimate = (e[day] + sign * t * d[day]) / 2
                errors["dualSlotError"][seed, slot] = np.abs(
                    estimate - samples[seed, slot]
                ).max()
            for key, table, actual in (
                ("dualWrongNormError", wrong, changed),
                ("dualRestoredNormError", restored, repaired),
            ):
                estimate = _norm(direction, scale, e, d, test[:, 1], table[:, 1])
                errors[key][seed] = np.abs(estimate - actual[seed]).max()
    for key, error in errors.items():
        if not np.isfinite(error).all() or error.max() > 0.003:
            raise ValueError(f"{key} exceeds reconstruction tolerance")
    return {**errors, "dualProjectionEffectiveRank": ranks}

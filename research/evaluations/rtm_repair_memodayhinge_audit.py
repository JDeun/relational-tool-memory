"""Label-free FP64 verification of both endpoints under radius changes."""

import numpy as np
from rtm_repair_memodaytrustscale_audit import _compare
from rtm_repair_memodaywriter_audit import _reader, _tensor


def check(raw, train, head):
    """Per radius, maximum shift, live projection and sampled grid errors."""
    width = raw["x"].shape[-1]
    shape = (16, 16, width)
    x, z = [_tensor(raw, k, (2, *shape)) for k in ("x", "z")]
    prob = _tensor(raw, "prob", (16, 16), False)
    if prob.dtype != np.float64 or not ((0 <= prob) & (prob <= 1)).all():
        raise ValueError("Expected relevance probabilities in FP64")
    grid = _tensor(raw, "grid", (4, 3, 9, 16, 16))
    moved = _tensor(raw, "moved", (4, *shape))
    shift = _tensor(raw, "shift", (4, 2, *shape))
    live = _tensor(raw, "live", (4, 16, 16))
    a, b, c = [_tensor(train, k, (3, 3, width, 4))[:, 0].astype(float) for k in "ABC"]
    v, u = [_tensor(train, k, (3, 3, 4, width))[:, 0].astype(float) for k in "VU"]

    # Each language occupies four consecutive edges for each question.
    language = np.arange(16) // 4 % 2
    loc, sx, _, _ = [p[language] for p in _reader(head, "avgX", width)]
    center, sz, wz, bz = [p[language] for p in _reader(head, "avgZ", width)]
    contexts = np.arange(16)
    banks = contexts % 3
    radii = np.array([0, 0.5, 1, 2])
    rid = np.arange(len(radii))[:, None]
    ticks = (contexts + 3 * banks + rid) % 9
    selected = grid[rid, banks, ticks, contexts]
    errors = np.zeros((4, 3))
    projection = np.empty_like(live, dtype=float)
    for i, j in enumerate(banks):
        left, right = x[:, i].astype(float)
        mean = (left + right) / 2
        diff = (left - right) / 2
        ctx = (mean - loc) / sx
        gate = 1 + np.tanh(ctx @ b[j] / 2)
        odd = (np.tanh((diff / sx) @ a[j]) * gate) @ v[j]
        even = np.tanh(ctx @ c[j]) @ u[j]
        strength = (ticks[:, i, None, None] - 4) / 2
        active = strength != 0
        signed = strength * (prob[i, :, None] >= 0.5)
        midpoint = signed * (diff + sx * odd) + active * sx * even
        extra = active * (radii[:, None, None] - 1) * diff
        expected = np.stack((midpoint + extra, midpoint - extra), axis=1)
        observed = shift[:, :, i]
        np.testing.assert_allclose(
            observed, expected, atol=1e-3, rtol=0, equal_nan=False
        )
        errors[:, 0] = np.maximum(
            errors[:, 0], np.abs(observed - expected).max(axis=(1, 2, 3))
        )
        neutral = ticks[:, i] == 4
        if neutral.any():
            np.testing.assert_allclose(
                moved[neutral, i], z[:, i].mean(0)[None], atol=1e-3, rtol=0
            )
        projection[:, i] = ((moved[:, i] - center) * (wz / sz)).sum(-1) + bz

    errors[:, 1] = _compare(live, projection, (1, 2))
    errors[:, 2] = _compare(live, selected, (1, 2))
    return errors

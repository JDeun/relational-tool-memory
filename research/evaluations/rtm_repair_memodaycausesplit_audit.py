"""Independent replay of source-free common writes and filtered live endpoints."""

import numpy as np
from rtm_repair_memodaywriter_audit import _reader, _tensor


def _agreement(actual, expected, axes):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4, equal_nan=False)
    np.testing.assert_array_equal(actual > 0, expected > 0)
    return np.abs(actual.astype(float) - expected).max(axis=axes)


def check(raw, prev, train, head, scores):
    """Recover the common component from the midpoint, without signed evidence."""
    width = prev["x"].shape[-1]
    shape = (64, 4, width)
    for key in ("x", "z"):
        np.testing.assert_array_equal(
            _tensor(raw, key, (2, *shape)), _tensor(prev, key, (2, *shape))
        )
    prob, old = [_tensor(d, "prob", (16, 16), False) for d in (raw, prev)]
    for p in (prob, old):
        if p.dtype != np.float64 or not ((0 <= p) & (p <= 1)).all():
            raise ValueError("Expected FP64 probabilities")
    np.testing.assert_allclose(prob, old, rtol=0, atol=1e-9)
    mask = old >= 0.5
    np.testing.assert_array_equal(prob >= 0.5, mask)
    if "mask" in raw:
        np.testing.assert_array_equal(raw["mask"], mask)
    if scores.shape != (24, 3, 3, 16, 16) or not np.isfinite(scores).all():
        raise ValueError("Expected all 24 sealed grids")

    common = _tensor(raw, "common", (3, 6, 16, 16))
    physical = _tensor(raw, "physical", (3, 2, 16, 16))
    moved = _tensor(raw, "moved", (3, *shape))
    change = _tensor(raw, "change", (3, *shape))
    c = _tensor(train, "C", (3, 3, width, 4)).astype(float)
    u = _tensor(train, "U", (3, 3, 4, width)).astype(float)
    readers = [_reader(head, key, width) for key in ("avgX", "avgZ")]
    ref = np.empty((3, 6, 64, 4))
    for lang in (0, 1):
        rows = slice(lang, None, 2)
        (loc, sx, wx, bx), (center, sz, wz, bz) = [
            tuple(field[lang] for field in reader) for reader in readers
        ]
        mx = prev["x"][:, rows].mean(axis=0, dtype=float)
        mz = prev["z"][:, rows].mean(axis=0, dtype=float)
        ctx = (mx - loc) / sx
        base_x = ctx @ wx + bx
        base_z = (mz - center) @ (wz / sz) + bz
        for i in range(3):
            hidden = np.tanh(ctx.reshape(-1, width) @ c[i])
            internal, direct_x, direct_z = (hidden @ u[i]).reshape(3, 32, 4, width)
            shift = sx * internal
            np.testing.assert_allclose(
                change[i, rows], shift, rtol=0, atol=0.001, equal_nan=False
            )
            out = ref[i, :, rows]
            out[0] = (moved[i, rows] - center) @ (wz / sz) + bz
            # Each direct residual's scale cancels in its own affine reader.
            out[1] = base_x + direct_x @ wx
            out[2] = base_z + direct_z @ wz
            out[3] = base_x
            out[4] = base_z
            out[5] = base_z + shift @ (wz / sz)

    common_error = _agreement(common, ref.reshape(common.shape), (0, 2, 3))
    selected = scores[0, :, ::2]
    original = _tensor(prev, "pred", (3, 10, 3, 16, 16))[:, 0, ::2]
    np.testing.assert_array_equal(
        selected, np.where(mask, original, common[:, 0, None])
    )
    live_error = _agreement(physical, selected, (1, 2, 3))
    return common_error, live_error

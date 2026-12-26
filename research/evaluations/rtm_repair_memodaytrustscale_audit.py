"""Label-free FP64 replay of posterior-scaled direct controls and live samples."""

import numpy as np
from rtm_repair_memodaywriter_audit import _reader, _tensor


def _compare(scores, expected, axes=None):
    np.testing.assert_allclose(scores, expected, atol=1e-4, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(scores > 0, expected > 0)
    return np.abs(scores.astype(float) - expected).max(axis=axes)


def check(raw, train, head):
    """Return six direct errors, live projection and grid errors, and shift error."""
    width = raw["x"].shape[-1]
    shape = (16, 16, width)
    x, z = [_tensor(raw, key, (2, *shape)) for key in ("x", "z")]
    prob = _tensor(raw, "prob", (16, 16), False)
    if prob.dtype != np.float64 or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Expected FP64 probabilities in [0,1]")
    grid = _tensor(raw, "grid", (7, 3, 9, 16, 16))
    moved = _tensor(raw, "moved", (3, *shape))
    delta = _tensor(raw, "delta", (3, *shape))
    live = _tensor(raw, "live", (3, 16, 16))
    a, b, c = [_tensor(train, k, (3, 3, width, 4)).astype(float) for k in "ABC"]
    v, u = [_tensor(train, k, (3, 3, 4, width)).astype(float) for k in "VU"]
    readers = [_reader(head, k, width) for k in ("avgX", "avgZ")]
    banks, contexts = np.indices((3, 16))
    sampled = (contexts + 3 * banks) % 9
    ticks = (np.arange(9)[:, None, None] - 4) / 2
    active = ticks != 0
    controls = np.empty(grid[1:].shape)
    projected = np.empty(live.shape)
    shift_error = 0.0

    for lang in (0, 1):
        (loc, sx, wx, bx), (center, sz, wz, bz) = [
            tuple(field[lang] for field in reader) for reader in readers
        ]
        cols = np.flatnonzero(np.arange(16) // 4 % 2 == lang)
        xl, xr = x[:, :, cols].astype(float)
        zl, zr = z[:, :, cols].astype(float)
        dx, dz = (xl - xr) / 2, (zl - zr) / 2
        ctx = ((xl + xr) / 2 - loc) / sx
        base_x = ctx @ wx + bx
        base_z = ((zl + zr) / 2 - center) @ (wz / sz) + bz
        signed = ticks * (prob[:, cols] >= 0.5)
        plain_x = base_x + signed * (dx @ (wx / sx))
        plain_z = base_z + signed * (dz @ (wz / sz))
        projected[..., cols] = (moved[:, :, cols] - center) @ (wz / sz) + bz
        context = ctx.reshape(-1, width)
        diff = (dx / sx).reshape(-1, width)
        for i in range(3):
            # All learners see X. Project the slope and intercept separately.
            rank = np.tanh(diff @ a[i]) * (1 + np.tanh(context @ b[i] / 2))
            odd = (rank @ v[i]).reshape(3, *dx.shape)
            even = (np.tanh(context @ c[i]) @ u[i]).reshape(3, *dx.shape)
            slope = dx + sx * odd[0]
            intercept = sx * even[0]
            ref = np.stack(
                (
                    plain_x + signed * (odd[1] @ wx) + active * (even[1] @ wx),
                    plain_z + signed * (odd[2] @ wz) + active * (even[2] @ wz),
                    plain_x,
                    plain_z,
                    base_z
                    + signed * (slope @ (wz / sz))
                    + active * (intercept @ (wz / sz)),
                    np.broadcast_to(base_z, plain_z.shape),
                )
            )
            controls[:, i][..., cols] = ref
            sample = sampled[i]
            direction = signed[sample, contexts[i], :, None]
            expected = direction * slope + active[sample] * intercept
            observed = delta[i][:, cols]
            np.testing.assert_allclose(
                observed, expected, atol=1e-3, rtol=0, equal_nan=False
            )
            shift_error = max(shift_error, np.abs(observed - expected).max())

    chosen = grid[0, banks, sampled, contexts]
    return np.r_[
        _compare(grid[1:], controls, (1, 2, 3, 4)),
        _compare(live, projected),
        _compare(live, chosen),
        shift_error,
    ]

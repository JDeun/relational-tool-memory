"""Independent FP64 replay of the three cause banks and ten reader paths."""

import numpy as np
from rtm_repair_memodaywriter_audit import _reader, _tensor


def check(raw, train, heads):
    """Rebuild odd and even displacements from X and project the observed writes."""
    width = raw["x"].shape[-1]
    shape = (64, 4, width)
    x, z = [_tensor(raw, k, (2, *shape)) for k in ("x", "z")]
    change = _tensor(raw, "change", (3, 3, *shape))
    moved = _tensor(raw, "moved", (3, 4, 3, *shape))
    pred = _tensor(raw, "pred", (3, 10, 3, 16, 16))
    a, b, c = [_tensor(train, k, (3, 3, width, 4)).astype(float) for k in "ABC"]
    v, u = [_tensor(train, k, (3, 3, 4, width)).astype(float) for k in "VU"]
    readers = [_reader(heads, key, width) for key in ("avgX", "avgZ")]

    # The live hook must be an exact no-op. Compact passes can differ by rounding.
    baseline = z.mean(0)
    np.testing.assert_array_equal(change[:, 1], 0)
    for bank in moved:
        np.testing.assert_array_equal(bank[0, 1], baseline)
        for other in bank[1:]:
            np.testing.assert_allclose(other[1], baseline, rtol=0, atol=0.001)

    result = np.empty((3, 10, 3, 64, 4))
    for lang in (0, 1):
        (loc, sx, wx, bx), (center, sz, wz, bz) = [
            tuple(field[lang] for field in reader) for reader in readers
        ]
        rows = slice(lang, None, 2)
        xl, xr = x[:, rows].astype(float)
        zl, zr = z[:, rows].astype(float)
        dx, dz = (xl - xr) / 2, (zl - zr) / 2
        mx, mz = (xl + xr) / 2, (zl + zr) / 2
        diff = (dx / sx).reshape(-1, width)
        context = ((mx - loc) / sx).reshape(-1, width)
        base_x = (mx - loc) @ (wx / sx) + bx
        base_z = (mz - center) @ (wz / sz) + bz
        slope_x, slope_z = dx @ (wx / sx), dz @ (wz / sz)

        for i in range(3):
            # 2*sigmoid(t) = 1+tanh(t/2). All learners condition on the same X.
            rank = np.tanh(diff @ a[i]) * (1 + np.tanh(context @ b[i] / 2))
            odd = (rank @ v[i]).reshape(3, 32, 4, width)
            even = (np.tanh(context @ c[i]) @ u[i]).reshape(3, 32, 4, width)
            for k, s in enumerate((-1, 0, 1)):
                internal, direct_x, direct_z = s * odd + abs(s) * even
                shift = s * dx + sx * internal
                np.testing.assert_allclose(
                    change[i, k, rows], shift, rtol=0, atol=0.001, equal_nan=False
                )
                out = result[i, :, k, rows]
                out[[0, 1, 8, 9]] = (moved[i, :, k, rows] - center) @ (wz / sz) + bz
                out[2] = base_z
                out[5] = base_x + s * slope_x
                out[6] = base_z + s * slope_z
                out[3] = out[5] + direct_x @ wx
                out[4] = out[6] + direct_z @ wz
                out[7] = base_z + shift @ (wz / sz)
    ref = result.reshape(pred.shape)
    np.testing.assert_allclose(pred, ref, atol=1e-4, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(pred > 0, ref > 0)
    return np.max(np.abs(pred - ref), axis=(2, 3, 4))

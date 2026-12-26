"""R8213. Compare accuracy per decision and on all seven decisions together."""

import numpy as np


def _delta(rows, full):
    # Re-select the better direct comparator separately for each loss and draw.
    gaps = np.stack(
        (
            rows[..., 2] - rows[..., 1],
            full[..., 1] - full[..., 2],
            rows[..., 0] - rows[..., 1:].max(axis=-1),
            full[..., 0] - full[..., 1:].max(axis=-1),
        ),
        axis=-1,
    )
    return gaps / (8192 * np.array([7, 1, 7, 1]))


def _weights(seed):
    rng = np.random.default_rng(seed)
    stream = rng.integers(32, size=(4096, 32))
    family = rng.integers(8, size=(4096, 2, 8))
    family[:, 1] += 8
    draw = np.arange(4096)[:, None]
    a = np.zeros((4096, 32), np.int64)
    b = np.zeros((4096, 16), np.int64)
    np.add.at(a, (draw, stream), 1)
    np.add.at(b, (draw, family.reshape(4096, 16)), 1)
    return (a[:, :, None] * b[:, None, :]).reshape(4096, 512)


def metrics(hit, group, seed):
    """Report paired differences under the crossed stream and family bootstrap."""
    if hit.shape != (2, 8192, 7, 3) or hit.dtype.kind != "b":
        raise ValueError("Expected Boolean hits for seven decisions and three methods")
    if group.shape != (8192,) or group.dtype.kind not in "iu":
        raise ValueError("Expected an integer family ID per case")
    families = group.reshape(32, 256)
    if not (np.sort(families, axis=1) == np.repeat(np.arange(16), 16)).all():
        raise ValueError("Expected 16 cases in every stream and family cell")

    correct = hit.sum(axis=2, dtype=np.int64)
    totals = np.concatenate((correct, correct == 7), axis=-1)
    rows, full = np.split(totals.sum(axis=1), 2, axis=-1)
    order = 256 * np.arange(32)[:, None] + families.argsort(axis=1)
    cells = totals[:, order].reshape(2, 512, 16, 6).sum(axis=2)
    samples = _weights(seed) @ cells
    gaps = _delta(samples[..., :3], samples[..., 3:])
    interval = np.quantile(gaps, (0.025, 0.975), axis=1).transpose(1, 2, 0)
    return {
        "rows": rows,
        "full": full,
        "delta": _delta(rows, full),
        "interval": interval,
    }

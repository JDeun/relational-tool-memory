"""R8653. Independent expectations and crossed intervals for noisy probes."""

import numpy as np


def _inputs(correct, wrong, perm, target):
    correct, wrong, perm, target = map(np.asarray, (correct, wrong, perm, target))
    if (
        correct.shape != (2, 3, 8, 512, 32)
        or wrong.shape != correct.shape
        or target.shape != (512, 32)
        or perm.shape != (512,)
        or perm.dtype.kind not in "iu"
        or not np.array_equal(np.sort(perm), np.arange(512))
        or any(
            x.dtype != np.int64 or x.min() < 0 or x.max() > 7
            for x in (correct, wrong, target)
        )
    ):
        raise ValueError(
            "Expected aligned date panels, shuffled IDs and canonical targets"
        )
    if not np.array_equal(correct[:, :, 6:], wrong[:, :, 6:]):
        raise ValueError("Changing a probe must not affect unprobed readers")
    return correct, wrong, perm, target


def verify_rates(correct, wrong, perm, target):
    """Enumerate the four independent response outcomes for each destination pair."""
    correct, wrong, perm, target = _inputs(correct, wrong, perm, target)
    index = np.empty(512, dtype=np.int64)
    index[perm] = np.arange(512)
    a, b = index[::2], index[1::2]
    left = [x[..., a, :] == target[::2] for x in (correct, wrong)]
    right = [x[..., b, :] == target[1::2] for x in (correct, wrong)]
    # Canonical pairs within each language have rules 00, 01, 10 and 11.
    shared = np.isin(np.arange(256) % 4, (0, 3))
    outcomes = np.empty((2, 3, 4, 3, 8))
    for j, (i, k) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        joint = left[i] & right[k]
        outcomes[:, :, j, 0] = (
            left[i].mean(axis=(-2, -1)) + right[k].mean(axis=(-2, -1))
        ) / 2
        outcomes[:, :, j, 1] = joint[..., shared, :].mean(axis=(-2, -1))
        outcomes[:, :, j, 2] = joint[..., ~shared, :].mean(axis=(-2, -1))
    p = np.array([0, 0.125, 0.25, 0.5, 1])
    q = 1 - p
    weights = np.stack((q * q, q * p, p * q, p * p), axis=1)
    return np.einsum("po,msoia->mspia", weights, outcomes)


def verify_interval(correct, wrong, perm, target):
    """Rebuild integer quarter-probability masses and resample template/order cells."""
    correct, wrong, perm, target = _inputs(correct, wrong, perm, target)
    labels = target[perm]
    mass = 3 * (correct == labels).astype(np.int16) + (wrong == labels)
    # A single policy has four equally weighted outcomes per destination.
    grid = mass[..., np.argsort(perm), :].reshape(2, 3, 8, 32, 2, 2, 2, 2, 32)
    hits = grid.sum(axis=(4, 5, 6, 7))
    joint = (grid[..., 0, :] * grid[..., 1, :]).sum(axis=4)
    same = joint[..., 0, 0, :] + joint[..., 1, 1, :]
    different = joint[..., 0, 1, :] + joint[..., 1, 0, :]
    # Both the 16 individual decisions weighted by 4 and each set of four
    # joint decisions weighted by 16 contribute at most 64 per seed and cell.
    cells = np.stack((hits, same, different), axis=2).sum(axis=1)
    rows = (cells[:, :, :1] - cells[:, :, 1:]).reshape(-1, 1024).astype(np.float64)
    draws = np.random.default_rng(864503).integers(32, size=(4096, 2, 32))
    gaps = np.empty((4096, 2, 3, 7))
    for first in range(0, len(draws), 128):
        block = draws[first : first + 128]
        ids = block[:, 0, :, None] * 32 + block[:, 1, None, :]
        counts = np.stack([np.bincount(x.ravel(), minlength=1024) for x in ids])
        totals = counts @ rows.T
        gaps[first : first + 128] = totals.reshape(-1, 2, 3, 7) / (3 * 1024 * 64)
    return np.percentile(gaps, [2.5, 97.5], axis=0).transpose(1, 2, 3, 0)

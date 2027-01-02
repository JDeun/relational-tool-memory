"""R8111. Apply frozen decisions to remembered states and grade against true states."""

import numpy as np


def _integers(value, shape, low, high):
    if (
        value.shape != shape
        or value.dtype.kind not in "iu"
        or (value < low).any()
        or (value > high).any()
    ):
        raise ValueError(f"Expected {shape} integer values in [{low}, {high}]")
    return value.astype(np.int64, copy=False)


def _counts(target, amount, truth, paths):
    # For each pair, grade each frozen memory state against every possible
    # true state. The two requests must be right in the same time step.
    correct = (amount[:, :, None] == target[None, :, :, None, :, None]).all(axis=-2)
    counts = np.empty((2, 32, 2, 4, 19), dtype=np.int64)
    # Collapse the four trajectories per pair into a 4 x 4 contingency table
    # before looking up method outcomes. No per-time model scores are retained.
    key = (np.arange(128)[:, None] // 4) * 16 + 4 * truth
    for selector, memory in np.ndindex(2, 4):
        code = key + paths[selector, :, :, memory]
        times = np.bincount(code.ravel(), minlength=32 * 16).reshape(32, 4, 4)
        counts[:, :, selector, memory] = np.einsum("pij,mpijk->mpk", times, correct)
    return counts


def _margins(counts):
    after = counts[:, :, 1, 3]
    alternatives = np.concatenate(
        (
            counts[:, :, 1, 1:3, 0],
            counts[:, :, 0, 3, :1],
            after[..., 9:],
            after[..., [1, 5]],
            after[..., [2, 6]],
        ),
        axis=-1,
    )
    return after[..., :1] - alternatives


def _strongest(total):
    # Select the strongest comparator after aggregating the sampled pairs.
    return np.concatenate(
        (
            total[..., :3],
            total[..., 3:13].min(-1, keepdims=True),
            total[..., 13:15].min(-1, keepdims=True),
            total[..., 15:17].min(-1, keepdims=True),
        ),
        axis=-1,
    )


def _interval(margins, seed):
    # Repeated rows enter as multiplicities. The largest temporary for
    # sampled outcomes has only 256 replicates and 17 comparisons per model.
    rng = np.random.default_rng(seed)
    values = np.empty((2, 4096, 6), dtype=float)
    offsets = np.arange(256)[:, None] * 32
    for start in range(0, 4096, 256):
        draw = rng.integers(32, size=(256, 32))
        freq = np.bincount((draw + offsets).ravel(), minlength=256 * 32).reshape(
            256, 32
        )
        values[:, start : start + 256] = _strongest(freq @ margins) / (128 * 24)
    return np.quantile(values, [0.025, 0.975], axis=1).transpose(1, 2, 0)


def evaluate(target, truth, y, h, seed=811002):
    """Compare the two query policies and four memories on the same trajectories."""
    target = _integers(target, (32, 4, 2), 6, 7)
    truth = _integers(truth, (128, 24), 0, 3)
    amount = _integers(y["amount"], (2, 32, 4, 2, 19), 6, 7)
    choice = _integers(h["choice"], (2, 128, 24), 0, 1)
    obs = _integers(h["obs"], (2, 128, 24), 0, 1)
    paths = _integers(h["paths"], (2, 128, 24, 4), 0, 3)
    counts = _counts(target, amount, truth, paths)
    by_pair = counts / (4 * 24)
    margins = _margins(counts)
    delta = _strongest(margins.sum(axis=1)) / (128 * 24)
    interval = _interval(margins, seed)
    passed = (delta >= [0.03, 0.03, 0.01, 0.02, 0.02, 0.02]) & (interval[..., 0] > 0)
    # Service zero uses the high state bit. Only the selected bit is observed.
    shift = 1 - choice
    after = (paths[..., 3] >> shift) & 1
    actual = (truth[None] >> shift) & 1
    ignored = after != obs
    return {
        "byPair": by_pair,
        "rate": by_pair.mean(axis=1),
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :3].all(axis=1),
        "internal": passed.all(axis=1),
        "ignored": ignored.sum(axis=(1, 2), dtype=np.int64),
        "rightIgnored": (ignored & (after == actual)).sum(axis=(1, 2), dtype=np.int64),
    }

"""R8120. Score complete service pairs and joint two-request success over time."""

import numpy as np
from rtm_repair_memodriftprobe_metrics import _integers

_TOTAL = 128 * 24


def _gaps(counts):
    """Compare against the strongest aggregate alternative in each family."""
    alternatives = np.stack(
        (
            counts[..., 0],
            counts[..., 8],
            np.maximum(counts[..., 20], counts[..., 24]),
            np.maximum(counts[..., 21], counts[..., 25]),
            counts[..., 9:19].max(axis=-1),
            counts[..., 22],
            counts[..., 26],
        ),
        axis=-1,
    )
    return (counts[..., 19, None] - alternatives) / _TOTAL


def _interval(active):
    # A draw keeps all four trajectories and all ticks of each sampled pair.
    draw = np.random.default_rng(811902).integers(32, size=(4096, 32))
    offsets = np.arange(4096)[:, None] * 32
    freq = np.bincount((draw + offsets).ravel(), minlength=4096 * 32).reshape(4096, 32)
    samples = _gaps(freq @ active)
    return np.quantile(samples, [0.025, 0.975], axis=1).transpose(1, 2, 0)


def evaluate(target, truth, paths, table):
    """Separate the complete-information diagnostic from the new trajectory test."""
    target = _integers(target, (32, 4, 2), 6, 7)
    truth = _integers(truth, (128, 24), 0, 3)
    paths = _integers(paths, (2, 128, 24, 4), 0, 3)
    table = _integers(table, (2, 32, 4, 2, 27), 6, 7)

    complete = (table == target[None, ..., None]).all(axis=(2, 3))
    counts = complete.sum(axis=1, dtype=np.int64)

    # Look up both actions at the inferred state; only the grader sees truth.
    group = np.arange(128)[:, None] // 4
    answer = target[group, truth]
    prediction = table[:, group, paths[..., 3]]
    hit = (prediction == answer[None, None, ..., None]).all(axis=-2)
    by_pair = hit.reshape(2, 2, 32, 4 * 24, 27).sum(axis=3, dtype=np.int64)
    totals = by_pair.sum(axis=2)
    delta = _gaps(totals[:, 1])
    interval = _interval(by_pair[:, 1])
    passed = (delta[:, :5] >= [0.03, 0.03, 0.02, 0.02, 0.02]) & (interval[:, :5, 0] > 0)
    return {
        "counts": counts,
        "rate": totals / _TOTAL,
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :2].all(axis=1),
        "internal": passed.all(axis=1) & (delta[:, 5:] >= 0.01).all(axis=1),
    }

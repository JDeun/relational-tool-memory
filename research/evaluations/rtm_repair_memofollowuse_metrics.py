"""R8180. Grade follow-up decisions and bootstrap whole paired streams."""

import numpy as np

_STREAMS, _LENGTH = 32, 256
_CASES = _STREAMS * _LENGTH
_TOTAL = _CASES * 2 * 2


def _lead(scores):
    """Contrast joint full writes with five controls and the best direct pair."""
    direct = scores[..., 8:].max(axis=(-2, -1))
    rivals = np.stack(
        (
            scores[..., 0, 0],
            scores[..., 1, 0],
            scores[..., 2, 1],
            scores[..., 2, 3],
            scores[..., 2, 2],
            direct,
        ),
        axis=-1,
    )
    return (scores[..., 2, 0, None] - rivals) / _TOTAL


def _interval(streams):
    draw = np.random.default_rng(817902).integers(_STREAMS, size=(4096, _STREAMS))
    weights = np.zeros((4096, _STREAMS), np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draw), 1)
    result = np.empty((2, 6, 2))
    for model, scores in enumerate(streams):
        # Reselect both the distribution and the direct decoder in each draw.
        totals = weights @ scores.reshape(_STREAMS, -1)
        gaps = _lead(totals.reshape(4096, 3, 20))
        result[model] = np.quantile(gaps, [0.025, 0.975], axis=0).T
    return result


def metrics(answers, truth, kind):
    """Count binary decisions at both times and quantities with equal weights."""
    if answers.shape != (2, _CASES, 2, 2, 6, 3, 20) or answers.dtype.kind != "b":
        raise ValueError("Expected Boolean answers across six policies and 20 decoders")
    if truth.shape != (_CASES, 2, 2) or truth.dtype.kind != "b":
        raise ValueError("Expected Boolean targets for both times and quantities")
    if (
        kind.shape != (_CASES,)
        or kind.dtype.kind not in "iu"
        or (kind < 0).any()
        or (kind >= 8).any()
    ):
        raise ValueError("Expected one integer condition from 0 to 7 per case")
    times = np.zeros((2, 2, 6, 3, 20), np.int64)
    streams = np.empty((2, _STREAMS, 3, 20), np.int64)
    by_kind = np.zeros((2, 8, 3), np.int64)
    for i in range(_STREAMS):
        # Allocate correctness for just one contiguous stream at a time.
        sl = slice(i * _LENGTH, (i + 1) * _LENGTH)
        correct = answers[:, sl] == truth[None, sl, :, :, None, None, None]
        block = correct.sum(axis=(1, 3), dtype=np.int64)
        times += block
        streams[:, i] = block[:, :, 0].sum(axis=1)
        primary = correct[..., 0, :, 0].sum(axis=(2, 3), dtype=np.int64)
        for k in range(8):
            by_kind[:, k] += primary[:, kind[sl] == k].sum(axis=1)
    counts = times.sum(axis=1)
    delta = _lead(counts[:, 0])
    interval = _interval(streams)
    positive = interval[..., 0] > 0
    return {
        "counts": counts,
        "rate": counts / _TOTAL,
        "times": times,
        "byKind": by_kind,
        "kindN": np.bincount(kind.astype(np.int64, copy=False), minlength=8),
        "delta": delta,
        "interval": interval,
        "improved": ((delta[:, :2] >= 0.002) & positive[:, :2]).all(axis=1),
        "internal": ((delta[:, 2:] >= 0.01) & positive[:, 2:]).all(axis=1),
    }

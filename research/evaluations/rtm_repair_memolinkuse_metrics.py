"""R8159. Transfer frozen relation estimates to joint quantity decisions."""

import numpy as np

_N = 8192
_POLICIES = 21
_READERS = 26
_PAIR = np.arange(_N) // 256


def _validate(truth, target, code, h):
    for name, x, shape, lo, hi in (
        ("truth", truth, (_N, 2), 0, 3),
        ("target", target, (32, 4, 2), 6, 7),
        ("code", code, (_N,), 0, 7),
        ("state", h["state"], (_N, _POLICIES, 2), 0, 3),
        ("amount", h["amount"], (2, 2, 32, 4, 2, 2, _READERS), 6, 7),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < lo).any()
            or (x > hi).any()
        ):
            raise ValueError(name)
    if h["novel"].shape != (_N, _POLICIES) or h["novel"].dtype.kind != "b":
        raise ValueError("novel")


def _decisions(truth, target, state, amount):
    # Pair each true state with each estimated state. Count one point per
    # display only when both of that display's requested amounts are correct.
    correct = amount[:, :, :, None] == target[None, None, :, :, None, None, :, None]
    points = correct.all(axis=6).sum(axis=5, dtype=np.int64)
    points = points.reshape(2, 2, 32, 16, _READERS)
    offset = (_PAIR[:, None] * _POLICIES + np.arange(_POLICIES)) * 16
    by_pair = np.zeros((2, 2, 32, _POLICIES, _READERS), np.int64)
    times = np.empty((2, 2, 2, _POLICIES, _READERS), np.int64)
    primary = np.empty((2, 2, _N, 2), np.int64)
    for t in range(2):
        index = 4 * truth[:, t, None] + state[:, :, t]
        histogram = np.bincount((offset + index).ravel(), minlength=32 * _POLICIES * 16)
        earned = histogram.reshape(32, _POLICIES, 16) @ points
        by_pair += earned
        times[:, :, t] = earned.sum(axis=2)
        primary[:, :, :, t] = points[:, :, _PAIR, index[:, 0], 0]
    return by_pair, times, primary


def _comparisons(by_pair):
    hard = by_pair[:, 1]
    paired = hard[:, :, 0]
    # Keep all direct methods separate through paired resampling.
    cols = np.concatenate(
        (paired[..., :1], hard[:, :, 10, :1], paired[..., 2:5], paired[..., 9:]),
        axis=-1,
    )

    def gap(total):
        direct = total[..., 5:].max(axis=-1, keepdims=True)
        rivals = np.concatenate((total[..., 1:5], direct), axis=-1)
        return (total[..., :1] - rivals) / (4 * _N)

    draw = np.random.default_rng(815802).integers(16, size=(4096, 2, 16))
    draw[:, 1] += 16
    weight = np.zeros((4096, 32), np.int64)
    np.add.at(weight, (np.arange(4096)[:, None], draw.reshape(4096, 32)), 1)
    bands = np.quantile(gap(weight @ cols), (0.025, 0.975), axis=1)
    return gap(cols.sum(axis=1)), bands.transpose(1, 2, 0)


def _groups(primary, code, detected):
    novel = ~np.isin(code, (0, 3, 5))
    tp = detected & novel
    fp = detected & ~novel
    fn = ~detected & novel
    masks = np.stack((~novel, novel, tp, fn))
    n = masks.sum(axis=1, dtype=np.int64)
    hits = np.stack([primary[:, :, mask].sum(axis=2) for mask in masks], axis=2)
    # Empty groups are identified by n=0, with finite zero placeholders.
    rate = np.divide(hits.sum(axis=3), 4 * n, out=np.zeros((2, 2, 4)), where=n > 0)
    return {
        "groupN": n,
        "groupHits": hits,
        "groupRate": rate,
        "novelCounts": np.array([tp.sum(), fp.sum(), fn.sum()], np.int64),
    }


def metrics(truth, target, code, h):
    """Score both time points and both displays using equal weights."""
    _validate(truth, target, code, h)
    by_pair, times, primary = _decisions(
        truth.astype(np.int64), target, h["state"].astype(np.int64), h["amount"]
    )
    counts = by_pair.sum(axis=2)
    delta, interval = _comparisons(by_pair)
    positive = interval[..., 0] > 0
    improved = (delta[:, :2] >= (0.05, 0.02)).all(axis=1) & positive[:, :2].all(axis=1)
    internal = (
        improved & (delta[:, 2:] >= 0.02).all(axis=1) & positive[:, 2:].all(axis=1)
    )
    return {
        "byPair": by_pair,
        "counts": counts,
        "rate": counts / (4 * _N),
        "times": times,
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "internal": internal,
        **_groups(primary, code, h["novel"][:, 0]),
    }

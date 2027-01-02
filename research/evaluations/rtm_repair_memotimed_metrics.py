"""R8129 paired timing tests and observed-bit trust diagnostics."""

import numpy as np

_GRID = (2, 128, 24)
_ARMS = (*_GRID, 6)


def _validate(truth, h):
    for name, x, shape, low, high in (
        ("truth", truth, _GRID, 0, 3),
        ("obs", h["obs"], _GRID, 0, 1),
        ("flag", h["flag"], _GRID, 0, 1),
        ("pre", h["pre"], _ARMS, 0, 3),
        ("paths", h["paths"], _ARMS, 0, 3),
        ("review", h["review"], _ARMS, -1, 1),
        ("shadow", h["shadow"], _GRID, -1, 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    mask = 2 - np.arange(24) % 2
    bit = (truth.astype(np.int64) & mask) != 0
    reviewed = h["review"] >= 0
    if (reviewed & (h["review"] != bit[..., None])).any():
        raise ValueError("review must expose the exact observed service bit")
    eligible = reviewed[..., 0] & (np.arange(24) < 22)
    if not np.array_equal(eligible, h["shadow"] >= 0):
        raise ValueError("shadow must exist only for reviews with a follow-up")
    return bit, mask


def _service_counts(events):
    """Group by the observed service (first on even ticks, second on odd)."""
    first = events[:, :, ::2].sum(axis=(1, 2), dtype=np.int64)
    second = events[:, :, 1::2].sum(axis=(1, 2), dtype=np.int64)
    return np.stack((first, second), axis=1)


def _diagnostics(bit, mask, h):
    # Acceptance is defined by the pre-review MAP's observed bit, independent
    # of whether it predicted the other, currently unobserved, service.
    pre_bit = (h["pre"].astype(np.int64) & mask[:, None]) != 0
    accepted = pre_bit == h["obs"][..., None]
    right = pre_bit == bit[..., None]
    trust = _service_counts(
        np.stack(
            (
                accepted & right,
                accepted & ~right,
                ~accepted & right,
                ~accepted & ~right,
            ),
            axis=-1,
        )
    )
    flag = h["flag"][..., None] == np.arange(2)
    wrong = (h["obs"] != bit)[..., None]
    errors = _service_counts(np.stack((flag, flag & wrong), axis=-1))
    return trust, errors


def _effect(eligible, before, after):
    events = np.stack(
        (
            eligible,
            eligible & before,
            eligible & after,
            eligible & ~before & after,
            eligible & before & ~after,
        ),
        axis=-1,
    )
    return _service_counts(events)


def _lead(counts):
    controls = np.stack((counts[..., 5], counts[..., 1:5].max(axis=-1)), axis=-1)
    return counts[..., :1] - controls


def metrics(truth, h):
    """Score both groups, with the improvement gate restricted to group one."""
    bit, mask = _validate(truth, h)
    hits = h["paths"] == truth[..., None]
    by_pair = hits.reshape(2, 32, 4, 24, 6).sum(axis=(2, 3), dtype=np.int64)
    counts = by_pair.sum(axis=1)
    n = truth[0].size
    delta = _lead(counts) / n
    # Each cluster contributes 96 decisions. Select the best equal-cost arm
    # after aggregating all sampled providers, independently in each group.
    rows = np.random.default_rng(812802).integers(32, size=(4096, 32))
    samples = by_pair[:, rows].sum(axis=2)
    interval = np.quantile(_lead(samples) / n, [0.025, 0.975], axis=1).transpose(
        1, 2, 0
    )
    improved = (delta[1] >= (0.02, 0.01)).all() & (interval[1, :, 0] > 0).all()
    trust, errors = _diagnostics(bit, mask, h)
    now = _effect(h["review"][..., 0] >= 0, h["pre"][..., 0] == truth, hits[..., 0])
    # The shadow prediction is stored at the review time, but predicts the
    # same service's next turn. Both arms retain later scheduled reviews.
    shadow = h["shadow"][:, :, :-2]
    later = _effect(shadow >= 0, shadow == truth[:, :, 2:], hits[:, :, 2:, 0])
    total = counts.sum(axis=0)
    return {
        "byPair": by_pair,
        "byService": _service_counts(hits),
        "counts": counts,
        "rate": counts / n,
        "total": total,
        "overall": total / truth.size,
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(improved),
        "trust": trust,
        "errors": errors,
        "effects": np.stack((now, later), axis=2),
    }

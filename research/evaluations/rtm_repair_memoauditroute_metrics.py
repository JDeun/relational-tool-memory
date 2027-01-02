"""R8198. Crossed resampling of reliability streams and wording families."""

import numpy as np

_N = 8192 * 7


def _cells(hits, group):
    if (
        hits.shape != (2, 8192, 5, 26)
        or hits.dtype.kind not in "iu"
        or (hits < 0).any()
        or (hits > 7).any()
    ):
        raise ValueError("Expected zero to seven correct held-out decisions per case")
    if group.shape != (8192,) or group.dtype.kind not in "iu":
        raise ValueError("Expected integer group IDs")
    families = group.reshape(32, 256)
    if not (np.sort(families, axis=1) == np.repeat(np.arange(16), 16)).all():
        raise ValueError("Every stream must contain 16 cases per wording family")
    rows = 256 * np.arange(32)[:, None] + families.argsort(axis=1)
    return hits[:, rows].reshape(2, 32, 16, 16, 5, 26).sum(axis=3, dtype=np.int64)


def _gaps(total):
    # Pool all sampled cases before comparing the 5 x 24 direct alternatives.
    direct = total[..., 2:].max(axis=(-2, -1))
    rivals = np.concatenate(
        (total[..., 1:, 0], total[..., 0, 1, None], direct[..., None]), axis=-1
    )
    return (total[..., 0, :1] - rivals) / _N


def _interval(cells, seed):
    rng = np.random.default_rng(seed)
    streams = rng.integers(32, size=(4096, 32))
    groups = rng.integers(8, size=(4096, 2, 8))
    groups[:, 1] += 8
    # All weighted counts are small integers, exactly represented in float64.
    a = np.zeros((4096, 32), np.float64)
    b = np.zeros((4096, 16), np.float64)
    rows = np.arange(4096)[:, None]
    np.add.at(a, (rows, streams), 1)
    np.add.at(b, (rows, groups.reshape(4096, 16)), 1)
    weights = (a[:, :, None] * b[:, None, :]).reshape(4096, 512)
    sample = weights @ cells.reshape(2, 512, 130).astype(np.float64)
    gaps = _gaps(sample.reshape(2, 4096, 5, 26))
    return np.quantile(gaps, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def metrics(hits, group, seed):
    """Report the routing and internal-reader criteria independently."""
    cells = _cells(hits, group)
    counts = cells.sum(axis=(1, 2))
    delta = _gaps(counts)
    interval = _interval(cells, seed)
    positive = interval[..., 0] > 0
    improved = (delta[:, :4] >= (0.01, 0.01, 0.005, 0.005)).all(axis=1) & positive[
        :, :4
    ].all(axis=1)
    internal = (delta[:, 4:] >= 0.01).all(axis=1) & positive[:, 4:].all(axis=1)
    return {
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "internal": internal,
    }

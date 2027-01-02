"""R8121 replay of constrained decisions and provider-level paired comparisons."""

import numpy as np
from rtm_repair_memodriftpair_verify import _actions, _check, _public, _target


def _table(y, candidates):
    original = _actions(y, candidates)
    _check(y["amount"], original, "amount")
    # Each state permits exactly two actions. Score both possible assignments
    # of signed answers (-1 for six, +1 for seven) before looking at labels.
    equal = (candidates[..., 0] == candidates[..., 1])[None, ..., None]
    first, second = np.moveaxis(y["neural"], 3, 0)
    signed = first + np.where(equal, second, -second)
    high = signed > 0
    added = 6 + np.stack((high, high == equal), axis=3)
    return np.concatenate((original, added), axis=-1)


def _lead(points):
    controls = (
        points[..., 0],
        points[..., 8],
        points[..., [20, 24]].max(-1),
        points[..., [21, 25]].max(-1),
        points[..., 9:19].max(-1),
        points[..., 22],
        points[..., 26],
    )
    return points[..., 19:20] - np.stack(controls, axis=-1)


def _grade(table, target, paths, truth):
    counts = (table == target[None, ..., None]).all(axis=(2, 3)).sum(1)
    provider = np.arange(128)[:, None] // 4
    expected = target[provider, truth]
    points = np.empty((2, 2, 32, 27), dtype=np.int64)
    for model, selector in np.ndindex(2, 2):
        predicted = table[model, provider, paths[selector, :, :, 3]]
        correct = (predicted == expected[..., None]).all(axis=2)
        points[model, selector] = correct.reshape(32, 96, 27).sum(axis=1)

    total = points.sum(axis=2)
    n = truth.size
    delta = _lead(total[:, 1]) / n
    # Every draw keeps four trajectories of each sampled service together.
    sample = np.random.default_rng(811902).integers(32, size=(4096, 32))
    weights = np.zeros((4096, 32), np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], sample), 1)
    boot = _lead(weights @ points[:, 1])
    interval = np.percentile(boot, (2.5, 97.5), axis=1).transpose(1, 2, 0) / n
    positive = interval[..., 0] > 0
    improved = (delta[:, :2] >= 0.03).all(1) & positive[:, :2].all(1)
    internal = (
        improved
        & (delta[:, 2:5] >= 0.02).all(1)
        & positive[:, 2:5].all(1)
        & (delta[:, 5:] >= 0.01).all(1)
    )
    return {
        "counts": counts,
        "rate": total / n,
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "internal": internal,
    }


def verify(d, y, h, z):
    """Check decisions before using the truth and replay all paired effects."""
    candidates = _public(d["keys"])
    table = _table(y, candidates)
    _check(h["table"], table, "table")
    target = _target(d, candidates)
    for name, data, shape in (
        ("paths", h["paths"], (2, 128, 24, 4)),
        ("truth", z["truth"], (128, 24)),
    ):
        if (
            data.shape != shape
            or data.dtype.kind not in "iu"
            or (data < 0).any()
            or (data > 3).any()
        ):
            raise ValueError(name)
    result = _grade(table, target, h["paths"], z["truth"])
    for name, expected in result.items():
        _check(z[name], expected, name)
    return result

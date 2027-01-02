"""Direct role prediction from differences between paired policy features."""

import math

import numpy as np
import rtm_repair_memodaystatus_ridge as ridge


def _partners(swap, size):
    p = np.asarray(swap)
    idx = np.arange(size)
    if (
        p.shape != (size,)
        or p.dtype.kind not in "iu"
        or np.any((p < 0) | (p >= size))
        or np.any(p == idx)
        or not np.array_equal(p[p], idx)
    ):
        raise ValueError("Expected a distinct reciprocal partner for every notice")
    return p.astype(np.int64, copy=False)


def _text(train, test, partner):
    """Subtract unit 2–4-gram counts and retain the full norm before projection."""
    rows = []
    for lines, size in ((train, 128), (test, 256)):
        for counts in ridge._counts(lines, size):
            norm = math.sqrt(sum(v * v for v in counts.values()))
            rows.append({k: v / norm for k, v in counts.items()})
    vocab = dict.fromkeys(k for row in rows[:128] for k in row)
    index = {key: i for i, key in enumerate(vocab)}
    features = np.zeros((len(rows), len(index)), dtype=np.float64)
    for i, j in enumerate(partner):
        if i > j:
            continue
        delta = rows[i].copy()
        for key, value in rows[j].items():
            delta[key] = delta.get(key, 0.0) - value
        # Test-only grams have zero fitted weight but do affect both norms.
        norm = math.sqrt(math.fsum(v * v for v in delta.values()))
        if norm:
            for key, value in delta.items():
                if key in index:
                    features[i, index[key]] = value / norm
            features[j] = -features[i]
    return features


def _unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=x, where=norm > 0)


def _hidden(raw, partner):
    """Use the training center and equal-weight unit layers of status ridge."""
    train, test = np.asarray(raw["train"]), np.asarray(raw["test"])
    if (
        train.ndim != 3
        or train.shape[:2] != (2, 128)
        or not train.shape[2]
        or test.shape != (2, 256, train.shape[2])
        or any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (train, test))
    ):
        raise ValueError("Expected aligned, finite hidden states at two layers")
    x = np.concatenate((train, test), axis=1, dtype=np.float64)
    x -= x[:, :128].mean(axis=1, keepdims=True)
    x = np.concatenate(_unit(x), axis=1) / math.sqrt(2)
    return _unit(x - x[partner])


def _predict(x, target):
    """Dual ridge without bias, including both orientations of every pair."""
    kernel = x @ x[:128].T
    eye = np.eye(128)
    return [
        kernel[128:] @ np.linalg.solve(kernel[:128] + strength * eye, target)
        for strength in ridge.PENALTIES
    ]


def contrast(train, test, raw, swap_train, swap_test, y):
    """Return signed carrier (+) versus warehouse (−) scores for the test rows.

    For both representations, subtract the partner from the original features
    and L2-normalize each difference. Identical features give a zero score.
    Rows are character ridge at 1 and 0.01, then two-layer ridge at 1 and 0.01.
    """
    left = _partners(swap_train, 128)
    right = _partners(swap_test, 256)
    target = np.asarray(y)
    if (
        target.shape != (128,)
        or target.dtype.kind not in "if"
        or not np.isin(target, (-1, 1)).all()
        or np.any(target[left] == target)
    ):
        raise ValueError("Expected opposite signed training roles in every pair")
    target = target.astype(np.float64, copy=False)
    partner = np.concatenate((left, right + 128))
    text = _predict(_text(train, test, partner), target)
    hidden = _predict(_hidden(raw, partner), target)
    return np.stack((*text, *hidden))

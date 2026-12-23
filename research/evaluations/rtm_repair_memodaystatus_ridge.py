"""Two signed status coefficients from policy words or frozen hidden states."""

import math
from collections import Counter

import numpy as np

PENALTIES = (1.0, 0.01)


def _predict(x, y):
    """Dual ridge with a free intercept and training-only centering."""
    target = np.asarray(y)
    if (
        target.shape != (128, 2)
        or target.dtype.kind not in "iuf"
        or not np.isfinite(target).all()
    ):
        raise ValueError("Expected 128 pairs of finite signed coefficients")
    target = target.astype(np.float64, copy=False)
    center = target.mean(axis=0)
    centered = x - x[:128].mean(axis=0)
    kernel = centered @ centered[:128].T
    eye = np.eye(128)
    return np.stack(
        [
            center
            + kernel[128:]
            @ np.linalg.solve(kernel[:128] + scale * eye, target - center)
            for scale in PENALTIES
        ]
    )


def _counts(lines, n):
    rows = np.asarray(lines, dtype=object)
    if rows.shape != (n,):
        raise ValueError(f"Expected {n} policy strings")
    for line in rows:
        if not isinstance(line, str) or not line.strip():
            raise ValueError("Expected nonempty policy text")
        s = " " + " ".join(line.casefold().split()) + " "
        yield Counter(s[i : i + k] for k in (2, 3, 4) for i in range(len(s) + 1 - k))


def text(train, test, y):
    """Use all characters, including spaces and punctuation, in original notices."""
    rows = [*_counts(train, 128), *_counts(test, 256)]
    vocab = dict.fromkeys(key for row in rows[:128] for key in row)
    index = {key: i for i, key in enumerate(vocab)}
    x = np.zeros((len(rows), len(index)), dtype=np.float64)
    for i, row in enumerate(rows):
        # Unseen n-grams contribute to the test norm, but their fitted weights are zero.
        norm = math.sqrt(sum(count * count for count in row.values()))
        for key, count in row.items():
            if key in index:
                x[i, index[key]] = count / norm
    return _predict(x, y)


def hidden(train, test, y):
    """Give the last MLP input and final state equal weight after normalization."""
    train, test = map(np.asarray, (train, test))
    if (
        train.ndim != 3
        or train.shape[:2] != (2, 128)
        or not train.shape[2]
        or test.shape != (2, 256, train.shape[2])
        or any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in (train, test))
    ):
        raise ValueError("Expected aligned finite hidden states for both layers")
    x = np.concatenate((train, test), axis=1, dtype=np.float64)
    x -= x[:, :128].mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    np.divide(x, norms, out=x, where=norms > 0)
    return _predict(np.concatenate((x[0], x[1]), axis=1) / math.sqrt(2), y)

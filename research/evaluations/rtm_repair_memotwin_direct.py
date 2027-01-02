"""Independent R8332 rule readers with training-only feature transforms."""

from collections import Counter, defaultdict

import numpy as np


def _unit(rows):
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    np.divide(rows, norm, out=rows, where=norm != 0)


def _hidden(x, name):
    train, test = (np.asarray(x[part + name]) for part in ("train", "test"))
    if (
        train.ndim != 3
        or train.shape[:2] != (128, 8)
        or train.shape[-1] < 1
        or test.shape != train.shape
        or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (train, test))
    ):
        raise ValueError(f"Expected finite float32 {name} states for 128 by 8 rows")
    rows = np.concatenate((train, test), dtype=np.float64).reshape(2048, -1)
    _unit(rows)
    rows -= rows[:1024].mean(axis=0)
    _unit(rows)
    return rows @ rows[:1024].T


def _grams(text):
    return Counter(
        text[j : j + width] for width in (2, 3, 4) for j in range(len(text) - width + 1)
    )


def _characters(conditions):
    """Sparse raw counts, with the vocabulary and cosine axes fixed by training."""
    texts = np.asarray(conditions)
    if texts.shape != (256,) or not all(isinstance(t, str) for t in texts):
        raise ValueError("Expected 128 training and 128 evaluation strings")
    postings = defaultdict(list)
    for column, text in enumerate(texts[:128]):
        for gram, count in _grams(text).items():
            postings[gram].append((column, count))

    kernel = np.zeros((256, 128))
    norm = np.zeros(256)
    for i, text in enumerate(texts):
        for gram, count in _grams(text).items():
            if gram in postings:
                norm[i] += count * count
                for j, freq in postings[gram]:
                    kernel[i, j] += count * freq
    norm = np.sqrt(norm)
    norm[norm == 0] = 1
    return kernel / norm[:, None] / norm[None, :128]


def _ridge(kernel, targets):
    n = len(targets)
    dual = np.linalg.solve(kernel[:n] + 0.1 * np.eye(n), targets)
    return kernel[n:] @ dual


def scores(x, v, labels):
    """Score all eight rules at each state without pooling hidden observations."""
    labels = np.asarray(labels)
    if (
        labels.shape != (128,)
        or labels.dtype.kind not in "iu"
        or not np.array_equal(np.sort(labels), np.repeat(np.arange(8), 16))
    ):
        raise ValueError("Expected sixteen training labels per rule")
    one_hot = np.eye(8)[labels]
    repeated = np.repeat(one_hot, 8, axis=0)
    mean, query = _hidden(x, "Mean"), _hidden(x, "Query")
    # Concatenating both views divided by sqrt(2) averages their linear kernels.
    char = _ridge(_characters(v["conditions"]), one_hot)
    return {
        "joint": _ridge((mean + query) / 2, repeated).reshape(128, 8, 8),
        "mean": _ridge(mean, repeated).reshape(128, 8, 8),
        "query": _ridge(query, repeated).reshape(128, 8, 8),
        "char": np.repeat(char[:, None, :], 8, axis=1),
    }

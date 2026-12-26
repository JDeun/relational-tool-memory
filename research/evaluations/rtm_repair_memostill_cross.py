"""Independent condition-level cosine kernels and eight-way ridge readouts."""

import numpy as np


def _unit(rows):
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(lengths == 0.0, 1.0, lengths)


def _grams(text):
    for width in (2, 3, 4):
        for start in range(len(text) - width + 1):
            yield text[start : start + width]


def _characters(clauses):
    # Count exact code-point substrings. Unknown test substrings contribute
    # neither to the dot product nor to the length used for normalization.
    vocab = {s for text in clauses[:128] for s in _grams(text)}
    index = {s: i for i, s in enumerate(sorted(vocab))}
    counts = np.zeros((384, len(vocab)), np.float64)
    for row, text in enumerate(clauses):
        for s in _grams(text):
            if s in index:
                counts[row, index[s]] += 1
    vectors = _unit(counts)
    return vectors @ vectors[:128].T


def _ridge(kernel, targets):
    factor = np.linalg.cholesky(kernel[:128] + 0.1 * np.eye(128))
    coef = np.linalg.solve(factor.T, np.linalg.solve(factor, targets))
    return kernel[128:] @ coef


def scores(train, test, clauses, labels):
    """Return [evaluation request, hybrid/hidden/character, rule] scores."""
    train, test, labels = map(np.asarray, (train, test, labels))
    if (
        train.ndim != 2
        or train.shape[0] != 128
        or not train.shape[1]
        or test.shape != (256, train.shape[1])
        or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (train, test))
    ):
        raise ValueError("Expected finite float32 prefix vectors of a common width")
    if (
        labels.shape != (128,)
        or labels.dtype.kind not in "iu"
        or not np.isin(labels, np.arange(8)).all()
    ):
        raise ValueError("Expected one training rule ID from zero to seven per row")
    if (
        isinstance(clauses, str)
        or len(clauses) != 384
        or not all(isinstance(text, str) for text in clauses)
    ):
        raise ValueError("Expected 128 training and 256 evaluation strings")

    rows = _unit(np.concatenate((train, test), dtype=np.float64))
    features = _unit(rows - rows[:128].mean(axis=0))
    hidden = features @ features[:128].T
    chars = _characters(clauses)
    hybrid = (hidden + chars) / 2
    targets = np.eye(8)[labels]
    return np.stack([_ridge(k, targets) for k in (hybrid, hidden, chars)], axis=1)

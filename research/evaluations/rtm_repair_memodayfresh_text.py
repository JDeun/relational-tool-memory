"""R8685 character role ridge compiled into a CPU dictionary for new requests."""

import math
from collections import Counter

import numpy as np


def _counts(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty notice")
    s = " " + " ".join(text.casefold().split()) + " "
    return Counter(s[i : i + n] for n in (2, 3, 4) for i in range(len(s) + 1 - n))


def _difference(left, right):
    """Consume two fresh counters and return their sparse, unit-length contrast."""
    a = math.sqrt(sum(v * v for v in left.values()))
    b = math.sqrt(sum(v * v for v in right.values()))
    delta = {}
    for gram, count in left.items():
        other = right.pop(gram, 0)
        if a == b and count == other:
            continue
        delta[gram] = count / a - other / b
    for gram, count in right.items():
        delta[gram] = -count / b
    # The full contrast norm includes unseen grams, even at inference.
    norm = math.sqrt(math.fsum(v * v for v in delta.values()))
    if not norm:
        return {}
    return {gram: v / norm for gram, v in delta.items()}


def fit(train, swap_train, y):
    """Fit both orientations at penalty one, with no intercept, on 128 notices."""
    train = np.asarray(train, dtype=object)
    swap = np.asarray(swap_train)
    target = np.asarray(y)
    indices = np.arange(128)
    if (
        train.shape != (128,)
        or swap.shape != (128,)
        or swap.dtype.kind not in "iu"
        or np.any((swap < 0) | (swap >= 128) | (swap == indices))
        or not np.array_equal(swap[swap], indices)
    ):
        raise ValueError("Expected 128 notices with distinct reciprocal partners")
    if (
        target.shape != (128,)
        or target.dtype.kind not in "if"
        or not np.isin(target, (-1, 1)).all()
        or np.any(target[swap] == target)
    ):
        raise ValueError("Expected opposite signed roles for every training pair")
    rows = [_counts(text) for text in train]
    vocab = dict.fromkeys(gram for row in rows for gram in row)
    index = {gram: i for i, gram in enumerate(vocab)}
    x = np.zeros((128, len(vocab)), dtype=np.float64)
    for i, j in enumerate(swap):
        if i < j:
            for gram, value in _difference(rows[i], rows[j]).items():
                x[i, index[gram]] = value
            x[j] = -x[i]
    alpha = np.linalg.solve(x @ x.T + np.eye(128), target.astype(np.float64))
    weights = x.T @ alpha
    return dict(zip(vocab, weights.tolist(), strict=True))


def predict(head, texts, swapped):
    """Score paired raw strings in arrival order. An empty contrast scores zero."""
    if isinstance(texts, str) or isinstance(swapped, str):
        raise TypeError("Expected two sequences of notices")

    def score(text, twin):
        row = _difference(_counts(text), _counts(twin))
        return math.fsum(v * head.get(gram, 0.0) for gram, v in row.items())

    return np.fromiter(
        (score(a, b) for a, b in zip(texts, swapped, strict=True)), dtype=np.float64
    )

"""Selected-clause character ridge control with an unpenalized intercept."""

import math
import re
from collections import Counter, defaultdict

import numpy as np


def features(text):
    """Return unit-length 2–4 character counts for the requested policy clause."""
    if not isinstance(text, str) or not text:
        raise ValueError("Expected a policy string")
    first = text.splitlines()[0].strip()
    parts = re.split(r"(?<=[.?!])\s+", first)
    if len(parts) != 3:
        raise ValueError("Expected two policy sentences and one question")
    requested = [s for s in parts[:2] if "Requested Region" in s or "대상 지역" in s]
    if len(requested) != 1:
        raise ValueError("Expected a single requested region clause")
    clause = " " + " ".join(requested[0].casefold().split()) + " "
    counts = Counter(
        clause[i : i + n] for n in (2, 3, 4) for i in range(len(clause) - n + 1)
    )
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return {gram: value / norm for gram, value in counts.items()}


def _kernel(rows, postings, size):
    """Sum sparse dot products against training rows only."""
    matrix = np.zeros((len(rows), size), dtype=np.float64)
    for row, vector in zip(matrix, rows, strict=True):
        for gram, value in vector.items():
            if gram in postings:
                indices, weights = postings[gram]
                row[indices] += value * weights
    return matrix


def margins(train, labels, test):
    """Fit centered ridge at penalty one and return one margin per test row."""
    x = [features(text) for text in train]
    y = np.asarray(labels, dtype=np.float64)
    if not x or y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Expected a finite label per training example")
    z = [features(text) for text in test]
    columns = defaultdict(list)
    for i, vector in enumerate(x):
        for gram, value in vector.items():
            columns[gram].append((i, value))
    postings = {}
    for gram, items in columns.items():
        indices, weights = zip(*items, strict=True)
        postings[gram] = (np.array(indices), np.array(weights))

    gram = _kernel(x, postings, len(x))
    cross = _kernel(z, postings, len(x))
    # Both matrices are centered about the same training feature mean.
    center = gram.mean(axis=0)
    for kernel in (gram, cross):
        kernel -= kernel.mean(axis=1, keepdims=True)
        kernel -= center - center.mean()
    bias = y.mean()
    alpha = np.linalg.solve(gram + np.eye(len(x)), y - bias)
    return cross @ alpha + bias

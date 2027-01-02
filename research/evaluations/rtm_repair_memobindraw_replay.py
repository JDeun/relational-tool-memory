"""Independent cosine-kernel replay of the two clause-level lexical controls."""

import re
from collections import Counter

import numpy as np


def _parse(texts):
    if isinstance(texts, str):
        raise TypeError("Expected a collection of directives")
    rows = []
    for line in texts:
        if not isinstance(line, str):
            raise TypeError("Expected string directives")
        parts = line.removesuffix(".").split(". ")
        if len(parts) != 2 or any("." in s or not s for s in parts):
            raise ValueError("Expected two sentences separated by a period and space")
        for sentence in parts:
            rows.append(re.sub(r"\W+", " ", sentence.casefold()).strip())
    if not rows:
        raise ValueError("Expected at least one directive")
    return rows


def _kernel(train, test, triples):
    # Compute the norm of each entire clause before omitting unseen coordinates.
    # Integer counts in float64 give the exact numerator of the cosine here.
    def frequencies(text):
        if triples:
            return Counter(zip(text, text[1:], text[2:], strict=False))
        return Counter(text.split())

    counts = [frequencies(text) for text in train + test]
    norm = np.sqrt([sum(n * n for n in row.values()) for row in counts])
    if (norm == 0).any():
        raise ValueError("Every clause must have words and character trigrams")
    known = sorted(set().union(*counts[: len(train)]))
    positions = {token: i for i, token in enumerate(known)}
    values = np.zeros((len(counts), len(known)), np.float64)
    for i, row in enumerate(counts):
        for token, n in row.items():
            if token in positions:
                values[i, positions[token]] = n
    cosine = (values @ values[: len(train)].T) / (
        norm[:, None] * norm[None, : len(train)]
    )
    # Inner product of (a-b) and (c-d) from the four clause similarities.
    same = cosine[::2, ::2] + cosine[1::2, 1::2]
    cross = cosine[::2, 1::2] + cosine[1::2, ::2]
    return same - cross


def replay(train, labels, test):
    """Predict the two role scores by word and character kernels, in that order."""
    train, test = _parse(train), _parse(test)
    n = len(train) // 2
    labels = np.asarray(labels)
    if (
        labels.shape != (n, 2)
        or labels.dtype.kind != "i"
        or not np.isin(labels, (-1, 1)).all()
    ):
        raise ValueError(
            "Expected two signed integer roles for each training directive"
        )
    out = []
    for triples in (False, True):
        matrix = _kernel(train, test, triples)
        factor = np.linalg.cholesky(matrix[:n] + 0.01 * np.eye(n))
        weights = np.linalg.solve(
            factor.T, np.linalg.solve(factor, labels.astype(float))
        )
        out.append(matrix[n:] @ weights)
    return np.stack(out, axis=1)

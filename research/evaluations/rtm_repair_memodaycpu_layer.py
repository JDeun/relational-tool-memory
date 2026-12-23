"""Compile the character ridge into a single sparse CPU readout."""

from collections import defaultdict
from math import fsum

import numpy as np
from rtm_repair_memodayboth_lex import features


def fit(train, labels):
    """Return a weight map and intercept, retaining no examples or Gram matrix."""
    rows = [features(text) for text in train]
    n = len(rows)
    y = np.asarray(labels, dtype=np.float64)
    if not n or y.shape != (n,) or not np.isfinite(y).all():
        raise ValueError("Expected a finite label per training example")
    columns = defaultdict(list)
    for i, row in enumerate(rows):
        for gram, value in row.items():
            columns[gram].append((i, value))

    # K = X Xᵀ. Each nonempty column contributes a sparse outer product.
    kernel = np.zeros((n, n), dtype=np.float64)
    for entries in columns.values():
        ids, values = zip(*entries, strict=True)
        kernel[np.ix_(ids, ids)] += np.outer(values, values)
    center = kernel.mean(axis=0)
    kernel -= center[:, None]
    kernel -= center - center.mean()
    alpha = np.linalg.solve(kernel + np.eye(n), y - y.mean())

    # Fold centering into the dual coefficients and the unpenalized intercept.
    # w = Xᵀ (alpha - mean(alpha)), b = mean(y) - mean(X) w.
    alpha -= alpha.mean()
    weights = {}
    for gram, entries in columns.items():
        weight = fsum(alpha[i] * value for i, value in entries)
        if weight:
            weights[gram] = weight
    return weights, float(y.mean() - center @ alpha)


def predict(head, texts):
    """Score each incoming role-marked notice independently on the CPU."""
    weights, bias = head
    return np.fromiter(
        (
            bias
            + fsum(
                value * weights.get(gram, 0.0) for gram, value in features(text).items()
            )
            for text in texts
        ),
        dtype=np.float64,
    )

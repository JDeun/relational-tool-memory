"""Reconstruct the R8368 temperature sweep from training inputs alone."""

from collections import Counter

import numpy as np


def _unit(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, lengths, out=np.zeros_like(x), where=lengths > 0)


def _features(documents, retained):
    # The vocabulary is local to this paired fold. A substring unique to
    # the held-out group contributes nothing to either length or similarity.
    vocab = {}
    for row in retained:
        for term in documents[row]:
            vocab.setdefault(term, len(vocab))
    values = np.zeros((128, len(vocab)), dtype=np.float64)
    for i, counts in enumerate(documents):
        for term, count in counts.items():
            if term in vocab:
                values[i, vocab[term]] = count
    return _unit(values)


def _oof(train, clauses, labels, groups):
    vectors = _unit(train.astype(np.float64))
    documents = [
        Counter(
            text[start:stop]
            for start in range(len(text))
            for stop in range(start + 2, min(len(text), start + 4) + 1)
        )
        for text in clauses
    ]
    result = np.empty((128, 3, 8), dtype=np.float64)
    for family in range(8):
        held = np.flatnonzero(groups % 8 == family)
        fit = np.flatnonzero(groups % 8 != family)
        hidden = _unit(vectors - vectors[fit].mean(axis=0))
        char = _features(documents, fit)
        h = hidden @ hidden[fit].T
        c = char @ char[fit].T
        y = (labels[fit, None] == np.arange(8)).astype(float)
        for axis, kernel in enumerate(((h + c) / 2, h, c)):
            # Spectral ridge with no intercept, including rank-deficient folds.
            eigenvalues, basis = np.linalg.eigh(kernel[fit])
            coeff = (basis.T @ y) / (eigenvalues[:, None] + 0.1)
            result[held, axis] = (kernel[held] @ basis) @ coeff
    return result


def check(train, clauses, labels, groups, z):
    """Verify out-of-fold evidence, all 64 losses and each chosen multiplier."""
    train, labels, groups = map(np.asarray, (train, labels, groups))
    if (
        train.ndim != 2
        or train.shape[0] != 128
        or not train.shape[1]
        or train.dtype != np.float32
        or not np.isfinite(train).all()
    ):
        raise ValueError("Expected 128 finite float32 prefix vectors")
    if (
        isinstance(clauses, str)
        or len(clauses) != 128
        or not all(isinstance(text, str) for text in clauses)
    ):
        raise ValueError("Expected 128 training conditions")
    if (
        labels.shape != (128,)
        or labels.dtype.kind not in "iu"
        or not np.isin(labels, np.arange(8)).all()
    ):
        raise ValueError("Expected signed rule IDs from zero to seven")
    if (
        groups.shape != (128,)
        or groups.dtype.kind not in "iu"
        or not np.array_equal(np.sort(groups), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected sixteen groups of eight training conditions")

    oof = _oof(train, clauses, labels, groups)
    grid = np.arange(1, 65, dtype=float) / 2
    correct = oof[np.arange(128), :, labels]
    relative = oof - correct[:, :, None]
    loss = np.logaddexp.reduce(relative[..., None] * grid, axis=2).mean(axis=0)
    for key, shape in (("oof", (128, 3, 8)), ("loss", (3, 64)), ("scale", (3,))):
        saved = np.asarray(z[key])
        if (
            saved.shape != shape
            or saved.dtype != np.float64
            or not np.isfinite(saved).all()
        ):
            raise AssertionError(f"Invalid {key} field")
    np.testing.assert_allclose(z["oof"], oof, rtol=0, atol=1e-9, err_msg="oof")
    np.testing.assert_allclose(z["loss"], loss, rtol=0, atol=1e-9, err_msg="loss")

    # A saturated loss can change its last bit under a different factorization.
    # Verify the independent optimum and the exact first minimum of the stored
    # sweep to avoid accepting another grid point just because it nearly ties.
    winner = np.argmin(z["loss"], axis=1)
    best = loss.argmin(axis=1)
    axis = np.arange(3)
    np.testing.assert_allclose(loss[axis, winner], loss[axis, best], atol=1e-12, rtol=0)
    scale = grid[winner]
    np.testing.assert_array_equal(z["scale"], scale)
    return {"oof": oof, "loss": loss, "scale": scale}

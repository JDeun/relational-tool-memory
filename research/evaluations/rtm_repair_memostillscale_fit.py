"""R8368. Calibrate each rule reader on paired out-of-fold training scores."""

import numpy as np
from rtm_repair_memostill_cross import _grams, _unit


def _fold(vectors, clauses, labels, train, test):
    hidden = _unit(vectors - vectors[train].mean(axis=0))
    vocab = sorted({gram for i in train for gram in _grams(clauses[i])})
    index = {gram: j for j, gram in enumerate(vocab)}
    counts = np.zeros((128, len(vocab)), dtype=np.float64)
    for i, clause in enumerate(clauses):
        for gram in _grams(clause):
            if gram in index:
                counts[i, index[gram]] += 1
    char = _unit(counts)
    a, b = hidden @ hidden[train].T, char @ char[train].T
    kernels = np.stack(((a + b) / 2, a, b))
    target = np.eye(8)[labels[train]]
    coef = np.linalg.solve(kernels[:, train] + 0.1 * np.eye(len(train)), target[None])
    return (kernels[:, test] @ coef).transpose(1, 0, 2)


def fit(train, clauses, labels, groups):
    """Select the minimum log-loss scale on eight bilingual holdout folds."""
    train, labels, groups = map(np.asarray, (train, labels, groups))
    if (
        train.ndim != 2
        or train.shape[0] != 128
        or train.shape[1] == 0
        or train.dtype != np.float32
        or not np.isfinite(train).all()
    ):
        raise ValueError("Expected 128 finite float32 prefix vectors")
    if (
        isinstance(clauses, str)
        or len(clauses) != 128
        or not all(isinstance(text, str) for text in clauses)
    ):
        raise ValueError("Expected 128 training clauses")
    if (
        labels.shape != (128,)
        or labels.dtype.kind not in "iu"
        or not np.isin(labels, np.arange(8)).all()
    ):
        raise ValueError("Expected one signed rule ID from zero to seven per clause")
    if (
        groups.shape != (128,)
        or groups.dtype.kind not in "iu"
        or not np.array_equal(np.sort(groups), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight clauses per language and expression family")

    vectors = _unit(train.astype(np.float64))
    oof = np.empty((128, 3, 8), dtype=np.float64)
    for family in range(8):
        held = groups % 8 == family
        oof[held] = _fold(
            vectors, clauses, labels, np.flatnonzero(~held), np.flatnonzero(held)
        )

    # Factor out one maximum so even very small residual losses survive.
    grid = np.arange(1, 65, dtype=np.float64) / 2
    shifted = oof - oof.max(axis=-1, keepdims=True)
    truth = shifted[np.arange(128), :, labels]
    tail = np.sort(shifted, axis=-1)[..., :-1, None]
    log_z = np.log1p(np.exp(tail * grid).sum(axis=2))
    loss = (log_z - truth[..., None] * grid).mean(axis=0)
    return {"oof": oof, "loss": loss, "scale": grid[loss.argmin(axis=1)]}

"""Independent NumPy replay of dispatch episode and relation scores."""

import numpy as np


def _centered(vectors, train, query):
    # Each space has its own center, fitted without either member of the held pair.
    center = vectors[train].mean(axis=0)
    rows = vectors[np.concatenate((train, query))] - center
    norms = np.linalg.norm(rows, axis=1)
    if not (np.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Undefined centered direction")
    rows /= norms[:, None]
    return rows[: len(train)], rows[len(train) :]


def _ridge(differences):
    # A component orthogonal to the training contrasts only increases the penalty.
    # Work in their span and append sqrt(0.25) times the identity as observations.
    basis, triangular = np.linalg.qr(differences.T, mode="reduced")
    width = basis.shape[1]
    design = np.vstack((triangular.T, 0.5 * np.eye(width)))
    target = np.concatenate((np.full(len(differences), 2.0), np.zeros(width)))
    reduced = np.linalg.lstsq(design, target, rcond=None)[0]
    return basis @ reduced


def check(records, context, episode, relation):
    """Return the maximum absolute discrepancy over all 104 rows of both scores."""
    records, context, episode, relation = map(
        np.asarray, (records, context, episode, relation)
    )
    if (
        records.ndim != 2
        or records.shape[0] != 104
        or not records.shape[1]
        or context.shape != records.shape
        or any(
            v.dtype.kind != "f" or not np.isfinite(v).all() for v in (records, context)
        )
        or any(
            v.shape != (104,) or v.dtype != np.float64 or not np.isfinite(v).all()
            for v in (episode, relation)
        )
    ):
        raise ValueError(
            "Expected aligned finite embeddings and two FP64 score vectors"
        )
    records, context = (
        records.astype(float, copy=False),
        context.astype(float, copy=False),
    )
    worst = 0.0
    pairs = np.arange(40).reshape(20, 2)
    for held in range(21):
        train = pairs[np.arange(20) != held].ravel()
        query = pairs[held] if held < 20 else np.arange(40, 104)
        memory, read = _centered(records, train, query)
        # Cosines are bounded, so the exponent is always between -8 and 8.
        weights = np.exp(8 * (read @ memory.T))
        signed = (weights[:, ::2] - weights[:, 1::2]).sum(axis=1)
        expected_episode = signed / weights.sum(axis=1)
        memory, read = _centered(context, train, query)
        expected_relation = read @ _ridge(memory[::2] - memory[1::2])
        for key, saved, reference in (
            ("episode", episode, expected_episode),
            ("relation", relation, expected_relation),
        ):
            error = float(np.max(np.abs(saved[query] - reference)))
            if not np.isfinite(error) or error > 1e-10:
                raise ValueError(f"Mismatch in {key} for fold {held}")
            worst = max(worst, error)
    return worst

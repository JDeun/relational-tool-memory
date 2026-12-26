"""Audit per-field episode votes and relation fits for crossed notices."""

import numpy as np
from rtm_dispatch_memory_audit import _centered, _ridge


def check(record, index, episode, relation):
    """Check unscaled first-minus-second scores on the actor and event axes."""
    record, index, episode, relation = map(
        np.asarray, (record, index, episode, relation)
    )
    if (
        record.ndim != 2
        or record.shape[0] != 192
        or not record.shape[1]
        or record.dtype.kind != "f"
        or not np.isfinite(record).all()
        or index.shape != (192, 2, 2)
        or index.dtype.kind not in "iu"
        or index.min() < 0
        or index.max() >= 192
        or any(
            v.shape != (192, 2) or v.dtype != np.float64 or not np.isfinite(v).all()
            for v in (episode, relation)
        )
    ):
        raise ValueError("Invalid clause records, addresses or FP64 scores")
    vectors = record.astype(float, copy=False)
    worst = 0.0
    for axis in (0, 1):
        # The first notice of each training quartet supplies its canonical pair.
        pairs = index[:64:4, axis]
        for fold in range(17):
            train = pairs[np.arange(16) != fold].ravel()
            test = slice(4 * fold, 4 * (fold + 1)) if fold < 16 else slice(64, 192)
            fields = index[test, axis].ravel()
            memory, read = _centered(vectors, train, fields)
            # Normalize attention for each field before taking the signed contrast.
            weights = np.exp(8 * (read @ memory.T))
            weights /= weights.sum(axis=1, keepdims=True)
            votes = (weights[:, ::2] - weights[:, 1::2]).sum(axis=1)
            direction = _ridge(memory[::2] - memory[1::2])
            for name, scores, per_field in (
                ("episode", episode, votes),
                ("relation", relation, read @ direction),
            ):
                expected = per_field[::2] - per_field[1::2]
                error = float(np.max(np.abs(scores[test, axis] - expected)))
                if not np.isfinite(error) or error > 1e-10:
                    raise ValueError(f"Incorrect {name} on axis {axis}, fold {fold}")
                worst = max(worst, error)
    return worst

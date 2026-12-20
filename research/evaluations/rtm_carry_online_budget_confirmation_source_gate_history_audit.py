"""R5756. Reconstruct every selector decision directly from its cutoff time."""

import numpy as np


def _choose(costs, rows):
    if len(rows) < 8:
        return np.zeros((2, 3), dtype=np.int64)
    # Candidate order is 0, 0.5, 1. Argmin resolves a tie toward the first.
    return costs[rows].sum(axis=0).argmin(axis=-1)


def audit(ids, start, duration, pr, costs, history, choices):
    """Check original row indices, matched decisions and non-past perturbations."""
    ids, start, duration, pr, costs, history, choices = map(
        np.asarray, (ids, start, duration, pr, costs, history, choices)
    )
    n = ids.size
    if (
        not n
        or any(
            x.shape != (n,) or x.dtype.kind not in "iu" for x in (ids, start, duration)
        )
        or len(np.unique(ids)) != n
        or (duration <= 0).any()
        or pr.shape != (n,)
        or pr.dtype.kind != "b"
        or costs.shape != (n, 2, 3, 3)
        or costs.dtype != np.float64
        or not np.isfinite(costs).all()
        or (costs < 0).any()
        or history.shape != (n, 32)
        or history.dtype.kind != "i"
        or choices.shape != (n, 2, 3)
        or choices.dtype.kind not in "iu"
        or not ((choices >= 0) & (choices <= 2)).all()
    ):
        raise ValueError("Invalid history, timestamps or matched selector arrays")

    # Use Python integer arithmetic, independent of the streaming end-time queue.
    times = start.tolist()
    finish = [t + d for t, d in zip(times, duration.tolist(), strict=True)]
    keys = list(zip(finish, ids.tolist(), strict=True))
    for i, cutoff in enumerate(times):
        past = sorted(
            (j for j in range(n) if finish[j] < cutoff),
            key=keys.__getitem__,
            reverse=True,
        )
        same = [j for j in past if pr[j] == pr[i]]
        rows = (same if len(same) >= 8 else past)[:32]
        expected = rows + [-1] * (32 - len(rows))
        if not np.array_equal(history[i], expected):
            raise ValueError(f"Noncausal, misordered or incomplete history at row {i}")
        decision = _choose(costs, rows)
        if not np.array_equal(decision, choices[i]):
            raise ValueError(f"Incorrect historical choice at row {i}")

        # Force every unavailable record to favor a different arm in each
        # backbone/seed cell, including tied completions and ongoing older jobs.
        unavailable = np.ones(n, dtype=bool)
        unavailable[past] = False
        changed = costs.copy()
        rival = (decision[..., None] + 1) % 3
        changed[unavailable] = np.where(np.arange(3) == rival, 0.0, 1e6)
        replay = _choose(changed, history[i, : len(rows)])
        if not np.array_equal(replay, choices[i]):
            raise ArithmeticError(f"Unavailable outcomes affected choice at row {i}")
    return n

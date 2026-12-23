"""Paired account-level grading of two-question plans and delivery readers."""

import numpy as np


def _contrasts(totals, n):
    """Choose the strongest alternative after aggregation over accounts."""
    rivals = np.stack(
        (
            totals[..., 0, 0],
            totals[..., 1, 0],
            totals[..., 2, 5],
            totals[..., 2, 1:5].max(axis=-1),
            totals[..., :, 1:5].max(axis=(-2, -1)),
        ),
        axis=-1,
    )
    return (totals[..., 2, 0, None] - rivals) / (4 * n)


def _interval(wins):
    """Apply identical sampled account multiplicities to every reader and plan."""
    n = wins.shape[1]
    # At most four hits per account. Float64 matrix products are exact for
    # these integer counts and keep the resampling memory bounded by a block.
    grouped = wins.sum(axis=2, dtype=np.float64).transpose(1, 0, 2, 3).reshape(n, 60)
    rng = np.random.default_rng(843804)
    draws = np.empty((4096, 2, 5), dtype=np.float64)
    for start in range(0, 4096, 64):
        ids = rng.integers(n, size=(64, n))
        ids += np.arange(64)[:, None] * n
        weights = np.bincount(ids.ravel(), minlength=64 * n).reshape(64, n)
        totals = (weights @ grouped).reshape(64, 2, 5, 6)
        draws[start : start + 64] = _contrasts(totals, n)
    return np.quantile(draws, (0.025, 0.975), axis=0).transpose(1, 2, 0)


def grade(choice, target, exception):
    """Return exact matched counts, paired intervals and two independent gates.

    Plans use common, Bayes, internal, external and direct questions. Readers
    use internal, external, direct, Bayes, past copy and disabled memory.
    """
    choice, target, exception = map(np.asarray, (choice, target, exception))
    if target.ndim != 2 or target.shape[1] != 4 or not len(target):
        raise ValueError("Expected four matched futures for at least one account")
    n = len(target)
    if choice.shape != (2, n, 4, 5, 6) or any(
        a.dtype.kind not in "iu" or (a < 0).any() or (a > 3).any()
        for a in (choice, target)
    ):
        raise ValueError("Expected integer day codes in the range 0 through 3")
    if exception.shape != (n,) or exception.dtype.kind != "b":
        raise ValueError("Expected one Boolean historical exception flag per account")
    wins = choice == target[None, :, :, None, None]
    forks = wins.sum(axis=1, dtype=np.int64)
    counts = forks.sum(axis=1)
    special = wins[:, exception].sum(axis=1, dtype=np.int64)
    delta = _contrasts(counts, n)
    interval = _interval(wins)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    return {
        "wins": wins,
        "counts": counts,
        "forks": forks,
        "special": special,
        "delta": delta,
        "interval": interval,
        "planning": passed[:, :2].all(axis=1),
        "internal": passed[:, 2:].all(axis=1),
    }

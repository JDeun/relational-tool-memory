"""R8444. Paired delivery accuracy under four shared retention environments."""

import numpy as np

# Fork order: stable revoke/retain, switch revoke/retain. Keep weights in
# twentieths to preserve exact ties when taking minima and selecting readers.
_UNITS = np.array([[10 - a, a, 10 - b, b] for a in (1, 9) for b in (1, 9)])


def _weighted(counts):
    """Replace the fork axis with environment after pooling all sampled accounts."""
    return np.einsum("ef,...mfpcr->...mepcr", _UNITS, counts)


def _gaps(weighted, n):
    worst = weighted.min(axis=-4)
    mean = weighted.mean(axis=-4)
    candidate = worst[..., 0, 1, 0]
    # Each rival must keep a single plan, criterion and reader across the
    # four environments. Maximize only after computing each rival's floor.
    same = worst[..., 0, 1, 1:5].max(-1)
    any_plan = worst[..., 1:5].max(axis=(-3, -2, -1))
    return np.stack(
        (
            candidate - worst[..., 0, 0, 0],
            mean[..., 0, 1, 0] - mean[..., 0, 0, 0],
            candidate - same,
            candidate - any_plan,
        ),
        axis=-1,
    ) / (20 * n)


def _bootstrap(wins):
    n = wins.shape[1]
    # One multiplicity for each account applies to every model, fork, plan,
    # criterion and reader. All summed integers are exactly representable.
    panel = np.ascontiguousarray(wins.swapaxes(0, 1), dtype=np.float64).reshape(n, -1)
    rng = np.random.default_rng(844404)
    sampled = np.empty((4096, 2, 4), dtype=np.float64)
    chunk = 128
    for start in range(0, len(sampled), chunk):
        draws = rng.integers(n, size=(chunk, n))
        draws += n * np.arange(chunk)[:, None]
        frequency = np.bincount(draws.ravel(), minlength=chunk * n).reshape(chunk, n)
        counts = (frequency @ panel).reshape(chunk, 2, 4, 4, 2, 6)
        sampled[start : start + chunk] = _gaps(_weighted(counts), n)
    return np.quantile(sampled, (0.025, 0.975), axis=0).transpose(1, 2, 0)


def grade(choice, target):
    """Evaluate uniform and robust planning, and test reader advantage separately.

    Input axes are model, account, fork, planner, criterion and reader.
    Rates use the four retention pairs (1,1), (1,9), (9,1), (9,9) in tenths.
    """
    choice, target = map(np.asarray, (choice, target))
    if target.ndim != 2 or target.shape[1] != 4 or not len(target):
        raise ValueError("Expected one target day per account and matched fork")
    n = len(target)
    if choice.shape != (2, n, 4, 4, 2, 6) or any(
        x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
        for x in (choice, target)
    ):
        raise ValueError("Expected two complete forecast panels with day codes 0 to 3")
    wins = choice == target[None, :, :, None, None, None]
    counts = wins.sum(1, dtype=np.int64)
    weighted = _weighted(counts)
    rate = weighted / (20 * n)
    delta = _gaps(weighted, n)
    interval = _bootstrap(wins)
    lower = interval[..., 0]
    robust = (delta[:, 0] >= 0.002) & (lower[:, 0] > 0) & (lower[:, 1] > -0.005)
    internal = ((delta[:, 2:] >= 0.02) & (lower[:, 2:] > 0)).all(-1)
    return {
        "wins": wins,
        "counts": counts,
        "rate": rate,
        "worst": rate.min(1),
        "delta": delta,
        "interval": interval,
        "robust": robust,
        "internal": internal,
    }

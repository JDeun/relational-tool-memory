"""R8439. Recount delivery hits and paired planning and readout contrasts."""

import numpy as np


def _minimums(summed):
    return np.stack(
        (
            summed[..., 0, 0],
            summed[..., 1, 0],
            summed[..., 2, 5],
            summed[..., 2, 1:5].min(axis=-1),
            summed[..., 1:5].min(axis=(-2, -1)),
        ),
        axis=-1,
    )


def _contrasts(wins):
    """Resample whole accounts and minimize the paired margins after summation."""
    n = wins.shape[1]
    # Collapse the four matched forks before applying account multiplicities.
    # Each column is a per-account hit difference against one comparator.
    totals = wins.sum(axis=2, dtype=np.int64)
    margins = totals[:, :, 2:3, :1] - totals
    profile = margins.transpose(1, 0, 2, 3).reshape(n, 60).astype(np.float64)
    gaps = np.empty((4096, 2, 5), dtype=np.float64)
    weights = np.empty((64, n), dtype=np.float64)
    rng = np.random.default_rng(843804)
    for start in range(0, 4096, 64):
        draws = rng.integers(n, size=(64, n))
        for i, sample in enumerate(draws):
            weights[i] = np.bincount(sample, minlength=n)
        summed = (weights @ profile).reshape(-1, 2, 5, 6)
        gaps[start : start + 64] = _minimums(summed)
    gaps /= 4 * n
    interval = np.quantile(gaps, (0.025, 0.975), axis=0)
    return _minimums(margins.sum(axis=1)) / (4 * n), np.moveaxis(interval, 0, -1)


def recount(choice, target, exception, score):
    """Check all recorded outcomes, both sets of controls and separate gates."""
    n = len(target)
    if (
        not n
        or choice.shape != (2, n, 4, 5, 6)
        or target.shape != (n, 4)
        or exception.shape != (n,)
        or exception.dtype.kind != "b"
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
    ):
        raise ValueError(
            "Expected four possible days and one exception flag per account"
        )
    wins = choice == target[None, :, :, None, None]
    forks = wins.sum(axis=1)
    special = wins.sum(axis=1, where=exception[None, :, None, None, None])
    delta, interval = _contrasts(wins)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    expected = {
        "wins": wins,
        "counts": forks.sum(axis=1),
        "forks": forks,
        "special": special,
        "delta": delta,
        "interval": interval,
        "planning": passed[:, :2].all(axis=1),
        "internal": passed[:, 2:].all(axis=1),
    }
    for key, result in expected.items():
        stored = np.asarray(score[key])
        if stored.shape != result.shape:
            raise AssertionError(f"Wrong dimensions for {key}")
        if result.dtype.kind == "f":
            np.testing.assert_allclose(
                stored, result, rtol=0, atol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            if (stored.dtype.kind == "b") != (result.dtype.kind == "b"):
                raise AssertionError(f"Unexpected flag type for {key}")
            np.testing.assert_array_equal(stored, result, err_msg=key)
    return True

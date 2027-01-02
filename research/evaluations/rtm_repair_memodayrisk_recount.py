"""R8445. Independently recount worst-environment and average delivery accuracy."""

import numpy as np


def _contrasts(counts, n):
    """Minimize the stable and switched contributions independently.

    Each pair of fork counts x, y contributes either 9x+y or x+9y to the
    weighted numerator. Its minimum is x+y+8*min(x,y), its mean is 5*(x+y).
    All four combinations are present, so the pairwise minima are attainable.
    """
    a, b, c, d = np.moveaxis(counts, -4, 0)
    total = a + b + c + d
    worst = total + 8 * (np.minimum(a, b) + np.minimum(c, d))
    candidate = worst[..., 0, 1, 0]
    direct = worst[..., 1:5]
    return np.stack(
        (
            candidate - worst[..., 0, 0, 0],
            5 * (total[..., 0, 1, 0] - total[..., 0, 0, 0]),
            candidate - direct[..., 0, 1, :].max(-1),
            candidate - direct.max(axis=(-3, -2, -1)),
        ),
        axis=-1,
    ) / (20 * n)


def _interval(wins):
    """Weight all forecasts of one account by the same resampled multiplicity."""
    n = wins.shape[1]
    rng = np.random.default_rng(844404)
    result = np.empty((4096, 2, 4))
    weight = np.empty((64, n))
    # Retain sufficient counts, avoiding a draw-by-account-by-reader tensor.
    profiles = wins.swapaxes(0, 1).reshape(n, -1).astype(np.float64)
    for start in range(0, 4096, 64):
        draws = rng.integers(n, size=(64, n))
        for j, draw in enumerate(draws):
            weight[j] = np.bincount(draw, minlength=n)
        totals = (weight @ profiles).reshape(64, 2, 4, 4, 2, 6)
        result[start : start + 64] = _contrasts(totals, n)
    return np.moveaxis(np.quantile(result, (0.025, 0.975), axis=0), 0, -1)


def recount(choice, target, score):
    """Verify recorded hits, environment rates, resampled contrasts and gates."""
    n = len(target)
    if (
        n == 0
        or target.shape != (n, 4)
        or choice.shape != (2, n, 4, 4, 2, 6)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
    ):
        raise ValueError("Expected four matched forks with day codes 0 to 3")
    wins = choice == target[None, :, :, None, None, None]
    counts = wins.sum(1, dtype=np.int64)
    weights = np.array([[9, 1, 9, 1], [9, 1, 1, 9], [1, 9, 9, 1], [1, 9, 1, 9]])
    rate = np.einsum("ef,mfpcr->mepcr", weights, counts) / (20 * n)
    worst = rate.min(1)
    delta = _contrasts(counts, n)
    interval = _interval(wins)
    lower = interval[..., 0]
    robust = (delta[:, 0] >= 0.002) & (lower[:, 0] > 0) & (lower[:, 1] > -0.005)
    internal = ((delta[:, 2:] >= 0.02) & (lower[:, 2:] > 0)).all(1)
    expected = {
        "wins": wins,
        "counts": counts,
        "rate": rate,
        "worst": worst,
        "delta": delta,
        "interval": interval,
        "robust": robust,
        "internal": internal,
    }
    for key, result in expected.items():
        stored = np.asarray(score[key])
        if stored.shape != result.shape:
            raise AssertionError(f"Wrong shape for {key}")
        if result.dtype.kind == "f":
            np.testing.assert_allclose(
                stored, result, atol=1e-12, rtol=0, equal_nan=False, err_msg=key
            )
        else:
            if stored.dtype.kind not in ("iu" if key == "counts" else "b"):
                raise AssertionError(f"Wrong count or decision type for {key}")
            np.testing.assert_array_equal(stored, result, err_msg=key)
    return True

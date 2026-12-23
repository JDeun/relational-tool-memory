"""R8451. Independent paired recount for 128 streams of 64 successive orders."""

import numpy as np


def _compare(wins):
    """Keep each stream intact and select the strongest reader after resampling."""
    hits = wins.reshape(2, 128, 64, 14).sum(axis=2)
    differences = hits[:, :, :1] - hits
    draws = np.random.default_rng(845004).integers(128, size=(4096, 128))
    weights = np.ones((4097, 128), dtype=np.int64)
    for i, draw in enumerate(draws, 1):
        weights[i] = np.bincount(draw, minlength=128)
    # The first row keeps every stream once for the observed contrasts.
    paired = weights @ differences
    contrasts = np.empty((2, 4097, 6), dtype=np.float64)
    contrasts[:, :, :5] = paired[:, :, [3, 8, 4, 5, 9]]
    contrasts[:, :, 5] = paired[:, :, [1, 2, 10, 11, 12, 13]].min(axis=2)
    contrasts /= wins.shape[1]
    bounds = np.quantile(contrasts[:, 1:], (0.025, 0.975), axis=1)
    return contrasts[:, 0], np.moveaxis(bounds, 0, -1)


def recount(choice, target, exception, age, score):
    """Verify decisions and independent adaptation, feedback and placement gates."""
    n = 128 * 64
    if (
        choice.shape != (2, n, 14)
        or target.shape != (n,)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
        or exception.shape != (n,)
        or exception.dtype.kind != "b"
        or age.shape != (n,)
        or age.dtype.kind not in "iu"
        or (age < 0).any()
        or (age >= 64).any()
    ):
        raise ValueError("Expected 128 streams of 64 orders and 14 day predictions")
    wins = choice == target[None, :, None]
    delta, interval = _compare(wins)
    thresholds = np.repeat([0.005, 0.002, 0.02], 2)
    passed = (delta >= thresholds) & (interval[..., 0] > 0)
    adapted, feedback, internal = passed.reshape(2, 3, 2).all(axis=2).T
    expected = {
        "wins": wins,
        "counts": wins.sum(axis=1),
        "early": wins[:, age < 4].sum(axis=1),
        "special": wins[:, exception].sum(axis=1),
        "delta": delta,
        "interval": interval,
        "adapted": adapted,
        "feedback": feedback,
        "internal": internal,
    }
    for key, result in expected.items():
        actual = np.asarray(score[key])
        if actual.shape != result.shape:
            raise AssertionError(f"Unexpected dimensions for {key}")
        if result.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, result, atol=1e-12, rtol=0, equal_nan=False, err_msg=key
            )
        else:
            if actual.dtype.kind not in ("b" if result.dtype.kind == "b" else "iu"):
                raise AssertionError(f"Unexpected count or decision type for {key}")
            np.testing.assert_array_equal(actual, result, err_msg=key)
    return True

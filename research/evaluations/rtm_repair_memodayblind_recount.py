"""R8457. Recompute the paired history ablations over independent streams."""

import numpy as np


def _paired(wins):
    """Form per-stream paired differences, then sample whole streams directly."""
    hits = wins.sum(axis=1).reshape(2, 128, 64, 13).sum(axis=2)
    a, b, c, d = (hits[:, :, i] for i in range(4))
    contrasts = np.stack(
        (
            a - b,
            c - d,
            b + c - a - d,
            a - hits[:, :, 6],
            b - d,
            a - c,
            a - hits[:, :, 7],
            a - hits[:, :, 4],
            a - hits[:, :, 5],
            a - hits[:, :, 8],
        ),
        axis=-1,
    )
    alternatives = a[..., None] - hits[:, :, [4, 5, 9, 10, 11, 12]]
    differences = np.concatenate((contrasts, alternatives), axis=2)

    def scale(totals):
        # Select the most competitive alternative only after adding all draws.
        best = totals[..., 10:].min(axis=-1, keepdims=True)
        return np.concatenate((totals[..., :10], best), axis=-1) / (3 * 128 * 64)

    delta = scale(differences.sum(axis=1))
    draws = np.random.default_rng(845604).integers(128, size=(4096, 128))
    sampled = np.empty((2, 4096, 11))
    for start in range(0, 4096, 64):
        indices = draws[start : start + 64]
        sampled[:, start : start + 64] = scale(differences[:, indices].sum(axis=2))
    interval = np.quantile(sampled, (0.025, 0.975), axis=1)
    return delta, np.moveaxis(interval, 0, -1)


def recount(choice, target, age, score):
    """Check seed counts, durations, paired intervals and both-backbone gates."""
    choice, target, age = map(np.asarray, (choice, target, age))
    if (
        choice.shape != (2, 3, 8192, 13)
        or target.shape != (8192,)
        or age.shape != (8192,)
        or age.dtype.kind not in "iu"
        or (age < 0).any()
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
    ):
        raise ValueError("Expected 128 streams and three seeds for each reader")
    wins = choice == target[:, None]
    counts = wins.sum(axis=2)
    # A positive run start excludes the initial regime of each stream.
    duration = age.reshape(128, 64).astype(np.int64)
    start = np.arange(64) - duration
    switched = ((start > 0) & (duration <= 3)).ravel()
    steady = (duration > 3).ravel()
    delta, interval = _paired(wins)
    lower = interval[..., 0]
    verdicts = {
        "feedback": (delta[:, 0] >= 0.002) & (lower[:, 0] > 0),
        "redundancy": (delta[:, 1] >= 0.005) & (lower[:, 1:3].min(axis=1) > 0),
        "internal": (delta[:, 9:].min(axis=1) >= 0.02) & (lower[:, 9:].min(axis=1) > 0),
    }
    expected = {
        "counts": counts,
        "switched": wins.sum(axis=2, where=switched[:, None]),
        "steady": wins.sum(axis=2, where=steady[:, None]),
        "switchedN": switched.sum(),
        "steadyN": steady.sum(),
        "accuracy": counts.mean(axis=1) / 8192,
        "delta": delta,
        "interval": interval,
    }
    for name, passed in verdicts.items():
        expected[name + "ByModel"] = passed
        expected[name] = passed.all()
    for key, value in expected.items():
        stored = np.asarray(score[key])
        if stored.shape != value.shape:
            raise AssertionError(f"Invalid {key} dimensions")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                stored, value, rtol=0, atol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            if stored.dtype.kind not in ("b" if value.dtype.kind == "b" else "iu"):
                raise AssertionError(f"Unexpected type for {key}")
            np.testing.assert_array_equal(stored, value, err_msg=key)
    return True

"""R8456. Compare delayed outcome feedback and probe evidence by whole stream."""

import numpy as np

_N = 128 * 64
CONTRASTS = (
    "fullMinusProbeOnly",
    "outcomeOnlyMinusNeither",
    "outcomeOnlyMinusNeitherMinusFullMinusProbeOnly",
    "fullMinusReset",
    "probeOnlyMinusNeither",
    "fullMinusOutcomeOnly",
    "fullMinusWrong",
    "fullMinusExternal",
    "fullMinusDirect",
    "fullMinusOff",
    "fullMinusBestDirect",
)


def _contrasts(totals):
    """Compute differences in probability units after pooling all three seeds."""
    full, probe, outcome, neither = np.moveaxis(totals[..., :4], -1, 0)
    feedback = full - probe
    isolated = outcome - neither
    direct = totals[..., [4, 5, 9, 10, 11, 12]].max(axis=-1)
    return np.stack(
        (
            feedback,
            isolated,
            isolated - feedback,
            full - totals[..., 6],
            probe - neither,
            full - outcome,
            full - totals[..., 7],
            full - totals[..., 4],
            full - totals[..., 5],
            full - totals[..., 8],
            full - direct,
        ),
        axis=-1,
    ) / (3 * _N)


def grade(choice, target, age):
    """Return JSON-ready seed counts, paired intervals and joint model verdicts.

    Each count has axes backbone, seed and reader. The early switch subset
    excludes the first regime. Probability differences follow CONTRASTS.
    """
    choice, target, age = map(np.asarray, (choice, target, age))
    if (
        choice.shape != (2, 3, _N, 13)
        or target.shape != (_N,)
        or any(
            a.dtype.kind not in "iu" or (a < 0).any() or (a > 3).any()
            for a in (choice, target)
        )
    ):
        raise ValueError("Invalid dimensions or delivery-day code")
    if age.shape != (_N,) or age.dtype.kind not in "iu" or (age < 0).any():
        raise ValueError("Expected a nonnegative integer age for every order")
    timestep = np.arange(_N) % 64
    switched = (age < 4) & (age < timestep)
    steady = age >= 4
    wins = choice == target[None, None, :, None]
    by_seed = wins.reshape(2, 3, 128, 64, 13).sum(axis=3, dtype=np.int64)
    counts = by_seed.sum(axis=2)
    # Store each stream mean as its numerator over 3*64. This keeps ties
    # exact, shares the same draws across seeds and never resamples a seed.
    stream = by_seed.sum(axis=1)
    draws = np.random.default_rng(845604).integers(128, size=(4096, 128))
    weights = np.zeros((4096, 128), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    delta = _contrasts(stream.sum(axis=1))
    sampled = _contrasts(weights @ stream)
    low, high = np.quantile(sampled, [0.025, 0.975], axis=1)
    verdicts = {
        "feedback": (delta[:, 0] >= 0.002) & (low[:, 0] > 0),
        "redundancy": (delta[:, 1] >= 0.005) & (low[:, 1] > 0) & (low[:, 2] > 0),
        "internal": ((delta[:, 9:] >= 0.02) & (low[:, 9:] > 0)).all(axis=1),
    }
    return {
        "counts": counts.tolist(),
        "switched": wins[:, :, switched].sum(axis=2, dtype=np.int64).tolist(),
        "steady": wins[:, :, steady].sum(axis=2, dtype=np.int64).tolist(),
        "switchedN": int(switched.sum()),
        "steadyN": int(steady.sum()),
        "accuracy": (counts.sum(axis=1) / (3 * _N)).tolist(),
        "contrasts": list(CONTRASTS),
        "delta": delta.tolist(),
        "interval": np.stack((low, high), axis=-1).tolist(),
        "byModel": {key: result.tolist() for key, result in verdicts.items()},
        **{key: bool(result.all()) for key, result in verdicts.items()},
    }

"""R8450. Score ordered delivery forecasts with paired whole-stream resampling."""

import numpy as np

_STREAMS = 128
_LENGTH = 64
_N = _STREAMS * _LENGTH


def _differences(counts):
    """Select the best direct comparison on each complete sample."""
    direct = counts[..., [1, 2, 10, 11, 12, 13]].max(axis=-1, keepdims=True)
    references = np.concatenate((counts[..., [3, 8, 4, 5, 9]], direct), axis=-1)
    return (counts[..., :1] - references) / _N


def grade(choice, target, exception, age):
    """Grade both models and all fourteen readers on the same 128 streams."""
    choice, target, exception, age = map(np.asarray, (choice, target, exception, age))
    if (
        choice.shape != (2, _N, 14)
        or target.shape != (_N,)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
    ):
        raise ValueError("Expected four-day integer predictions and targets")
    if exception.shape != (_N,) or exception.dtype.kind != "b":
        raise ValueError("Each order requires one Boolean exception flag")
    if age.shape != (_N,) or age.dtype.kind not in "iu" or (age < 0).any():
        raise ValueError("Each order requires a nonnegative integer age")
    wins = choice == target[None, :, None]
    grouped = wins.reshape(2, _STREAMS, _LENGTH, 14).sum(axis=2, dtype=np.int64)
    counts = grouped.sum(axis=1)
    delta = _differences(counts)

    # The same multiplicity vector applies to every reader on both models.
    draws = np.random.default_rng(845004).integers(_STREAMS, size=(4096, _STREAMS))
    weight = np.zeros((4096, _STREAMS), dtype=np.int64)
    np.add.at(weight, (np.arange(4096)[:, None], draws), 1)
    gaps = _differences(weight @ grouped)
    interval = np.quantile(gaps, [0.025, 0.975], axis=1).transpose(1, 2, 0)
    passed = (delta >= [0.005, 0.005, 0.002, 0.002, 0.02, 0.02]) & (
        interval[..., 0] > 0
    )
    return {
        "wins": wins,
        "counts": counts,
        "early": wins[:, age < 4].sum(axis=1, dtype=np.int64),
        "special": wins[:, exception].sum(axis=1, dtype=np.int64),
        "delta": delta,
        "interval": interval,
        "adapted": passed[:, :2].all(axis=1),
        "feedback": passed[:, 2:4].all(axis=1),
        "internal": passed[:, 4:].all(axis=1),
    }

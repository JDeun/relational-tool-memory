"""R8469. Independently recount learned switching and the direct comparisons."""

import numpy as np


def _streams(choice, target, age):
    """Keep all three training seeds on each of the same 128 streams."""
    if (
        choice.shape != (2, 3, 8192, 24)
        or target.shape != (8192,)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
    ):
        raise ValueError("Invalid forecast or target day codes")
    if age.shape != (8192,) or age.dtype.kind not in "iu" or (age < 0).any():
        raise ValueError("Invalid regime ages")
    age = age.reshape(128, 64)
    t = np.arange(64)
    masks = np.stack(
        (
            np.ones_like(age, dtype=bool),
            (age < t) & (age <= 3),
            age > 3,
            (age == 0) & (t != 0),
        ),
        axis=1,
    )
    wins = (choice == target[None, None, :, None]).reshape(2, 3, 128, 64, 24)
    hits = np.einsum("srt,mbstj->srmbj", masks, wins, dtype=np.int64)
    sizes = masks.sum(axis=2, dtype=np.int64)
    # Each seed contributes one third of each stream's numerator. Preserve
    # those numerators as integers until after resampling.
    records = np.concatenate(
        (sizes[..., None], hits.sum(axis=3).reshape(128, 4, 48)), axis=-1
    )
    return records, hits.sum(axis=0)


def _resample(records):
    """Copy complete stream records, retaining actual subset support on each draw."""
    draws = np.random.default_rng(846804).integers(128, size=(4096, 128))
    totals = np.empty((4097, 4, 49), dtype=np.int64)
    totals[0] = records.sum(axis=0)
    for start in range(0, len(draws), 64):
        batch = draws[start : start + 64]
        totals[start + 1 : start + 65] = records[batch].sum(axis=1)
    sizes = totals[:, :, 0]
    if (sizes == 0).any():
        raise ValueError("Empty subset in the original panel or a bootstrap draw")
    hits = totals[:, :, 1:].reshape(4097, 4, 2, 24)
    # The smallest paired difference is the margin against the strongest
    # competitor for this same draw, subset and backbone.
    diff = hits[..., :1] - hits
    learned = diff[..., 7:19].min(axis=-1)
    direct = np.minimum(learned, diff[..., 20:24].min(axis=-1))
    numerator = np.concatenate(
        (diff[..., 1:7], diff[..., 19:20], learned[..., None], direct[..., None]),
        axis=-1,
    )
    denom = 3 * sizes[..., None, None]
    margin = numerator / denom
    interval = np.percentile(margin[1:], (2.5, 97.5), axis=0)
    return {
        "sizes": sizes[0],
        "accuracy": hits[0] / denom[0],
        "delta": margin[0],
        "interval": np.moveaxis(interval, 0, -1),
    }


def recount(choice, target, age, score):
    """Check every saved statistic and return the independently computed fields."""
    records, counts = _streams(*map(np.asarray, (choice, target, age)))
    result = {"counts": counts, **_resample(records)}
    delta = result["delta"]
    lower = result["interval"][..., 0]
    result["adaptation"] = (
        (delta[1, :, 0] >= 0.005)
        & (lower[1, :, 0] > 0)
        & (lower[0, :, 0] > -0.002)
        & (lower[2, :, 0] > -0.002)
        & (lower[1, :, 2] > 0)
        & (lower[1, :, 4] > 0)
    )
    result["intrinsic"] = (
        (delta[0, :, 6] >= 0.02)
        & (delta[0, :, 8] >= 0.02)
        & (lower[0, :, 6] > 0)
        & (lower[0, :, 8] > 0)
    )
    for key, expected in result.items():
        observed = np.asarray(score[key])
        if observed.shape != expected.shape:
            raise AssertionError(f"Unexpected shape for {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                observed, expected, rtol=0, atol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            np.testing.assert_array_equal(observed, expected, err_msg=key)
    return result

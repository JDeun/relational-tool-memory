"""R8482. Recount third-query effects with shared four-stream budgets."""

import numpy as np


def _groups(choice, target, age):
    if (
        choice.shape != (2, 3, 8192, 23)
        or target.shape != (8192,)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
    ):
        raise ValueError("Invalid forecast or target day codes")
    if age.shape != (8192,) or age.dtype.kind not in "iu" or (age < 0).any():
        raise ValueError("Invalid regime ages")
    t = np.arange(8192) % 64
    masks = np.stack(
        (
            np.ones_like(age, dtype=bool),
            (age < 4) & (age < t),
            age >= 4,
            (age == 0) & (t > 0),
        ),
        axis=-1,
    ).reshape(32, 256, 4)
    wins = (choice == target[None, None, :, None]).reshape(2, 3, 32, 256, 23)
    hits = np.einsum("gts,mbgtj->gsmbj", masks, wins, dtype=np.int64)
    sizes = masks.sum(axis=1, dtype=np.int64)
    # Each group jointly consumes the query budget. Preserve the 4 streams
    # and all training replicas together until after sampling groups.
    records = np.concatenate(
        (sizes[..., None], hits.sum(axis=3).reshape(32, 4, 46)), axis=-1
    )
    return records, hits.sum(axis=0)


def _resample(records):
    draws = np.random.default_rng(848104).integers(32, size=(4096, 32))
    totals = np.empty((4097, 4, 47), dtype=np.int64)
    totals[0] = records.sum(axis=0)
    for start in range(0, len(draws), 64):
        batch = draws[start : start + 64]
        totals[start + 1 : start + 65] = records[batch].sum(axis=1)
    sizes = totals[:, :, 0]
    if (sizes == 0).any():
        raise ValueError("Empty subset in the original panel or a bootstrap draw")
    hits = totals[:, :, 1:].reshape(4097, 4, 2, 23)
    # Only compare against controls with the same allocation. The minimum
    # paired difference selects the strongest control anew on each draw.
    diff = hits[..., :1] - hits
    learned = np.minimum(diff[..., 4], diff[..., 8])
    direct = np.minimum(learned, diff[..., [14, 15, 19]].min(axis=-1))
    numerator = np.concatenate(
        (
            diff[..., [1, 2, 3, 12, 13]],
            learned[..., None],
            direct[..., None],
            hits[..., [15, 19]] - hits[..., [17, 21]],
        ),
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
    """Verify scores and return the statistics recalculated from raw choices."""
    records, counts = _groups(*map(np.asarray, (choice, target, age)))
    result = {"counts": counts, **_resample(records)}
    delta = result["delta"][0]
    lower = result["interval"][0, ..., 0]
    result["allocation"] = (
        (delta[:, 1] >= 0.002) & (lower[:, 1] > 0) & (lower[:, 0] > 0)
    )
    result["useful"] = (delta[:, 2] >= 0.005) & (lower[:, 2] > 0)
    result["intrinsic"] = (
        (delta[:, 4] >= 0.02)
        & (delta[:, 6] >= 0.02)
        & (lower[:, 4] > 0)
        & (lower[:, 6] > 0)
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

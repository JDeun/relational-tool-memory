"""R8503. Independently recount guarded reads of possibly stale diagnostics."""

import numpy as np


def _groups(choice, target, age, selected, stale, changed):
    if (
        choice.shape != (2, 3, 8192, 28)
        or target.shape != (8192,)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (choice, target)
        )
    ):
        raise ValueError("Invalid forecast or target day codes")
    if age.shape != (8192,) or age.dtype.kind not in "iu" or (age < 0).any():
        raise ValueError("Invalid regime ages")
    for mask in (selected, stale, changed):
        if mask.shape != (8192,) or mask.dtype != np.bool_:
            raise ValueError("Invalid selection or staleness flags")
    if not selected[stale].all() or not stale[changed].all():
        raise ValueError("Inconsistent stale or changed indicators")
    t = np.arange(8192) % 64
    masks = np.stack(
        (
            np.ones_like(age, dtype=bool),
            (age < 4) & (age < t),
            age >= 4,
            (age == 0) & (t > 0),
            stale,
            selected ^ stale,
            changed,
        ),
        axis=-1,
    ).reshape(32, 256, 7)
    wins = (choice == target[None, None, :, None]).reshape(2, 3, 32, 256, 28)
    guard, always, two = (wins[..., i] for i in range(3))
    fixes, losses = always & ~two, two & ~always
    saved, dropped = losses & guard, fixes & ~guard
    # Each diagnostic event rate uses the full denominator of its subset.
    wins = np.concatenate((wins, saved[..., None], dropped[..., None]), axis=-1)
    hits = np.einsum("gts,mbgtj->gsmbj", masks, wins, dtype=np.int64)
    sizes = masks.sum(axis=1, dtype=np.int64)
    # Each group jointly consumes the query budget. Preserve the 4 streams
    # and all training replicas together until after sampling groups.
    records = np.concatenate(
        (sizes[..., None], hits.sum(axis=3).reshape(32, 7, 60)), axis=-1
    )
    return records, {
        "counts": hits[..., :28].sum(axis=0),
        "fixes": fixes.sum(axis=(2, 3)),
        "losses": losses.sum(axis=(2, 3)),
        "saved": saved.sum(axis=(2, 3)),
        "dropped": dropped.sum(axis=(2, 3)),
    }


def _resample(records):
    draws = np.random.default_rng(850204).integers(32, size=(4096, 32))
    totals = np.empty((4097, 7, 61), dtype=np.int64)
    totals[0] = records.sum(axis=0)
    for start in range(0, len(draws), 64):
        batch = draws[start : start + 64]
        totals[start + 1 : start + 65] = records[batch].sum(axis=1)
    sizes = totals[:, :, 0]
    if (sizes == 0).any():
        raise ValueError("Empty subset in the original panel or a bootstrap draw")
    outcomes = totals[:, :, 1:].reshape(4097, 7, 2, 30)
    hits = outcomes[..., :28]
    # Only compare against controls with the same allocation. The minimum
    # paired difference selects the strongest control anew on each draw.
    diff = hits[..., :1] - hits
    learned = diff[..., 6:18].min(axis=-1)
    direct = np.minimum(learned, diff[..., 19:25].min(axis=-1))
    numerator = np.concatenate(
        (
            diff[..., [1, 2, 3, 4, 5, 24, 25, 18]],
            learned[..., None],
            direct[..., None],
            outcomes[..., 28:],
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


def recount(choice, target, age, selected, stale, changed, score):
    """Verify scores and return the statistics recalculated from raw choices."""
    records, events = _groups(
        *map(np.asarray, (choice, target, age, selected, stale, changed))
    )
    result = {**events, **_resample(records)}
    delta = result["delta"][0]
    lower = result["interval"][0, ..., 0]
    # Compare integer totals across the three replicas, with no rounding
    # at the 1/4 prevention and 9/10 preservation boundaries.
    fixes, losses, saved, dropped = (
        events[k].sum(axis=1) for k in ("fixes", "losses", "saved", "dropped")
    )
    result["protect"] = (
        (fixes > 0)
        & (losses > 0)
        & (4 * saved >= losses)
        & (10 * dropped <= fixes)
        & (lower[:, 0] > 0)
    )
    result["robust"] = (delta[:, 2] >= 0.002) & (lower[:, [0, 2]].min(axis=1) > 0)
    result["useful"] = (delta[:, 1] >= 0.005) & (lower[:, 1] > 0)
    result["intrinsic"] = (
        (delta[:, 7] >= 0.02)
        & (delta[:, 9] >= 0.02)
        & (lower[:, 7] > 0)
        & (lower[:, 9] > 0)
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

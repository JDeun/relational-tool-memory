"""R8510. Independently recount delivery decisions and source forecasts."""

import numpy as np


def _groups(choice, target, age, selected, stale, changed):
    if (
        choice.shape != (2, 3, 8192, 36)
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
    wins = (choice == target[None, None, :, None]).reshape(2, 3, 32, 256, 36)
    hits = np.einsum("gts,mbgtj->gsmbj", masks, wins, dtype=np.int64)
    sizes = masks.sum(axis=1, dtype=np.int64)
    # Each group jointly consumes the query budget. Preserve the 4 streams
    # and all training replicas together until after sampling groups.
    records = np.concatenate(
        (sizes[..., None], hits.sum(axis=3).reshape(32, 7, 72)), axis=-1
    )
    return records, hits.sum(axis=0)


def _resample(records, draws):
    totals = np.empty((4097, 7, 73), dtype=np.int64)
    totals[0] = records.sum(axis=0)
    for start in range(0, len(draws), 64):
        batch = draws[start : start + 64]
        totals[start + 1 : start + 65] = records[batch].sum(axis=1)
    sizes = totals[:, :, 0]
    if (sizes == 0).any():
        raise ValueError("Empty subset in the original panel or a bootstrap draw")
    hits = totals[:, :, 1:].reshape(4097, 7, 2, 36)
    # Only compare against controls with the same allocation. The minimum
    # paired difference selects the strongest control anew on each draw.
    diff = hits[..., :1] - hits
    learned = diff[..., 8:24].min(axis=-1)
    direct = np.minimum(learned, diff[..., 25:33].min(axis=-1))
    numerator = np.concatenate(
        (
            diff[..., [1, 2, 3, 4, 5, 6, 7, 32, 33, 24]],
            learned[..., None],
            direct[..., None],
            diff[..., [27, 30]],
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


def _losses(selected, stale, trust, fixed, draws):
    for p in (trust, fixed):
        if p.shape != (8192,) or p.dtype != np.float64:
            raise ValueError("Expected float64 source probabilities")
        if (
            not np.isfinite(p[selected]).all()
            or (p[selected] < 0).any()
            or (p[selected] > 1).any()
        ):
            raise ValueError("Invalid source probability")
    # Count a returned archive entry as stale even if a fresh delivery service
    # would have reported the same day. Unqueried rows have no outcome.
    group_loss = np.zeros((32, 2))
    for group in range(32):
        part = slice(group * 256, (group + 1) * 256)
        used = selected[part]
        for k, p in enumerate((trust, fixed)):
            valid = p[part][used]
            errors = np.where(stale[part][used], valid, 1 - valid)
            group_loss[group, k] = errors @ errors
    n = selected.reshape(32, 256).sum(axis=1)
    mean = group_loss.sum(axis=0) / n.sum()
    sample = group_loss[draws].sum(axis=1) / n[draws].sum(axis=1, keepdims=True)
    gain = np.diff(mean).reshape(())
    interval = np.percentile(sample[:, 1] - sample[:, 0], (2.5, 97.5))
    return {
        "brier": mean,
        "brierGain": gain,
        "brierInterval": interval,
        "calibrated": np.asarray(gain >= 0.01 and interval[0] > 0),
    }


def recount(choice, target, age, selected, stale, changed, trust, fixed, score):
    """Check all reported outcomes against raw decisions and source flags."""
    selected, stale, changed, trust, fixed = map(
        np.asarray, (selected, stale, changed, trust, fixed)
    )
    records, counts = _groups(
        np.asarray(choice),
        np.asarray(target),
        np.asarray(age),
        selected,
        stale,
        changed,
    )
    draws = np.random.default_rng(850904).integers(32, size=(4096, 32))
    result = {
        "counts": counts,
        **_resample(records, draws),
        **_losses(selected, stale, trust, fixed, draws),
    }
    delta = result["delta"][0]
    lower = result["interval"][0, ..., 0]
    for name, columns, cutoff in (
        ("adaptive", (2, 5), 0.001),
        ("location", (4, 10), 0.002),
        ("useful", (1,), 0.005),
        ("intrinsic", (9, 11), 0.02),
    ):
        result[name] = (delta[:, columns].min(axis=1) >= cutoff) & (
            lower[:, columns].min(axis=1) > 0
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

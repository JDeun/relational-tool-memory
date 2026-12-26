"""R8268. Independent checks of paired outcomes under three corruption rates."""

import numpy as np

_DENOM = 10 * 128


def _validate(actions, target, keep, group):
    if actions.shape != (2, 2, 128, 8, 3, 26) or actions.dtype.kind != "b":
        raise ValueError("Expected two histories, three policies and 26 binary readers")
    if (
        target.shape != (128, 8)
        or target.dtype.kind not in "iu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected binary targets")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not np.all(keep.sum(axis=2) == 7)
    ):
        raise ValueError("Each model must exclude one state per wording")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight wordings in each of sixteen families")


def _gaps(mixed):
    # First mix matched histories, then reselect across policies and direct
    # readers. The disabled column is not a candidate for this comparison.
    best = mixed[..., 2:].max(axis=(-2, -1))
    opponents = np.stack((mixed[..., 1, 0], mixed[..., 2, 0], best), axis=-1)
    return mixed[..., 0, 0, None] - opponents


def _draws():
    ix = np.random.default_rng(826604).integers(8, size=(4096, 2, 8))
    ix[:, 1] += 8
    # Multiplicities are shared across histories, models, policies and readers.
    return (ix[..., None] == np.arange(16)).sum(axis=(1, 2), dtype=np.int64)


def check(actions, target, keep, group, z):
    """Recount seven-state successes and audit a frozen report without file access."""
    _validate(actions, target, keep, group)
    counts = np.empty((2, 2, 3, 26), dtype=np.int64)
    rate = np.empty((3, 2, 3, 26), dtype=np.float64)
    gaps = np.empty((3, 2, 3), dtype=np.int64)
    interval = np.empty((3, 2, 3, 2), dtype=np.float64)
    freq = _draws()
    for model, mask in enumerate(keep):
        truth = target[mask, None, None]
        families = np.zeros((2, 16, 3, 26), dtype=np.int64)
        for memory in (0, 1):
            correct = actions[memory, model][mask] == truth
            perfect = correct.reshape(128, 7, 3, 26).all(axis=1)
            counts[memory, model] = perfect.sum(axis=0)
            np.add.at(families[memory], group, perfect)
        for env, stale in enumerate((1, 5, 9)):
            # Preserve exact integer tenths through all comparisons.
            mixed = (10 - stale) * families[0] + stale * families[1]
            full = mixed.sum(axis=0)
            rate[env, model] = full / _DENOM
            gaps[env, model] = _gaps(full)
            samples = (freq @ mixed.reshape(16, -1)).reshape(4096, 3, 26)
            limits = np.percentile(_gaps(samples), (2.5, 97.5), axis=0)
            interval[env, model] = limits.T / _DENOM

    passed = (100 * gaps >= _DENOM * np.array([1, 1, 2])) & (interval[..., 0] > 0)
    result = {
        "counts": counts,
        "rate": rate,
        "delta": gaps / _DENOM,
        "interval": interval,
        "useful": passed[..., :2].all(axis=-1),
        "internal": passed.all(axis=-1),
    }
    for name, expected in result.items():
        actual = np.asarray(z[name])
        kinds = "iu" if expected.dtype.kind == "i" else expected.dtype.kind
        if actual.shape != expected.shape or actual.dtype.kind not in kinds:
            raise AssertionError(f"Invalid shape or dtype for {name}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, atol=1e-12, rtol=0, err_msg=name
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
    return result

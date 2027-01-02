"""R8271. Independently replay selective reversal with an imperfect current report."""

import numpy as np


def _validate(current, reverse, reply, target, keep, group):
    for x, shape in (
        (current, (2, 2, 128, 2, 8, 26)),
        (reverse, (2, 2, 128, 2, 3)),
        (keep, (2, 128, 8)),
    ):
        if x.shape != shape or x.dtype.kind != "b":
            raise ValueError(f"Expected Boolean observations of shape {shape}")
    if not (keep.sum(axis=2) == 7).all():
        raise ValueError("Retain exactly seven decisions per wording")
    for x, shape in ((reply, (2, 128)), (target, (128, 8))):
        if x.shape != shape or x.dtype.kind not in "iu" or not np.isin(x, (0, 1)).all():
            raise ValueError("Expected binary replies and targets")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected 16 families of eight wordings each")


def _gaps(total):
    # The off path is not part of the 3 x 24 direct comparison.
    best = total[..., 2:].max(axis=(-2, -1))
    return total[..., 0, 0, None] - np.concatenate(
        (total[..., 1:, 0], best[..., None]), axis=-1
    )


def check(current, reverse, reply, target, keep, group, z):
    """Check all six score fields using integer hundredths of a successful wording."""
    _validate(current, reverse, reply, target, keep, group)
    # Grade both possible memory orientations before selecting an orientation.
    # Reversing the record does not change the report used to read it.
    match = current == target[None, None, :, None, :, None]
    wins = (match | ~keep[None, :, :, None, :, None]).all(axis=4)
    events = np.empty((2, 2, 2, 128, 3, 26), bool)
    row = np.arange(128)
    for world, model, wrong in np.ndindex(2, 2, 2):
        report = reply[model] ^ wrong
        flip = reverse[world, model, row, report]
        stay = wins[world, model, row, report]
        switch = wins[1 - world, model, row, report]
        events[world, model, wrong] = np.where(
            flip[..., None], switch[:, None], stay[:, None]
        )
    counts = events.sum(axis=3, dtype=np.int64)
    expected = 9 * events[:, :, 0] + events[:, :, 1]
    stale = np.array([1, 5, 9], np.int64)[:, None, None, None, None]
    units = (10 - stale) * expected[0] + stale * expected[1]
    total = units.sum(axis=2)
    lead = _gaps(total)

    draw = np.random.default_rng(826904).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    freq = (draw.reshape(4096, 16, 1) == np.arange(16)).sum(axis=1)
    family = np.stack([units[:, :, group == i].sum(axis=2) for i in range(16)], axis=2)
    bounds = np.empty((3, 2, 3, 2))
    for e, m in np.ndindex(3, 2):
        sampled = (freq @ family[e, m].reshape(16, -1)).reshape(4096, 3, 26)
        bounds[e, m] = np.percentile(_gaps(sampled), [2.5, 97.5], axis=0).T
    passed = (lead >= (128, 128, 256)) & (bounds[..., 0] > 0)
    result = {
        "counts": counts,
        "rate": total / 12800,
        "delta": lead / 12800,
        "interval": bounds / 12800,
        "useful": passed[..., :2].all(axis=-1),
        "internal": passed.all(axis=-1),
    }
    for key, expected in result.items():
        saved = np.asarray(z[key])
        if saved.shape != expected.shape or saved.dtype.kind != expected.dtype.kind:
            raise AssertionError(f"Invalid shape or type for {key}")
        np.testing.assert_allclose(saved, expected, atol=1e-12, rtol=0, err_msg=key)
    return result

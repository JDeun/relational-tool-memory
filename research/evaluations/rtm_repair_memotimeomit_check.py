"""Independent seven-row and paired-family reconstruction for R8323–25."""

from math import comb

import numpy as np


def _input(value, shape, kinds):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in kinds:
        raise ValueError(f"Expected {kinds} input of shape {shape}")
    return a


def check(actions, reply, keep, target, group, z):
    """Verify one model, conditioning on only its returned bit for each request."""
    actions = _input(actions, (256, 128, 2, 8, 4), "b")
    reply = _input(reply, (256, 128), "iu")
    keep = _input(keep, (256, 128, 8), "b")
    target = _input(target, (128, 8), "biu")
    group = _input(group, (128,), "iu")
    if not np.isin(reply, (0, 1)).all() or not np.isin(target, (0, 1)).all():
        raise ValueError("Nonbinary reply or target")
    if not (keep.sum(axis=2) == 7).all():
        raise ValueError("Exactly one checked row must be omitted")
    if not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8)):
        raise ValueError("Each of the sixteen groups needs eight requests")

    # Pool paired translations before resampling, retaining all masks of each size.
    family = group % 8
    successes = np.zeros((8, 9, 4), dtype=np.int64)
    requests = np.arange(128)
    for mask in range(256):
        answers = actions[mask, requests, reply[mask]]
        failures = keep[mask, :, :, None] & (answers != target[:, :, None])
        correct = ~failures.any(axis=1)
        np.add.at(successes[:, mask.bit_count()], family, correct)

    totals = 128 * np.array([comb(8, k) for k in range(9)], dtype=np.int64)
    counts = successes.sum(axis=0)
    differences = successes[:, :, [0, 0, 3, 3, 3]] - successes[:, :, [1, 2, 1, 2, 0]]
    delta = differences.sum(axis=0) / totals[:, None]
    picks = np.random.default_rng(832304).integers(8, size=(4096, 8))
    frequency = (picks[:, :, None] == np.arange(8)).sum(axis=1)
    samples = (frequency @ differences.reshape(8, -1)).reshape(4096, 9, 5)
    interval = np.percentile(samples / totals[None, :, None], (2.5, 97.5), axis=0)
    passed = (delta >= 0.01) & (interval[0] > 0)
    expected = {
        "counts": counts,
        "totals": totals,
        "delta": delta,
        "interval": np.moveaxis(interval, 0, -1),
        "passed": np.column_stack(
            (passed[:, :2].all(axis=1), passed[:, 2:].all(axis=1))
        ),
    }
    for key, value in expected.items():
        got = _input(
            z[key], value.shape, "iu" if value.dtype.kind == "i" else value.dtype.kind
        )
        if value.dtype.kind == "f":
            np.testing.assert_allclose(got, value, atol=1e-12, rtol=0, err_msg=key)
        else:
            np.testing.assert_array_equal(got, value, err_msg=key)
    return expected

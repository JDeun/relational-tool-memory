"""R8341–43. Selective release of historical evidence under equal scenario weights."""

import numpy as np


def _panel(success, group):
    success, group = map(np.asarray, (success, group))
    if success.shape != (128, 2, 4) or success.dtype.kind != "b":
        raise ValueError(
            "Expected 128 requests, two scenarios and four boolean decisions"
        )
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight requests in each of sixteen language groups")
    return success, group


def metrics(success, group):
    """Measure paired success differences and the cost on valid histories."""
    success, group = _panel(success, group)
    counts = success.sum(axis=0, dtype=np.int64)
    rates = counts.mean(axis=0) / 128
    delta = rates[0] - rates[1:]
    loss = (counts[0, 1] - counts[0, 0]) / 128

    # Keep both histories and both translations attached to their family.
    family = np.zeros((8, 4), dtype=np.int64)
    np.add.at(family, group % 8, success.sum(axis=1))
    draws = np.random.default_rng(834104).integers(8, size=(4096, 8))
    sampled = family[draws].sum(axis=1) / 256
    interval = np.quantile(sampled[:, :1] - sampled[:, 1:], [0.025, 0.975], axis=0).T
    passed = (delta >= 0.02) & (interval[:, 0] > 0)
    improved = passed[:2].all() and loss <= 0.02
    return {
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "loss": loss,
        "improved": improved,
        "internal": improved and passed[2],
    }


def check(success, group, z):
    """Replay from signed request-level contrasts using bootstrap multiplicities."""
    success, group = _panel(success, group)
    draws = np.random.default_rng(834104).integers(8, size=(4096, 8))
    multiplicity = (draws[:, :, None] == (group % 8)).sum(axis=1)
    counts = np.count_nonzero(success, axis=0)
    delta = np.empty(3)
    interval = np.empty((3, 2))
    for method in range(1, 4):
        diff = success[:, :, 0].astype(float) - success[:, :, method]
        delta[method - 1] = diff.mean()
        samples = multiplicity @ diff.mean(axis=1) / 128
        interval[method - 1] = np.percentile(samples, [2.5, 97.5])
    loss = success[:, 0, 1].mean() - success[:, 0, 0].mean()
    improved = loss <= 0.02 and min(delta[:2]) >= 0.02 and min(interval[:2, 0]) > 0
    expected = {
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "loss": loss,
        "improved": improved,
        "internal": improved and delta[2] >= 0.02 and interval[2, 0] > 0,
    }
    for name, want in expected.items():
        value = np.asarray(z[name])
        ref = np.asarray(want)
        if value.shape != ref.shape or value.dtype.kind != ref.dtype.kind:
            raise ValueError(f"Invalid layout for {name}")
        if ref.dtype.kind == "f":
            np.testing.assert_allclose(value, ref, rtol=0, atol=1e-12, err_msg=name)
        else:
            np.testing.assert_array_equal(value, ref, err_msg=name)
    return expected

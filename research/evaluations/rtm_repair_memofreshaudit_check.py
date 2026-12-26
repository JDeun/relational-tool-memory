"""R8229. Reconstruct policy success directly from the three response branches."""

import numpy as np


def _validate(weights, table, reply, target, keep, group):
    if (
        weights.shape != (2, 6, 3)
        or weights.dtype != np.float64
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.allclose(weights.sum(axis=2), 1.0, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected three branch probabilities for each audit policy")
    if table.shape != (2, 128, 3, 8, 26) or table.dtype.kind != "b":
        raise ValueError("Expected binary actions for three branches and 26 readers")
    for x, shape in ((reply, (2, 128)), (target, (128, 8))):
        if x.shape != shape or x.dtype.kind not in "iu" or not np.isin(x, (0, 1)).all():
            raise ValueError("Expected binary replies and targets")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(axis=2) == 7).all()
    ):
        raise ValueError("Retain exactly seven decisions per sentence")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected 16 families of eight sentences each")


def _diff(rate):
    # New-only audits are a direct-reader option, not a timing requirement.
    rivals = np.column_stack(
        (
            rate[:, [1, 2, 4, 5], 0],
            rate[:, 0, 1],
            rate[:, :, 2:].max(axis=(1, 2)),
        )
    )
    return rate[:, 0, 0, None] - rivals


def check(weights, table, reply, target, keep, group, score):
    """Independently grade, pair-bootstrap and compare the five reported fields."""
    _validate(weights, table, reply, target, keep, group)
    draws = np.random.default_rng(822704).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    # Row zero gives the original panel. The same resamples apply to both
    # environments, models and every policy-reader combination.
    freq = np.zeros((4097, 16), np.int64)
    freq[0] = 1
    np.add.at(freq[1:], (np.arange(4096)[:, None], draws.reshape(4096, 16)), 1)

    rate = np.empty((2, 2, 6, 26))
    delta = np.empty((2, 2, 6))
    interval = np.empty((2, 2, 6, 2))
    for model in range(2):
        # Score each branch jointly before mixing its probability. Mixing
        # separate per-state correctness probabilities breaks dependence.
        wrong = (table[model] != target[:, None, :, None]) & keep[
            model, :, None, :, None
        ]
        wins = ~wrong.any(axis=2)
        labels = reply[model].astype(np.int64)
        branches = np.column_stack((np.zeros(128, np.int64), 1 + labels, 2 - labels))
        outcomes = wins[np.arange(128)[:, None], branches]
        family = np.zeros((16, 3, 26), np.int64)
        np.add.at(family, group, outcomes)
        totals = (freq @ family.reshape(16, -1)).reshape(-1, 3, 26)
        for env in range(2):
            rates = (weights[env] @ totals) / 128
            gaps = _diff(rates)
            rate[env, model] = rates[0]
            delta[env, model] = gaps[0]
            interval[env, model] = np.quantile(gaps[1:], (0.025, 0.975), axis=0).T

    passed = (delta >= (0.01, 0.01, 0.01, 0.01, 0.02, 0.02)) & (interval[..., 0] > 0)
    result = {
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "timely": passed[..., :4].all(axis=-1),
        "internal": passed.all(axis=-1),
    }
    for name, expected in result.items():
        saved = np.asarray(score[name])
        if saved.shape != expected.shape or saved.dtype != expected.dtype:
            raise AssertionError(f"Invalid shape or type for {name}")
        np.testing.assert_allclose(saved, expected, atol=1e-12, rtol=0, err_msg=name)
    return result

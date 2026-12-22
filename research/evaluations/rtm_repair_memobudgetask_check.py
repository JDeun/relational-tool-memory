"""R8223. Reconstruct the fixed-budget comparison from frozen branch decisions."""

import numpy as np


def _multiplicity(group):
    """Start with the original panel, then count copies in each paired draw."""
    draws = np.random.default_rng(822104).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    weight = np.ones((4097, 16), dtype=np.int16)
    weight[1:] = 0
    np.add.at(weight[1:], (np.arange(4096)[:, None], draws.reshape(4096, 16)), 1)
    return weight[:, group]


def _allocate(rank, copies):
    """Cut the ordered list of copies at 32, possibly partway through a tie."""
    checked = np.empty((len(copies), 4, 128), dtype=np.float64)
    for policy, priority in enumerate(rank.T):
        order = np.argsort(-priority, kind="stable")
        end = copies[:, order].cumsum(axis=1, dtype=np.int16)
        np.minimum(end, 32, out=end)
        checked[:, policy, order] = np.diff(end, axis=1, prepend=0)
    # For a uniform sample without replacement each copy is selected with 32/128.
    checked[:, 3] = copies * 0.25
    return checked.reshape(-1, 128)


def _compare(rates):
    slot = rates[:, 0, 0]
    best = rates[:, :, 2:].max(axis=(1, 2))
    return slot[:, None] - np.column_stack(
        (rates[:, [3, 1, 2], 0], rates[:, 0, 1], best)
    )


def check(rank, table, reply, target, keep, group, score):
    """Validate all reported fields with exact branch expectations, without a scorer."""
    if (
        rank.shape != (2, 128, 3)
        or rank.dtype != np.float64
        or not np.isfinite(rank).all()
    ):
        raise ValueError("Expected finite ranking scores for each backbone")
    if table.shape != (2, 128, 3, 8, 26) or table.dtype.kind != "b":
        raise ValueError("Expected three Boolean action branches per case")
    for value, shape in ((reply, (2, 128)), (target, (128, 8))):
        if (
            value.shape != shape
            or value.dtype.kind not in "iub"
            or not np.isin(value, (0, 1)).all()
        ):
            raise ValueError("Expected binary replies and targets")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(axis=2) == 7).all()
    ):
        raise ValueError("Retain seven decisions per case")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight sentences per family")

    wins = ((table == target[None, :, None, :, None]) | ~keep[:, :, None, :, None]).all(
        axis=3
    )
    copies = _multiplicity(group)
    rate = np.empty((2, 2, 4, 26), np.float64)
    delta = np.empty((2, 2, 5), np.float64)
    interval = np.empty((2, 2, 5, 2), np.float64)
    for model in range(2):
        budget = _allocate(rank[model], copies)
        no = wins[model, :, 0].astype(np.float64)
        branch = reply[model].astype(np.int64)
        right = wins[model, np.arange(128), 1 + branch].astype(np.float64)
        wrong = wins[model, np.arange(128), 2 - branch].astype(np.float64)
        unchanged = (copies @ no)[:, None, :]
        for environment, checked in enumerate((right, 0.75 * right + 0.25 * wrong)):
            correction = (budget @ (checked - no)).reshape(-1, 4, 26)
            rates = (unchanged + correction) / 128
            gaps = _compare(rates)
            rate[environment, model] = rates[0]
            delta[environment, model] = gaps[0]
            interval[environment, model] = np.quantile(
                gaps[1:], (0.025, 0.975), axis=0
            ).T

    gates = (delta >= (0.02, 0.005, 0.005, 0.02, 0.02)) & (interval[..., 0] > 0)
    result = {
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "improved": gates[..., :3].all(axis=-1),
        "internal": gates.all(axis=-1),
    }
    for key, expected in result.items():
        actual = np.asarray(score[key])
        if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
            raise AssertionError(f"Wrong shape or type for {key}")
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=key)
    return result

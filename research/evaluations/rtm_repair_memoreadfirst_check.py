"""Independent R8305 and R8311 replay from a single backbone's decisions."""

import numpy as np


def _validate(allow, actions, direct, target, top, kl, template):
    for data, shape in (
        (allow, (128, 2, 2)),
        (actions, (128, 2, 4)),
        (direct, (128, 11)),
    ):
        if data.shape != shape or data.dtype.kind != "b":
            raise ValueError("Invalid decision layout")
    if (
        target.shape != (128,)
        or target.dtype.kind not in "biu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected 128 binary tool targets")
    if top.shape != (128, 2, 2) or top.dtype.kind not in "iu" or (top < 0).any():
        raise ValueError("Expected nonnegative token IDs for each revoked pair")
    if (
        kl.shape != (128, 2)
        or kl.dtype.kind != "f"
        or not (np.isfinite(kl) & (kl >= 0)).all()
    ):
        raise ValueError(
            "Expected finite nonnegative divergence for each revoked prompt"
        )
    if template.shape != (128,) or template.dtype.kind not in "iu":
        raise ValueError("Expected an integer template for each request")
    ids, counts = np.unique(template, return_counts=True)
    if not np.array_equal(ids, np.arange(12)) or not np.isin(counts, (10, 12)).all():
        raise ValueError("Invalid paired template distribution")
    return 2 * counts


def _contrasts(groups, sizes):
    # Carry individual signed differences through resampling before taking
    # the minimum against all eleven direct competitors.
    gaps = groups[:, :1] - groups[:, 1:]
    draws = np.random.default_rng(831104).integers(12, size=(4096, 12))
    frequency = (draws[..., None] == np.arange(12)).sum(axis=1)
    weights = np.vstack((np.ones(12, np.int64), frequency))
    differences = weights @ gaps
    signed = np.column_stack(
        (
            differences[:, 0],
            differences[:, 1],
            differences[:, 3:].min(axis=1),
            differences[:, 2],
        )
    )
    ratio = signed / (weights @ sizes)[:, None]
    return ratio[0], np.percentile(ratio[1:], [2.5, 97.5], axis=0).T


def check(allow, actions, direct, target, top, kl, template, z):
    """Verify the permission, interference and joint-action metrics independently."""
    allow, actions, direct = map(np.asarray, (allow, actions, direct))
    target, top, kl, template = map(np.asarray, (target, top, kl, template))
    sizes = _validate(allow, actions, direct, target, top, kl, template)

    # Encode the enabled decision as the high bit. Code 2 is the only
    # successful pair. A direct reader gives the same answer in both orders.
    code = 2 * allow[:, :, 1].astype(np.int64) + allow[:, :, 0]
    histogram = np.bincount(code.ravel(), minlength=4)
    groups = np.zeros((12, 15), dtype=np.int64)
    both = 0
    for i, family in enumerate(template):
        orders = np.flatnonzero(code[i] == 2)
        both += int(len(orders) == 2)
        groups[family, :4] += (actions[i, orders] == target[i]).sum(axis=0)
        groups[family, 4:] += len(orders) * (direct[i] == target[i])
    enabled = histogram[2] + histogram[3]
    blocked = histogram[0] + histogram[2]
    counts = np.array([enabled, blocked, histogram[2], both], np.int64)
    changes = (top.reshape(-1, 2)[:, 0] != top.reshape(-1, 2)[:, 1]).sum(dtype=np.int64)
    mean_kl = kl.astype(np.float64).sum() / 256
    transfer = (
        min(enabled, blocked) >= 244
        and histogram[2] >= 231
        and changes <= 2
        and mean_kl <= 0.01
    )
    delta, interval = _contrasts(groups, sizes)
    criteria = (delta >= 0.02) & (interval[:, 0] > 0)
    result = {
        "counts": counts,
        "changes": np.asarray(changes),
        "meanKL": np.asarray(mean_kl),
        "transfer": np.asarray(transfer),
        "noRead": np.asarray(blocked == 256),
        "joint": groups.sum(axis=0),
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(criteria[0] and criteria[1]),
        "internal": np.asarray(np.all(criteria)),
    }
    for key, expected in result.items():
        actual = np.asarray(z[key])
        if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
            raise AssertionError(f"Incompatible shape or dtype for {key}")
        if actual.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, atol=1e-12, rtol=0, err_msg=key
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=key)
    return result

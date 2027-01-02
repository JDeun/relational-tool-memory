"""Independent crossed-family replay for the permission and action decisions."""

import numpy as np


def _array(values, shape, kinds):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in kinds or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {kinds} data of shape {shape}")
    return a


def _totals(success, noun, verb, seed):
    """Keep both languages and both presentation orders together in each cell."""
    noun = _array(noun, (128,), "iu")
    verb = _array(verb, (128,), "iu")
    if not np.isin([noun, verb], np.arange(8)).all():
        raise ValueError("Invalid noun or verb family")
    groups = np.zeros((8, 8), dtype=int)
    np.add.at(groups, (noun, verb), 1)
    if not (groups == 2).all():
        raise ValueError("Expected two requests at every noun and verb combination")

    cells = np.zeros((8, 8, success.shape[-1]), dtype=np.int64)
    np.add.at(cells, (noun, verb), success.sum(axis=1))
    draws = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    # Cartesian multiplicity equals the product of the two marginal counts.
    freq = np.eye(8, dtype=np.int64)[draws].sum(axis=2)
    multiplicity = freq[:, 0, :, None] * freq[:, 1, None, :]
    totals = multiplicity.reshape(4096, 64) @ cells.reshape(64, -1)
    return np.vstack((success.sum(axis=(0, 1)), totals))


def _gaps(counts, comparisons):
    gaps = (
        np.column_stack(
            [counts[:, 0] - counts[:, group].max(axis=1) for group in comparisons]
        )
        / 256
    )
    interval = np.percentile(gaps[1:], [2.5, 97.5], axis=0).T
    passes = (gaps[0] >= 0.02) & (interval[:, 0] > 0)
    return gaps[0], interval, passes


def _verify(z, rebuilt):
    for key, expected in rebuilt.items():
        value = np.asarray(z[key])
        expected = np.asarray(expected)
        if value.shape != expected.shape or value.dtype.kind != expected.dtype.kind:
            raise ValueError(f"Invalid score layout for {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12, err_msg=key)
        else:
            np.testing.assert_array_equal(value, expected, err_msg=key)
    return rebuilt


def check_gate(allow, noun, verb, top, kl, z):
    """Check the six permission methods for one model."""
    allow = _array(allow, (128, 2, 2, 6), "b")
    top = _array(top, (128, 2, 2), "iu")
    kl = _array(kl, (128, 2), "f")
    if (top < 0).any() or (kl < 0).any():
        raise ValueError("Negative token ID or divergence")
    permit = allow[:, :, 1]
    deny = ~allow[:, :, 0]
    pair = permit & deny
    totals = _totals(pair, noun, verb, 831404)
    counts = np.column_stack(
        (permit.sum((0, 1)), deny.sum((0, 1)), totals[0], pair.all(axis=1).sum(axis=0))
    )
    changes = np.count_nonzero(top[:, :, 0] != top[:, :, 1])
    mean = kl.mean(dtype=np.float64)
    delta, interval, passed = _gaps(totals, ([1], [2], [3, 4, 5]))
    transfer = (
        (counts[0, :3] >= [244, 244, 231]).all() and changes <= 2 and mean <= 0.01
    )
    return _verify(
        z,
        {
            "counts": counts,
            "changes": np.asarray(changes),
            "meanKL": mean,
            "transfer": np.asarray(transfer),
            "noRead": counts[0, 1] == 256,
            "delta": delta,
            "interval": interval,
            "improved": passed[:2].all(),
            "better": passed[2],
        },
    )


def check_action(allow, action, target, noun, verb, z):
    """Require both instructions and the permitted action to be correct."""
    allow = _array(allow, (128, 2, 2), "b")
    action = _array(action, (128, 2, 16), "b")
    target = _array(target, (128,), "iu")
    if not np.isin(target, (0, 1)).all():
        raise ValueError("Expected binary action targets")
    pair = allow[:, :, 1] & ~allow[:, :, 0]
    success = pair[:, :, None] & (action == target[:, None, None])
    totals = _totals(success, noun, verb, 832004)
    delta, interval, passed = _gaps(totals, ([1], [2], [3], list(range(4, 15)), [15]))
    return _verify(
        z,
        {
            "joint": totals[0],
            "delta": delta,
            "interval": interval,
            "improved": passed[:2].all(),
            "internal": passed.all(),
        },
    )

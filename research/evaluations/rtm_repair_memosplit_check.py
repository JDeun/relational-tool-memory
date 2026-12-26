"""R8220. Independent verification of similarity, confirmation and repair gains."""

import numpy as np
from rtm_repair_memodispute_check import _validate


def _gains(totals):
    # Compare with history removed, confirmation removed, wrong confirmation,
    # refit without history, external reader, disabled writer and best direct.
    fixed = totals[..., [6, 7, 33, 1, 2, 8]]
    direct = totals[..., 9:33].max(axis=-1, keepdims=True)
    return totals[..., :1] - np.concatenate((fixed, direct), axis=-1)


def _interval(perfect, group):
    rng = np.random.default_rng(821504)
    samples = rng.integers(8, size=(4096, 2, 8))
    samples[:, 1] += 8
    # Apply the same family multiplicities to all arms and both readers.
    weights = np.zeros((4096, 16), np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], samples.reshape(4096, 16)), 1)
    families = np.zeros((16, 2, 34), np.int64)
    np.add.at(families, group, perfect.transpose(1, 0, 2))
    totals = (weights @ families.reshape(16, -1)).reshape(4096, 2, 34)
    # Select the strongest direct method *after* each draw has been pooled.
    return np.quantile(_gains(totals) / 128, (0.025, 0.975), axis=0).transpose(1, 2, 0)


def check(actions, target, keep, group, restored, general, score):
    """Check held-out actions. General flags refer to disabled writing only."""
    _validate(actions, target, keep, group, restored, general)
    correct = (actions == target[None, :, :, None]) & keep[..., None]
    perfect = correct.sum(axis=2) == 7
    counts = perfect.sum(axis=1, dtype=np.int64)
    slot, no_check, nearest = perfect[..., 0], perfect[..., 7], perfect[..., 10]
    gains = _gains(counts)
    interval = _interval(perfect, group)
    passes = (gains >= [8, 8, 8, 2, 2, 2, 2]) & (interval[..., 0] > 0)
    improved = passes[:, :2].all(axis=1)
    repair = passes[:, 2] & restored & general
    internal = (
        improved
        & repair
        & passes[:, 3:].all(axis=1)
        & (counts[:, 0] > counts[:, 3])
        & (counts[:, 0] > counts[:, 4])
    )
    result = {
        "counts": counts,
        "rows": correct.sum(axis=(1, 2), dtype=np.int64),
        "rescued": np.count_nonzero(slot & ~no_check, axis=1),
        "lost": np.count_nonzero(no_check & ~slot, axis=1),
        "disagreed": np.count_nonzero(
            (actions[..., 0] != actions[..., 10]) & keep, axis=(1, 2)
        ),
        "fixedDirect": np.count_nonzero(slot & ~nearest, axis=1),
        "harmedDirect": np.count_nonzero(nearest & ~slot, axis=1),
        "delta": gains / 128,
        "interval": interval,
        "improved": improved,
        "repair": repair,
        "internal": internal,
    }
    for key, expected in result.items():
        observed = np.asarray(score[key])
        kinds = "iu" if expected.dtype.kind == "i" else expected.dtype.kind
        if observed.shape != expected.shape or observed.dtype.kind not in kinds:
            raise AssertionError(f"Unexpected shape or dtype for {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                observed, expected, atol=1e-12, rtol=0, err_msg=key
            )
        else:
            np.testing.assert_array_equal(observed, expected, err_msg=key)
    return result

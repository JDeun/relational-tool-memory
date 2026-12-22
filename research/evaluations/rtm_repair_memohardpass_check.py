"""R8265. Independent recount of seven-state decisions and paired intervals."""

import numpy as np


def _verify_inputs(actions, target, keep, group):
    if actions.shape != (2, 2, 128, 8, 28) or actions.dtype != np.bool_:
        raise ValueError("Expected 28 binary readers in four conditions")
    if (
        target.shape != (128, 8)
        or target.dtype.kind not in "iu"
        or (target > 1).any()
        or (target < 0).any()
    ):
        raise ValueError("Bad answer key")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype != np.bool_
        or np.any(np.count_nonzero(~keep, axis=-1) != 1)
    ):
        raise ValueError("Invalid diagnostic mask")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or any(np.count_nonzero(group == i) != 8 for i in range(16))
    ):
        raise ValueError("Invalid family membership")


def _advantages(counts):
    # The worst difference is the comparison with the strongest direct reader.
    difference = counts[..., :1] - counts[..., 1:]
    return np.concatenate(
        (difference[..., :3], difference[..., 3:].min(axis=-1, keepdims=True)), axis=-1
    )


def _recount(actions, target, keep, group, draws):
    actual = actions[keep]
    match = actual == target[keep, None]
    perfect = match.reshape(128, 7, 28).all(axis=1)
    counts = np.count_nonzero(perfect, axis=0)
    disagreed = np.count_nonzero(actual[:, 0] ^ actual[:, 3])
    family = np.stack(
        [perfect[group == i].sum(axis=0, dtype=np.int8) for i in range(16)]
    )
    replicated = family[draws].sum(axis=(1, 2), dtype=np.int64)
    interval = np.percentile(_advantages(replicated), [2.5, 97.5], axis=0).T / 128
    return {
        "counts": counts,
        "rows": np.count_nonzero(match, axis=0),
        "disagreed": disagreed,
        "delta": _advantages(counts) / 128,
        "interval": interval,
        "improved": counts[0] >= max(counts[1], counts[2]) + 2
        and min(interval[:2, 0]) > 0,
        "faithful": disagreed < 9 and counts[3] <= counts[0] + 1,
        "internal": counts[0] >= counts[3:].max() + 2 and min(interval[2:, 0]) > 0,
    }


def check(actions, target, keep, group, z):
    """Verify a frozen report against direct indexing of each history-model pair."""
    _verify_inputs(actions, target, keep, group)
    draws = np.random.default_rng(826304).integers(8, size=(4096, 2, 8))
    draws = draws + np.array([0, 8])[None, :, None]
    values = [
        [_recount(actions[s, m], target, keep[m], group, draws) for m in (0, 1)]
        for s in (0, 1)
    ]
    result = {}
    for key in values[0][0]:
        expected = np.asarray([[row[key] for row in condition] for condition in values])
        observed = np.asarray(z[key])
        if observed.shape != expected.shape or observed.dtype != expected.dtype:
            raise AssertionError(f"Unexpected shape or dtype for {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                observed, expected, atol=1e-12, rtol=0, err_msg=key
            )
        else:
            np.testing.assert_array_equal(observed, expected, err_msg=key)
        result[key] = expected
    return result

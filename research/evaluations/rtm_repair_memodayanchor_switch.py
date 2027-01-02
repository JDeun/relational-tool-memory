"""Descriptive decision changes when the internal gate is read out directly."""

import numpy as np


def _count(mask):
    return mask.reshape(3, 2, 3, -1).sum(axis=-1, dtype=np.int64)


def decompose(prediction, rows, target, candidates):
    """Count individual decisions and policy-reversal pairs per path, model and seed."""
    prediction, rows, target, candidates = map(
        np.asarray, (prediction, rows, target, candidates)
    )
    if (
        prediction.shape != (3, 2, 3, 13, 256, 32)
        or target.shape != (256, 32)
        or candidates.shape != (32, 2)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 7).any()
            for x in (prediction, target, candidates)
        )
        or (candidates[:, 0] == candidates[:, 1]).any()
    ):
        raise ValueError("Expected valid day predictions and two distinct candidates")
    if (
        rows.shape != (32, 2, 2, 2)
        or rows.dtype.kind not in "iu"
        or not np.array_equal(np.sort(rows.ravel()), np.arange(256))
    ):
        raise ValueError("Expected a complete family-language-destination-policy grid")
    a, b = candidates.T
    trust, ignore = rows[..., 0], rows[..., 1]
    if not (target[trust] == a).all() or not (target[ignore] == b).all():
        raise ValueError("Policy reversal does not match the displayed target days")

    internal, extract = prediction[..., 0, :, :], prediction[..., 4, :, :]
    if ((extract != a) & (extract != b)).any():
        raise ValueError("The extracted gate must return one of the two candidates")
    hit, ref = internal == target, extract == target
    outside = (internal != a) & (internal != b)
    result = {
        "fixed": _count(hit & ~ref),
        "harmed": _count(ref & ~hit),
        "outside": _count(outside),
        "disagreement": _count(internal != extract),
    }
    # A disagreement can also mean both failed with different wrong answers.
    np.testing.assert_array_equal(
        result["disagreement"],
        result["fixed"] + result["harmed"] + _count(outside & ~ref),
    )

    x, y = internal[..., trust, :], internal[..., ignore, :]
    other = outside[..., trust, :] | outside[..., ignore, :]
    masks = {
        "correctBoth": (x == a) & (y == b),
        "swappedBoth": (x == b) & (y == a),
        "alwaysTrust": (x == a) & (y == a),
        "alwaysIgnore": (x == b) & (y == b),
        "outsidePair": other,
    }
    if not (sum(masks.values()) == 1).all():
        raise AssertionError("Each policy pair must belong to exactly one class")
    result.update({k: _count(v) for k, v in masks.items()})

    # Top-1 rate minus both-correct rate is half the rate of one-hit pairs.
    # An outside pair may still have one hit on the other policy.
    single = (
        result["alwaysTrust"]
        + result["alwaysIgnore"]
        + _count(other & ((x == a) | (y == b)))
    )
    np.testing.assert_array_equal(_count(hit), 2 * result["correctBoth"] + single)
    left, right = ref[..., trust, :], ref[..., ignore, :]
    paired_gain = result["correctBoth"] - _count(left & right)
    net = result["fixed"] - result["harmed"]
    np.testing.assert_array_equal(net, _count(hit) - _count(ref))
    np.testing.assert_array_equal(net, 2 * paired_gain + single - _count(left ^ right))
    return result

"""R9123. Reconstruct paired decisions and policy-level intervals independently."""

import numpy as np


def _array(value, shape, kinds, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in kinds:
        raise ValueError(f"Unexpected {name} shape or type")
    return a


def _intervals(correct):
    """Weight paired differences by how often each bilingual policy was drawn."""
    counts = np.stack(
        [
            np.count_nonzero(correct[..., i : i + 2, :], axis=(2, 3, 4))
            for i in range(0, 64, 2)
        ],
        axis=-1,
    )
    draws = np.random.default_rng(912205).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in draws])
    ordered = np.sort((counts[:, :1] - counts) @ weights.T, axis=-1)
    # Linear interpolation at 1/40 and 39/40 of the last zero-based index.
    endpoints = []
    for numerator in (1, 39):
        i, r = divmod((len(weights) - 1) * numerator, 40)
        endpoints.append(((40 - r) * ordered[..., i] + r * ordered[..., i + 1]) / 40)
    return np.stack(endpoints, axis=-1)


def verify(policy, labels, results, general_ok):
    """Audit R9122 against the original tenant actions even during corruption."""
    shape = (3, 9, 2, 64, 4)
    scores = _array(policy["scores"], shape, "fiu", "scores")
    pred = _array(policy["pred"], shape, "biu", "predictions")
    signs = _array(policy["direction"], (3, 2, 64), "i", "directions")
    labels = _array(labels, (64, 4), "biu", "labels")
    general_ok = _array(general_ok, (), "b", "general preservation").item()
    if not np.isfinite(scores).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Scores must be finite and labels binary")
    if not np.isin(signs, (-1, 1)).all():
        raise ValueError("Every tenant direction must be a unit sign")
    equal = np.testing.assert_array_equal
    equal(signs[:, 0], -signs[:, 1])
    equal(signs[0], signs[2])
    answers = scores > 0
    equal(pred, answers)
    target = (signs[0, :, :, None] > 0) == labels
    correct = answers == target
    same = np.count_nonzero(answers[:, :, 0] == answers[:, :, 1], axis=(-2, -1))
    both = np.count_nonzero(correct.all(axis=2), axis=(-2, -1))
    # With opposite targets, an identical answer always earns exactly one hit.
    hits = 2 * both + same
    equal(hits, np.count_nonzero(correct, axis=(2, 3, 4)))
    for key, value in (("hits", hits), ("both", both), ("same", same)):
        equal(_array(results[key], (3, 9), "iu", key), value)
    ci = _intervals(correct)
    np.testing.assert_allclose(
        _array(results["ci"], (3, 9, 2), "f", "ci"), ci, atol=1e-10, rtol=0
    )
    restored = np.array_equal(scores[0], scores[2])
    margins = hits[0, 0] - hits[0]
    useful = (
        margins[7] >= -4
        and margins[1] >= 80
        and both[0, 0] >= 192
        and restored
        and general_ok
    )
    unique = np.all(margins[1:] >= 8) and np.all(ci[0, 1:, 0] > 0)
    for key, value in (("restored", restored), ("useful", useful), ("unique", unique)):
        equal(_array(results[key], (), "b", key), value)

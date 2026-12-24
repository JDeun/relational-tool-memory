"""Replay the previous graded writer on new prompts without using new labels."""

import numpy as np
from rtm_repair_memodayboost_audit import _double_shift
from rtm_repair_memodayclausegate_verify import cue
from rtm_repair_memodaymixgain_certificate import apply
from rtm_repair_memodaymixgain_verify import features, levels
from rtm_repair_memodaytailpair_audit import project
from rtm_repair_memodayweakwrite_verify import without_u
from rtm_repair_memodaywriter_audit import _reader, _tensor


def _probability(x, bank, reader, detector, params, i):
    """Recover the frozen detector with the independent text and affine readers."""
    if i not in (0, 1):
        raise ValueError("Unexpected backbone index")
    hint = np.empty((64, 4), np.int8)
    for row, edge in np.ndindex(hint.shape):
        pair = bank["reports"][row, bank["index"][row, edge]]
        hint[row, edge] = cue(bank["questions"][row], *pair)
    a, b = x.astype(float)
    margin = project(np.abs(a - b), detector, "plain")
    fields = features(x, reader, margin, hint.reshape(16, 16))
    # apply checks the complete parameter table. Only model i is used here.
    return apply(np.broadcast_to(fields, (2, 64, 4, 5)), params)[i]


def check(raw, bank, reader, detector, params, train, i):
    """Check the three signed strengths for all six R9599 routes."""
    width = raw["x"].shape[-1]
    shape = (64, 4, width)
    x, z = [_tensor(raw, k, (2, *shape)) for k in ("x", "z")]
    moved = _tensor(raw, "legacyMoved", (3, *shape))
    scores = _tensor(raw, "legacy", (6, 3, 16, 16))
    for k in "AB":
        _tensor(train, k, (3, width, 4))
    _tensor(train, "V", (3, 4, width))
    _reader(reader, "avgX", width)
    _reader(reader, "avgZ", width)
    _reader(detector, "plain", width)
    p = _tensor(raw, "prob", (16, 16), False)
    if p.dtype != np.float64 or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Expected FP64 probabilities")
    if raw["level"].shape != (16, 16) or raw["level"].dtype != np.int64:
        raise ValueError("Expected an int64 strength grid")
    expected = _probability(x, bank, reader, detector, params, i)
    np.testing.assert_allclose(p, expected, rtol=0, atol=1e-9)
    level = levels(expected)
    np.testing.assert_array_equal(raw["level"], level)
    np.testing.assert_array_equal(levels(p), level)

    center = z.mean(0)
    np.testing.assert_allclose(moved[1], center, rtol=0, atol=0.001)
    inactive = level.reshape(64, 4) == 0
    for row in moved:
        np.testing.assert_allclose(row[inactive], center[inactive], rtol=0, atol=0.001)

    # Without U the four direct scores are affine in signed strength.
    signed = np.array([-1, 0, 1])[:, None, None] * level
    ref = np.empty(scores.shape)
    ref[0] = project(moved.astype(float), reader, "avgZ")
    for k, values in enumerate(without_u(raw, train, reader), start=1):
        ref[k] = values[4] + signed * (values[8] - values[4])
    for k, name, pair in ((3, "avgX", x), (4, "avgZ", z)):
        left, right = project(pair.astype(float), reader, name)
        ref[k] = (left + right + signed * (left - right)) / 2
    shift = _double_shift(x, train, reader) * level.reshape(64, 4, 1) / 2
    ref[5] = project(z.mean(0, dtype=float) + shift, reader, "avgZ")
    np.testing.assert_allclose(scores, ref, atol=1e-4, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(scores > 0, ref > 0)
    return np.max(np.abs(scores - ref), axis=(1, 2, 3))

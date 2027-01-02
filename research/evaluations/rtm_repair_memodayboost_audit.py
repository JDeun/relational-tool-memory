"""Verify the learned writer inside and beyond the training trust interval."""

import numpy as np
from rtm_repair_memodaytailpair_audit import project
from rtm_repair_memodayweakwrite_verify import without_u
from rtm_repair_memodaywriter_audit import _tensor
from rtm_repair_memodaywriter_audit import check as check_writer


def _double_shift(x, training, heads):
    """Reconstruct the internal shift with the uncertainty term removed."""
    lang = np.arange(64) % 2
    mu = heads["avgX_loc"][lang, None]
    sd = heads["avgX_sd"][lang, None]
    a, b, v = (training[key][0].astype(float) for key in "ABV")
    left, right = x.astype(float)
    delta = left - right
    context = (left + right - 2 * mu) / (2 * sd)
    hidden = np.tanh((delta / (2 * sd)) @ a) * (1 + np.tanh((context @ b) / 2))
    full = delta + 2 * sd * (hidden @ v)
    return np.stack((-full, np.zeros_like(full), full))


def _extend(scores):
    """A no-U direct route is affine in signed trust."""
    return 2 * scores[[0, len(scores) // 2, -1]] - scores[len(scores) // 2]


def check(raw, training, heads):
    """Check ordinary routes, doubled shifts and eight doubled score surfaces."""
    ordinary = check_writer(raw, training, heads)
    shape = (3, *raw["x"].shape[1:])
    high = _tensor(raw, "high", (2, *shape))
    delta = _tensor(raw, "delta", shape)
    measured = _tensor(raw, "boost", (8, 3, 16, 16))
    np.testing.assert_array_equal(high[0, 1], raw["moved"][0, 4])
    np.testing.assert_allclose(
        high[1, 1], raw["moved"][1, 4], rtol=0, atol=0.001, equal_nan=False
    )
    expected_shift = _double_shift(raw["x"], training, heads)
    np.testing.assert_allclose(
        delta, expected_shift, atol=0.001, rtol=0, equal_nan=False
    )
    ref = np.empty(measured.shape)
    ref[:2] = project(high, heads, "avgZ")
    for route, key, name in ((5, "x", "avgX"), (6, "z", "avgZ")):
        first, second = project(raw[key].astype(float), heads, name)
        mid = (first + second) / 2
        ref[route] = _extend(np.stack((second, mid, first)))
    ref[2] = ref[6, 1]
    x, z = without_u(raw, training, heads)
    ref[3] = _extend(x)
    ref[4] = _extend(z)
    ref[7] = project(raw["z"].mean(0, dtype=float) + expected_shift, heads, "avgZ")
    np.testing.assert_allclose(measured, ref, atol=1e-4, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(measured > 0, ref > 0)
    errors = np.max(np.abs(measured - ref), axis=(1, 2, 3))
    return np.stack((ordinary, errors))

"""Check both signed endpoint grids using independent FP64 projections."""

import numpy as np
from rtm_repair_memodayboost_audit import _double_shift
from rtm_repair_memodaytailpair_audit import project
from rtm_repair_memodayweakwrite_verify import without_u
from rtm_repair_memodaywriter_audit import _reader, _tensor


def check(raw, training, heads):
    """Reconstruct both strengths without using any measured score as input."""
    width = raw["x"].shape[-1]
    shape = (64, 4, width)
    for key in "xz":
        _tensor(raw, key, (2, *shape))
    for key in "AB":
        _tensor(training, key, (3, width, 4))
    _tensor(training, "V", (3, 4, width))
    for name in ("avgX", "avgZ"):
        _reader(heads, name, width)

    # The uncertainty term is absent even for the doubled intervention.
    full = _double_shift(raw["x"], training, heads)
    direct = without_u(raw, training, heads)[:, ::4]
    center = raw["z"].mean(0)
    plain = []
    for key, name in (("x", "avgX"), ("z", "avgZ")):
        left, right = project(raw[key].astype(float), heads, name)
        plain.append(np.stack((right, (left + right) / 2, left)))
    linear = np.concatenate((direct, plain))
    errors = []
    for strength, state_key, shift_key, score_key in (
        (1, "moved", "change", "pred"),
        (2, "high", "delta", "boost"),
    ):
        moved = _tensor(raw, state_key, (2, 3, *shape))
        changed = _tensor(raw, shift_key, (3, *shape))
        measured = _tensor(raw, score_key, (8, 3, 16, 16))
        np.testing.assert_array_equal(moved[0, 1], center)
        np.testing.assert_array_equal(changed[1], 0)
        np.testing.assert_allclose(moved[1, 1], center, rtol=0, atol=0.001)
        shift = full * (strength / 2)
        np.testing.assert_allclose(changed, shift, rtol=0, atol=0.001, equal_nan=False)

        ref = np.empty(measured.shape)
        ref[:2] = project(moved.astype(float), heads, "avgZ")
        ref[2] = plain[1][1]
        ref[3:7] = linear[:, 1:2] + strength * (linear - linear[:, 1:2])
        ref[7] = project(raw["z"].mean(0, dtype=float) + shift, heads, "avgZ")
        np.testing.assert_allclose(measured, ref, rtol=0, atol=1e-4, equal_nan=False)
        np.testing.assert_array_equal(measured > 0, ref > 0)
        errors.append(np.max(np.abs(measured - ref), axis=(1, 2, 3)))
    return np.stack(errors)

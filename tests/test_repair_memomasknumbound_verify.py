"""Synthetic extremal cases and vectorized reference for R7917."""

import unittest

import numpy as np
import rtm_repair_memomasknumbound_verify as verifier


def _reference(v):
    diff = v[..., [0, 1]][..., None] - v[..., [[4, 5], [8, 9]]]
    positive = diff.max((2, 3, 4))
    negative = -diff.min((2, 3, 4))
    per_mode = np.stack((positive, negative), axis=2).clip(min=0)
    best = np.concatenate((per_mode, per_mode.max(3, keepdims=True)), axis=3)
    families = best.reshape(2, 16, 4, 2, 3, 2).any((2, 3)).sum(1)
    floor = np.minimum(1.0, np.exp2(1.0 - families))
    ceiling = best.mean((1, 2)) / 2
    y = {
        "best": best,
        "families": families,
        "floor": floor,
        "ceiling": ceiling,
        "excluded": (floor > 0.05) | (ceiling < 0.02),
    }
    return {"vote": v}, {"gap": diff}, y


class TestMaskNumBound(unittest.TestCase):
    def test_extrema(self):
        v = np.random.default_rng(7917).integers(
            -1, 2, (2, 64, 2, 2, 2, 19), dtype=np.int8
        )
        y = verifier.verify(*_reference(v))
        self.assertTrue((y["ceiling"][:, 2] >= y["ceiling"][:, 0]).all())
        self.assertTrue((y["ceiling"][:, 2] >= y["ceiling"][:, 1]).all())
        self.assertTrue((y["floor"] >= 2**-15).all())

    def test_active_families_and_half_units(self):
        v = np.ones((2, 64, 2, 2, 2, 19), np.int8)
        # Five families clear the gain criterion but cannot clear the
        # two-sided significance threshold. A sixth exists only in full.
        v[0, :20:4, 1, 0, 1, 4] = -1
        v[0, 20, 0, 1, 0, 8] = -1
        v[1, :24:4, 0, 0, 1, 5] = 0
        y = verifier.verify(*_reference(v))
        np.testing.assert_array_equal(y["families"][0, :, 0], [5, 1, 6])
        np.testing.assert_allclose(y["floor"][0, :, 0], [1 / 16, 1, 1 / 32])
        np.testing.assert_array_equal(y["excluded"][0, :, 0], [True, True, False])
        np.testing.assert_allclose(y["ceiling"][1, :, 1], [6 / 256, 0, 6 / 256])
        np.testing.assert_array_equal(y["best"][1, 0, :, 0, 1], [1, 0])
        np.testing.assert_array_equal(y["floor"][1, :, 0], 1)
        np.testing.assert_array_equal(y["excluded"][1, :, 0], True)

    def test_same_input_and_mode(self):
        # Each pair is identical even though the two modes disagree.
        v = np.ones((2, 64, 2, 2, 2, 19), np.int8)
        v[..., 1] = -1
        v[..., 8:10] = -1
        v[:, :, 1] *= -1
        y = verifier.verify(*_reference(v))
        np.testing.assert_array_equal(y["ceiling"], 0)
        np.testing.assert_array_equal(y["families"], 0)
        np.testing.assert_array_equal(y["floor"], 1)

    def test_corruption(self):
        z, x, y = _reference(np.zeros((2, 64, 2, 2, 2, 19), np.int8))
        with self.assertRaisesRegex(AssertionError, "gap"):
            verifier.verify(z, {"gap": x["gap"] + 1}, y)
        with self.assertRaisesRegex(AssertionError, "excluded"):
            verifier.verify(z, x, {**y, "excluded": ~y["excluded"]})

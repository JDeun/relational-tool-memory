"""Synthetic scope checks for topic swaps and same-history projections."""

import unittest

import numpy as np
from rtm_repair_scope_reference import shifts
from rtm_repair_scope_run import geometry


class TestScopeGeometry(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(91)
        self.a = {"family": np.repeat(np.arange(12), 8), "train": np.tile([0, 1], 24)}
        self.v = {"middle": rng.normal(size=(528, 14)).astype(np.float32)}

    def test_reference_and_limits(self):
        out = geometry(self.a, self.v)
        x = self.v["middle"]
        expected = shifts(
            x[:384].reshape(96, 2, 2, -1),
            x[384:480].reshape(12, 2, 2, 2, -1),
            self.a["family"],
            self.a["train"],
        )
        np.testing.assert_allclose(
            out["shift"], np.stack(expected), rtol=1e-6, atol=1e-6
        )
        self.assertLessEqual(out["ratios"].max(), 0.100001)
        np.testing.assert_array_equal(out["ranks"], np.full((12, 2), 3))

    def test_training_label_not_reused_in_own_crossfit(self):
        baseline = geometry(self.a, self.v)
        self.a["train"][:8] ^= 1
        altered = geometry(self.a, self.v)
        np.testing.assert_array_equal(baseline["dot"][:8], altered["dot"][:8])
        self.assertFalse(np.allclose(baseline["dot"][8:], altered["dot"][8:]))

    def test_identical_questions_zero_write(self):
        x = self.v["middle"][:384].reshape(96, 2, 2, -1)
        x[:, 1] = x[:, 0]
        out = geometry(self.a, self.v)
        self.assertFalse(out["shift"].any())
        self.assertFalse(out["dot"].any())

    def test_modify_one_family_memory(self):
        before = geometry(self.a, self.v)
        x = self.v["middle"][384:480].reshape(12, 2, 2, 2, -1)
        x[6] = 0
        after = geometry(self.a, self.v)
        np.testing.assert_array_equal(before["shift"][:, 8:], after["shift"][:, 8:])
        np.testing.assert_array_equal(before["shift"][1], after["shift"][1])
        self.assertFalse(np.allclose(before["shift"][0, :8], after["shift"][0, :8]))

    def test_reject_held_in_training(self):
        self.a["family"][0] = 6
        with self.assertRaises(ValueError):
            geometry(self.a, self.v)

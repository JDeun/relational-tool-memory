import unittest

import numpy as np
from rtm_regex_attribution import MASKS, effects, switch_effects


class AttributionTest(unittest.TestCase):
    def test_additive(self):
        known = np.arange(-6.0, 6.0).reshape(2, 3, 2)
        loss = 42.0 - MASKS @ known
        np.testing.assert_allclose(effects(loss), known, atol=1e-12, rtol=0)

    def test_interaction(self):
        loss = (
            10.0 - (MASKS[:, 0] & MASKS[:, 1]).astype(float) * 4 - 6 * MASKS.all(axis=1)
        )
        np.testing.assert_allclose(
            effects(loss[:, None])[:, 0], [4.0, 4.0, 2.0], atol=1e-12, rtol=0
        )
        with self.assertRaises(ValueError):
            effects(loss[:7, None])

    def test_partition(self):
        before = np.zeros((3, 5), int)
        after = before.copy()
        after[0, :] = 1
        after[1, 3] = 1
        flags, part = switch_effects(before, after, np.array([2.0, -1.0, 0.0]))
        np.testing.assert_array_equal(flags, [[1, 0, 0], [0, 1, 0]])
        np.testing.assert_array_equal(part, [[2.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        with self.assertRaises(ArithmeticError):
            switch_effects(before, after, np.ones(3))

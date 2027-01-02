import unittest

import numpy as np
import rtm_repair_aliasdrift_score as s


class BoundaryTests(unittest.TestCase):
    def test_fixed(self):
        plan = np.zeros((64, 1), bool)
        to = np.zeros((1, 3), int)
        base = s.boundaries(plan, to, 0)
        np.testing.assert_allclose(base[..., 0], 0.18)
        np.testing.assert_allclose(base[0, :, 1], np.linspace(0.25, 0.018, 65))
        np.testing.assert_allclose(base[1], base[0, ::-1])
        np.testing.assert_allclose(s.boundaries(~plan, to, 0)[:, :, 0], 1.0)

    def test_reset(self):
        to = np.ones((2, 3), int)
        plan = np.tile([True, False], (64, 1))
        out = s.boundaries(plan, to, 0, period=16)
        np.testing.assert_allclose(out[:, :, 0], 0.18 + 0.82 / 16)
        with self.assertRaises(ValueError):
            s.boundaries(plan, to + 2, 0)
        with self.assertRaises(ValueError):
            s.boundaries(plan[:-1], to, 0)

import unittest

import numpy as np
import rtm_carry_online_budget_group_shift as study


class ShiftTest(unittest.TestCase):
    def test_resolution(self):
        rng = np.random.default_rng(2)
        x = rng.random((4, 2, 576))
        a, b = rng.random((2, 288))
        flat = x.reshape(4, 2, 288, 2).sum(-1)
        out = study.effects(x, np.repeat(a, 2), np.repeat(b, 2))
        np.testing.assert_allclose(out, study.effects(flat, a, b), rtol=0, atol=1e-12)
        np.testing.assert_allclose(-out, study.effects(flat, b, a), rtol=0, atol=1e-12)
        flat[:] = 0
        flat[:, 1, 3] = 0.5
        np.testing.assert_array_equal(
            study.effects(flat, a * 0, b * 0 + 1), np.tile([0, 0, 0, 1], (4, 1))
        )
        with self.assertRaises(ValueError):
            study.effects(x, a, b)

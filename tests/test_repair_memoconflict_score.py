import unittest

import numpy as np
import rtm_repair_memoconflict_score as s
from test_repair_memoconflict_policy import sample


class PairTest(unittest.TestCase):
    def test_copy(self):
        d, x = sample()
        y = s.evaluate(s.p.policy(d, x, d["runs"][:, 0]))["expected"]
        self.assertTrue(((0 <= y) & (y <= 1)).all())
        np.testing.assert_allclose(
            y[:, 2, :, :5], 0.5 * (y[:, 1, :, :5] + y[:, 1, :, 5:6])
        )
        np.testing.assert_allclose(y[..., 1], 0.5 * (y[..., 0] + y[..., 2]))

    def test_ideal(self):
        d, x = sample()
        z = s.p.policy(d, x, d["runs"][:, 0])
        z["votes"][...] = np.array([1, -1])[:, None, None]
        z["pick"][:] = 0.5
        a = s.evaluate(z)
        np.testing.assert_allclose(a["expected"][0, 0, :, 0], 1 - s.p.RATES[:, 0] * 0.5)
        self.assertFalse(a["valid"].any())

    def test_invalid(self):
        d, x = sample()
        z = s.p.policy(d, x, d["runs"][:, 0])
        z["pick"][..., 2] = -1
        with self.assertRaises(ValueError):
            s.evaluate(z)

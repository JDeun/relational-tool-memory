import unittest

import numpy as np
import rtm_repair_memovalue_score as s
from test_repair_memovalue_policy import panel


class ValueTest(unittest.TestCase):
    def test_no_call(self):
        z = panel()
        for k in ("first", "last", "joint"):
            z[k].fill(1)
        z["repeat"].fill(False)
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["selective"], 0.5)
        np.testing.assert_array_equal(y["perCall"], 0)
        np.testing.assert_array_equal(y["chosen"], 0)
        self.assertTrue(y["flatTie"].all())
        self.assertFalse(y["inRange"].any())

    def test_reliability(self):
        z = panel()
        z["first"][:] = np.array([1, -1])[:, None]
        z["joint"][:] = z["first"]
        z["last"][:] = 0
        z["repeat"].fill(True)
        z["past"].fill(1)
        y = s.evaluate(z)
        np.testing.assert_allclose(y["selective"][0, 0, 0], [1, 0.9, (0.9 + 0.81) / 2])
        np.testing.assert_allclose(y["root"], 0.19)
        np.testing.assert_allclose(y["slope"], -1)
        np.testing.assert_allclose(y["perCall"], 0.09)
        self.assertTrue(y["passed"].all())

    def test_opposite(self):
        z = panel()
        z["first"][:] = np.array([1, -1])[:, None]
        z["first"][1] *= -1
        z["joint"][:] = 0
        z["last"][:] = 0
        z["repeat"].fill(True)
        z["past"].fill(0.5)
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["chosen"][0], 0)
        np.testing.assert_array_equal(y["chosen"][1], 1)
        np.testing.assert_allclose(y["target"][1], 0.19)
        self.assertFalse(y["inRange"].any())

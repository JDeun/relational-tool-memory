import unittest

import numpy as np
import rtm_repair_memoskip_score as s
from test_repair_memoskip_policy import example


class BudgetTest(unittest.TestCase):
    def test_never(self):
        z = s.p.actions(example())
        z["repeat"][:] = False
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["counts"], 0)
        for k in (2, 3, 5):
            np.testing.assert_array_equal(y["means"][..., 0], y["means"][..., k])

    def test_forced(self):
        z = s.p.actions(example())
        z["repeat"][:] = True
        z["past"][:] = 1
        z["joint"][:] = np.array([1, -1])[:, None]
        y = s.evaluate(z)
        np.testing.assert_allclose(y["expected"][:, :, 0, :, 0], 1)
        np.testing.assert_allclose(y["expected"][:, :, 1, :, 0], 0.9)
        np.testing.assert_array_equal(y["counts"], 1)
        self.assertFalse(y["valid"].any())
        self.assertFalse(y["passed"].any())

    def test_language(self):
        z = s.p.actions(example())
        z["repeat"][:, :, :, :4] = False
        z["repeat"][:, :, :, 4:] = True
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["counts"][..., 0], 0)
        np.testing.assert_array_equal(y["counts"][..., 1], 1)
        np.testing.assert_allclose(y["expected"][..., 0], y["expected"][..., 2])

import unittest

import numpy as np
import rtm_repair_memoabstain_score as s
from test_repair_memoabstain_policy import example


class ChoiceTest(unittest.TestCase):
    def test_inactive(self):
        old, x = example()
        old["requested"][:] = 0
        y = s.evaluate(s.p.policy(old, x))
        np.testing.assert_array_equal(y["counts"], 0)
        np.testing.assert_array_equal(y["accuracy"][..., [0, 1, 3]], 0.75)
        self.assertFalse(y["valid"].any())

    def test_matched(self):
        z = s.p.policy(*example())
        z["use"] = z["follow"]
        z["prob"] = z["use"].astype(float)
        y = s.evaluate(z)
        np.testing.assert_allclose(y["accuracy"][..., 0], y["accuracy"][..., 3])
        np.testing.assert_allclose(
            y["pointsOverCopy"].sum(1), 1024 * (y["accuracy"][..., 0] - 0.75)
        )
        z["prob"][:] = 0
        with self.assertRaises(ValueError):
            s.evaluate(z)

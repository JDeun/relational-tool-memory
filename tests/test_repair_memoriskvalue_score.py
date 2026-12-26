import unittest

import numpy as np
import rtm_repair_memoriskvalue_score as s
from test_repair_memoriskvalue_policy import example


class Reweighted(unittest.TestCase):
    def test_uniform_reliability(self):
        d = example()
        a = s.p.policy(d, d, d)
        y = s.evaluate(a, d)
        np.testing.assert_allclose(y["overall"][..., 0], 0.875)
        np.testing.assert_allclose(y["overall"][0, 4, ..., 4], 0.975)
        np.testing.assert_allclose(y["overall"][1, 4, ..., 4], 0.775)
        self.assertFalse(y["keep"].any())
        np.testing.assert_array_equal(y["adjusted"][:, 1], 1)

    def test_unusable(self):
        d = example()
        d["vote"][:] = 1
        a = s.p.policy(d, d, d)
        y = s.evaluate(a, d)
        np.testing.assert_array_equal(y["overall"], 0.5)
        a["orders"][0, 0, 0, 0, 1, 2] = 2
        with self.assertRaises(ValueError):
            s.evaluate(a, d)

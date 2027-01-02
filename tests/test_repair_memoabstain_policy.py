import unittest

import numpy as np
import rtm_repair_memoabstain_policy as p
import rtm_repair_memobranch_policy as b
from test_repair_memobranch_policy import fake


def example():
    d, r = fake()
    old = {"requested": np.tile([0.5, -0.5], (2, 32, 2, 1))}
    return old, b.policy(d, r)


class CalibrationTest(unittest.TestCase):
    def test_fit(self):
        t = np.tile([0.5, -0.5], (32, 1))
        self.assertEqual(p.fit(-t), 0)
        k = p.fit(t)
        self.assertAlmostEqual(k, 32 / (1 + np.exp(k * 0.5)))
        with self.assertRaises(ValueError):
            p.fit(t[:20])

    def test_hidden(self):
        old, x = example()
        a = p.policy(old, x)
        x["paths"] *= -1
        x["questions"][..., 0] *= -1
        z = p.policy(old, x)
        np.testing.assert_array_equal(a["use"], z["use"])
        np.testing.assert_allclose(z["prob"].sum(3), 1)
        self.assertTrue((~a["use"] | a["follow"]).all())

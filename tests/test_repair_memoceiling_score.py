import unittest

import numpy as np
import rtm_repair_memoceiling_score as s


class TestValue(unittest.TestCase):
    def setUp(self):
        w = s.p.recent.histories()[1][:2]
        self.z = s.p.policy(w)

    def test_uniform(self):
        a, m, c = s.cases(self.z)
        np.testing.assert_allclose(m[..., 3, 0], 0.8125)
        np.testing.assert_allclose(m[..., 3], 0.0)
        np.testing.assert_allclose(c, 1.25)
        np.testing.assert_allclose(a[..., 3], 0.25)

    def test_independent(self):
        x = np.zeros((2, 64, 8, 4, 17), np.int8)
        x[..., 0] = np.array(
            [
                [1 - 2 * (a ^ b ^ l ^ r) for a, b in np.ndindex(2, 2)]
                for _, l, r in np.ndindex(2, 2, 2)
            ]
        )
        y = s.evaluate({"vote": x}, self.z)
        np.testing.assert_allclose(y["response"][..., 0, 0], y["total"])
        np.testing.assert_allclose(y["response"][..., 1:], 0.5)
        np.testing.assert_allclose(y["total"][2, 0], y["total"][2, 1])

    def test_unknown_action(self):
        self.z["action"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            s.cases(self.z)

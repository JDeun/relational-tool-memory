import unittest

import numpy as np
import rtm_repair_memoforget_policy as p


class TestPolicy(unittest.TestCase):
    def test_predict_before_observing(self):
        z = p.policy(np.eye(3)[::-1])
        rates = z["followRate"]
        np.testing.assert_array_equal(rates[1, :65, :5], rates[0, :65, :5])
        np.testing.assert_array_equal(rates[2, :97, :5], rates[1, :97, :5])
        np.testing.assert_array_equal(rates[1, 64:68, 0], [1, 1, 0.5, 0])
        np.testing.assert_array_equal(rates[1, 64:66, 3], [1, 0])
        self.assertTrue((rates[1, :, 1] >= 0.5).all())
        np.testing.assert_array_equal(rates[1, 71:74, 2], [1, 0.5, 0])
        np.testing.assert_array_equal(rates[1, 63:65, 5], [1, 0])

    def test_no_feedback(self):
        z = p.policy(np.tile([0.0, 1.0, 0.0], (3, 1)))
        np.testing.assert_array_equal(z["followRate"][..., :5], 0.5)

    def test_expiring(self):
        r = p.rates(np.eye(3)[[2] + [1] * 17])
        np.testing.assert_array_equal(r[17], [1.0, 1.0, 0.5, 1.0])

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            p.policy(-np.eye(3))

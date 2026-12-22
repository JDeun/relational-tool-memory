import unittest

import numpy as np
import rtm_repair_memopartial_score as s
from test_repair_memotransfer_policy import example


class TestFeedback(unittest.TestCase):
    def test_boundary(self):
        z = s.p.policy(example())
        residual, cost, skip = s.outcomes(z)
        np.testing.assert_allclose(cost, 3.0)
        np.testing.assert_allclose(skip[:, 0], (0.57 / 0.61) ** 2)
        np.testing.assert_allclose(skip[:, 1], 0.57 / 0.61)
        np.testing.assert_allclose(residual[..., 0, 3], 0.39**2 * 0.04**2)
        np.testing.assert_allclose(residual[..., 2, 0], 0.86835)

    def test_reject(self):
        z = s.p.policy(example())
        z["first"][0, 0] = 2
        with self.assertRaises(ValueError):
            s.outcomes(z)
        with self.assertRaises(ValueError):
            s.one_case(z, 5, 0, np.array([0.5]))

    def test_both_wrong(self):
        x = np.zeros((2, 64, 8, 4, 20), np.int8)
        x[..., 0] = np.array(
            [
                [1 - 2 * (a ^ b ^ l ^ r) for a, b in np.ndindex(2, 2)]
                for _, l, r in np.ndindex(2, 2, 2)
            ]
        )
        y = s.evaluate({"vote": x}, s.p.policy(example()))
        np.testing.assert_allclose(y["response"][..., 0, 0], y["parity"])
        np.testing.assert_allclose(y["learning"][0, :, 0], y["learning"][0, :, 1])
        np.testing.assert_allclose(y["response"][..., 1:], 0.5)

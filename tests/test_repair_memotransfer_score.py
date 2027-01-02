import unittest

import numpy as np
import rtm_repair_memotransfer_score as s
from test_repair_memotransfer_policy import example


class TestParity(unittest.TestCase):
    def test_independent(self):
        m, c, b = s.outcomes(s.p.decisions(example()))
        np.testing.assert_allclose(b[:, 1], 0.5)
        np.testing.assert_allclose(m[..., 1], m[..., 2])
        np.testing.assert_allclose(b[:, :, 2] + b[:, :, 3], 1)
        np.testing.assert_allclose(c, 3.0)
        np.testing.assert_array_equal(m[..., 3], 0.0)

    def test_wrong_side(self):
        z = s.p.decisions(example())
        z["checkLeft"][0, 1] = 1.0
        with self.assertRaises(ValueError):
            s.outcomes(z)

    def test_perfect(self):
        x = np.zeros((2, 64, 8, 4, 18), np.int8)
        x[..., 0] = np.array(
            [
                [1 - 2 * (a ^ b ^ l ^ r) for a, b in np.ndindex(2, 2)]
                for _, l, r in np.ndindex(2, 2, 2)
            ]
        )
        z = s.evaluate({"vote": x}, s.p.decisions(example()))
        np.testing.assert_allclose(z["response"][..., 0, 0], z["restore"])
        np.testing.assert_allclose(z["response"][..., 1:], 0.5)

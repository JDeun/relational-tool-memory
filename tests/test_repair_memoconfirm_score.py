import unittest

import numpy as np
import rtm_repair_memoconfirm_score as s


class TestOutcome(unittest.TestCase):
    def test_symmetry(self):
        z = s.p.decisions()
        weights, *_ = s.one_tool(z)
        np.testing.assert_allclose(weights.sum(-1), 1.0)
        m, c = s.outcomes(z)
        np.testing.assert_allclose(c, 3.0)
        np.testing.assert_allclose(m[..., 1], m[..., 2])
        np.testing.assert_array_equal(m[..., 3], 0.0)
        np.testing.assert_allclose(m[:, 3], m[:, 5])
        np.testing.assert_allclose(m[0, 0] + m[-1, 0], 2 * m[3, 0])

    def test_response(self):
        x = np.zeros((2, 64, 8, 4, 18), np.int8)
        x[..., 0] = np.array(
            [
                [1 - 2 * (a ^ b ^ l ^ r) for a, b in np.ndindex(2, 2)]
                for _, l, r in np.ndindex(2, 2, 2)
            ]
        )
        r = s.evaluate({"vote": x}, s.p.decisions())
        np.testing.assert_allclose(r["response"][..., 0, 0], r["restore"])
        np.testing.assert_allclose(r["response"][..., 1:], 0.5)

    def test_mutate(self):
        z = s.p.decisions()
        z["checkLeft"][0, 1, 0, 1] = 1.0
        with self.assertRaises(AssertionError):
            s.outcomes(z)

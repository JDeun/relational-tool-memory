import unittest

import numpy as np
import rtm_repair_memodrift_score as s


class TestOpportunities(unittest.TestCase):
    def test_states(self):
        v = np.zeros((2, 4, 1024, 20), np.int8)
        v[..., 0] = s.target()
        truth = np.array([[[[0, 1], [1, 0]], [[1, 1], [0, 1]]]], np.int8)
        pick = truth[..., None, :] ^ s.p.BITS
        y = s.decode(v, truth, pick)
        np.testing.assert_array_equal(y[0, :, 0, 0], [1, 0, 0, 1])
        np.testing.assert_array_equal(y[..., 1:], 0.5)

    def test_interval(self):
        np.testing.assert_allclose(s.interval(np.array([[1.0, 1.0], [0.0, 0.0]])), 0.5)
        np.testing.assert_allclose(
            s.interval(np.array([[1.0, -1.0]])), [-1.96, 0.0, 1.96]
        )

    def test_visibility(self):
        truth = np.zeros((5, 512, 64, 2), np.int8)
        z = {
            "truth": truth,
            "pick": np.zeros((5, 512, 64, 5, 2), np.int8),
            "seen": truth[..., 0].copy(),
            "posterior": np.full((5, 512, 64, 2, 3), 1 / 3),
            "prob": np.zeros((5, 512, 64, 5)),
        }
        x = {"vote": np.zeros((2, 4, 1024, 20), np.int8)}
        z["pick"][:, :, ::2, 2, 1] = 1
        z["pick"][:, :, 1::2, 2, 0] = 1
        y = s.evaluate(x, z)
        np.testing.assert_array_equal(y["ci"], 1)
        np.testing.assert_array_equal(y["response"], 0.5)
        self.assertFalse(y["passed"])
        z["pick"][0, 0, 0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            s.evaluate(x, z)

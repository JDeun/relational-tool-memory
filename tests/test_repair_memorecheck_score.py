import unittest

import numpy as np
import rtm_repair_memorecheck_score as s


class Exact(unittest.TestCase):
    def test_tied(self):
        w = s.weights(np.array([[1, 2, 1, 2], [2, 2, 2, 2]]))
        np.testing.assert_array_equal(w[0, :, 0], [0.5, 0, 0.5, 0])
        np.testing.assert_array_equal(w[0, :, 2], [0, 0.5, 0, 0.5])
        self.assertTrue((w[1] == 0.25).all())

    def test_old_reader(self):
        # A toy readout trusts the first receipt completely. A reliable probe separates mistakes.
        z = {
            "read": np.zeros((2, 32, 2, 2, 2, 3), np.int8),
            "ignore": np.zeros((2, 32, 2, 2, 3), np.int8),
            "env": np.array([[0.2, 0.0], [0.2, 0.2]]),
            "sim": np.tile(np.eye(2), (32, 1, 1)),
            "groups": np.arange(32).reshape(4, 8).T,
            "bars": np.array([0.05, 0.01, 0.01]),
            "passed": np.ones(2, bool),
        }
        for k in range(2):
            z["read"][:, :, :, k] = 1 - 2 * k
            z["ignore"][:, :, :, k] = 1 - 2 * k
        y = s.evaluate(z)
        h = 1 - 0.8**4
        np.testing.assert_allclose(y["hit"][0, :, 0], h)
        np.testing.assert_allclose(y["hit"][:, :, 1], 0.2)
        np.testing.assert_allclose(y["rate"][0, :, :, :, 0], 0.8 + h / 4)
        np.testing.assert_allclose(y["rate"][:, :, :, :, 1], 0.85)
        np.testing.assert_allclose(y["rate"][:, :, :, :, 3], 0.8)
        np.testing.assert_allclose(y["half"][:, :, :, :, 1], 0.825)
        np.testing.assert_allclose(y["rate"][0, :, :, :, 4], 1)
        self.assertTrue(y["valid"].all())

    def test_gate(self):
        h = np.array([[[0.3, 0.2, 0.1]]])
        r = np.full((9, 8, 2, 3, 5), 0.5)
        r[:, :, :, 0, 0] = 0.52
        r[0, :, 1, 0, 0] = 0.48
        np.testing.assert_array_equal(
            s.judge(h, r, [0.05, 0.01, 0.01], np.ones(2, bool)), [True, False]
        )

import unittest

import numpy as np
import rtm_repair_memoinfluence_score as m


class Intervention(unittest.TestCase):
    def test_symmetry(self):
        t = np.array([[2, 1, 2, 0], [1, 1, 1, 1]])[..., None, None, None]
        w = m.allocate(t, np.array([[3, 4, 2, 5], [0, 0, 0, 0]]))
        np.testing.assert_allclose(w.sum(1), 1)
        np.testing.assert_array_equal(w[0, :, 0, 0, 0, 0], [0.5, 0, 0.5, 0])
        np.testing.assert_array_equal(w[0, :, 0, 0, 0, 2], [0, 0, 1, 0])
        np.testing.assert_array_equal(w[0, :, 0, 0, 0, 3], [0, 0, 0, 1])
        self.assertTrue((w[1] == 0.25).all())

    def test_perfect_probe(self):
        # If the old-only reader disagrees with a perfect new probe, correcting helps.
        z = {
            "env": np.array([[0.2, 0]]),
            "sim": np.ones((32, 2, 2)),
            "groups": np.arange(32).reshape(4, 8).T,
            "read": np.ones((2, 32, 2, 2, 2, 2), np.int8),
            "ignore": np.ones((2, 32, 2, 2, 2), np.int8),
            "passed": np.ones(2, bool),
            "bars": np.array([0.01] * 3),
        }
        z["read"][:, :, :, 1] = -1
        z["ignore"][:, :, :, 1] = -1
        y = m.evaluate(z)
        np.testing.assert_allclose(y["rate"][..., 0], 0.8 + (1 - 0.8**4) / 4)
        np.testing.assert_allclose(y["rate"][..., 1:3], 0.85)
        np.testing.assert_allclose(y["rate"][..., 4], 0.8)
        np.testing.assert_allclose(y["rate"][..., 5], 1.0)
        np.testing.assert_allclose(y["hit"][..., 0], 1 - 0.8**4)
        self.assertTrue(y["valid"].all())

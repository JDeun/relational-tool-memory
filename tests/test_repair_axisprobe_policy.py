import unittest

import numpy as np
import rtm_repair_axisprobe_policy as p


class Trust(unittest.TestCase):
    def test_groups(self):
        x = np.ones((64, 2))
        x[0] = [-1, 1]
        x[1] = [0, 1]
        pooled = np.ones((4, 64))
        pooled[1] *= -1
        g = p.agreement(x, pooled)
        self.assertFalse(g[:, 1].any())
        np.testing.assert_array_equal(g[:, 0], [False, False, True, False])
        np.testing.assert_array_equal(g[:, 2], [True, True, False, False])

    def test_held_out_slope(self):
        index = np.array(list(np.ndindex(8, 2, 2, 2)))
        a = np.ones((2, 64, 2, 2))
        a[1, :, 0, 0] += 2
        x = {"calibrationLogits": a, "calibrationScore": np.ones((2, 64, 3))}
        np.testing.assert_allclose(p.slopes(x, index), 2)
        a[1, :8, 0, 0] = 123
        y = p.slopes(x, index)
        self.assertEqual(y[0], 2)
        self.assertNotEqual(y[1], 2)

    def test_pair_identity(self):
        rng = np.random.default_rng(7075)
        x = rng.normal(size=(64, 3, 8))
        d = p.individual(
            {"historyParts": x, "parts": x},
            np.array(list(np.ndindex(8, 2, 2, 2)))[:, :2],
        )
        np.testing.assert_allclose(
            d[np.arange(64), np.arange(64) % 2], 1 - 2 * ((np.arange(64) // 2) % 2)
        )

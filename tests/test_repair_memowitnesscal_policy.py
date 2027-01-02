import unittest

import numpy as np
import rtm_repair_memowitnesscal_policy as p


class Calibration(unittest.TestCase):
    def test_counterbalance(self):
        w = np.zeros((7, 2, 2, 2, 2), int)
        for h, b in np.ndindex(2, 2):
            w[:, 0, h, b, :] = 1 if h != b else -1
        np.testing.assert_array_equal(p.calibrate(w), [[28, 28], [0, 28]])
        w[:, 1] = 1
        np.testing.assert_array_equal(p.calibrate(w), [[28, 28], [0, 28]])

    def test_neutral_prior(self):
        a = p.policy(np.zeros((2, 2)))
        np.testing.assert_array_equal(a[..., 0], a[..., 1])
        np.testing.assert_array_equal(a[0, 1, 0, 0, 2], [0, 0, 1, 1, 0])
        np.testing.assert_array_equal(a[0, 1, 0, 1, 0], [1, 1, 1, 0, 0])

    def test_other_drift(self):
        a = p.policy(np.array([[20, 20], [0, 20]]))
        self.assertEqual(a[3, 0, 3, 0, 2, 0], 1)
        self.assertEqual(a[3, 12, 3, 0, 2, 0], 0)
        self.assertEqual(a[3, 12, 3, 0, 0, 0], 1)
        with self.assertRaises(ValueError):
            p.policy(np.array([[2, 1], [1, 2]]))

    def test_nine_paths(self):
        d = {
            "profiles": np.zeros((3, 2)),
            "coef": np.zeros(171),
            "testKey": np.zeros((64, 2, 2, 2, 2, 3, 19)),
            "witness": np.ones((64, 2, 2, 2, 2), int),
            "runs": np.zeros((64, 3, 3), int),
        }
        raw = {"endpoint": np.zeros((2, 3, 1024, 2, 9, 2))}
        raw["endpoint"][:, :, ::2, 1, :, 0] = 1.0
        v = p.endpoints(raw, d)
        self.assertEqual(v.shape, (3, 64, 2, 2, 2, 2, 2, 8))
        np.testing.assert_array_equal(v, 0)

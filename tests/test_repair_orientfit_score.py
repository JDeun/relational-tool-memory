import unittest

import numpy as np
import rtm_repair_orientfit_score as p


class Transfer(unittest.TestCase):
    def test_leaveout(self):
        a = np.zeros((8, 190, 4), int)
        b = np.zeros((8, 190, 36, 6), int)
        c = np.zeros((8, 190, 2))
        a[0, :, -1] = 1
        b[..., -1] = np.tile([1, -1], 18)
        c[:, :, -1] = 0.5
        r = p.performance(a, b, c)
        self.assertEqual(r["accepted"].tolist(), [False, True, True])
        self.assertEqual(r["delta"].tolist(), [0.0625, 0.5, 0.75])

    def test_no_direction(self):
        x = p.predict(np.ones((8, 4, 40, 40)), np.ones(12), np.ones(20))
        np.testing.assert_equal(x["prob"], 0.5)
        self.assertFalse(x["ticket"].any())

    def test_sign_counts(self):
        np.testing.assert_equal(p.counts(np.array([1, 2, 0, 1e-14, -2])), [2, 2, 1])

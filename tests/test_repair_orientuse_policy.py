import unittest

import numpy as np
import rtm_repair_orientuse_policy as p


class Learning(unittest.TestCase):
    def test_unknown(self):
        for q in (0.5, 0.5 - 1e-13, 0.5 + 1e-13):
            a, b = p.update(q, 0, -1)
            self.assertEqual(a[2].tolist(), [-1, 0])
            self.assertAlmostEqual(b[0], 0.5)
            self.assertEqual(a[0, 0], 1)

    def test_policy(self):
        self.assertEqual(p.update(0.499, 1, -1)[0][2].tolist(), [1, -1])
        self.assertEqual(p.update(0.51, 1, -1)[0][2].tolist(), [1, 1])

    def test_symmetry(self):
        a = np.random.default_rng(7129).normal(size=(16, 4, 4, 6))
        labels = p.old.STATES[:4, np.arange(64) % 2] * np.tile([1, 1, -1, -1], 16)
        prob = p.infer(
            np.zeros((64, 2)), a @ a.transpose(0, 1, 3, 2), labels, np.ones(12)
        )
        np.testing.assert_allclose(prob[0], prob[1])
        np.testing.assert_allclose(prob[0] + prob[2], 1)
        np.testing.assert_allclose(prob[2], prob[3])

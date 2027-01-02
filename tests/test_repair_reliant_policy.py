import unittest

import numpy as np
import rtm_repair_reliant_policy as p


class Policy(unittest.TestCase):
    def test_weights(self):
        cases = np.tile([[1.0, -1.0, -0.5, 0.3]], (128, 1)).T
        w = np.zeros((128, 4))
        w[0, 0] = 2
        w[1, :2] = 1
        result = p.combine(cases, w)
        self.assertTrue((result[4] == 0).all())
        np.testing.assert_allclose(result[-1, :3], [1, -0.05, -0.05])
        np.testing.assert_array_equal(result[10, :3], [2, 0, 0])

    def test_weak_difference(self):
        scores = np.tile([[1.0, -1.0, 0.0, 1.0]], (128, 1)).T
        w = np.tile([0, 1, 0, 0], (128, 1))
        values = p.combine(scores, w)
        self.assertEqual(values[-1, 0], -1)
        self.assertEqual(values[8, 0], 1)
        self.assertEqual(values[10, 0], -1)
        scores[2] = 1
        self.assertEqual(p.combine(scores, w)[-1, 0], 0.5)

    def test_budgets(self):
        self.assertEqual(len(set(p.METHODS)), 32)
        self.assertEqual(p.METHODS[16], "weightedWeak")
        self.assertEqual(p.METHODS[28], "early+1u")
        self.assertTrue(set(p.COMPARISONS).isdisjoint([2, 3, 4, 5, 28, 29, 30, 31]))
        with self.assertRaises(ValueError):
            p.readers(None, None, np.zeros((128, 3)), None, None)

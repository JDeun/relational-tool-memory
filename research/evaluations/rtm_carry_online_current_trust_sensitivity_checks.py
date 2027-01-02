"""Small exact examples for shared draws, deletion and simultaneous bounds."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_sensitivity as study


class Sensitivity(unittest.TestCase):
    def test_deletion(self):
        d = np.array([[3.0, 5.0], [1.0, 7.0], [-1.0, 9.0]])
        m = np.array([[1, 1], [1, 0], [1, 0]], bool)
        r, x = study.contrast(d, m, np.array([[1, 1, 1], [0, 2, 1], [3, 0, 0]]))
        np.testing.assert_allclose(x, [2.0, 1 / 3, 4.0])
        self.assertEqual(r["maxContributor"], 0)
        self.assertEqual(r["minLeaveOneOut"], 0.0)
        self.assertEqual(r["withoutMax"], 0.0)

    def test_constant(self):
        self.assertEqual(study.simultaneous(np.ones(2), np.ones((6, 2))), (None, None))

    def test_shared(self):
        d = np.arange(-10, 11)
        p = np.array([2.0, 4.0])
        c, l = study.simultaneous(p, p + np.column_stack([d, -2 * d]))
        self.assertGreater(c, 0.0)
        np.testing.assert_allclose(l, p - [10.0, 20.0])
        _, other = study.simultaneous(p, p + np.column_stack([d, 2 * d]))
        self.assertTrue(np.all(other > l))


if __name__ == "__main__":
    unittest.main()

import unittest
from fractions import Fraction as F

import numpy as np
import rtm_repair_probequality_law as law
import rtm_repair_probequality_policy as src


class Quality(unittest.TestCase):
    def test_exact_opposite_actions(self):
        a, b, c = [law.world(*args) for args in law.WORLDS]
        self.assertEqual(a[0][0], b[0][0])
        self.assertEqual(a[0][2], c[0][2])
        self.assertEqual(b[0][1], c[0][1])
        self.assertEqual(a[2][0][1], F(-3, 50))
        self.assertEqual(b[2][0][1], F(1, 10))
        self.assertEqual(b[2], c[2])

    def test_no_update_from_lag(self):
        h = src.histories()
        self.assertEqual(h.shape, (606, 3))
        patterns = np.asarray([law.world(*a)[0] for a in law.WORLDS], dtype=float)
        p = src.infer(h, patterns)
        np.testing.assert_array_equal(p[0], 0.5)
        np.testing.assert_array_equal(p[2, h[:, 1] > 0], 1.0)
        # Changing the unmodeled deployment never changes the policy.
        np.testing.assert_array_equal(p, src.infer(h, patterns[:2]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            law.cells(F(-1, 1))
        with self.assertRaises(ValueError):
            law.world(F(3), F(1), False)
        with self.assertRaises(ValueError):
            src.likelihood(np.array([[-1, 0, 9]]), np.array([1.0, 0.0, 0.0]))

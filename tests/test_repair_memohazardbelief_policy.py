import unittest
from fractions import Fraction as F

import numpy as np
import rtm_repair_memohazardbelief_policy as p


class BeliefLaw(unittest.TestCase):
    def test_round(self):
        for pred, change in np.ndindex(2, 2):
            a, b = (4, 1) if pred else (1, 4)
            if not change:
                a, b = 10 - a, 10 - b
            q = [round(8 + 240 * F(i * a, i * a + (256 - i) * b)) for i in range(257)]
            np.testing.assert_array_equal(p.update(np.arange(257), pred, change), q)
        self.assertEqual(p.update(128, 1, 1), 200)

    def test_feedback(self):
        z = p.propagate(1, 4)
        np.testing.assert_array_equal(z[:, :, 0, 1], 1)
        np.testing.assert_allclose(z[:, 0, 1, 0], (0.5 - p.LOW) / 2)
        np.testing.assert_allclose(z[:, 0, 1, 2], p.LOW / 2)
        np.testing.assert_allclose(
            z[:, 4, 1, 0], ((0.5 - p.LOW) * 0.88 + p.LOW * 0.12) / 2
        )
        b = p.propagate(0, 4)
        np.testing.assert_allclose(b[:, :, 1, 1], 1)
        self.assertGreater(b[3, 0, 2, 0], 0)
        np.testing.assert_allclose(z, p.propagate(2, 4))

    def test_bad(self):
        with self.assertRaises(ValueError):
            p.propagate(-1, 5)
        with self.assertRaises(ValueError):
            p.propagate(0, 97)

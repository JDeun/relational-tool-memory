"""R1611–12. Test time boundaries, history reset, and symmetric attribution."""

import unittest

import numpy as np
import rtm_carry_split_score as score


class SplitChecks(unittest.TestCase):
    def test_past_current(self):
        rng = np.random.default_rng(1611)
        s = rng.normal(size=(3, 3, 5, 3))
        w = np.tri(5)
        values = score.study.cross(s, w)
        for t in range(5):
            for j in range(5):
                for a in range(3):
                    for b in range(3):
                        row = s[:, a if j < t else b, j]
                        expected = (row[:, 1:] - row[:, :1]) * (j <= t)
                        np.testing.assert_array_equal(
                            values[:, a, b, t, :, j], expected
                        )
        w[0, 2] = 0.5
        with self.assertRaises(AssertionError):
            score.study.cross(s, w)

    def test_sum_and_symmetry(self):
        x = np.array([[4.0, 1.0], [3.0, 0.0]])
        self.assertEqual(score.split(x, 0, 1)["current"], 3.0)
        self.assertEqual(score.split(x, 0, 1)["past"], 1.0)
        rng = np.random.default_rng(1612)
        z = rng.random((2, 2, 20))
        a = score.split(z, 0, 1)
        b = score.split(z, 1, 0)
        for k in a:
            np.testing.assert_allclose(a[k], -b[k], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            a["past"], score.split(z.swapaxes(0, 1), 0, 1)["current"]
        )

    def test_reset(self):
        flags, late = score.flags(np.array([[False, True, True], [False, True, False]]))
        self.assertFalse(late[:, 0].any())
        self.assertEqual(flags["enter"].sum(), 2)
        self.assertEqual(flags["leave"].sum(), 1)

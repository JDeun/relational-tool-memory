import unittest

import numpy as np
import rtm_repair_memoprecise_feature as f


class Numeric(unittest.TestCase):
    def test_direction(self):
        a = (("(3, 7, 5)", "37"), ("(5, 8, 9)", "41"))
        q = ("(7, 4, 8)", "44", "31")
        x = f.expand(a, q, 0)
        self.assertEqual(x.shape, (3, 38))
        np.testing.assert_array_equal(x, -f.expand(a, q, 1))
        np.testing.assert_allclose(x, -f.expand(a, (q[0], q[2], q[1]), 0), atol=1e-13)
        np.testing.assert_allclose(x, f.expand(a[::-1], q, 0)[[1, 0, 2]], atol=1e-13)

    def test_hypotheses(self):
        groups = f.predictions((3, 5), 20, (6, 15))
        np.testing.assert_array_equal(groups[4], [120])
        np.testing.assert_allclose(groups[5], [40 / 3, 30])
        np.testing.assert_array_equal(sorted(groups[3]), [7, 13, 27, 33])

    def test_bad(self):
        with self.assertRaises(ValueError):
            f.predictions((2, 0), 1, (2, 3))
        with self.assertRaises(ValueError):
            f.positions((2, 2), 1, (3, 3), 5, 5)

    def test_old(self):
        x = f.numeric(((2, 3), 0), ((5, 8), 0), (4, 6), -1, 1)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x[:, 0], -1)

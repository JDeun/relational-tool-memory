import unittest

import numpy as np
import rtm_repair_memoupdate_score as s
from test_repair_memoupdate_policy import example


class DriftTest(unittest.TestCase):
    def test_uniform(self):
        z = example()
        z["paths"].fill(0)
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["expected"], 0.5)
        np.testing.assert_array_equal(y["conflict"], 0.5)
        np.testing.assert_array_equal(y["adjusted"], 1)
        self.assertFalse(y["passed"].any())

    def test_tails(self):
        self.assertEqual(s.exact([10**24] * 16), 2 / 65536)
        self.assertEqual(s.exact([10**24, -(10**24)] * 8), 1)
        self.assertEqual(s.exact([10**24] * 3 + [0] * 13), 0.25)

    def test_effect(self):
        z = example()
        v = z["paths"]
        v.fill(0)
        for a, b in np.ndindex(2, 2):
            v[..., a, b, 1, 0] = 1 - 2 * a
            v[..., a, b, 2, 0] = 1 - 2 * b
        y = s.evaluate(z)
        self.assertGreater(y["conflict"][0, 0, 0, 1], 0.5)
        self.assertLess(y["conflict"][0, 1, 0, 1], 0.5)
        self.assertAlmostEqual(y["conflict"][0, 0, 0, 2], y["conflict"][0, 1, 0, 2])
        self.assertGreater(y["conflict"][0, 1, 0, 0], y["conflict"][0, 1, 0, 1])

    def test_disjoint(self):
        z = example()
        z["groups"][0, 5] = 0
        with self.assertRaises(ValueError):
            s.evaluate(z)

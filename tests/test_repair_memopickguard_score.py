import unittest

import numpy as np
from rtm_repair_memopickguard_score import comparisons


class TestComparisons(unittest.TestCase):
    def test_weak(self):
        g = np.full((2, 2, 16, 2, 5, 9), 0.5)
        g[..., 0] = 0.6
        a = comparisons(g)
        self.assertTrue(a["keep"].all())
        g[..., 0, 4] = 0.7
        b = comparisons(g)
        self.assertFalse(b["keep"].any())
        np.testing.assert_allclose(b["byRate"][:, 0], -0.1)

    def test_missing(self):
        with self.assertRaises(ValueError):
            comparisons(np.ones(3))

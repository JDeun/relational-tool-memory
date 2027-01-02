import unittest

import numpy as np
import rtm_repair_memodaydory_graniteridgeauk as d


class Preserve(unittest.TestCase):
    def test_all(self):
        g, a, b = np.indices((8, 8, 8)).reshape(3, -1)
        y = d.guard(g, a, b)
        np.testing.assert_array_equal(y == g, (a == g) | (b == g))

    def test_independent(self):
        train = d.c.fit(170756001)
        for k in range(8):
            row = d.trial(170756101 + k, k, train, 48)
            self.assertEqual(row["groups"]["independent"][0][3], 0)

    def test_equal(self):
        x = np.arange(6)
        np.testing.assert_array_equal(x, d.guard(x, x, x[::-1]))

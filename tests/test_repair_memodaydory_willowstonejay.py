import unittest

import numpy as np
import rtm_repair_memodaydory_willowstonejay as r


class Nested(unittest.TestCase):
    def test_prefix(self):
        z = [({"a": np.arange(8)}, np.ones(8), np.arange(8))]
        x, _u, g = r.prefix(z, 2)[0]
        np.testing.assert_array_equal(x["a"], np.arange(4))
        self.assertEqual(len(g), 4)

    def test_limit(self):
        model = r.c.fit(172356001)
        levels = r.levels(172356001, model, (32, 64, 128))
        for p in levels:
            self.assertLessEqual(max(p[2::2]), p[0] + 1e-8)

    def test_cross(self):
        model = r.c.fit(172356002)
        levels = r.levels(172356002, model, (32, 64, 128))
        for k in range(8):
            r.trial(172356101 + k, k, model, levels, 64)

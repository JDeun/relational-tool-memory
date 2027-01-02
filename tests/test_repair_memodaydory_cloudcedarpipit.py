import unittest

import numpy as np
import rtm_repair_memodaydory_cloudcedarpipit as r


class Match(unittest.TestCase):
    def test_permutation(self):
        for i, j in ((0, 1), (0, 5), (1, 5)):
            p = r.align(i, j)
            self.assertTrue(np.any(p != np.arange(10)))
            np.testing.assert_array_equal(p[p], np.arange(10))

    def test_same(self):
        seed = 288366001
        coef = r.m.fit(seed + 50000, 1)[1]
        data = r.bundle(seed, 0, "again", True, coef)
        self.assertEqual(data["scores"]["memory"], data["scores"]["direct"])
        self.assertEqual(data["scores"]["other"][3], 8)
        self.assertTrue(all(v["action"] == [2, 2] for v in data["steps"][1::3]))

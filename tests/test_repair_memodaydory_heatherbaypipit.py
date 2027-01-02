import unittest

import numpy as np
import rtm_repair_memodaydory_heatherbaypipit as r


class Difference(unittest.TestCase):
    def test_contrast(self):
        x = np.arange(80).reshape(2, 2, 10, 2) ** 2
        np.testing.assert_equal(
            r.contrast(x), np.einsum("bhgm,h,m->bg", x, [1, -1], [1, -1])
        )

    def test_transfer(self):
        seed = 296766001
        coef = r.m.fit(seed + 50000, 1)[1]
        models, stats = r.learn(seed + 60000, coef, 1)
        v = r.run(seed, 3, "return", True, coef, r.damage(seed, 3, 3), models)
        self.assertEqual(len(stats["grid"]["memory"]), 6)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])

import unittest

import numpy as np
import rtm_repair_memodaydory_lapisowl as t


class Support(unittest.TestCase):
    def test_tie(self):
        rng = np.random.default_rng(958441)
        o, z = t.r.sample(rng, (2, 1), 96)
        a = np.zeros(96, int)
        j = np.full((96, 2, 2, 4), 0.125)
        l = np.full((96, 4, 4), 0.25)
        p = {"old": (a, j), "dummy": (a, j)}
        for kind in ("immediate", "late", "absent"):
            x, y, num = t.observed(
                o, z, p, l, "dummy", rng.random(96), rng.random(96), kind
            )
            self.assertTrue(0 < num <= 96)
            self.assertFalse(x.any() or y.any())

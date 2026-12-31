import unittest

import numpy as np
import rtm_repair_memodaydory_maplehilltern as r


class Hidden(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(r.MASS.sum(), 1)
        self.assertEqual(len(set(map(tuple, r.MASK))), 6)
        self.assertEqual(
            [sum(r.damage(296166001, 2, i)) for i in range(4)], [0, 0, 4, 1]
        )

    def test_intervene(self):
        seed = 296166001
        v = r.run(
            seed, 3, "return", True, r.m.fit(seed + 50000, 1)[1], r.damage(seed, 3, 3)
        )
        np.testing.assert_allclose(np.sum(v["weights"], 1), 1, atol=1e-12)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])

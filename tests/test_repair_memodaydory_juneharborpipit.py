import unittest

import numpy as np
import rtm_repair_memodaydory_juneharborpipit as b


class Support(unittest.TestCase):
    def test_mean(self):
        x = np.array([[0.6, 0.7]])
        delta = (
            sum(b.residual(i, x, 0.5, np.array([int(i == 2)]), 0) for i in range(3)) / 3
        )
        self.assertAlmostEqual(delta[0] + 0.1, 1)
        z = np.zeros((8, 3, 8))
        self.assertEqual(b.pick(np.tile(x, (3, 1)), np.zeros((3, 8)), 0, z), (2, 2))

    def test_transfer(self):
        s = 274366001
        weights, _ = b.f.develop(s + 30000, 1)
        model = b.reader(s + 40000, weights, 1)
        coeff = b.fit(s + 50000, weights, model, 1)
        row = b.trial(s, 5, "again", False, b.j.h.fit(s), weights, model, coeff)
        self.assertEqual(row["scores"]["direct"], row["scores"]["memory"])

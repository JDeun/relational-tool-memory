import unittest

import numpy as np
import rtm_repair_memodaydory_cloudalderlark as x


class TestMoments(unittest.TestCase):
    def test_joint(self):
        mass = np.arange(1, 13).reshape(3, 2, 2) / 78
        ev = np.array([0.04, 0.96])
        for signs in ([1], [1, 0], [0, 1, 0, 1, 0, 0], [0, 1] * 9, [1] * 19):
            ref = x.external(mass, ev, signs, x.FIXED)
            new = x.step(x.compress(mass), ev, signs, x.FIXED)
            np.testing.assert_allclose(x.compress(ref), new, rtol=0, atol=1e-12)

    def test_live(self):
        seed = 254766001
        counts = x.m.train(seed, x.z.Clock)
        samples = x.w.training(seed, counts)
        theta = x.train(samples, steps=1)
        curves = x.c.table(samples, counts)
        row = x.validate(
            seed, 6, counts, theta, np.array([0.16, 0.76, -0.5, 2.0]), curves
        )
        self.assertEqual(row["diag"]["revision"], 3)
        self.assertEqual(row["scores"]["memory"], row["scores"]["direct"])

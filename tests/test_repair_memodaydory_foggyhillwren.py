import unittest

import numpy as np
import rtm_repair_memodaydory_foggyhillwren as c


class TestUtility(unittest.TestCase):
    def test_continuation(self):
        seed = 254566001
        counts = c.m.train(seed, c.z.Clock)
        samples = c.w.training(seed, counts)
        curves = c.table(samples, counts)
        self.assertTrue(np.all(np.diff(curves, n=2, axis=-1) >= -1e-12))
        for flag in (0, 1):
            s = samples[flag]
            board, service, _, _, _, pool, _, x = s[0]
            mass = c.g.menu(
                c.z.law(counts[flag]), board, service.scout.cell, int(x[2]), (1, 1, 1)
            )
            for i in range(65):
                v = c.g.value(mass, np.array([1 - i / 64, i / 64]), pool)
                self.assertTrue(np.all((v >= 0) & (v <= 1 + 1e-12)))
        theta = np.array([0.1, 0.3, 0.1, 1.0])
        result = c.validate(seed, 1, counts, theta, theta, curves)
        self.assertEqual(result["scores"]["same"][3], 0)

    def test_constant(self):
        theta = np.array([0.16, 0.76, -0.5, 2.0])
        tab = np.ones((2, 2, 4)) / 8
        self.assertAlmostEqual(
            c.future(c.w.start(), theta, "normal", [], tab, 1, np.ones(65) * 0.6), 0.6
        )

import unittest

import numpy as np
import rtm_repair_memodaydory_moorlinnet as t


class Value(unittest.TestCase):
    def test_max(self):
        rng = np.random.default_rng(103)
        for law in t.LAWS:
            fit, true = t.history(rng, law, 13)
            x = t.compare(fit, true)
            self.assertAlmostEqual(x[1, 2], 1.0)
            self.assertAlmostEqual(x[0, 2], 0.0)
            self.assertAlmostEqual(x[4, 3], max(x[:, 3]))
            self.assertAlmostEqual(x[4, 3], t.values(true, t.first(fit)).max(1).sum())

    def test_ignore(self):
        s = t.prior(0.6), np.full((3, 3), 0.5)
        self.assertEqual(t.compare(s, s)[3, 2], 0)

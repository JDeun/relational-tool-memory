import unittest

import numpy as np
import rtm_repair_memodaydory_duskliftdove as d


class Shared(unittest.TestCase):
    def test_twins(self):
        for k in range(8):
            d.trial(168756001 + k, k, 40)

    def test_hidden(self):
        task = d.Joint(168756020, 4, 120)
        w = task.observe()
        self.assertTrue(np.all(w.d == 0))
        self.assertTrue((d.gains(w, d.channels(w)) > 0).any())
        self.assertFalse((d.gains(w, d.channels(w, independent=True)) > 1e-12).any())

    def test_uncoupled(self):
        w = d.Joint(168756021, 5, 50).observe()
        coef = d.COEF.copy()
        coef[1] = 0.0
        for p, q in zip(d.channels(w, coef), d.channels(w, coef, True)):
            np.testing.assert_allclose(p, q)

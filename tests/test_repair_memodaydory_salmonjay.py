import unittest

import numpy as np
import rtm_repair_memodaydory_salmonjay as t


class Ledger(unittest.TestCase):
    def test_orientation(self):
        p = t.g.law(t.g.SIG)
        q = t.g.law(t.g.SIG, True)
        np.testing.assert_allclose(t.mixture(p, q * 500), q)
        np.testing.assert_allclose(t.mixture(p, p * 500), p)

    def test_axes(self):
        counts = t.r.counts(*t.history(np.random.default_rng(87120), 64, 1))
        self.assertEqual(counts.sum(), 64)
        np.testing.assert_allclose(t.r.decode(t.r.freq(counts), [0, 2, 6]).sum(1), 1)

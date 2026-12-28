import unittest

import numpy as np
import rtm_repair_memodaydory_verdintit as m


class Persistent(unittest.TestCase):
    def test_prior(self):
        self.assertAlmostEqual(m.PRIOR.sum(), 1.0)

    def test_cycle(self):
        rng = np.random.default_rng(92799001)
        net = m.k.train(rng)
        sys = m.k.a.balance(m.k.l.system(net, np.ones((5, 7)), False))
        bank = m.k.stream(rng, 6, 2)
        plans = m.plans(sys, bank)
        np.testing.assert_allclose(
            plans["cycle_full"][1], m.k.l.path(sys, m.k.Clock(bank), "cycle")[-1][1]
        )

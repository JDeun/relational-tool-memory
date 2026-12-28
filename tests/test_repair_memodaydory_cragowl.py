import unittest

import numpy as np
import rtm_repair_memodaydory_cragowl as r


class Matching(unittest.TestCase):
    def test_old(self):
        rng = np.random.default_rng(87599001)
        net = r.p.train(rng)
        rates = r.p.h.maps(net).reshape(3, 12)
        table = r.f.make(r.p.hypotheses(net), r.f.design(rng, net))[0]
        bank = r.e.reference(rng, 2)
        for method in ("mixed", "cycle", "decision", "info"):
            rows = r.path(table, rates, bank, method, r.f.PRIOR)
            old = (
                r.m.mixed(table, rates, bank)
                if method == "mixed"
                else r.h.path(table, rates, bank, method)
            )
            for i, s in enumerate(rows):
                np.testing.assert_array_equal(s[1], old[i][1])

    def test_prior(self):
        self.assertEqual(r.CAUTIOUS.sum(), 1.0)

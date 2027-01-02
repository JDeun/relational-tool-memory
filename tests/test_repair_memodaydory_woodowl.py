import unittest

import rtm_repair_memodaydory_woodowl as w


class Contraction(unittest.TestCase):
    def test_mass(self):
        self.assertEqual([t[0] for t in w.factors(w.p.START)], [768] * 4)
        s = ((1, 2), (2, 0), (0, 2), (1, 0))
        self.assertEqual(w.factors(s), w.brute(s))

    def test_matched(self):
        for n in range(3):
            self.assertEqual(
                w.risk(w.PRIORS["P"], n)[:2], tuple(map(w.Q, w.p.row(n)["plan"]))
            )

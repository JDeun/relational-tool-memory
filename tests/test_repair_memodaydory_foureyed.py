import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_foureyed as f


class Test(unittest.TestCase):
    def test_binary_channel(self):
        atom = f.Atom(-1, 1, (1, -1), 5)
        for c in (*f.HISTORY, *f.ACTIONS):
            for iid in (False, True):
                self.assertEqual(
                    128, sum(f.likelihood(atom, c, y, (2, 8, 3), iid) for y in f.SIGNS)
                )
        self.assertEqual(f.likelihood(atom, "R0", 1, (2, 8, 3), True), 64)

    def test_perfect_prior_device(self):
        history = (-1, 1, -1, 1)
        z = (8, 0, 0)
        self.assertEqual(f.evidence(history, z), f.evidence(history, z, True))
        self.assertEqual(f.evidence(history, z).probability, Q(7, 256))

    def test_no_anchor(self):
        h = (1, 1, -1, -1)
        b = f.evidence(h, (8, 8, 8))
        for d in (-1, 1):
            self.assertEqual(f.metrics(b, f.Rule("stop", (d,)))["hit"], Q(1, 2))
        rule, p = f.choose(h, ((8, 8, 8),), actions=("N1",))
        self.assertEqual((rule, p), (("stop", (0,)), f.CREDIT))

    def test_skip(self):
        b = f.Branch(Q(1), {"N1": ((1, 3), (4, 0))})
        r = f.metrics(b, f.Rule("N1", (0, -1)))
        self.assertEqual(r["hit"], Q(1, 2))
        self.assertEqual(r["net"], Q(7, 8) - f.FEE)

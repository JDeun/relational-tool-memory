import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_herring as f


class Herring(unittest.TestCase):
    def test_fair_readout(self):
        law = f.paths(Q(2, 3), Q(1, 2), f.METER)
        p, hits, _ = f.decision(law, (1, -1), f.METER)
        self.assertEqual(p, Q(1, 4))
        self.assertEqual(hits, Q(1, 4))

    def test_perfect_command(self):
        self.assertEqual(f.paths(Q(1), Q(2, 3), f.READ), f.paths(Q(1), Q(2, 3), f.NEW))

    def test_fixed_execution(self):
        args = Q(2, 3), Q(1)
        self.assertEqual(f.moments(*args, f.READ, 1, -1, 1, "X", 1), 0)
        self.assertEqual(f.moments(*args, f.NEW, 1, -1, 1, "X", 1), Q(1, 18))

    def test_meter_fidelity(self):
        self.assertEqual(f.moments(Q(1), Q(1), f.METER, 1, 1, -1, "U", 1), Q(15, 64))

    def test_tie_order(self):
        scores = {a: {"net": Q(1, 4)} for a in reversed(f.ACTIONS)}
        self.assertEqual(f.best(scores), (f.STOP, list(f.ACTIONS)))

    def test_no_execution(self):
        law = f.checked(Q(), Q(1), f.STOP)
        self.assertEqual(f.decision(law, (1, 1), f.STOP)[1], Q(1, 2))

    def test_separate_cost_ranking(self):
        scores = {
            f.READ: {"hits": Q(1, 2), "net": Q(31, 64)},
            f.NEW: {"hits": Q(17, 32), "net": Q(15, 32)},
        }
        self.assertEqual(f.ranking(scores), {"hits": f.NEW, "net": f.READ})

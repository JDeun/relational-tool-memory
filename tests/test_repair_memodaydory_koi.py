import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_koi as k


class NoisyBit(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(k.evolve(Q(1)), Q(9, 16))
        self.assertEqual(k.evolve(Q(0)), Q(7, 16))

    def test_branch_mass(self):
        for p in (Q(0), Q(2, 5), Q(1)):
            rows = k.paid_branches(p)
            self.assertEqual(sum(x[0] for x in rows), 1)
            self.assertEqual(sum(w * y for w, _, y in rows), k.evolve(p))

    def test_known(self):
        self.assertEqual(k.bellman(Q(1), 1, Q(1, 10)), k.Policy(1, 0))

    def test_tie(self):
        self.assertEqual(k.bellman(Q(1, 2), 1, Q(3, 8)), k.Policy(Q(1, 2), 0))

    def test_free(self):
        self.assertEqual(k.bellman(Q(3, 5), 1, Q()), k.Policy(Q(7, 8), 1))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            k.bellman(Q(2), 1, Q(1))
        with self.assertRaises(ValueError):
            k.bellman(Q(1), -1, Q(1))

    def test_endpoint(self):
        self.assertEqual(k.advance_bound(Q(1)), k.DECAY)

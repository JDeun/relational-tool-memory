import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_blowfish as f


class Persistence(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(sum(f.prior()), 1)
        self.assertEqual(sum(f.joint((), False).values()), 1)

    def test_meter_reads_original(self):
        state = ("U", 1, True)
        self.assertEqual(f.chance(state, f.METER, -1, True), Q(7, 8))
        self.assertEqual(f.chance(state, f.METER, -1, False), Q(7, 8))

    def test_repeated_y(self):
        state = ("X", 1, False)
        self.assertEqual(f.chance(state, f.READ, 1, False), Q(7, 8))
        self.assertEqual(f.chance(state, f.READ, 1, True), Q(5, 16))
        self.assertEqual(f.chance(state, f.NEW, 1, False), Q(5, 16))

    def test_normalization(self):
        self.assertEqual(f.receipt("X", -1, -1, True, f.READ, 1), Q(7, 8))

    def test_first_request_is_sunk(self):
        row = f.score((f.STOP, 1, -1), ((f.READ, -1),))
        self.assertEqual(row["cost"], 0)

    def test_one_charge(self):
        leaf = (f.STOP, 1, 1)
        row = f.score((f.METER, leaf, leaf), ((f.READ, 1),))
        self.assertEqual(row["cost"], Q(1, 32))

import unittest

import rtm_repair_memodaydory_plaice as p


class Channel(unittest.TestCase):
    def test_conditional_pair(self):
        wire = p.Wire(1, -1, 1, 1)
        self.assertEqual(p.hit_units(wire, (1, 1, -1), -1, (1, -1)), 60)
        self.assertEqual(p.hit_units(wire, (1, 1, -1), -1, (-1, 1)), 20)

    def test_code_sets(self):
        self.assertEqual([len(p.books(i)) for i in p.BITS], [4, 10, 15])

    def test_fee_tie(self):
        self.assertEqual(p.route([3, 4], [5, 6], 1), p.Outcome(11, 3))
        self.assertEqual(p.route([2, 4], [2, 2], 0), p.Outcome(6, 0))
        self.assertEqual(p.route([3, 4], [5, 6], 2), p.Outcome(7, 0))

    def test_keep_assignment(self):
        self.assertEqual(p.locked_score([9, 5], [3, 4], 1), 8)

    def test_fee_units(self):
        record = p.Outcome(256, 15).record(8, 7)
        self.assertEqual(record["positive"], "1/2")
        self.assertEqual(record["charge"], "1/8")
        self.assertEqual(record["net"], "3/8")
        self.assertEqual(record["changed"], 1)

    def test_rank(self):
        a = p.Outcome(20, 3)
        b = p.Outcome(18, 1)
        self.assertGreater(a.rank(1), b.rank(1))
        self.assertLess(a.rank(2), b.rank(2))

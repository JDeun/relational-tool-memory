import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_vega as v


def equal_words(label):
    return {bits: (1, label(*bits)) for bits in product((0, 1), repeat=3)}


class VegaTest(unittest.TestCase):
    def test_constant_stops_at_root(self):
        row = v.evaluate(equal_words(lambda *_: False), 3)
        self.assertEqual(row["can_stop"], 27)
        for order in v.ORDERS:
            self.assertIsNone(row[order]["first_read"])
            self.assertEqual(row[order]["expected_reads"], 0)
            self.assertEqual(row[order]["decision_nodes"], 0)
            self.assertEqual(row[order]["leaves"], 1)

    def test_last_bit_only(self):
        row = v.evaluate(equal_words(lambda x, y, z: z), 3)
        self.assertEqual(row["partial_states"], 27)
        self.assertEqual(row["can_stop"], 18)
        self.assertEqual(row["optimal"], row["newest"])
        self.assertEqual(row["optimal"]["first_read"], 3)
        self.assertEqual(row["optimal"]["expected_reads"], 1)
        self.assertEqual(row["oldest"]["worst_reads"], 3)
        self.assertEqual(row["oldest"]["decision_nodes"], 7)

    def test_adaptive_address(self):
        row = v.evaluate(equal_words(lambda x, y, z: z if x else y), 3)
        self.assertEqual(row["optimal"]["expected_reads"], 2)
        self.assertEqual(row["optimal"]["worst_reads"], 2)
        self.assertEqual(row["optimal"]["decision_nodes"], 3)
        self.assertEqual(row["oldest"]["expected_reads"], Q(5, 2))
        self.assertEqual(row["newest"]["expected_reads"], Q(5, 2))
        self.assertEqual(row["newest"]["read_probabilities"], [0, 0, Q(1, 2), Q(1, 2)])

    def test_small_difference_in_large_masses(self):
        # AND stops at a zero. The second bit has one extra zero in 4m+1.
        m = 2**80
        words = {(x, y): (m + (x > y), x & y) for x, y in product((0, 1), repeat=2)}
        row = v.evaluate(words, 2)
        self.assertEqual(row["optimal"]["first_read"], 2)
        self.assertEqual(row["optimal"]["expected_reads"], 1 + Q(2 * m, 4 * m + 1))
        self.assertLess(
            row["optimal"]["expected_reads"], row["oldest"]["expected_reads"]
        )

    def test_exact_tie_and_full_word(self):
        row = v.evaluate(equal_words(lambda x, y, z: (x, y, z)), 3)
        self.assertEqual(row["optimal"]["first_read"], 1)
        self.assertEqual(row["optimal"]["expected_reads"], 3)
        self.assertEqual(row["optimal"]["leaves"], 8)

    def test_policy_boundary(self):
        law = [((0, 0), 1, 2), ((0, 1), 2, 2), ((1, 0), 1, 1), ((1, 1), 2, 1)]
        cuts = [(Q(1, 2), 0), (Q(1, 2), 1)]
        words = v.targets(law, cuts)
        self.assertEqual(words["both"][(0, 1)], (4, (True, 1)))
        self.assertEqual(words["both"][(1, 1)], (3, (True, 2)))
        self.assertEqual(words["posterior"][(0, 0)], (3, Q(1, 3)))

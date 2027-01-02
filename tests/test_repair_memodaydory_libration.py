import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_libration as m


class LibrationTests(unittest.TestCase):
    def test_bucket_endpoints(self):
        self.assertEqual([m.bucket(q, 4) for q in (Q(0), Q(1, 4), Q(1))], [0, 1, 3])

    def test_exact_decoder_not_midpoint(self):
        table = m.compile_table((Q(0),), 1, 2, False, True)
        self.assertEqual(table.decoder, (Q(1, 14), Q(49, 86)))
        self.assertEqual(table.size()["transition_bits"], 2)

    def test_merged_prefix_stays_merged(self):
        table = m.compile_table((Q(0),), 3, 1, False, False)
        self.assertEqual(table.size()["active"], [1, 1, 2])
        self.assertEqual(table.lookup((0, 0, 1)), table.lookup((1, 1, 1)))
        self.assertEqual(table.decoder[table.lookup((0, 0, 1))], Q(49, 86))

    def test_final_pooling(self):
        table = m.compile_table((Q(0),), 2, 1, True, True)
        self.assertEqual(table.decoder, (Q(1, 2),))
        self.assertEqual(table.size()["entries"], 6)
        self.assertEqual(table.size()["active"], [2, 1])

    def test_hidden_hazard_mixture(self):
        table = m.compile_table((Q(0), Q(1)), 2, 2, True, False)
        # Equal weights on persistence and certain switching make the
        # second cause independent of the first before observing bit two.
        self.assertEqual(table.decoder[table.lookup((1, 1))], Q(49, 86))
        self.assertEqual(table.decoder[table.lookup((1, 0))], Q(1, 14))

    def test_terminal_pricing(self):
        table = m.compile_table((Q(0),), 1, 2, False, True)
        law = [((1,), 49, 37), ((0,), 1, 13)]
        scores = m.score(table, law, lambda q: (q, 0, 0, max(q, 1 - q)), 100)
        self.assertEqual(scores["H"], Q(1, 2))
        self.assertEqual(scores["accuracy"], Q(31, 50))
        self.assertEqual(scores["net"], Q(31, 50))
        self.assertEqual(scores["brier"], (Q(49 * 37, 86) + Q(13, 14)) / 100)

import unittest

import rtm_repair_memodaydory_arcturus as a


class ArcturusChecks(unittest.TestCase):
    def test_no_edits(self):
        r = a.minima([0, 0, 0, 1], 0)
        self.assertEqual((r["now"], r["one_flip"], r["arbitrary"]), (2, 2, 2))

    def test_irrelevant_bit(self):
        row = a.group([0, 0, 0, 0, 0, 0, 1, 1], 1)
        self.assertEqual(row["oldest"]["arbitrary"], 3)
        self.assertEqual(row["newest"]["arbitrary"], 2)
        self.assertEqual(row["summary"]["arbitrary"]["minimum_positions"], [[3]])
        self.assertEqual(row["summary"]["arbitrary"]["maximum_positions"], [[1], [2]])

    def test_longer_paths_distinguish(self):
        r = a.minima([0] * 7 + [1], 7)
        self.assertEqual((r["one_flip"], r["arbitrary"]), (5, 8))
        self.assertEqual(r["depth"], 2)

    def test_bit_cost(self):
        row = a.group([0] * 15 + [1], 4)
        r = row["oldest"]
        self.assertEqual((r["one_flip"], r["arbitrary"]), (6, 16))
        self.assertEqual((r["one_flip_bits"], r["arbitrary_bits"]), (3, 4))
        self.assertEqual(row["extra_bits_needed"], 1)

    def test_parity(self):
        row = a.group([word.bit_count() % 2 for word in range(16)], 2)
        self.assertEqual(row["combinations"], 6)
        self.assertEqual(row["extra_states_needed"], 0)
        self.assertEqual(row["summary"]["one_flip"]["max"], 2)
        self.assertEqual(row["summary"]["arbitrary"]["min"], 2)

    def test_unavailable_position(self):
        with self.assertRaises(ValueError):
            a.minima([0, 1], 2)

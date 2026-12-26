import unittest

import rtm_repair_memodaydory_dormouse as d


class RepairCosts(unittest.TestCase):
    def test_merge_and_clip(self):
        # Two touching windows, an overlap and one clipped at the right edge.
        self.assertEqual(
            d.intervals([14, 7, 5, 1], 15),
            ([(1, 11), (14, 15)], [(11, 14)]),
        )
        self.assertEqual(d.intervals([2], 7), ([(2, 6)], [(6, 7)]))

    def test_one_gap(self):
        paths = d.gap_costs(1)
        # For each of eight columns, 3 decay products and 3 updates, each
        # with a 3-product dot, one scale and 3-product outer contribution.
        self.assertEqual(paths["cached_replay"].online, (192, 144))
        # Delta drops 24 innovation subtractions but needs two 24-entry merges.
        self.assertEqual(paths["sequential"].online, (192, 168))
        # Naive basis uses twelve columns. Apply 24 three-term dot products.
        self.assertEqual(paths["map"].prepare, (288, 180))
        self.assertEqual(paths["map"].online, (72, 96))
        self.assertEqual(paths["map"].work(3), (504, 468))
        # Four taps per channel on 24 value, 18 key and 6 query projections.
        self.assertEqual(paths["replay"].online, (384, 288))

    def test_multiple_gaps(self):
        paths = d.gap_costs(5, 2)
        self.assertEqual(paths["map"].coefficients, 72)
        self.assertEqual(paths["map"].elements(), 72 + 96 + 288)
        self.assertEqual(paths["sequential"].coefficients, 170)
        self.assertEqual(paths["sequential"].elements(), 170 + 96 + 288)
        self.assertEqual(paths["cached_replay"].elements(), 290 + 288)
        self.assertEqual(paths["replay"].elements(), 320)

    def test_strict_threshold(self):
        # At two repairs: 288L + 144 < 384L and 180L + 192 < 240L + 96.
        row = d.threshold("map", "sequential", 2)
        self.assertEqual(row["mul"], 2)
        self.assertEqual(row["add"], 2)
        self.assertEqual(row["retained"], 2)
        self.assertIsNone(d.threshold("map", "sequential", 1)["mul"])
        self.assertEqual(d.threshold("sequential", "cached_replay", 1)["add"], 3)

    def test_no_remaining_gap(self):
        for row in d.gap_costs(0, 0).values():
            self.assertEqual(row.work(3), (0, 0))
            self.assertEqual(row.elements(), 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            d.intervals([9], 9)
        with self.assertRaises(ValueError):
            d.gap_costs(1, 2)

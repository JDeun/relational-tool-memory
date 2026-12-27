import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_sweetlips as s


class SweetlipsTest(unittest.TestCase):
    def test_hand_specified_lookup_and_classes(self):
        self.assertEqual(s.table((0, 0, 0), False), (-1, -1, -1, 1, 1, -1, 1, 1))
        self.assertEqual(s.table((1, 1, 0), True), (1, -1, -1, 1, 1, -1, -1, 1))
        self.assertEqual(s.CLASS[(1, -1, -1, 1, 1, -1, -1, 1)], "shared")
        self.assertEqual(s.CLASS[(1, -1, -1, 1, 1, -1, 1, 1)], "exception")
        self.assertEqual(s.CLASS[(1,) * 8], "other")

    def test_unregistered_weight_vector(self):
        # Neither a registered card count nor a posterior under either prior.
        weights = (18, 5, 2, 1, 14, 4, 12, 3)
        cells = s.totals(weights)
        s.check(weights, cells)
        self.assertEqual(s.positive(cells), (-1, -1, -1, -1, 1, 1, 1, 1))
        self.assertEqual(F(min(map(abs, cells)), sum(weights)), F(5, 59))

    def test_ties_are_not_strict(self):
        counts = s.Reach()
        counts.add(tuple(i for i in range(8) for _ in range(23)), (23,) * 8)
        self.assertEqual(counts.total["strict"].accepted, 0)
        self.assertEqual(counts.total["positive"].report()["by_class"]["other"], 1)
        self.assertIsNone(counts.shortest)

    def test_seven_hand_reports_outside_search_horizon(self):
        # Five positive and two negative reports concerning the very first cell.
        events = (1, 1, 1, 1, 1, 0, 0)
        self.assertEqual(
            s.evidence(events), tuple(7 ** (5 if row[0] > 0 else 2) for row in s.OLD)
        )
        self.assertEqual(s.evidence(events), s.evidence(events[::-1]))


if __name__ == "__main__":
    unittest.main()

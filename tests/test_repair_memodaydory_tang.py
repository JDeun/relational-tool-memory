import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tang as f


class Calibration(unittest.TestCase):
    def test_repeated_single_condition(self):
        self.assertEqual(f.one_condition(2, 1), Q(7, 64))
        self.assertEqual(f.one_condition(2, 2), Q(25, 64))

    def test_no_calibration(self):
        self.assertEqual(list(f.count_laws(0)), [{-1: Q(1, 2), 1: Q(1, 2)}])

    def test_unknown_world(self):
        hits = f.fresh({1: Q(1, 7), -1: Q(1, 7)})
        self.assertEqual(hits["A"], Q(1, 2))
        self.assertEqual(hits["B"], Q(7, 8))

    def test_tie_saves_probe(self):
        self.assertEqual(
            f.select({"A": Q(2, 3), "AB": Q(5, 6)}, Q(1, 6), ("AB", "A")), "A"
        )

    def test_b_only(self):
        hits = {"none": Q(1, 2), "A": Q(3, 5), "B": Q(4, 5), "AB": Q(4, 5)}
        table = f.summary([(Q(1), hits)], Q(1, 10))
        self.assertEqual(table["free_choice"], table["B"])
        self.assertEqual(table["choose_after_A"], table["AB"])
        self.assertEqual(table["AB"]["net"], Q(3, 5))
        self.assertEqual(table["B"]["net"], Q(7, 10))

    def test_one_time_calibration_cost(self):
        grid = [
            {"calibration_cost": c, "per_fresh": {"A": {"hits": h, "cost": Q(1, 10)}}}
            for c, h in [(Q(), Q(1, 2)), (Q(1, 5), Q(3, 5))]
        ]
        self.assertEqual(set(f.optimize(grid, "A", 2)), {"0", "1"})
        self.assertEqual(f.optimize(grid, "A", 3)["1"]["net"], Q(13, 10))

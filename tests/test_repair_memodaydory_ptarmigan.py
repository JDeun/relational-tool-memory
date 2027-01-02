import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_ptarmigan as p


class Dependence(unittest.TestCase):
    def test_uniform(self):
        values = p.scores(4, 8, 8, 1, 64)
        self.assertEqual(values, (Q(1, 2), Q(1, 2)) + (Q(31, 64),) * 4)
        self.assertEqual(p.best(values), 0)

    def test_known_error(self):
        values = p.scores(4, 8, 4, 8, 32)
        self.assertEqual(values[3], Q(5, 8))
        self.assertEqual(values[4], Q(1, 8))
        self.assertEqual(p.best(values), 3)
        with self.assertRaises(ValueError):
            p.scores(4, 8, 4, 8, 65)

    def test_ground_truth_prior_shift(self):
        row = p.evaluate(2, 6, 4, 1)
        self.assertEqual(row["assume"], "read01")
        self.assertEqual(row["points"]["high"]["skip"], Q(18, 28))
        self.assertEqual(row["points"]["high"]["assume"], Q(16, 28) - Q(1, 64))
        self.assertGreaterEqual(row["mixFloor"], row["singleFloor"])

    def test_artificial_crossing(self):
        single, mix, floor = p.robust((Q(0), Q(1)), (Q(1), Q(0)))
        self.assertEqual(single, 0)
        self.assertEqual(mix, (0, 1, Q(1, 2)))
        self.assertEqual(floor, Q(1, 2))

    def test_anti_reliable(self):
        row = p.evaluate(4, 8, 15, 1)
        self.assertEqual(row["assume"], "read10")
        self.assertEqual(row["singleFloor"], Q(15, 16) - Q(1, 64))


if __name__ == "__main__":
    unittest.main()

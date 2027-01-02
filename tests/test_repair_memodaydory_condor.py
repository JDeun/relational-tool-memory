import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_condor as c

TOY = ((Q(1, 2), Q(3, 4), Q(3, 4)),)


class CondorTest(unittest.TestCase):
    def test_count_orientation(self):
        self.assertEqual(
            c.training(TOY, 1, 1), [(Q(3, 16),), (Q(1, 16),), (Q(9, 16),), (Q(3, 16),)]
        )
        self.assertEqual(c.training(TOY, 0, 0), [(1,)])

    def test_strict_after_equality(self):
        self.assertEqual(c.first_strict(Q(1, 12), Q(1, 4)), 4)
        self.assertEqual(c.first_strict(Q(1, 10), Q(1, 4)), 3)
        self.assertIsNone(c.first_strict(Q(0), Q(1, 4)))

    def test_equal_scores_use_fewer_probes_then_less_a(self):
        def row(a, b):
            return {
                "mean": {"net": Q(3, 4) + (a + b) * Q(1, 16)},
                "training_cost": (a + b) * Q(1, 8),
                "A_train": a,
                "B_train": b,
            }

        rows = {"1/0": row(1, 0), "0/1": row(0, 1), "0/0": row(0, 0)}
        results = c.compare(rows)
        self.assertEqual(results["first_strict"], 3)
        self.assertEqual(results["boundary"]["2"]["best"], "0/0")
        self.assertEqual(results["boundary"]["3"]["best"], "0/1")

    def test_paid_probe_with_known_device(self):
        row = c.evaluate(TOY, 0, 0, 1, 1, Q(1, 32))
        self.assertEqual(row["mean"]["hit"], Q(13, 16))
        self.assertEqual(row["mean"]["probes"], Q(1, 2))
        self.assertEqual(row["mean"]["net"], Q(51, 64))

    def test_redundant_training_paid_once(self):
        row = c.evaluate(TOY, 1, 1, 1, 0, Q(1, 32))
        self.assertEqual(row["mean"]["net"], Q(3, 4))
        self.assertEqual(c.adjusted(row, 2), Q(23, 32))

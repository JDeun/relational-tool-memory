import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_scoter as s


class Hand(unittest.TestCase):
    def test_posterior(self):
        self.assertEqual(s.posterior(4, 0), (Q(9, 16), Q(1, 6)))
        self.assertEqual(s.posterior(4, 1), (Q(7, 16), Q(5, 14)))
        self.assertEqual(s.posterior(6, 1), (Q(15, 32), Q(1, 2)))
        self.assertEqual(s.neighbors(1), (1, 2))
        self.assertEqual(s.neighbors(15), (14, 15))
        with self.assertRaises(ValueError):
            s.evaluate(4, 1, -1, 1)

    def test_false_purchase(self):
        row = s.evaluate(4, 6, -1, -1)
        self.assertEqual(row["policies"]["oracle"], ["0", "0"])
        self.assertEqual(row["policies"]["estimated"], ["0", "01"])
        self.assertEqual(row["policies"]["robust"], ["0", "0"])
        bad = row["scores"]["estimated"]
        # Only Z=1 buys the test. The best forced decoder ignores S.
        self.assertEqual(bad["calls"], Q(7, 16))
        self.assertEqual(bad["utility"], Q(753, 1024))
        self.assertEqual(bad["selection"], Q(7, 1024))
        self.assertEqual(bad["interpretation"], Q(1, 128))
        self.assertEqual(bad["regret"], Q(15, 1024))

    def test_negative_and_positive(self):
        row = s.evaluate(4, 10, 1, 1)
        self.assertEqual(row["policies"]["estimated"], ["0", "10"])
        self.assertEqual(row["scores"]["estimated"]["regret"], Q(15, 1024))
        self.assertEqual(row["scores"]["ignoreWeakNegative"]["utility"], Q(3, 4))
        strong = s.evaluate(12, 15, -1, 0)
        self.assertEqual(strong["policies"]["estimated"], ["10", "10"])
        self.assertEqual(strong["scores"]["estimated"]["utility"], Q(59, 64))
        self.assertEqual(strong["scores"]["estimated"]["regret"], 0)

    def test_guard_has_opportunity_cost(self):
        row = s.evaluate(6, 10, -1, -1)
        self.assertEqual(row["policies"]["estimated"], ["0", "10"])
        self.assertEqual(row["policies"]["robust"], ["0", "0"])
        self.assertEqual(row["policies"]["robustGrid"], ["0", "10"])
        for k in ("robust", "ignoreWeakNegative"):
            self.assertEqual(row["scores"][k]["regret"], Q(105, 2048))
            self.assertEqual(row["scores"][k]["interpretation"], 0)

    def test_summary_and_case(self):
        first = s.evaluate(4, 6, -1, -1)
        second = s.evaluate(4, 6, 0, 0)
        summary = s.stats([first, second], "estimated")
        self.assertEqual(summary["bothLosses"], 1)
        self.assertEqual(summary["regretMean"], Q(15, 2048))
        self.assertEqual(summary["belowPassive"], 1)
        case = s.counterexample(first, "estimated")
        self.assertEqual(case["regret"], summary["maxRegret"])
        self.assertEqual(case["chosen"], ["0", "01"])

    def test_ties_and_asymmetry(self):
        self.assertEqual(s.choose(Q(1, 2), (8, 8)), "0")
        self.assertEqual(s.choose(Q(39, 64), (6, 6)), "1")
        table = s.joint(Q(1, 2), (5, 7))
        self.assertEqual(table, ((Q(11, 32), Q(7, 32)), (Q(5, 32), Q(9, 32))))
        self.assertEqual(s.value(table, "01"), Q(39, 64))

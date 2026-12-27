"""Independent small hand cases for VERDIN."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_verdin as v


class VerdinTest(unittest.TestCase):
    def test_single_and_tied_reports(self):
        self.assertEqual(v.law(1, 1), (F(1, 2), F(5, 16), F(5, 16)))
        self.assertEqual(v.law(1, 0)[1], -F(5, 16))
        self.assertEqual(v.law(2, 1)[1], 0)
        half = F(1, 2)
        self.assertEqual(v.predict(half, F(1, 32)), (False, (0, 0)))
        self.assertEqual(v.predict(half, F(-1, 16)), (True, (1, 0)))
        self.assertEqual(v.predict(F(3, 4), F(1, 2)), (False, (1, 1)))
        self.assertEqual(v.predict(F(3, 4), F(3, 4)), (True, (0, 1)))

    def test_reference_counts(self):
        ledger = v.Ledger()
        for tool in ("x", "y"):
            ledger.add(tool, 100, "a", 1)
            ledger.add(tool, 103, "a", 1)
            ledger.add(tool, 117, "b", -1)
        with self.assertRaises(ValueError):
            ledger.add("x", 118, "a", -1)
        with self.assertRaises(ValueError):
            ledger.add("x", 103, "b", -1)
        ledger.retract("x", 100)
        self.assertEqual(ledger.counts["x"], (2, 1, 2, 1))
        ledger.revise("x", "a", -1)
        self.assertEqual(ledger.counts["x"], (2, 0, 2, 0))
        self.assertEqual(ledger.reports["x", 103], ("a", -1))
        ledger.delete("x", "a")
        self.assertEqual(ledger.counts["x"], (1, 0, 1, 0))
        self.assertEqual(ledger.counts["y"], (2, 1, 3, 2))
        self.assertEqual(ledger.reports["y", 103], ("a", 1))

    def test_three_report_revision(self):
        true, wrong = v.audit((1, -1, -1), 3)
        self.assertEqual(true, (3, 1, 5, 3))
        self.assertEqual(wrong, (3, 0, 5, 0))
        self.assertGreater(v.rebuild((1, 1, 1, -1, -1))[0], 0)
        self.assertLess(v.rebuild((1, -1, -1))[0], 0)
        _, scores = v.conditional(true, wrong)
        self.assertGreater(scores["duplicateRegret"], 0)
        self.assertEqual(
            scores["reportsMSE"] - scores["eventsMSE"], scores["mseIncrease"]
        )
        self.assertEqual(
            scores["eventsHit"] - scores["wrongEventsHit"],
            scores["eventsCorrectionFixed"] - scores["eventsCorrectionLost"],
        )

    def test_single_event_retraction(self):
        true, wrong = v.audit((-1,), 1)
        self.assertEqual(true, (1, 0, 1, 0))
        self.assertEqual(wrong, (1, 1, 1, 1))
        mass, scores = v.conditional(true, wrong)
        self.assertEqual(mass, F(1, 2))
        self.assertEqual(scores["mseIncrease"], 0)
        self.assertEqual(scores["answerDiff"], 0)
        self.assertEqual(scores["inspectionDiff"], 0)
        self.assertEqual(scores["eventsBuy"], F(5, 15))
        self.assertEqual(scores["eventsCorrectionFixed"], F(5, 15) * F(21, 32))
        self.assertEqual(scores["eventsCorrectionLost"], F(5, 15) * F(11, 32))


if __name__ == "__main__":
    unittest.main()
